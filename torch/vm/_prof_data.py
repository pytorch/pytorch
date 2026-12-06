"""The report of the profile of torch.vm as data: ``build(prof, why, prev)`` makes the dict that is written
as ``prof.json`` and rendered as ``prof.md`` (the step, the cuts in the program's code with the moves of
``torch.vm.hints``, the regions, what is outside regions, rightness, what moved against the report before,
and ``next``: the report's second line). Host time inside regions is the executor's clock (``time`` of a row of
``torch.vm.regions``) over the measured calls; a region's kernels are those of ``torch.vm._kernel_times`` where
``TORCH_VM_PROF_KERNELS`` asked for them.
"""

import collections
import os
import re
import sys
import time

from torch.vm import hints
from torch.vm._prof_rows import (
    CHAIN,
    end_of,
    explain_lines,
    Handles,
    Index,
    middle,
    num,
    pass_names,
    rightness,
    short,
    switch_cost,
    us,
    window,
)


def build(prof, why, prev):
    vm, calls = prof.mod, prof.calls
    st = max(prof.fns, key=lambda s: (s.n, -s.index))
    index, handles = Index(prof), Handles(prev)
    S, T, timed = window(prof, st)
    W = T - S
    snap = st.snaps.get(S, {})
    seen, rows, never = set(), [], 0
    for r in vm._rows(st.run) if st.run is not None else []:
        key = (r["state"], r["where"], r.get("why"))
        if key in seen:
            continue
        seen.add(key)
        if r["state"] == "not movable" and "never ran" in (r.get("why") or ""):
            never += 1
            continue
        r = dict(r)
        r["prog"] = index.find(r["function"], r.get("lines"))
        if "traces" in r:
            was = snap.get(r["where"], (0, 0, 0, 0, None))
            r["d_runs"], r["d_misses"] = (
                r["runs"] - was[0],
                sum(r["misses"].values()) - was[1],
            )
            r["d_traces"] = len(r["traces"]) - was[2]
            if "time" in r:  # the executor's clock over the measured calls
                r["d_time"] = {
                    k: v - (was[4] or {}).get(k, 0) for k, v in r["time"].items()
                }
        rows.append(r)
    regions = [r for r in rows if r["state"] == "region"]

    def per(x):
        return x / W if W else 0.0

    inside = per(sum(r["ops"] * r["d_runs"] for r in regions))
    host = {
        k: per(sum(r["d_time"][k] for r in regions)) / 1e6
        for k in ("check_us", "call_us", "turned_away_us")
    }
    host_inside = sum(host.values())
    # Operators per call as written, in the unit of a region's `ops`: the records of the operator log of the
    # last counted call. (Where no log was taken: as dispatched, which counts below a composite operator's
    # decomposition, and the report says so.)
    counted = st.counted[-1] if st.counted else None
    logged = st.logged is not None
    eager = (
        st.logged
        if logged
        else (counted["operators"] if counted and st.not_logged else None)
    )

    # On a synchronized step a call's time has a third part: the wait for the device behind the host's work.
    wait = timed.get("wait_mean_s")
    # The counts by function of the logged call, in the log's unit (None: the log was not taken).
    in_records = (counted or {}).get("logged") if logged else None

    # ---- part 1: the step
    step = {
        "function": st.name, "passes": pass_names(vm, st.passes), **timed,
        "region_runs_per_call": per(sum(r["d_runs"] for r in regions)),
        "traces_per_call": per(sum(r.get("d_traces", 0) for r in rows)),
        "misses_per_call": per(sum(r.get("d_misses", 0) for r in rows)),
        "operators_as_written": eager, "operators_counted_calls": [c["operators"] for c in st.counted],
        "operators_unit": "records of the operator log" if logged else "as dispatched", "operators_not_logged": st.not_logged,
        "operators_dispatched": counted["operators"] if counted else None,
        "operators_in_regions_per_call": inside, "share_of_operators_in_regions": (inside / eager) if eager else None,
        "host_in_regions_s": host_inside, "host_in_checks_s": host["check_us"], "host_in_calls_s": host["call_us"],
        "host_turned_away_s": host["turned_away_us"], "wait_for_device_s": wait,
        "host_outside_regions_s": timed["time_mean_s"] - host_inside - (wait or 0.0) if "time_mean_s" in timed else None,
        "other_functions": [{"function": s.name, "calls": s.n} for s in prof.fns if s is not st],
    }  # fmt: skip
    entry = index.find(st.name) if hasattr(st.fn, "__code__") else None
    step["file"] = f"{index.show(entry[0])}:{entry[1]}" if entry else None

    # ---- handles of places, in an order that does not depend on costs
    def place_key(r):
        where = r["where"]
        if r["prog"] and r.get("lines"):
            block = where.partition(":")[2].partition(" lines ")[0]
            return f"{r['function']}:{block}+{r['lines'][0] - r['prog'][1]}"
        return where

    for r in sorted(
        (r for r in rows if "traces" in r and (r["prog"] or r["state"] == "region")),
        key=place_key,
    ):
        r["key"] = place_key(r)
        r["handle"] = ("R" if r["state"] == "region" else "P") + str(
            handles.get("P", r["key"])
        )

    def at(r, line=None):
        if not r["prog"]:
            return r["where"]
        return f"{index.show(r['prog'][0])}:{line or (r.get('lines') or (r['prog'][1],))[0]}"

    # ---- part 2: the cuts
    dispatched = (counted or {}).get("under", {})
    under = in_records["under"] if in_records else dispatched
    sites = {}  # (function, the reason from the function's own instruction on) -> what the rows say of it
    component_rows, component_own = collections.defaultdict(list), collections.Counter()

    def site(function, tail, kind, hint, end, line=None, ops=0, caller=None):
        s = sites.setdefault((function, tail), {"function": function, "kind": kind, "hint": hint, "end": end, "lines": set(),
                                               "own": not CHAIN.search(tail), "rows": 0, "callers": [], "ops": 0})  # fmt: skip
        s["rows"] += 1
        s["ops"] += ops
        if line is not None:
            s["lines"].add(line)
        if caller and caller not in s["callers"]:
            s["callers"].append(caller)

    for r in rows:
        state, text = r["state"], r.get("why") or ""
        first = r["lines"][0] if r.get("lines") else (r["prog"][1] if r["prog"] else 0)
        component = r["function"].split(".")[0]
        if state == "not movable":
            chain = [
                (index.chain_name(m.group(1), bool(m.group(2))), m.end())
                for m in CHAIN.finditer(text)
            ]
            program = [(name, end) for (name, is_program), end in chain if is_program]
            if not r["prog"]:
                component_rows[component].append(r)
                component_own[component] += not program
            if (
                program
            ):  # the deciding instruction is in a function of the program further down
                function, tail = program[-1][0], text[program[-1][1] :]
            elif r["prog"]:
                function, tail = r["function"], text
            else:
                continue
            leaf = r["function"] == function and text == tail
            site(function, tail, state, hints.hint({"state": state, "why": tail}), end_of(tail), first if leaf else None,
                 caller=r["function"] if r["prog"] and not leaf and r["function"] != function else None)  # fmt: skip
        elif state == "region":
            if (
                r["prog"]
                and W
                and r["d_runs"] == 0
                and (r["d_misses"] or r["d_traces"])
            ):
                site(
                    r["function"],
                    "miss " + r["where"],
                    "a miss",
                    hints.hint(r),
                    f"a region of {r['ops']} operators did not run: misses {r['misses']}",
                    first,
                    r["ops"],
                )
        elif not r["prog"]:
            if state == "refused":
                component_rows[component].append(r)
                component_own[component] += 1
        elif state == "too small":
            if r["ops"]:
                site(
                    r["function"],
                    "small " + r["where"],
                    state,
                    hints.hint(r),
                    "too small",
                    first,
                    r["ops"],
                )
        else:  # refused, gave up, not yet, on CPython
            m = re.search(r"\(line (\d+): ", text)
            site(
                r["function"],
                text,
                state,
                hints.hint(r),
                short(text),
                int(m.group(1)) if m else first,
                r.get("ops", 0),
            )
    by_line = collections.defaultdict(list)
    for s in sites.values():
        for line in s["lines"]:
            by_line[(s["function"], line)].append(s)
    for s in sites.values():  # on one line of the program, the construct in the program's own instruction names the move
        here = [
            o
            for line in sorted(s["lines"])
            for o in by_line[(s["function"], line)]
            if o["own"] and o["hint"] and o["kind"] != "too small"
        ]
        if not s["own"] and s["kind"] == "not movable" and here:
            s["hint"] = here[0]["hint"]
    groups = {}
    for (function, tail), s in sites.items():
        hint = s["hint"]
        key = (
            f"{function}|{hint.key if hint else re.sub(r'[0-9]+', 'N', s['end'])[:60]}"
        )
        g = groups.setdefault(key, {"key": key, "function": function, "hint": hint, "kinds": [], "lines": set(), "rows": 0, "callers": [],
                                    "ends": collections.Counter(), "ops_at": 0, "entry": index.find(function)})  # fmt: skip
        if s["kind"] not in g["kinds"]:
            g["kinds"].append(s["kind"])
        g["lines"] |= s["lines"]
        g["rows"] += s["rows"]
        g["callers"] += [c for c in s["callers"] if c not in g["callers"]]
        g["ends"][s["end"]] += s["rows"] + (
            1000 if s["own"] and s["hint"] is hint else 0
        )  # the program's own instruction first
        g["ops_at"] += s["ops"]
    blocks_of = collections.defaultdict(list)
    for r in rows:
        if r["prog"] and r.get("kind") == "block" and r.get("ops"):
            blocks_of[r["function"]].append(r)
    cuts = []
    for key in sorted(groups):
        g = groups[key]
        lines = sorted(g["lines"]) or ([g["entry"][1]] if g["entry"] else [0])
        hint = g["hint"]
        order = (
            2
            if g["kinds"] == ["too small"]
            else (
                1
                if hint is None or hint.do.startswith(("nothing", "ignore", "as for"))
                else 0
            )
        )
        end = sorted(g["ends"].items(), key=lambda e: (-e[1], e[0]))[0][0]
        cuts.append({
            "key": key, "function": g["function"], "kinds": g["kinds"],
            "at": (f"{index.show(g['entry'][0])}:" if g["entry"] else f"{g['function']} line ") + ",".join(map(str, lines[:6])),
            "lines": lines, "why": end, "reasons": len(g["ends"]), "rows": g["rows"], "callers": g["callers"],
            "ops_before": sum(b["ops"] for b in blocks_of[g["function"]] if b["lines"][1] < lines[0]),
            "ops_after": sum(b["ops"] for b in blocks_of[g["function"]] if b["lines"][0] > lines[-1]),
            "ops_at": sum(b["ops"] for b in blocks_of[g["function"]] if b["lines"][0] <= lines[-1] and b["lines"][1] >= lines[0]), "ops_under": max([under.get(f, 0) for f in (g["function"], *g["callers"])], default=0),
            "hint": hint.key if hint else None, "move": hint.do if hint else None, "see": hint.section if hint else None, "order": order,
        })  # fmt: skip
    cuts.sort(
        key=lambda c: (c["order"], -c["rows"], -c["ops_under"], c["lines"][0], c["key"])
    )
    for c in cuts:  # a new cut takes the next number in the order of the report; a known one keeps its own
        c["handle"] = f"C{handles.get('C', c['key'])}"

    # ---- part 3: the regions
    made = explain_lines(vm, prof)
    timed_kernels = sys.modules.get("torch.vm._kernel_times")
    kernels = timed_kernels.rows() if timed_kernels is not None else {}
    region_rows = []
    for r in regions:
        d, k = r["d_time"], kernels.get(r["where"])
        region_rows.append({
            "host_us_per_call": per(d["check_us"] + d["call_us"] + d["turned_away_us"]),
            "check_us_per_run": d["check_us"] / d["runs"] if d["runs"] else None,
            "call_us_per_run": d["call_us"] / d["runs"] if d["runs"] else None,
            "turned_away_per_call": per(d["turned_away"]), "kernels": dict(k, kernels=k["kernels"][:8]) if k else None,
            "handle": r["handle"], "key": r["key"], "where": r["where"], "at": at(r) if r["prog"] else None, "function": r["function"],
            "program": bool(r["prog"]), "ops": r["ops"], "inputs": r["inputs"], "weights": r["constants"], "reads": r["reads"],
            "variants": r["variants"], "runs": r["runs"], "runs_per_call": per(r["d_runs"]), "ops_per_call": per(r["ops"] * r["d_runs"]),
            "misses": dict(r["misses"]), "misses_per_call": per(r["d_misses"]), "traces_per_call": per(r["d_traces"]),
            "effects": len(r["effects"]), "values": list(r["values"])[:4], "passes": made.get(r["where"], "no record in vm.explain"),
        })  # fmt: skip
    region_rows.sort(
        key=lambda r: (-r["ops_per_call"], -r["misses_per_call"], -r["ops"], r["key"])
    )

    # ---- part 4: outside regions
    # The rows count in the unit of the head: the log's records where the log was taken, with the count as
    # dispatched beside it.
    parents = (counted or {}).get("parents", {})
    names = set(under) | set(dispatched) | {r["function"] for r in rows if r["prog"]}
    own = (in_records or counted or {}).get("own", {})
    functions = []
    for name in sorted(names):
        below = {name} | {g for g, above in parents.items() if name in above}
        ran = per(
            sum(
                r["ops"] * r["d_runs"]
                for r in regions
                if r["prog"] and r["function"] in below
            )
        )
        entry = index.find(name)
        above = [
            r["handle"]
            for r in regions
            if r["prog"] and r["function"] in parents.get(name, ()) and r["d_runs"]
        ]
        functions.append({
            "handle": f"F{handles.get('F', name)}", "function": name, "at": f"{index.show(entry[0])}:{entry[1]}" if entry else None,
            "operators_under": under.get(name, 0), "operators_own": own.get(name, 0), "dispatched_under": dispatched.get(name, 0),
            "in_regions_per_call": ran, "outside_per_call": None if above else max(under.get(name, 0) - ran, 0), "callers_regions": above,
        })  # fmt: skip
    functions.sort(
        key=lambda f: (
            f["outside_per_call"] is None,
            -(f["outside_per_call"] or 0),
            -f["operators_under"],
            f["function"],
        )
    )
    made_in = (in_records or counted or {}).get("library", {})
    components = []
    for name in sorted(set(component_rows) | set(made_in)):
        its = component_rows.get(name, [])
        ends = collections.Counter(end_of(r.get("why") or "", 90) for r in its)
        found = collections.Counter()
        for r in its:  # a library row is read with the function it is in: the table names components by their classes
            h = hints.hint(
                {"state": r["state"], "why": f"in {r['function']}: {r.get('why')}"}
            )
            if h is not None:
                found[h.key] += 1
        best = (
            sorted(found.items(), key=lambda e: (-e[1], e[0]))[0][0] if found else None
        )
        hint = next((h for h in hints.HINTS if h.key == best), None)
        components.append({
            "handle": f"L{handles.get('L', name)}", "component": name, "operators_made_in_it": made_in.get(name, 0), "rows": len(its),
            "rows_of_its_own": component_own.get(name, 0), "reasons": sorted(ends.items(), key=lambda e: (-e[1], e[0]))[:2],
            "hint": hint.key if hint else None, "move": hint.do if hint else None, "see": hint.section if hint else None,
        })  # fmt: skip
    components.sort(
        key=lambda c: (-c["rows"], -c["operators_made_in_it"], c["component"])
    )
    no_region = [
        r for r in rows if r["prog"] and r["state"] != "region" and r.get("ops")
    ]
    outside = {
        "operators_as_written": eager, "in_regions_per_call": inside, "outside_per_call": (eager - inside) if eager is not None else None,
        "in_library_places_per_call": per(sum(r["ops"] * r["d_runs"] for r in regions if not r["prog"])),
        "program_places_no_region": {s: [sum(r["state"] == s for r in no_region), sum(r["ops"] for r in no_region if r["state"] == s)]
                                     for s in sorted({r["state"] for r in no_region})},
        "functions": functions, "components": components, "rows_never_ran": never,
        "rows_unit": "records of the operator log" if in_records else "as dispatched",
        "records_in_no_row": in_records["unplaced"] if in_records else 0,
    }  # fmt: skip

    # ---- part 5 and the switch's own cost
    rightness_, switch = rightness(prof), switch_cost(prof, st)

    data = {"tool": "torch.vm profile 1", "written": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "why": why, "pid": os.getpid(),
            "argv": list(getattr(sys, "orig_argv", sys.argv))[:12], "hints": "torch.vm.hints", "calls_setting": calls, "step": step, "cuts": cuts,
            "regions": region_rows, "outside": outside, "rightness": rightness_, "switch": switch, "handles": handles.maps,
            "places": {r["key"]: [r["handle"], r["state"], r.get("ops", 0)] for r in rows if "key" in r}}  # fmt: skip
    data["against"] = against(data, prev) if prev else None
    data["next"] = next_move(data)
    data["next"]["preset"] = preset(data)
    return data


def against(now, prev):
    a, b = prev.get("step", {}), now["step"]
    out = {
        "written": prev.get("written"),
        "why": prev.get("why"),
        "passes": a.get("passes"),
        "calls": a.get("calls"),
        "step": {},
    }
    # Kernel timing in one of the two only: on a device every host time of the start that had it is higher.
    out["kernels_asked"] = [a.get("kernels_asked") or 0, b["kernels_asked"]]
    out["device"] = bool(a.get("gpu") or b["gpu"])
    for key in ("time_per_call_s", "back_to_back_s", "call_to_call_s", "host_in_regions_s", "host_outside_regions_s",
                "wait_for_device_s", "region_runs_per_call", "traces_per_call", "misses_per_call",
                "operators_as_written", "operators_in_regions_per_call", "share_of_operators_in_regions"):  # fmt: skip
        if a.get(key) is not None or b.get(key) is not None:
            out["step"][key] = [a.get(key), b.get(key)]
    was, is_ = prev.get("places", {}), now["places"]
    out["regions_gained"] = sorted(
        f"{v[0]} {k} ({v[2]} operators)"
        for k, v in is_.items()
        if v[1] == "region" and was.get(k, [0, ""])[1] != "region"
    )
    out["regions_lost"] = sorted(
        f"{v[0]} {k} ({v[2]} operators)"
        for k, v in was.items()
        if v[1] == "region" and is_.get(k, [0, ""])[1] != "region"
    )
    # A region of both reports: what an entry of it cost the host per run then and now, and its largest kernel.
    before = {r["key"]: r for r in prev.get("regions", [])}
    out["regions_host"] = []
    for r in sorted(now["regions"], key=lambda r: -r["host_us_per_call"]):
        b = before.get(r["key"])
        if (
            b is None
            or b.get("check_us_per_run") is None
            or r["check_us_per_run"] is None
        ):
            continue
        tops = [(x.get("kernels") or {}).get("kernels") or [None] for x in (b, r)]
        out["regions_host"].append({
            "handle": r["handle"], "check_us_per_run": [b["check_us_per_run"], r["check_us_per_run"]],
            "call_us_per_run": [b["call_us_per_run"], r["call_us_per_run"]],
            "top_kernel": [t[0] and [t[0]["name"], t[0]["us_per_run"], launches(t[0])] for t in tops],
        })  # fmt: skip
    old, new = (
        {c["key"]: c for c in prev.get("cuts", [])},
        {c["key"]: c for c in now["cuts"]},
    )
    out["cuts_gone"] = [
        f"{c['handle']} {c['hint'] or c['kinds'][0]} at {c['at']}"
        for k, c in sorted(old.items())
        if k not in new
    ]
    out["cuts_new"] = [
        f"{c['handle']} {c['hint'] or c['kinds'][0]} at {c['at']}"
        for k, c in sorted(new.items())
        if k not in old
    ]
    return out


def preset(data):
    """A preset of ``torch.vm.library`` for what this report shows, or None: the first whose entry lists the
    key of a cut that has a move, or a part of the name of a timed kernel, and none of whose pieces the
    function's pass list names. One lookup in a table (``torch.vm.library.presets.named``), as a row's hint is."""
    from torch.vm.library import presets

    cuts = [c["hint"] for c in data["cuts"] if c["order"] == 0 and c["hint"]]
    kernels = [
        k["name"]
        for r in data["regions"]
        if r["kernels"]
        for k in r["kernels"]["kernels"]
    ]
    return presets.named(cuts, kernels, data["step"].get("passes") or "")


def first_move(do):
    return do[: do.index("`", 1) + 1] if do.startswith("`") and "`" in do[1:] else do


# One of two times is the larger from this ratio on; below it the two are "about equal".
MARGIN = 1.2
# The operators' times under the profiler fit inside the call that held them up to this ratio.
FIT = 1.1
# An operator is named from this many times what an empty operator read, per launch.
WELL_ABOVE = 5.0


def launches(k):
    n = k["launches_per_run"]
    return f"{num(n)} launch{'' if n == 1 else 'es'}"


def kernel_line(r, k, top, more):
    cost = f"kernel {middle(top['name'], 60)} in {r['handle']}: {launches(top)}, {us(top['us_per_run'] / 1e6)} a run, {100 * top['share']:.0f}% of the kernels' time ({k['what']}; {num(k['runs'])} timed runs{more})"
    return {
        "cost": cost,
        "move": "a kernel of your own for it, tried on this region with vm.trial",
        "handle": r["handle"],
        "see": "sections 3 and 4",
    }


def timed_runs_among_the_calls(f):
    """The runs that TORCH_VM_PROF_KERNELS had timed are among the measured calls (a region that runs too
    rarely for them to be over in time): every time of the step carries profiler sessions, and no part of it
    can be named."""
    if not f["among"]:
        return None
    return {
        "cost": "cannot tell: runs timed for TORCH_VM_PROF_KERNELS are among the measured calls, so the step's times carry the profiler's sessions",
        "move": "more calls behind the timed runs, or the same start without TORCH_VM_PROF_KERNELS",
        "handle": None,
        "see": "part 7",
    }


def parts_do_not_add_up(f):
    """The regions' rows are process-wide: where their entries cost more than the step takes, runs that are not
    this function's calls are among them, and no part of the step can be named."""
    if f["inside"] <= FIT * f["step"]:
        return None
    cost = f"cannot tell: the regions' entries cost the host {us(f['inside'])} per call, more than the step's {us(f['step'])}: their rows count runs that are not this function's calls (another function from torch.vm, another thread)"
    return {
        "cost": cost,
        "move": "profile the step alone: one function from torch.vm per start",
        "handle": None,
        "see": "part 1",
    }


def the_device(f):
    """The wait for the device is the largest part: the step is the device's. A kernel is named from timed runs,
    with its launches; without them the line says how to get them, and never names the entry."""
    if f["wait"] <= max(f["inside"], f["outside"]):
        return None
    timed = [
        r
        for r in f["rows"]
        if r["kernels"]
        and r["kernels"]["kernels"]
        and r["kernels"]["what"].startswith("device")
    ]
    waits = f"waits for the device {us(f['wait'])} of its {us(f['step'])}"
    if timed:
        r = max(timed, key=lambda r: (r["kernels"]["us_per_run"], r["key"]))
        more = f"; the step {waits}"
        return kernel_line(r, r["kernels"], r["kernels"]["kernels"][0], more)
    cost = f"the step is the device's: it {waits} (the host: {us(f['inside'])} inside regions, {us(f['outside'])} outside)"
    if f["asked"]:
        return {
            "cost": cost + "; the timed runs gave no kernels of the device",
            "move": "none here: part 3 says why no kernel was read",
            "handle": f["region"]["handle"],
            "see": "part 3",
        }
    return {
        "cost": cost,
        "move": "TORCH_VM_PROF_KERNELS=3 on the same start says which kernel",
        "handle": f["region"]["handle"],
        "see": "section 2",
    }


def outside_regions(f):
    """The host outside regions is the largest part, though the regions hold the operators: the report has no
    time by line there, and says so."""
    if f["outside"] <= f["inside"]:
        return None
    rest = f"{us(f['inside'])} inside regions" + (
        f", {us(f['wait'])} waiting for the device" if f["device"] else ""
    )
    read = ", a value read off the device there" if f["device"] else ""
    cost = f"the host outside regions takes {us(f['outside'])} of the step's {us(f['step'])} ({rest}) though regions hold the operators: the program's Python around them, the executor between them{read}, or a wait for another thread; this report cannot tell which lines"
    return {
        "cost": cost,
        "move": "a sampling profiler from outside the process on the step (one set inside it runs every frame on CPython)",
        "handle": None,
        "see": "part 7",
    }


def a_kernel_on_the_host(f):
    """The entry is the largest part and its operators were timed on the CPU: one is named only where their sum
    fits inside the region's call, it has a kernel of its own (no view), it reads well above what the profiler
    costs per operator, and the operators are the larger part of the entry."""
    r, k = f["region"], f["region"]["kernels"]
    if not f["on_host"] or k["us_per_run"] > FIT * r["call_us_per_run"]:
        return None
    top = next((x for x in k["kernels"] if not x.get("view")), None)
    floor = k.get("empty_operator_us")
    if (
        top is None
        or not floor
        or top["us_per_run"] / top["launches_per_run"] < WELL_ABOVE * floor[0]
        or 2 * k["us_per_run"] < r["check_us_per_run"] + r["call_us_per_run"]
    ):
        return None
    fits = f"; their sum {us(k['us_per_run'] / 1e6)} fits the call's {us(r['call_us_per_run'] / 1e6)}"
    return kernel_line(r, k, top, fits)


def the_entry(f):
    """The entry is the largest part: it is named with its checks and its call, and the move is by which of the
    two is larger by the margin ("about equal" below it). What timed runs said of its kernels is beside it."""
    r, k = f["region"], f["region"]["kernels"]
    checks, call = r["check_us_per_run"], r["call_us_per_run"]
    step = f" of the step's {us(f['step'])}" if f["step"] else ""
    cost = f"the entry of {r['handle']} costs the host {us(r['host_us_per_call'] / 1e6)}{step} (a run: checks {us(checks / 1e6)}, call {us(call / 1e6)}"
    cost += ")" if max(checks, call) >= MARGIN * min(checks, call) else ": about equal)"
    slower = False
    if f["on_host"]:
        floor = k.get("empty_operator_us")
        each = f" ({us(floor[0] / 1e6)} each)" if floor else " (not measured here)"
        if k["us_per_run"] > FIT * call:
            # What the profiler costs can explain an excess of up to its cost per launch.
            excess = k["us_per_run"] - call
            slower = bool(floor) and excess > k["launches_per_run"] * floor[0]
            cost += (
                f"; its operators read {us(k['us_per_run'] / 1e6)} a run under the profiler, more than the call takes: "
                + (
                    f"the timed runs were slower than the step's own, by more than the profiler's cost{each}"
                    if slower
                    else f"they are too small for the profiler's own cost{each}"
                )
            )
        elif 2 * k["us_per_run"] < checks + call:
            cost += f"; its operators take {us(k['us_per_run'] / 1e6)} of it"
        else:
            cost += f"; none of its operators reads well above the profiler's own cost{each}"
    elif k and k["kernels"]:
        cost += f"; its kernels take {us(k['us_per_run'] / 1e6)} on the device"
    if checks >= MARGIN * call:
        move, see = "less for the entry to check: fewer weights and reads per region", "section 3"  # fmt: skip
    elif call < MARGIN * checks:
        move, see = "either: less for the entry to check (fewer weights and reads per region), or the lowering's own way to its graph", "section 3"  # fmt: skip
    elif slower:
        move, see = "more timed runs on the same start, for a median that stands for the step: TORCH_VM_PROF_KERNELS=10", "section 2"  # fmt: skip
    elif f["device"] or (k and k["kernels"]):
        move, see = "the lowering's own way to its graph (one graph bound to the region's weights)", "section 3"  # fmt: skip
    else:
        # On the CPU the call holds the operators' own time: timed runs say how much of it.
        move, see = "TORCH_VM_PROF_KERNELS=3 on the same start: the kernels inside the call, by their time in the step", "section 2"  # fmt: skip
    return {"cost": cost, "move": move, "handle": r["handle"], "see": see}


# The rules of the cost inside regions, in order: the first that speaks is the report's second line.
INSIDE_RULES = (
    timed_runs_among_the_calls,
    parts_do_not_add_up,
    the_device,
    outside_regions,
    a_kernel_on_the_host,
    the_entry,
)


def inside_cost(data):
    """The largest cost of a step whose operators are in regions, by the report's own numbers. A call's mean
    time has three parts the report knows: the host inside regions (the executor's clock: checks, calls), the
    host outside regions, and on a synchronized step the wait for the device. INSIDE_RULES name the largest, or
    say that the report cannot tell. None: no region ran with a clock among the measured calls."""
    s, rows = (
        data["step"],
        [r for r in data["regions"] if r["check_us_per_run"] is not None],
    )
    if not rows:
        return None
    # (Means on all sides: the clock's sums over the measured calls, and those calls' mean time.)
    region = max(rows, key=lambda r: (r["host_us_per_call"], r["key"]))
    k = region["kernels"]
    facts = {
        "step": s.get("time_mean_s") or 0.0,
        "inside": s["host_in_regions_s"],
        "outside": s.get("host_outside_regions_s") or 0.0,
        "wait": s.get("wait_for_device_s") or 0.0,
        "device": s.get("wait_for_device_s") is not None,
        "asked": bool(s.get("kernels_asked")),
        "among": bool(s.get("kernels_asked"))
        and (s.get("kernels_until") is None or s["kernels_until"] > s["window"][0]),
        "rows": rows,
        "region": region,
        "on_host": bool(k and k["kernels"] and not k["what"].startswith("device")),
    }
    if not facts["step"]:
        # No measured call's time (no synchronized call among them): only the entry is known.
        return the_entry(facts)
    for rule in INSIDE_RULES:
        found = rule(facts)
        if found is not None:
            return found
    return None


def next_move(data):
    """The report's first line: the largest cost, the move, and the row that has it."""
    s, cuts, regions = data["step"], data["cuts"], data["regions"]
    cut = cuts[0] if cuts and cuts[0]["order"] == 0 else None
    library = next(
        (
            c
            for c in data["outside"]["components"]
            if c["rows_of_its_own"] and c["move"]
        ),
        None,
    )
    share, eager = s["share_of_operators_in_regions"], s["operators_as_written"]
    if not s["calls"] or eager is None:
        return {
            "cost": "the function was called fewer than 2 times",
            "move": "call it at least 40 times",
            "handle": None,
            "see": "section 1",
        }
    if not eager:
        # A generator function (its call only makes the generator) or a function without tensor work.
        return {
            "cost": "none to move: the function ran no operator when its calls were counted",
            "move": "compile the function that does the tensor work",
            "handle": None,
            "see": "section 1",
        }
    outside = eager - s["operators_in_regions_per_call"]
    if (
        share < 0.5
        and library
        and (cut is None or library["rows_of_its_own"] > cut["rows"])
    ):
        cost = f"{num(outside)} of {num(eager)} operators per call run outside regions; {num(library['rows'])} rows end regions in {library['component']}"
        return {
            "cost": cost,
            "move": first_move(library["move"]),
            "handle": library["handle"],
            "see": library["see"],
        }
    if not regions:
        cost = f"no region: all {num(eager)} operators per call run as written"
    elif share < 0.9:
        cost = f"{num(outside)} of {num(eager)} operators per call run outside regions"
    elif s["region_runs_per_call"] >= 1.5:
        cost = f"{num(s['region_runs_per_call'])} region runs per call where one is possible"
    elif s["traces_per_call"] > 0.05 or s["misses_per_call"] > 0.05:
        cost = f"{num(s['traces_per_call'])} traces and {num(s['misses_per_call'])} misses per call"
    else:
        found = inside_cost(data)
        if found is not None:
            return found
        cost = f"none seen: {num(s['region_runs_per_call'])} region run per call holds {num(s['operators_in_regions_per_call'])} of {num(eager)} operators"
        return {
            "cost": cost,
            "move": "the region's own cost: kernels, the lowering, the entry",
            "handle": None,
            "see": "sections 2 and 3",
        }
    if cut is None:
        return {
            "cost": cost,
            "move": "none in the table of torch.vm.hints for the rows of this program",
            "handle": None,
            "see": "part 2 and part 4",
        }
    return {
        "cost": cost,
        "move": first_move(cut["move"]),
        "handle": cut["handle"],
        "see": cut["see"],
    }
