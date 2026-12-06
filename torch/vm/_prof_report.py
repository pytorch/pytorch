"""The report of the profile of torch.vm (``torch.vm._prof``): built from what the wrapper recorded and from
the engine's own reports (the rows of ``torch.vm.regions``, ``torch.vm.explain``), with the moves of
``torch.vm.hints``, and written as text and as data. Imported when a report is written.

Interface: ``write(prof, why)``.
"""

import json
import os
import time

from torch.vm._prof import COUNTED
from torch.vm._prof_data import build, launches
from torch.vm._prof_rows import middle, num, us


MAX_LINES = 150


def wrap(text, width=160, indent="   "):
    out = []
    while len(text) > width:
        cut = text.rfind(" ", len(indent) + 20, width)
        cut = width if cut < 0 else cut
        out.append(text[:cut])
        text = indent + text[cut:].lstrip()
    out.append(text)
    return out


def render(data, md_path, json_path, prev_path, top):
    s, L, said = data["step"], [], {}

    def add(text):
        L.extend(wrap(text))

    def move(
        row,
    ):  # a move is written once in full, then by the handle of the row that has it
        if not row["move"]:
            return "move: none in the table of torch.vm.hints"
        if row["hint"] in said:
            return f"move: as {said[row['hint']]}"
        said[row["hint"]] = row["handle"]
        return f"move: {row['move']} ({row['see']})"

    n = data["next"]
    add(
        f"# torch.vm profile: {' '.join(os.path.basename(a) if os.sep in a else a for a in data['argv'][:6])} (pid {data['pid']}; {data['written']}; {data['why']})"
    )
    see = n["see"].split("; ")[0]
    exists = n.get("preset")
    add(
        f"NEXT: {n['cost']} -> {n['move']} ({'; '.join(x for x in (n['handle'], 'skill ' + see if see.startswith('section') else see) if x)})"
        + (
            f"; a preset exists for this: `torch.vm.library.presets.{exists}`"
            if exists
            else ""
        )
    )
    S, T = s["window"]
    add(
        f"## 1. The step: {s['function']}"
        + (f" ({s['file']})" if s["file"] else "")
        + f", passes {s['passes']}; {s['calls']} calls, calls {S} to {T - 1} measured"
    )
    if s["short_run"]:
        add(
            f"TOO FEW CALLS: the measured calls are not all behind the warm-up (the setting asks for the last {data['calls_setting']}{' x 3' if s['gpu'] else ''}; regions are traced from call 24 on the stock schedule)"
        )
    if "time_per_call_s" in s:
        add(
            f"time per call: {us(s['time_per_call_s'])} (median of {s['timed_calls']}; {us(s['time_min_s'])[:-3]} to {us(s['time_max_s'])[:-3]})"
            + ("; synchronized" if s["gpu"] else "")
        )
    if "back_to_back_s" in s:
        add(
            f"back to back: {us(s['back_to_back_s'])} per call ({s['back_to_back_calls']} calls)"
        )
    elif s["gpu"]:
        add(
            "back to back: not measured (no whole block of calls without a synchronize among the measured calls)"
        )
    elif "call_to_call_s" in s:
        add(f"call to call: {us(s['call_to_call_s'])}")
    add(
        f"per call: {num(s['region_runs_per_call'])} region runs, {num(s['traces_per_call'])} traces, {num(s['misses_per_call'])} misses"
    )
    if s["operators_as_written"] is None:
        add("operators per call as written: not measured (fewer than 2 calls)")
    else:
        share, dispatched = (
            s["share_of_operators_in_regions"],
            s["operators_dispatched"],
        )
        of_them = "none to be in a region" if share is None else f"{100 * share:.0f}%"
        counts = f"operators per call: {num(s['operators_as_written'])} as written; {num(s['operators_in_regions_per_call'])} in regions that ran ({of_them})"
        if s["operators_unit"] != "as dispatched":
            # (One unit on both sides: a composite operator is one record, as it is one of a region's.)
            add(
                counts
                + (
                    f"; as dispatched, below the composite operators: {num(dispatched)}"
                    if dispatched not in (None, s["operators_as_written"])
                    else ""
                )
            )
        else:
            add(
                f"{counts}: NOT LIKE FOR LIKE: as written is as dispatched (below the composite operators), a region's are records of its operator log; the log of call {COUNTED} was not taken ({s['operators_not_logged']})"
            )
    outside, wait = s["host_outside_regions_s"], s["wait_for_device_s"]
    if outside is None:
        rest = ""
    elif wait is None:
        rest = f"; outside regions: {us(outside)} (the calls' mean time less that"
        # (No synchronized call was measured: what the device took is not apart from the host's.)
        rest += ", the wait for the device included)" if s["gpu"] else ")"
    else:
        rest = f"; outside regions: {us(outside)}; the wait for the device: {us(wait)} (at the synchronize behind each call; the three are the calls' mean time)"
    add(
        f"host time inside regions: {us(s['host_in_regions_s'])} per call (their checks {us(s['host_in_checks_s'])[:-3]}, their calls {us(s['host_in_calls_s'])[:-3]}, entries turned away {us(s['host_turned_away_s'])[:-3]}){rest}"
    )
    for o in s["other_functions"][:3]:
        add(
            f"also wrapped with torch.vm: {o['function']}, {o['calls']} calls (the rows below are process-wide)"
        )
    cuts = [c for c in data["cuts"] if c["order"] < 2]
    small = [c for c in data["cuts"] if c["order"] == 2]
    add(
        f"## 2. Cuts ({len(cuts)}): a move first, then by the rows a cut decides and the operators under it"
    )
    for c in cuts[:top]:
        more = f" (+{c['reasons'] - 1} reasons)" if c["reasons"] > 1 else ""
        callers = (
            f"; keeps apart {' > '.join(c['callers'][:4])}" if c["callers"] else ""
        )
        add(
            f"{c['handle']} {c['hint'] or 'no hint'} {c['at']} {c['function']} [{', '.join(c['kinds'])}]: {c['why']}{more}; decides {c['rows']} row{'s' if c['rows'] != 1 else ''}{callers}"
        )
        text = move(c)
        ops = f"   operators: {c['ops_at']} in the blocks at it, {c['ops_before']} before, {c['ops_after']} after (its function); {c['ops_under']} per call under the functions named"
        if len(text) < 40:
            add(f"{ops}; {text}")
        else:
            add(ops)
            add(f"   {text}")
    if len(cuts) > top:
        add(
            f"and {len(cuts) - top} more: {', '.join(c['handle'] + ' ' + (c['hint'] or c['kinds'][0]) + ' ' + c['at'] for c in cuts[top : top + 8])}"
        )
    if small:
        add(
            f"too small: {len(small)} function{'s' if len(small) != 1 else ''}, {sum(c['ops_at'] for c in small)} operators ({', '.join(c['handle'] + ' ' + c['at'] for c in small[:8])}): nothing to do unless no region is above them (skill section 1)"
        )
    add(f"## 3. Regions ({len(data['regions'])}): by the operators they ran per call")
    for r in data["regions"][:top]:
        misses = (
            f"; misses {num(r['misses_per_call'])} per call {r['misses']}"
            if r["misses"]
            else ""
        )
        carried = f", {r['effects']} writes carried" if r["effects"] else ""
        add(
            f"{r['handle']} {r['where']}"
            + (f" ({r['at']})" if r["at"] else " (library)")
            + f": {num(r['ops'])} operators, {num(r['inputs'])} inputs, {num(r['weights'])} weights, {num(r['reads'])} reads, {num(r['variants'])} variants{carried}; {num(r['runs_per_call'])} runs per call ({num(r['runs'])} in all){misses}; {r['passes']}"
        )
        away = (
            f"; {num(r['turned_away_per_call'])} entries per call turned away"
            if r["turned_away_per_call"]
            else ""
        )
        if r["check_us_per_run"] is not None:
            add(
                f"   host: {us((r['check_us_per_run'] + r['call_us_per_run']) / 1e6)} a run (checks {us(r['check_us_per_run'] / 1e6)[:-3]}, call {us(r['call_us_per_run'] / 1e6)[:-3]}); {us(r['host_us_per_call'] / 1e6)} per call{away}"
            )
        k = r["kernels"]
        if k and k["kernels"]:
            graphs = (
                f"; inside {num(k['graph_launches_per_run'])} CUDA graph replay a run"
                if k["graph_launches_per_run"]
                else ""
            )
            add(
                f"   kernels ({k['what']}; {num(k['runs'])} runs; {us(k['us_per_run'] / 1e6)} a run{graphs}): "
                + "; ".join(
                    f"{middle(x['name'], 96)} {us(x['us_per_run'] / 1e6)} {100 * x['share']:.0f}% in {launches(x)}"
                    + (" (a view: no kernel of its own)" if x.get("view") else "")
                    for x in k["kernels"][:4]
                )
            )
        elif k:
            add(f"   kernels: {k['note'] or 'no run of it was timed'}")
    if len(data["regions"]) > top:
        add(f"and {len(data['regions']) - top} more")
    o = data["outside"]
    no = "; ".join(
        f"{state} {v[1]} in {v[0]}"
        for state, v in o["program_places_no_region"].items()
    )
    head = (
        f"{num(o['outside_per_call'])} of {num(o['operators_as_written'])} operators per call"
        if o["operators_as_written"] is not None
        else "operators not counted"
    )
    lib = (
        f"; regions in library functions ran {num(o['in_library_places_per_call'])}"
        if o["in_library_places_per_call"]
        else ""
    )
    add(
        f"## 4. Outside regions: {head}; no-region places of the program, by the rows: {no or 'none'}{lib}"
    )
    # The rows count what the head counts: the log's records where the log was taken.
    in_records = o["rows_unit"] != "as dispatched"
    add(
        "function: operators per call made under it as written | by its own lines | in regions in it or in functions it calls | outside"
        + (
            ""
            if in_records
            else " (the first two as dispatched, below the composite operators: NOT the unit of the other two)"
        )
    )
    for f in o["functions"][:top]:
        rest = (
            num(f["outside_per_call"])
            if f["outside_per_call"] is not None
            else f"in a caller's region ({', '.join(f['callers_regions'][:3])}) or outside"
        )
        differs = in_records and f["dispatched_under"] != f["operators_under"]
        add(
            f"{f['handle']} {f['function']}"
            + (f" ({f['at']})" if f["at"] else "")
            + f": {num(f['operators_under'])}"
            + (f" ({num(f['dispatched_under'])} as dispatched)" if differs else "")
            + f" | {num(f['operators_own'])} | {num(f['in_regions_per_call'])} | {rest}"
        )
    if len(o["functions"]) > top:
        add(f"and {len(o['functions']) - top} more")
    if o["records_in_no_row"]:
        add(
            f"in no row: {num(o['records_in_no_row'])} of the operators as written (one that handed its input back or returned no tensor has no place among the dispatched)"
        )
    with_rows = [c for c in o["components"] if c["rows"]]
    without = [
        c for c in o["components"] if not c["rows"] and c["operators_made_in_it"]
    ]
    if with_rows:
        add(
            "library component: operators per call made in it as written | rows that end regions in it (the most frequent reasons)"
        )
    for c in with_rows[:top]:
        reasons = "; ".join(f"{k} x {text}" for text, k in c["reasons"])
        lead = (
            c is with_rows[0] or c["hint"] == "library-component"
        )  # the table's moves are for the program's rows: one per component kind
        add(
            f"{c['handle']} {c['component']}: {num(c['operators_made_in_it'])} | {num(c['rows'])} ({reasons})"
            + (f"; {move(c)}" if lead and c["move"] else "")
        )
    if len(with_rows) > top:
        add(
            f"and {len(with_rows) - top} more with rows: {', '.join(c['component'] + ' ' + str(c['rows']) for c in with_rows[top : top + 12])}"
        )
    if without:
        add(
            f"no rows end regions in: {', '.join(c['component'] + ' ' + str(c['operators_made_in_it']) for c in without[:12])}"
            + (f", and {len(without) - 12} more" if len(without) > 12 else "")
            + " (operators per call made in them)"
        )
    r = data["rightness"]
    if not r["asked"]:
        add("## 5. Rightness: not asked (TORCH_VM_PROF_CHECK=SHARE)")
    else:
        add(
            f"## 5. Rightness: {r['checked']} calls (every {r['every']}th) also ran as written; {r['differed']} differed bit for bit; largest difference {r['largest_difference']:.3g}"
        )
        if r["first_difference"]:
            add(f"first difference: {r['first_difference']}")
        if r["not_checked"]:
            add(f"not checked: {r['not_checked']}")
    a = data["against"]
    if a is None:
        add("## 6. Against the last report: none at this path")
    else:
        add(
            f"## 6. Against the report of {a['written']} (passes {a['passes']}; {a['calls']} calls; kept as {os.path.basename(prev_path)})"
        )
        label = {"time_per_call_s": "time per call", "back_to_back_s": "back to back", "call_to_call_s": "call to call", "region_runs_per_call": "region runs per call",
                 "host_in_regions_s": "host inside regions", "host_outside_regions_s": "host outside regions", "wait_for_device_s": "wait for the device",
                 "traces_per_call": "traces", "misses_per_call": "misses", "operators_as_written": "operators per call as written",
                 "operators_in_regions_per_call": "in regions that ran", "share_of_operators_in_regions": "share in regions"}  # fmt: skip
        # Kernel timing in one of the two starts only: on a device every host time of that start is higher, so
        # no time of the two is held against the other.
        k_was, k_now = a.get("kernels_asked", [0, 0])
        one_only = bool(k_was) != bool(k_now)
        unlike = one_only and a.get("device")
        if one_only:
            which = "this report" if k_now else "the report before"
            add(
                f"KERNEL TIMING IN ONE OF THE TWO ONLY ({which}: TORCH_VM_PROF_KERNELS): "
                + (
                    "on a device every host time of a start with it is higher (part 7), so no time of the two is compared here; compare two starts without it"
                    if unlike
                    else "on the CPU the times of the two starts compare (the timed runs are not among the measured calls)"
                )
            )
        times, counts = [], []
        for key, (was, now) in a["step"].items():
            if key.endswith("_s"):
                if unlike:
                    continue
                change = f" ({100 * (now - was) / was:+.0f}%)" if was and now else ""
                times.append(
                    f"{label[key]} {us(was)[:-3] if was is not None else 'none'} -> {us(now) if now is not None else 'none'}{change}"
                )
            elif key.startswith("share"):
                counts.append(
                    f"{label[key]} {100 * (was or 0):.0f}% -> {100 * (now or 0):.0f}%"
                )
            else:
                (counts if key.startswith("operators") else times).append(
                    f"{label[key]} {num(was) if was is not None else 'none'} -> {num(now) if now is not None else 'none'}"
                )
        if times:
            add("; ".join(times))
        add("; ".join(counts))
        for h in [] if unlike else a.get("regions_host", [])[:top]:
            (c0, c1), (r0, r1), (k0, k1) = (
                h["check_us_per_run"],
                h["call_us_per_run"],
                h["top_kernel"],
            )
            kernel = (
                f"; largest kernel {middle(k0[0], 40)} {us(k0[1] / 1e6)} in {k0[2]} -> {middle(k1[0], 40)} {us(k1[1] / 1e6)} in {k1[2]}"
                if k0 and k1
                else ""
            )
            add(
                f"{h['handle']} host a run: checks {us(c0 / 1e6)[:-3]} -> {us(c1 / 1e6)}, call {us(r0 / 1e6)[:-3]} -> {us(r1 / 1e6)}{kernel}"
            )
        same = [
            text
            for key, text in (
                ("regions_gained", "regions gained"),
                ("regions_lost", "regions lost"),
                ("cuts_gone", "cuts gone"),
                ("cuts_new", "cuts new"),
            )
            if not a[key]
        ]
        for key, text in (
            ("regions_gained", "regions gained"),
            ("regions_lost", "regions lost"),
            ("cuts_gone", "cuts gone"),
            ("cuts_new", "cuts new"),
        ):
            items = a[key]
            if items:
                add(
                    f"{text} ({len(items)}): {'; '.join(items[:top])}"
                    + (f"; and {len(items) - top} more" if len(items) > top else "")
                )
        if same:
            add(f"{', '.join(same)}: none")
    w = data["switch"]
    add("## 7. Method and cost (python -m torch.vm profile)")
    if s["gpu"]:
        fake = (
            f" (TORCH_VM_PROF_FAKE_SYNC=1: a synchronize that does nothing, called {w['sync_calls']} times)"
            if s["fake_sync"]
            else ""
        )
        add(
            f"time: the clock is read in the profile's wrapper; every second block of {data['calls_setting']} calls has torch.cuda.synchronize in front of and behind each call (time per call), the others have one in front of the first call and one behind the last (back to back, the program's code between calls included){fake}. The wait for the device is the clock around the synchronize behind a call; a host time holds any wait the code makes itself (a value read off the device: .item(), .cpu(), a branch on a tensor)"
        )
    else:
        add(
            "time: clock read in the profile's wrapper around each measured call; nothing synchronized (no GPU in use); call to call: entry to entry, program's code included"
        )
    add(
        f"operators as written: the records of the operator log of call {COUNTED}, the unit of a region's `ops` (a composite operator is one); calls 1 to {COUNTED} ran as written under a dispatch mode that counts by function (part 4, as dispatched), not on the executor. In regions: `ops` x runs from torch.vm.regions"
    )
    add(
        f"cost: wrapper {w['wrapper_s_per_call'] * 1e6:.2f} us per call; torch.vm.regions read {w['snapshots']} times between calls ({w['snapshots_s'] * 1e3:.1f} ms); this report: {w.get('report_s', 0) * 1e3:.0f} ms"
        + (
            "; a checked call runs twice (the second run repeats the function's own effects; the default generators are put back around it)"
            if r["asked"]
            else ""
        )
    )
    add(
        "inside regions: host time is the executor's clock, read at the boundaries of every region entry (always on: `time` of a row of torch.vm.regions), over the measured calls. Not measured: host time by function, the executor between regions"
    )
    if s["kernels_asked"]:
        until = s["kernels_until"]
        where = (
            f"before call {until}: not among the measured calls"
            if until is not None and until <= S
            else "AMONG the measured calls: the times of parts 1 and 3 carry the profiler"
        )
        timed = [x for x in data["regions"] if x["kernels"] and x["kernels"]["runs"]]
        floor = next(
            (
                x["kernels"]["empty_operator_us"]
                for x in timed
                if x["kernels"].get("empty_operator_us")
            ),
            None,
        )
        own = (
            f"an operator on an empty tensor read {us(floor[0] / 1e6)} as a session's first and {us(floor[1] / 1e6)} behind it in this process, and between a region's own code more"
            if floor
            else "not measured in this process"
        )
        add(
            f"kernels: TORCH_VM_PROF_KERNELS={s['kernels_asked']}: that many runs of each region that had run were made under torch.profiler (kineto), one session per run, behind two more that are not kept (a region's first runs under the profiler read 1.1 to 1.5 times the later ones), {where}. A time is the device's by kernel name (the run waits for the device), or with no device activity an operator's self CPU time, which carries the profiler's own cost per operator ({own}); a session's start and stop are in neither. NEXT names an operator of the CPU only where the operators' sum fits inside the region's call (within 10%), it is no view, and it reads at least 5 times what the empty operator read first, per launch. A timed run is the step's own: a region that replays a CUDA graph replays it, and its kernels are those of the replay (on one GPU the device's times inside a replay were held against the same six kernels launched one by one from the compiled function: within 0.3 us on five)"
        )
        add(
            "spread of a kernel's time, run by run (one machine; a kernel's time here is the median of its timed runs): on the CPU an operator that read 5.8 us (the median of 30 runs) read 5.2 to 17.5 us run by run; a region of 700 us read 0.97 of its untimed call, with one run in three at 1.15; on a GPU a 5 us kernel read 5.6 us in one process and 8.7 to 9.4 us in another. So these runs order kernels that are a factor of two apart; they do not order kernels of a few us, and say nothing of a difference under a quarter"
        )
        if s["gpu"]:
            add(
                "ON A DEVICE EVERY HOST TIME OF A START WITH KERNEL TIMING IS HIGHER, also behind the timed runs (one step: host time inside regions 167 us without it, 198 us with; in one process a run's call 77.9 us before the first session, 116 to 118 us after): read a step's time and the host's parts from a start without TORCH_VM_PROF_KERNELS, and the kernels from this one"
            )
        for x in timed[:1]:
            add(
                f"read no host time off a timed run: one of {x['handle']} took the host {us(x['kernels']['host_us_per_timed_run'] / 1e6)} with its profiler session, where a run takes {us((x['check_us_per_run'] + x['call_us_per_run']) / 1e6) if x['check_us_per_run'] is not None else 'an unmeasured time'}"
            )
        add(
            "the profiler writes to the process's stderr: two lines per session (`USDT: ... profiler_start`, `profiler_stop`) and, where no GPU is visible, one `gpuGetDeviceCount failed`. They are kineto's; KINETO_LOG_LEVEL=6 in the environment of the start silences them for the whole process (torch.vm does not set it: it would silence a profiler of the program's own too)"
        )
    add(
        f"Handles: C cut; R / P a place of the program that is / is not a region (one number per place); F function; L library component; kept in {os.path.basename(json_path)}"
    )
    add(
        f"Moves are the table of {data['hints']}, the one in section 9 of torch.vm.SKILL. Again: the same start with TORCH_VM_PROF={os.path.basename(md_path)}; part 6 then compares with this report"
    )
    return L


def write(prof, why):
    md_path, json_path, prev_path = prof.out_paths()
    prev = None
    if os.path.exists(json_path):
        try:
            with open(json_path) as f:
                prev = json.load(f)
        except (OSError, ValueError):
            prev = None
    began = time.perf_counter()
    data = build(prof, why, prev)
    data["switch"]["report_s"] = time.perf_counter() - began
    top = prof.top
    lines = render(data, md_path, json_path, prev_path, top)
    while len(lines) > MAX_LINES and top > 1:
        top -= 1
        lines = render(data, md_path, json_path, prev_path, top)
    data["report_lines"] = len(lines)
    if prev is not None:
        os.replace(json_path, prev_path)
    for path, text in (
        (json_path, json.dumps(data, indent=1, default=str)),
        (md_path, "\n".join(lines) + "\n"),
    ):
        with open(path + ".tmp", "w") as f:
            f.write(text)
        os.replace(path + ".tmp", path)
    return data
