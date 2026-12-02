# mypy: allow-untyped-defs
"""The text of a trial (``str(torch.vm.trial(...))``) and the sentences an
armed trial says while it cannot settle; torch/vm/_trial.py has the trial.
A line that begins with "~" is a timing of the machine."""

import statistics
from typing import Any


NO_ENTRY = "no entry kept: the region has not run since the trial was made (call the function, then ask again)"
OTHER_STATE = "the thread is not in the state the region is entered under (grad mode, autocast, default dtype, a mode): ask where the function is called, under the same torch.no_grad() or torch.autocast(...); the trial stays armed"


def _bytes(held: dict[str, int]) -> str:
    if not held:
        return "0 bytes"
    return ", ".join(f"{n:,} bytes on {where}" for where, n in sorted(held.items()))


def listed(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def written(found: list[Any]) -> tuple[list[str], list[str], str]:
    """Of what a comparison found changed among the tensors a candidate
    was handed read only (torch/vm/_inplace.py ``compared``: name, whether
    the bytes are what they were, whether the counter moved): the tensors
    whose counter was set back, those that stay changed, and the sentence
    that names every one of them once."""
    back = [name for name, same, moved in found if same and moved]
    wrote = [name for name, same, moved in found if same is False and moved]
    unknown = [name for name, same, moved in found if same is None and moved]
    data = [name for name, same, moved in found if same is False and not moved]
    record = "which the region's record does not write"
    parts = []
    if back:
        what = (
            "the tensor's contents are what they were, and its version counter was set back"
            if len(back) == 1
            else "the tensors' contents are what they were, and their version counters were set back"
        )
        parts.append(f"it wrote {listed(back)}, {record} ({what})")
    if wrote:
        what = (
            "its bytes are not what they were, and it is"
            if len(wrote) == 1
            else "their bytes are not what they were, and they are"
        )
        parts.append(
            f"it wrote {listed(wrote)} in place, {record} ({what} not put back: the trial holds no copy of what it hands read only)"
        )
    if unknown:
        parts.append(f"it wrote {listed(unknown)}, {record}")
    if data:
        parts.append(
            f"it changed {listed(data)} and moved no version counter (a write through .data or raw memory), {record}"
        )
    return back, [*wrote, *unknown, *data], "; ".join(parts)


def _memory(trial: Any) -> str:
    """What the settle took above what the trial held armed, by device,
    and how much of it one wide run of a judge (torch/vm/_peak.py says
    what each number counts)."""
    peak = trial._peak
    above = peak.above() if peak is not None else {}
    if not above:
        return "while it settled: nothing was measured"
    wide: dict[str, int] = {}
    for v in trial._variants:
        for where, n in v.wide_peak.items():
            wide[where] = max(wide.get(where, 0), n)
    each = []
    for where, (n, exact) in sorted(above.items()):
        text = f"{n:,} bytes on {where} above what it held armed"
        if wide.get(where):
            text += f", of which a judge's wide run {min(n, wide[where]):,}"
        if where == "cpu":
            text += " (counted: the trial's own tensors at its fullest; not what an operator, a pass or a kernel took while it ran)"
        elif not exact:
            text += " (at the moments the trial looked: the settle did not pass the process's earlier peak; torch.cuda.reset_peak_memory_stats() in front of the ask makes this exact)"
        each.append(text)
    return "while it settled: " + "; ".join(each)


def _waited(waits: list[int]) -> str:
    if not waits:
        return "no call of a compiled function from another thread waited while this trial settled"
    return f"calls of compiled functions from other threads waited while this trial settled: {len(waits)} call(s), the longest {max(waits) / 1e6:.0f} ms, {sum(waits) / 1e6:.0f} ms in all"


def _time(ns: list[int]) -> str:
    return f"{statistics.median(ns) / 1e3:.1f} us (min {min(ns) / 1e3:.1f}, max {max(ns) / 1e3:.1f}; {len(ns)} runs)"


def how_right(v: Any) -> str:
    """What the candidate was held to: a judge, bit for bit, or the
    tolerance, by dtype where the dtype's is what held."""
    if v.judge is not None:
        name = getattr(v.judge, "__name__", None) or repr(v.judge)
        return f"by the judge {name}"
    if v.rtol == 0 and v.atol == 0:
        return "bit for bit"
    if v.by_dtype and v.held:
        each = ", ".join(
            f"{tol:.3g} ({dtype})" for dtype, tol in sorted(v.held.items())
        )
        return f"within {each} of the largest magnitude"
    if v.rtol == 0:
        return f"within {v.atol:.3g}"
    plus = f" plus {v.atol:.3g}" if v.atol else ""
    return f"within {v.rtol:.3g} of the largest magnitude{plus}"


def seconds(v: Any) -> dict[str, float]:
    """Where the settle's time went in one region: the trial's own clock,
    and each block pass that was called."""
    out = dict(v.clock)
    if v.report is not None and not v.remembered:
        for name, s in v.report.seconds:
            out[f"pass {name}"] = out.get(f"pass {name}", 0.0) + s
    return out


def _lines(v: Any, many: int) -> list[str]:
    tag = f"  region {v.number}: " if many > 1 else "  "
    if v.kept == 0:
        return [f"{tag}no entry kept: untouched"]
    entries = f"{v.used} of {v.kept} entries used"
    if v.dropped:
        entries += f"; {len(v.dropped)} dropped ({v.dropped[0]})"
    if v.refused is not None:
        return [f"{tag}REFUSED: {v.refused}", f"{tag}{entries}"]
    if v.form is None:
        return [f"{tag}not tried", f"{tag}{entries}"]
    how = how_right(v)
    compared = f"{v.results} result(s) and {v.writes} written tensor(s) per entry against the region's recorded operators"
    if v.right:
        why = "" if v.judge is not None else f" ({v.why_rtol})"
        verdict = f"RIGHT, {how}{why}: {compared}; largest difference {v.largest:.3g}"
        if v.largest:
            verdict += f" ({v.largest_at})"
    else:
        verdict = f"WRONG ({how}): {v.differs}"
    took = "takes the execution over" if v.taken_over else "runs the region's operators"
    lines = [
        f"{tag}candidate [{v.form.label}] ({took}); the region runs [{v.bench.form.label}]",
        f"{tag}{verdict}",
    ]
    if v.remembered:
        lines.append(
            f"{tag}the candidate's form is one the region remembered (the same passes, as objects): no pass ran; fresh=True lowers again"
        )
    if (not v.right or v.judge is not None) and v.by_tensor:
        # So that a reader sees whether a kernel or the rule is at fault.
        worst = sorted(v.by_tensor.items(), key=lambda item: -item[1][0])[:4]
        lines.append(f"{tag}the largest differences, by tensor:")
        lines.extend(f"{tag}  {name}: {far:.3g} ({at})" for name, (far, at) in worst)
    lines.extend(f"{tag}judge: {note}" for note in v.judge_notes)
    summary = getattr(v.judge, "summary", None)
    if summary is not None and summary() is not None:
        lines.append(f"{tag}judge: {summary()}")
    lines.append(f"{tag}{entries}")
    if v.replays.get("in place"):
        lines.append(
            f"{tag}{v.replays['in place']} replay(s) in the program's own memory (a form bound to constants the region writes: the entry's state written in, the program's bytes and version counters put back) and {v.replays['on scratch']} on the trial's scratch"
        )
    lines.extend(f"{tag}note: {c}" for c in v.counts[:3])
    if len(v.counts) > 3:
        lines.append(f"{tag}note: and {len(v.counts) - 3} more version counters so")
    times = {which: _time(ns) for which, ns in v.times.items() if ns}
    if times:
        line = "; ".join(f"{which} {text}" for which, text in times.items())
        if len(times) == 2:
            ratio = statistics.median(v.times["candidate"]) / statistics.median(
                v.times["present"]
            )
            line += f"; candidate / present {ratio:.2f}"
        lines.append(f"~ {tag.strip()} time per run: {line}".replace("  ", " "))
    elif not v.right:
        lines.append(f"{tag}not timed: a candidate that is not right is not run again")
    if v.present_differs is not None:
        lines.append(
            f"{tag}what the region runs now, against its recorded operators: {v.present_differs}"
        )
    lines.extend(f"{tag}pass: {note}" for note in v.report.notes)
    spent = ", ".join(f"{what} {s:.2f}" for what, s in seconds(v).items() if s >= 0.005)
    if spent:
        lines.append(f"~ {tag.strip()} seconds: {spent}".replace("  ", " "))
    return lines


def text(trial: Any) -> str:
    if not trial._settle():
        return f"trial of {trial.where}: {trial._waits}; holds {_bytes(trial.held())}\n"
    many = len(trial._variants)
    tried = sum(1 for v in trial._variants if v.form is not None)
    head = f"trial of {trial.where}: {tried} of {many} region(s) of the place tried"
    if trial._refused is not None:
        return f"{head}\n  REFUSED: {trial._refused}\n"
    lines = [head]
    for v in trial._variants:
        lines.extend(_lines(v, many))
    entry = f"an entry cost the program's call {trial._entry_ns / 1e3:.0f} us"
    what = "every input" if trial._copy else "the storages the region writes"
    lines.append(
        f"  held while armed: {_bytes(trial._held)} in copies ({what}); all released"
    )
    lines.append(f"  {_memory(trial)}")
    lines.append(f"~ {entry}; the trial took {trial._seconds:.2f} s")
    lines.append(f"~ {_waited(trial._door_waits)}")
    # What is said of the program is what a comparison behind the last
    # replay found (``Variant.wrote``), not what the verdict implies.
    wrote = [name for v in trial._variants for name in v.wrote]
    if trial._kept:
        lines.append("  KEPT: the region runs the candidate; revert() takes it out")
    elif wrote:
        lines.append(
            f"  CHANGED BY THE CANDIDATE AND NOT PUT BACK: {', '.join(wrote)} (the program's own tensor: the trial holds no copy of what it hands read only); all else is as it was; keep() refuses"
        )
    elif trial.right:
        lines.append("  keep() puts the candidate in; nothing is changed yet")
    else:
        lines.append("  nothing is changed; keep() refuses")
    return "\n".join(lines) + "\n"
