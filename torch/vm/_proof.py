# mypy: allow-untyped-defs
"""What a trial of a region compares (torch/vm/_trial.py has the trial).

``once`` runs one form on one kept entry, on the trial's scratch memory
or in place (torch/vm/_inplace.py), and says what the run left
(``Outcome``) or how long it took; behind every run it holds the form to
what it was handed read only (``Wrote``).
``prove`` runs a form on every used entry and compares each outcome with
that of the region's recorded operators, into the ``Variant`` the trial
keeps per region. ``compared`` is the comparison of two values.

Compared per entry, the recorded operators' outcome against a form's:

- every result: type, shape, dtype, device, whether it requires grad, its
  strides and whether it is contiguous, and the elements, bit for bit,
  within a tolerance (``compared``) or as the caller's judge says
  (torch/vm/_judge.py). AN ELEMENT THAT IS NOT FINITE IS HELD TO EQUALITY
  ON EVERY ONE OF THOSE PATHS (``unlike``): a NaN or an infinity where
  the recorded operators give a finite number, a finite number where they
  give one of those, and another one of those than theirs (a NaN is a
  NaN; an infinity has its sign) are wrong under every tolerance and
  every judge;
- where every result is: an input itself, in which input's storage at
  which offset and strides, or memory of its own (``where``);
- every tensor of a copied storage after the run (what the region writes
  in place: an argument, a buffer, a cache), likewise, and whether its
  version counter moved. By how much it moved is a row of the report and
  no part of the verdict: a lowering may count one write where the program
  made three (torch.vm.passes.Inductor).

The tolerance (``tolerance_of``, ``rtol_of``): the caller's ``rtol`` and
``atol`` where it gave one; else none unless the candidate says it is not
exact. A tolerance a pass recorded with a replacement
(``vm.Kernel(rtol=)``, ``Match.replace(rtol=)``, ``vm.swap``,
``vm.swap_checked``) is that pass's word. A lowering to one call (what
Inductor returns), and ``exact=False``, are held to ``vm.tolerance`` of
each value's dtype. An element may then be ``atol`` plus that far,
relative to the larger of itself and the result's largest magnitude, from
the recorded operators' (``vm.swap_checked``'s rule). ``Variant.held``
has the tolerance each dtype was held to.
"""

import dataclasses
import statistics
import time
from collections.abc import Callable
from typing import Any

import torch
from torch.vm._graph import direct, tolerance
from torch.vm._trial_report import seconds


class Wrote(Exception):
    """A run moved the version counter of a tensor it was handed read only
    (the tensor's name in the trial: torch/vm/_inplace.py ``Ground.name``)."""


_INTS = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _bits(t: torch.Tensor) -> torch.Tensor:
    """The elements of ``t`` as integers of their size, one row."""
    if t.is_complex():
        t = torch.view_as_real(t)
    return t.contiguous().reshape(-1).view(_INTS[t.element_size()])


def _at(shape: torch.Size, flat: int) -> tuple[int, ...]:
    at = []
    for n in reversed(shape):
        at.append(flat % n)
        flat //= n
    return tuple(reversed(at))


def _kinds(t: torch.Tensor) -> torch.Tensor:
    """Per element: 0 finite, 1 a NaN, 2 the positive and 3 the negative
    infinity."""
    return (
        torch.isnan(t).to(torch.int8)
        + torch.isposinf(t).to(torch.int8) * 2
        + torch.isneginf(t).to(torch.int8) * 3
    )


def unlike(
    want: torch.Tensor, have: torch.Tensor, theirs: str = "the recorded operators"
) -> str | None:
    """The sentence for the first element at which one of two floating
    point tensors of one shape is finite and the other is not, or both are
    not finite and not in the same way; None where there is none."""
    want, have = want.detach(), have.detach()
    if want.is_complex():
        want, have = torch.view_as_real(want), torch.view_as_real(have)
    bad = _kinds(want) != _kinds(have)
    if not bool(bad.any()):
        return None
    at = _at(want.shape, int(bad.reshape(-1).nonzero()[0]))
    return f"element {at}: {have[at].item()!r} where {theirs} give {want[at].item()!r}: an element that is not finite is right only where theirs is the same (a NaN for a NaN, the same infinity), under every tolerance and every judge ({int(bad.sum())} such element(s))"


def compared(
    want: Any, have: Any, rtol: float, atol: float = 0.0, judged: bool = False
) -> tuple[str | None, float, str]:
    """How ``have`` first differs from ``want`` (None: it does not), the
    largest difference of two of their elements and where that is.
    ``rtol`` and ``atol`` 0: bit for bit. Else an element may be ``atol``
    plus ``rtol`` times the larger of itself and the largest magnitude of
    ``want`` away. ``judged``: the finite elements of a floating point
    tensor are somebody else's to decide (a judge's); all else is
    compared. On every path an element that is not finite in one of the
    two is held to ``unlike``."""
    if not isinstance(want, torch.Tensor):
        same = type(want) is type(have) and (want == have or want != want)
        return (None if same else f"is {have!r}, not {want!r}"), 0.0, ""
    if not isinstance(have, torch.Tensor):
        return f"is a {type(have).__name__}, not a tensor", 0.0, ""
    if have.shape != want.shape:
        return f"has shape {tuple(have.shape)}, not {tuple(want.shape)}", 0.0, ""
    if have.dtype != want.dtype or have.device != want.device:
        return (
            f"is {have.dtype} on {have.device}, not {want.dtype} on {want.device}",
            0.0,
            "",
        )
    if have.requires_grad != want.requires_grad:
        does = ("requires grad", "does not")
        mine, theirs = does if have.requires_grad else does[::-1]
        return f"{mine}, and the recorded operators' {theirs}", 0.0, ""
    if want.numel() == 0:
        return None, 0.0, ""
    want, have = want.detach(), have.detach()
    wide = torch.complex128 if want.is_complex() else torch.float64
    away = (have.to(wide) - want.to(wide)).abs()
    equal = _bits(have) == _bits(want)
    if want.is_complex():
        equal = equal.view(-1, 2).all(1)
    equal = equal.view(want.shape)
    # Equal bits are no difference (two infinities, two NaNs of one kind).
    away = torch.where(equal, torch.zeros_like(away), away)
    finite_away = torch.where(torch.isfinite(away), away, torch.zeros_like(away))
    largest = finite_away.max().item()
    most = ""
    if largest:
        at = _at(want.shape, int(finite_away.reshape(-1).argmax()))
        most = f"element {at}: {have[at].item()!r} where the recorded operators give {want[at].item()!r}"
    judged = judged and want.is_floating_point()
    if rtol == 0 and atol == 0 and not judged:
        bad = ~equal
        if not bad.any():
            return None, largest, most
    else:
        if want.is_floating_point() or want.is_complex():
            said = unlike(want, have)
            if said is not None:
                return said, largest, most
        if judged:
            return None, largest, most
        # (From here every element is finite in both, or the same NaN or
        # infinity in both.)
        size = want.to(wide).abs()
        finite = torch.isfinite(size)
        top = size[finite].max().item() if finite.any() else 0.0
        near = away <= atol + rtol * top + rtol * size
        bad = ~(equal | near | ~finite)
        if not bad.any():
            return None, largest, most
    at = _at(want.shape, int(bad.reshape(-1).nonzero()[0]))
    a, b, far = have[at].item(), want[at].item(), away[at].item()
    return (
        f"element {at}: {a!r} where the recorded operators give {b!r} (differs by {far:.3g})",
        largest,
        most,
    )


def where(r: Any, every: list[Any]) -> Any:
    """Where a result of a run on ``every`` (its inputs, then its
    constants) is: ("is", place), ("in", place, offset, strides) for memory
    of the first of them in its storage, or None for memory of its own."""
    if not isinstance(r, torch.Tensor):
        return None
    for place, x in enumerate(every):
        if x is r:
            return ("is", place)
    storage = r.untyped_storage()._cdata
    for place, x in enumerate(every):
        if isinstance(x, torch.Tensor) and x.untyped_storage()._cdata == storage:
            return ("in", place, r.storage_offset(), tuple(r.stride()))
    return None


def _said(at: Any, name: Callable[[int], str]) -> str:
    if at is None:
        return "memory of its own"
    if at[0] == "is":
        return f"{name(at[1])} itself"
    return f"in the storage of {name(at[1])} at offset {at[2]} with strides {at[3]}"


@dataclasses.dataclass
class Outcome:
    """What one run of a form on one entry left: its results (each with
    where it is), the tensors of the copied storages, and by how much the
    version counter of each moved."""

    results: list[tuple[Any, Any]]
    written: dict[int, torch.Tensor]
    moved: dict[int, int]
    # Per result that is a tensor: its strides and whether it is contiguous.
    laid: list[Any] = dataclasses.field(default_factory=list)
    # For a region whose close did not ask: where the results are as a
    # region hands them out (results.places), or why no lowering does. And
    # the inputs the run left with another key (sizes, strides).
    places: list[Any] | None = None
    unlowered: str | None = None
    rekeyed: list[int] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Variant:
    """One region of a trial's place, and what the trial found of it."""

    bench: Any
    number: int
    kept: int = 0
    used: int = 0
    dropped: list[str] = dataclasses.field(default_factory=list)
    refused: str | None = None
    # The candidate: its form, the report of its passes, whether it takes
    # the region's execution over.
    form: Any = None
    report: Any = None
    taken_over: bool = False
    right: bool = False
    # How far the candidate may be from the recorded operators (0: bit for
    # bit), whether a dtype's ``vm.tolerance`` holds where it is more, and
    # who said so (``tolerance_of``).
    rtol: float = 0.0
    atol: float = 0.0
    by_dtype: bool = False
    why_rtol: str = ""
    # The tolerance each dtype among the compared values was held to.
    held: dict[str, float] = dataclasses.field(default_factory=dict)
    # The caller's judge (torch/vm/_judge.py), what it noted, and what it
    # may ask for: the float64 copies of what is only read, the float64
    # values per entry, and the present form's values per entry.
    judge: Any = None
    judge_notes: list[str] = dataclasses.field(default_factory=list)
    wide: dict[Any, Any] = dataclasses.field(default_factory=dict)
    present_values: dict[int, Any] = dataclasses.field(default_factory=dict)
    # The recorded operators' outcome per used entry, while it settles.
    wanted: dict[int, Any] = dataclasses.field(default_factory=dict)
    largest: float = 0.0
    largest_at: str = ""
    # Per compared tensor, by name: its largest difference and where.
    by_tensor: dict[str, tuple[float, str]] = dataclasses.field(default_factory=dict)
    differs: str | None = None
    # The tensors of the program that are not what they were in front of
    # the settle, by name (from a comparison behind it: torch/vm/
    # _inplace.py ``compared``), those whose version counter was set back over
    # bytes that are what they were, and whether the lowered form was one
    # the region remembered.
    wrote: list[str] = dataclasses.field(default_factory=list)
    set_back: list[str] = dataclasses.field(default_factory=list)
    remembered: bool = False
    # The place's record of the region (torch._rust_inductor.Trace).
    record: Any = None
    results: int = 0
    writes: int = 0
    counts: list[str] = dataclasses.field(default_factory=list)
    # What the region runs now, against its recorded operators: "equal",
    # "within" (the tolerance of a lowering), "differs" or "not run".
    present: str = ""
    present_differs: str | None = None
    # Nanoseconds per timed run, of "candidate" and of "present".
    times: dict[str, list[int]] = dataclasses.field(default_factory=dict)
    # While the trial settles: what its replays run on (torch/vm/
    # _inplace.py) and the sums of the constants' bytes when the trial was
    # made. Behind it: the bytes the replays used, how many ran where, and
    # the seconds of each part of the settle.
    ground: Any = None
    sums: list[Any] = dataclasses.field(default_factory=list)
    scratch: dict[str, int] = dataclasses.field(default_factory=dict)
    replays: dict[str, int] = dataclasses.field(default_factory=dict)
    clock: dict[str, float] = dataclasses.field(default_factory=dict)
    # The settle's meter of memory (torch/vm/_peak.py), and per device the
    # most one wide run of a judge took.
    peak: Any = None
    wide_peak: dict[str, int] = dataclasses.field(default_factory=dict)

    def own(self) -> list[Any]:
        """The tensors the trial holds for this region now (for the meter
        of memory)."""
        out: list[Any] = []
        if self.ground is not None:
            out += [*self.ground.scratch, *self.ground.aside.values()]
        for outcome in self.wanted.values():
            out += values(outcome)
        for held in (*self.present_values.values(), *self.wide.values()):
            if isinstance(held, list):
                out += held
        return out

    def let_go(self) -> None:
        """Behind the settle: nothing of the trial's memory is held."""
        if self.ground is not None:
            self.scratch, self.replays = self.ground.held(), self.ground.replays
        self.ground = None
        self.sums = []
        self.wide.clear()
        self.present_values.clear()
        self.wanted.clear()

    def row(self) -> dict[str, Any]:
        def stats(ns: list[int]) -> dict[str, Any] | None:
            if not ns:
                return None
            return {
                "median_us": statistics.median(ns) / 1e3,
                "min_us": min(ns) / 1e3,
                "max_us": max(ns) / 1e3,
                "runs": len(ns),
            }

        return {
            "variant": self.number,
            "entries": self.kept,
            "used": self.used,
            "dropped": list(self.dropped),
            "refused": self.refused,
            "right": self.right,
            "exact": self.rtol == 0 and self.atol == 0 and self.judge is None,
            "rtol": self.rtol,
            "atol": self.atol,
            "tolerance": dict(self.held),
            "judge": None if self.judge is None else _judge_name(self.judge),
            "by_tensor": dict(self.by_tensor),
            "wrote": list(self.wrote),
            "set_back": list(self.set_back),
            "remembered": self.remembered,
            "largest": self.largest,
            "differs": self.differs,
            "results": self.results,
            "writes": self.writes,
            "counts": list(self.counts),
            "taken_over": self.taken_over,
            "passes": self.form.label if self.form is not None else None,
            "present": self.present,
            "notes": list(self.report.notes) if self.report is not None else [],
            "seconds": seconds(self),
            "candidate_time": stats(self.times.get("candidate", [])),
            "present_time": stats(self.times.get("present", [])),
        }


def _judge_name(judge: Any) -> str:
    return getattr(judge, "__name__", None) or repr(judge)


def tolerance_of(
    report: Any, pipe: Any, exact: bool | None, rtol: float | None, atol: float | None
) -> tuple[float, float, bool, str]:
    """``Variant.rtol``, ``atol``, ``by_dtype`` and ``why_rtol`` of a
    candidate whose passes (``pipe``) reported ``report``; ``exact``,
    ``rtol`` and ``atol`` are the caller's word."""
    if rtol is not None or atol is not None:
        return rtol or 0.0, atol or 0.0, False, "the caller's rtol and atol"
    return (*_tolerance_of(report, pipe, exact),)


def _tolerance_of(report: Any, pipe: Any, exact: bool | None):
    versions = report.versions
    said = max(
        (r[2] for x in versions for r in x.gm.meta.get("vm_replacements", ())),
        default=0.0,
    )
    lowers = pipe.autograd is not None or any(
        direct(x.gm) is not None for x in versions
    )
    if exact is True:
        return 0.0, 0.0, False, "exact=True"
    if said > 0:
        return said, 0.0, False, "a pass recorded a replacement with that tolerance"
    if exact is False:
        return tolerance(torch.float64), 0.0, True, "exact=False"
    if lowers:
        why = "the candidate is a lowering to one call"
        return tolerance(torch.float64), 0.0, True, why
    return 0.0, 0.0, False, "nothing of the candidate says it is not exact"


def rtol_of(rtol: float, want: Any, by_dtype: bool) -> float:
    """The tolerance for one value where the candidate may be ``rtol``
    away: with ``by_dtype`` ``vm.tolerance`` of its dtype where that is
    more (in bfloat16 four units in the last place are 0.03); none for what
    is no floating point tensor."""
    if not rtol or not torch.is_tensor(want) or not want.is_floating_point():
        return 0.0
    return max(rtol, tolerance(want.dtype)) if by_dtype else rtol


def once(form, entry, ground, prove, places=False):
    """One run of ``form`` on ``entry`` (torch/_rust_inductor/bench.py) on
    ``ground`` (torch/vm/_inplace.py: over scratch where the entry has
    copies, or in place for a bound form): its ``Outcome`` with ``prove``,
    else its time in nanoseconds, with the CUDA devices of the region's
    tensors waited for on both sides. ``places``: the outcome says where a
    region would hand the results out. Raises ``Wrote`` where the run
    moved the version counter of a tensor it was handed as the program
    holds it."""
    from torch._rust_inductor import bench as _bench, results as _results

    bench = entry.bench
    ins, consts, placed = ground.tensors(form, entry)
    n = bench.n_inputs
    every = [*ins, *consts]
    key_of = torch._rust_inductor._rust().TensorKey.of
    keys = {p: key_of(every[p]) for p in entry.specs if p < n} if places else {}
    with ground.state(entry, placed):
        versions = {
            place: every[place]._version
            for place in entry.specs
            if not every[place].is_inference()
        }
        handed = _bench.handed(form, ins)
        ground.sync()
        began = time.perf_counter_ns()
        out = _bench.run(form, handed, consts, bench.autocast)
        ground.sync()
        ns = time.perf_counter_ns() - began
        for place, version in entry.versions:
            t = entry.inputs[place] if place < n else bench.consts[place - n]
            if version is not None and t._version != version:
                raise Wrote(ground.name(entry, place))
        if not prove:
            return ns
        with torch.no_grad():
            results = [
                (where(r, every), r.detach().clone() if torch.is_tensor(r) else r)
                for r in out
            ]
            # (``detach`` drops the flag an output of the form has.)
            for (_, kept), r in zip(results, out):
                if torch.is_tensor(r) and r.requires_grad:
                    kept.requires_grad_(True)
            written = {place: every[place].detach().clone() for place in entry.specs}
        laid = [
            (tuple(r.stride()), r.is_contiguous()) if torch.is_tensor(r) else None
            for r in out
        ]
        moved = {place: every[place]._version - was for place, was in versions.items()}
        outcome = Outcome(results, written, moved, laid)
        if places:
            try:
                outcome.places = _results.places(list(out), every)
            except _results.Unlowered as x:
                outcome.unlowered = f"{x}, which only the graph as traced makes"
            outcome.rekeyed = [
                p for p, key in keys.items() if key is None or not key.holds(every[p])
            ]
    return outcome


def values(outcome: Outcome) -> list[Any]:
    """An outcome as a judge is handed it: the results, then the tensors
    of the copied storages after the run."""
    return [r for _, r in outcome.results] + list(outcome.written.values())


def _moved(outcome: Outcome, entry: Any, place: int) -> int | None:
    """By how much a run moved the version counter of the tensor at
    ``place``. Of a storage that holds a constant, the most any of its
    tensors moved: there the program's tensors are views of one another
    and count as one, which tensors over a copy do not."""
    group = entry.specs[place].group
    if group not in entry.shared:
        return outcome.moved.get(place)
    each = [
        outcome.moved.get(p) or 0 for p, s in entry.specs.items() if s.group == group
    ]
    return max(each)


def _laid(at: Any) -> str:
    return f"strides {at[0]} ({'contiguous' if at[1] else 'not contiguous'})"


def prove(v: Variant, form, used, wanted, ground, candidate: bool) -> bool:
    """Whether ``form`` gives on every used entry (``used``: (number,
    entry)) what the recorded operators gave (``wanted``: by number, their
    outcome). For the candidate the variant's verdict is written; for what
    the region runs now, only how it stands (``v.present``): equal, within
    the tolerance of a lowering, or neither, and its values are kept for a
    judge. Raises ``Wrote`` for a candidate."""
    from torch.vm import _judge

    rtol = v.rtol if candidate else max(v.rtol, tolerance(torch.float64))
    atol = v.atol
    by_dtype = v.by_dtype or not candidate
    judge = v.judge if candidate else None
    right, largest = True, 0.0

    def far(name, k, want, have):
        nonlocal largest
        allowed = rtol_of(rtol, want, by_dtype)
        # (What is no floating point tensor is held to equality.)
        floating = torch.is_tensor(want) and want.is_floating_point()
        plus = atol if floating else 0.0
        how, most, at = compared(want, have, allowed, plus, judge is not None)
        if candidate and judge is None and torch.is_tensor(want):
            if want.is_floating_point():
                v.held[str(want.dtype).removeprefix("torch.")] = allowed
        if candidate and most > v.by_tensor.get(name, (0.0, ""))[0]:
            v.by_tensor[name] = (most, f"entry {k}, {at}")
        if most > largest:
            largest = most
            if candidate:
                v.largest_at = f"entry {k}, {name}"
        return how

    for k, e in used:
        try:
            got = once(form, e, ground, prove=True)
        except Wrote:
            if candidate:
                raise
            v.present, v.present_differs = "not run", "it writes what it is handed"
            return False
        except Exception as x:
            why = f"it raised on entry {k}: {type(x).__name__}: {x}"
            if candidate:
                v.differs = f"{v.differs}; then {why}" if v.differs else why
            else:
                v.present, v.present_differs = "not run", why
            return False
        want = wanted[k]
        if not candidate:
            v.present_values[k] = values(got)
        first = None
        if len(got.results) != len(want.results):
            first = f"it has {len(got.results)} results, and the recorded operators {len(want.results)}"
        pairs = zip(got.results, want.results, got.laid, want.laid)
        for i, ((mine, a), (theirs, b), laid, wanted_laid) in enumerate(pairs):
            how = far(f"result {i}", k, b, a)
            if how is None and mine != theirs:
                how = f"is {_said(mine, e.name)}, where the recorded operators' is {_said(theirs, e.name)}"
            if how is None and laid != wanted_laid:
                how = f"has {_laid(laid)}, where the recorded operators' has {_laid(wanted_laid)}"
            first = first or (how and f"result {i}: {how}")
        for place, b in want.written.items():
            how = far(f"{e.name(place)} after the run", k, b, got.written[place])
            if how is None:
                mine, theirs = _moved(got, e, place), _moved(want, e, place)
                if bool(mine) != bool(theirs):
                    does = ("moves", "does not move")
                    m, t = does if mine else does[::-1]
                    how = f"its version counter: the candidate {m} it, and the recorded operators {t} it"
                elif mine != theirs and candidate:
                    count = f"the version counter of {e.name(place)} moves by {mine} where the recorded operators move it by {theirs}"
                    if count not in v.counts:
                        v.counts.append(count)
            first = first or (how and f"{e.name(place)} after the run: {how}")
        if first is None and judge is not None:
            names = [f"result {i}" for i in range(len(want.results))]
            names += [f"{e.name(place)} after the run" for place in want.written]

            def wide(dtype=torch.float64, k=k, e=e, reference=values(want)):
                if (k, dtype) not in v.wide:
                    began = time.perf_counter()
                    v.wide[k, dtype] = _wide(v, e, ground, dtype, reference, names)
                    spent = v.clock.get("the wide runs", 0.0)
                    v.clock["the wide runs"] = spent + time.perf_counter() - began
                if isinstance(v.wide[k, dtype], _judge.Unwide):
                    raise v.wide[k, dtype]
                return v.wide[k, dtype]

            asked = _judge.Judged(
                k,
                names,
                len(want.results),
                _wide=wide if e.bench.log is not None else None,
                _present=(lambda k=k: v.present_values.get(k)),
                _notes=v.judge_notes,
            )
            try:
                first = judge(values(want), values(got), asked)
            except Exception as x:
                first = f"the judge raised {type(x).__name__}: {x}"
            finally:
                if v.peak is not None:
                    v.peak.look()
                # One entry's wide run at a time is held.
                for key in [key for key in v.wide if key[0] == k]:
                    del v.wide[key]
            if first is not None and not isinstance(first, str):
                raise TypeError(
                    f"the judge {_judge_name(judge)} returned {first!r} on entry {k}: a judge returns None where the candidate is right on the entry, or the sentence that says how it is not"
                )
            if first is not None and not first.strip():
                first = "the judge gave no reason"
        if first is not None:
            right = False
            if candidate:
                v.differs = v.differs or f"entry {k}, {first}"
            else:
                v.present_differs = v.present_differs or f"entry {k}, {first}"
        if candidate:
            v.results, v.writes = len(want.results), len(want.written)
    if candidate:
        v.largest = largest
    else:
        v.present = (
            "equal" if right and largest == 0 else "within" if right else "differs"
        )
    return right


def _wide(v: Variant, e: Any, ground: Any, dtype: Any, reference: list[Any], names):
    """One entry's wide run (torch/vm/_judge.py ``wide``) for a judge, or
    the ``Unwide`` that says why there is none. A run whose values are not
    the recorded operators' in more precision (further from theirs than
    ten times ``vm.tolerance`` of the dtype, or not finite where theirs
    are) is another computation, and no reference."""
    from torch.vm import _judge, _peak

    meter = _peak.Peak(ground.devices, v.own)
    try:
        found = _judge.wide(e, ground.scratch, dtype, meter)
    except _judge.Unwide as x:
        return x
    finally:
        meter.end()
        for where, n in meter.above().items():
            v.wide_peak[where] = max(v.wide_peak.get(where, 0), n[0])
    for name, want, have in zip(names, reference, found):
        if not torch.is_tensor(want) or not want.is_floating_point():
            continue
        if not torch.is_tensor(have):
            return _judge.Unwide(f"its run in another dtype gives no tensor for {name}")
        allowed = 10 * tolerance(want.dtype)
        how, _, _ = compared(want.detach(), have.detach().to(want.dtype), allowed)
        if how is not None:
            return _judge.Unwide(
                f"the run of the recorded operators in {str(dtype).removeprefix('torch.')} is another computation than theirs ({name}: {how}; held to ten times vm.tolerance({want.dtype})): an operator that reads bits or has no kernel of that dtype"
            )
    return found


def generators(entries: Any, before: Any = None) -> Any:
    """Without ``before``: the states of the default generators (the CPU's,
    and CUDA's where a tensor of ``entries`` is on a device). With it: None
    if they are what they were, else the sentence, with the states put
    back."""
    if before is None:
        devices = {
            x.device
            for e in entries
            for x in (*e.inputs, *e.bench.consts)
            if isinstance(x, torch.Tensor) and x.is_cuda
        }
        return torch.get_rng_state(), {d: torch.cuda.get_rng_state(d) for d in devices}
    cpu, cuda = before
    moved = not torch.equal(torch.get_rng_state(), cpu)
    for d, state in cuda.items():
        if not torch.equal(torch.cuda.get_rng_state(d), state):
            moved = True
            torch.cuda.set_rng_state(state, d)
    if not moved:
        return None
    torch.set_rng_state(cpu)
    return "a replay drew from a default generator, which no record of the region says its operators do: the generator was put back, and the trial counts for nothing"
