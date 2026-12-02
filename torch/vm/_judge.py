# mypy: allow-untyped-defs
"""How right a trial's candidate is, as the caller states it
(torch/vm/_trial.py; torch/vm/_proof.py makes the comparison).

``torch.vm.trial(..., judge=f)``: ``f(reference, candidate, entry)`` is
asked once per kept entry and returns None (right on this entry) or the
sentence that says how it is not. ``reference`` and ``candidate`` are
lists of the same length: the region's results in order, then the tensors
the region writes in place as they are after the run (an argument, a
buffer, a cache); the first is what the region's recorded operators left,
the second what the candidate left. ``entry`` (``Judged``) names them and
gives what a rule may need beside them:

    entry.number     the entry, from 1
    entry.names      one name per value: "result 0", "constant 3 after the run"
    entry.results    how many of the values are results
    entry.wide(dtype=torch.float64)
                     the same list from a run of the recorded operators in
                     float64 (or float32), or None (``entry.why`` says why
                     not)
    entry.present()  the same list from what the region runs now, or None
    entry.note(text) a line for the trial's report

A judge returns None or a sentence. Anything else (True, a number) is a
``TypeError`` raised to whoever asked the trial, at the first entry, in
front of every timed run; an empty sentence is read as "the judge gave no
reason". A judge that raises is a candidate that is not right. A judge
runs while the calls of compiled functions on other threads wait
(torch/vm/_closed.py): it must not wait for a lock such a thread holds.

What a judge decides: the FINITE elements of floating point tensors. The
trial itself holds every value to its type, shape, dtype, device, strides
and place in memory, every value that is no floating point tensor to
equality, and EVERY ELEMENT THAT IS NOT FINITE to the recorded operators'
(torch/vm/_proof.py ``unlike``): a NaN or an infinity of the candidate
where the recorded operators give a finite number is wrong, and where
they give a NaN or an infinity the candidate must give a NaN, or the same
infinity; whatever the judge says, and before it is asked.

``no_worse(factor=2.0, reference="float64")`` is the judge for a kernel
of reduced precision, where the recorded operators are themselves a
rounded computation and a candidate that rounds elsewhere is no further
from the truth than they are, yet far from THEM: per floating point
tensor the candidate's largest error and its root mean square error
against the wide run may each be ``factor`` times what the PRESENT form's
is on the same entry (where the present form's is zero: one unit in the
last place of the tensor's dtype at its largest magnitude). An element
that is not finite is never within a factor: it is wrong unless the wide
run has the same there (and so, by the rule above, the recorded
operators).
WHAT IT LETS THROUGH BY DESIGN: a difference in single elements that
stays within ``factor`` times the present form's LARGEST error anywhere
in the same tensor. That can change which element is the largest (an
argmax, the most likely token): for a state that is kept, hold the
task's own rule too, as a ``judge`` of your own that asks this one
(``lambda r, c, e: mine(r, c) or bound(r, c, e)`` with ``bound =
vm.no_worse()``).
WHERE IT FALLS BACK, with a note in the report, to ``vm.tolerance`` of the
tensor's dtype against the recorded operators (what a trial without a
judge holds a lowering to): there is no wide run (an operator of the log
has no kernel for the wide dtype, tensors of two dtypes share a written
storage, a complex tensor, no memory); the wide run is another
computation (an operator of the region reads bits: ``BIT_READERS``; or
its values are further from the recorded operators' than ten times that
tolerance, or not finite where theirs are); or the present form did not
run.
``reference="float32"`` is a cheaper wide run for a region in bfloat16 or
float16: half the memory and the kernels of float32. What that loses: the
reference is itself rounded (to about 6e-8 of a value per operation,
where bfloat16 rounds to 4e-3 and float16 to 5e-4), so errors below about
a thousandth of the present form's are not told apart, and a region none
of whose tensors is narrower than float32 has no reference (a note, and
the fall back).

``wide`` is the wide run: the region's operator log run node by node
with every floating point tensor narrower than the wide dtype made that
dtype: the entry's written tensors as tensors of one wide storage per
copied storage (so what the log writes through one it reads through the
other), every floating point dtype among a node's arguments made wide,
and every tensor that is only read (a weight) made wide where an operator
takes it and let go behind that operator: no wide copy of the weights is
held.
"""

import dataclasses
from collections.abc import Callable
from typing import Any

import torch
import torch.fx
from torch.vm._graph import tolerance


class Unwide(Exception):
    """Why there is no float64 run of a region's log."""


# Operators whose result is of the bits of an operand: in another dtype
# they are another computation, which need not raise.
BIT_READERS = frozenset({"aten::view.dtype", "aten::nextafter", "aten::frexp.Tensor"})


def _reads_bits(log: torch.fx.GraphModule) -> str | None:
    for node in log.graph.nodes:
        schema = getattr(node.target, "_schema", None)
        if node.op == "call_function" and schema is not None:
            name = schema.name
            if schema.overload_name:
                name = f"{name}.{schema.overload_name}"
            if name in BIT_READERS:
                return name
    return None


class _Widened(torch.fx.Interpreter):
    """Runs a log with every floating point dtype and tensor narrower than
    ``to`` among a node's arguments made ``to``; ``glance`` is called every
    few nodes (the trial's meter of memory)."""

    def __init__(self, log, to: torch.dtype, glance: Callable[[], None]) -> None:
        super().__init__(log, garbage_collect_values=True)
        self.to = to
        self.bits = torch.finfo(to).bits
        self.glance = glance
        self.widened = 0
        self.nodes = 0

    def _narrow(self, dtype: torch.dtype) -> bool:
        return dtype.is_floating_point and torch.finfo(dtype).bits < self.bits

    def call_function(self, target, args, kwargs):
        def wide(a):
            if isinstance(a, torch.dtype):
                if self._narrow(a):
                    self.widened += 1
                    return self.to
            elif isinstance(a, torch.Tensor) and self._narrow(a.dtype):
                self.widened += 1
                return a.detach().to(self.to)
            return a

        args = torch.fx.node.map_aggregate(args, wide)
        kwargs = torch.fx.node.map_aggregate(kwargs, wide)
        self.nodes += 1
        if self.nodes % 32 == 0:
            self.glance()
        return target(*args, **kwargs)


def wide(
    entry: Any,
    scratch: list[torch.Tensor],
    to: torch.dtype = torch.float64,
    meter: Any = None,
) -> list[Any]:
    """The values a judge is handed (results, then the written tensors by
    place) from a run of ``entry``'s region's log in ``to`` (float64 or
    float32). ``meter`` (torch/vm/_peak.py): looked at while the run's
    memory is held. Raises ``Unwide``."""
    bench = entry.bench
    reads = _reads_bits(bench.log)
    if reads is not None:
        raise Unwide(
            f"an operator of the region reads bits ({reads}), so its run in another dtype is another computation"
        )
    bits = torch.finfo(to).bits
    named = str(to).removeprefix("torch.")
    ins, consts = entry.dry(scratch)
    entry.fill(scratch, frozenset())
    every = [*ins, *consts]
    storages: dict[int, torch.Tensor] = {}
    widened = 0
    try:
        with torch.no_grad():
            for place, t in enumerate(every):
                if not isinstance(t, torch.Tensor):
                    continue
                if t.is_complex():
                    raise Unwide("a complex tensor")
                spec = entry.specs.get(place)
                if spec is None or not t.is_floating_point():
                    # (What is only read is made wide where it is taken.)
                    continue
                if torch.finfo(spec.dtype).bits >= bits:
                    continue
                if spec.group not in storages:
                    dtypes = {
                        s.dtype for s in entry.specs.values() if s.group == spec.group
                    }
                    if len(dtypes) != 1:
                        raise Unwide("tensors of two dtypes share a written storage")
                    flat = scratch[spec.group][: entry.snaps[spec.group].numel()]
                    storages[spec.group] = flat.view(spec.dtype).to(to)
                widened += 1
                every[place] = torch.empty(0, dtype=to, device=t.device).set_(
                    storages[spec.group].untyped_storage(),
                    spec.offset,
                    spec.sizes,
                    spec.strides,
                )
            glance = meter.glance if meter is not None else (lambda: None)
            run = _Widened(bench.log, to, glance)
            out = run.run(*every)
            if widened + run.widened == 0:
                raise Unwide(
                    f"nothing of the region is narrower than {named}: a run in it is no reference"
                )
            values = [r.detach().clone() if torch.is_tensor(r) else r for r in out]
            # (A tensor over a wide storage of this run is the run's own.)
            values += [
                every[place].detach()
                if entry.specs[place].group in storages and every[place].dtype == to
                else every[place].detach().clone()
                for place in entry.specs
            ]
            if meter is not None:
                meter.look(*storages.values(), *values)
    except Unwide:
        raise
    except Exception as e:
        said = (str(e).splitlines() or [""])[0][:200]
        raise Unwide(
            f"the recorded operators do not run in {named} ({type(e).__name__}: {said})"
        ) from None
    return values


@dataclasses.dataclass(eq=False)
class Judged:
    """What a judge is handed of one entry: see the module."""

    number: int
    names: list[str]
    results: int
    why: str | None = None
    _wide: Callable[[torch.dtype], Any] | None = None
    _present: Callable[[], Any] | None = None
    _notes: list[str] = dataclasses.field(default_factory=list)

    def wide(self, dtype: torch.dtype = torch.float64) -> list[Any] | None:
        if self._wide is None:
            self.why = "no wide run is made for this form"
            return None
        try:
            return self._wide(dtype)
        except Unwide as e:
            self.why = str(e)
            return None

    def present(self) -> list[Any] | None:
        return self._present() if self._present is not None else None

    def note(self, text: str) -> None:
        if text not in self._notes:
            self._notes.append(text)


def _errors(x: torch.Tensor, truth: torch.Tensor) -> tuple[float, float]:
    """The largest and the root mean square error of ``x`` against
    ``truth`` over the elements that are finite in both. (For a caller
    that has held the others to equality: ``unlike``.)"""
    away = (x.double() - truth.double()).abs()
    away = away[torch.isfinite(away)]
    if away.numel() == 0:
        return 0.0, 0.0
    return away.max().item(), away.square().mean().sqrt().item()


_REFERENCES = {"float64": torch.float64, "float32": torch.float32}


class no_worse:
    """``judge=vm.no_worse(factor=2.0, reference="float64")``, the judge
    for a kernel of reduced precision: per floating point tensor the
    candidate's largest and its root mean square error against a float64
    run of the region's recorded operators may each be ``factor`` times
    the present form's. The module has the whole of it.

    BY DESIGN it lets through single elements that are off by less than
    ``factor`` times the present form's LARGEST error in the same tensor,
    which can change an argmax (the most likely token). For a state you
    keep, hold the task's own rule too: a ``judge`` of your own that also
    asks this one.

    An element that is not finite is never within a factor: it is wrong
    unless the recorded operators give the same there. Where the wide run
    is no reference (an operator that reads bits or has no kernel of the
    wide dtype; a run far from the recorded operators') the candidate is
    held to ``vm.tolerance`` of the dtype, and the report notes it.

    ``reference="float32"`` is a cheaper wide run for a region in bfloat16
    or float16 (half the memory). What it loses: the reference is itself
    rounded, so errors far below the present form's are not told apart,
    and a region with nothing narrower than float32 has no reference.

    Like every judge it runs while the calls of compiled functions on
    other threads wait: it takes no lock such a thread may hold.

    ``worst``: the largest ratio it found of the candidate's error to the
    present form's, with where."""

    def __init__(self, factor: float = 2.0, reference: str = "float64") -> None:
        if not factor >= 1:
            raise ValueError(f"factor is at least 1, not {factor}")
        if reference not in _REFERENCES:
            raise ValueError(f"reference is 'float64' or 'float32', not {reference!r}")
        self.factor = factor
        self.reference = reference
        self.worst: tuple[float, str] | None = None

    def __repr__(self) -> str:
        other = "" if self.reference == "float64" else f", reference={self.reference!r}"
        return f"no_worse(factor={self.factor:g}{other})"

    def __call__(self, reference: list[Any], candidate: list[Any], entry: Judged):
        from torch.vm._proof import unlike

        run = f"a {self.reference} run of the recorded operators"
        truth = entry.wide(_REFERENCES[self.reference])
        present = entry.present()
        if truth is None or present is None:
            why = entry.why if truth is None else "what the region runs now did not run"
            entry.note(
                f"{self!r} held the candidate to vm.tolerance of each dtype against the recorded operators: {why}"
            )
        for k, (want, have) in enumerate(zip(reference, candidate)):
            if not torch.is_tensor(want) or not want.is_floating_point():
                continue
            name = entry.names[k]
            said = unlike(want, have)
            if said is not None:
                return f"{name}: {said}"
            finite = torch.isfinite(want)
            if truth is None or present is None:
                far = (have.double() - want.double()).abs()[finite]
                size = want.double().abs()[finite]
                top = size.max().item() if size.numel() else 0.0
                allowed = tolerance(want.dtype) * (top + size)
                if bool((far > allowed).any()):
                    return f"{name} is up to {far.max().item():.3g} from the recorded operators', more than vm.tolerance({want.dtype}) of the largest magnitude {top:.3g}"
                continue
            said = unlike(truth[k], have, run)
            if said is not None:
                return f"{name}: {said}"
            size = truth[k].abs()
            top = size[torch.isfinite(size)].max().item() if size.numel() else 0.0
            slack = torch.finfo(want.dtype).eps * top
            mine, theirs = _errors(have, truth[k]), _errors(present[k], truth[k])
            for which, a, b in zip(("largest", "root mean square"), mine, theirs):
                ratio = a / b if b > 0 else (0.0 if a <= slack else float("inf"))
                if self.worst is None or ratio > self.worst[0]:
                    self.worst = (
                        ratio,
                        f"{which} error of {name}, entry {entry.number}: {a:.3g} against the present form's {b:.3g}",
                    )
                # (The slack is for a present form that is exact here.)
                if a > (self.factor * b if b > 0 else slack):
                    return f"the {which} error of {name} against {run} is {a:.3g}, and the present form's is {b:.3g}: more than {self.factor:g} times it"
        return None

    def summary(self) -> str | None:
        if self.worst is None:
            return None
        return f"errors against a {self.reference} run of the recorded operators; the largest ratio to the present form's: {self.worst[0]:.2f} ({self.worst[1]})"
