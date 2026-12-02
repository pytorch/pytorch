# mypy: allow-untyped-defs
"""torch.vm.check: is a compiled state still right when the PROGRAM changes?

A trial (torch.vm.trial) proves a candidate on the calls the program made.
This call asks what happens afterwards: it runs the compiled function and
the same program as written beside each other, first as they are and then
under each change of a standard list (a weight updated, a parameter
replaced, a hook registered late, modules swapped, other shapes,
``train()``, thread state, ...), and says per change ``same``, ``DIFFERS
at call k: what`` or ``not applicable: why``. ``python -m torch.vm check``
has the list and every rule; torch/vm/_check_changes.py the changes,
torch/vm/_check_state.py what the two sides run on, torch/vm/_check_compare.py
the comparison of two calls, torch/vm/_check_report.py the report,
torch/vm/_check_wide.py the float64 run a judge may ask for.

Given: ``compiled`` (what ``torch.vm`` returned, or a callable built on
it), ``reference`` (the function it was made from, or any callable that
is the program as written), ``inputs`` (a callable of the call's number
that returns its arguments: a tuple, a dict of keywords or one value; or
a list of those). Both sides run in ONE state, the program's own: per
call the reference runs first, the state is put back (the bytes and
version counters of every tensor the two callables and ``model=`` lead
to, what every dict, list and object on the way holds, the generators),
and the compiled function runs from the same state on equal arguments.

Guarantees: behind the call the program is as it was found: every change
undone, the tensors' bytes and version counters, the holders' items, the
generators and the thread's modes put back, also when a call or a change
raises. A change the program as written raises under is "not
applicable". A compiled call that runs no region is right when its
values are, and the row says how many did ("as written: N of M calls").

May not assume: that the changes are all a caller can do (it is a
battery, not a proof), or that state the walk does not reach is put back
(``_check_state``).

Costs: three copies of every tensor found, for the length of the call (as
it found them, as the warm-up left them, as they are in front of the call
in hand); per call two passes over them and the walk's holders.
"""

import contextlib
import dataclasses
import functools
import inspect
import time
import types
from collections.abc import Callable
from typing import Any

import torch
from torch.vm import _check_state as state
from torch.vm._check_changes import Change, CHANGES, NotApplicable, shaped, World
from torch.vm._check_compare import _mapped, _tensors, _worded, Rule
from torch.vm._check_report import Report, Row, WRITTEN
from torch.vm._check_state import Ground, Outcome
from torch.vm._judge import Judged, Unwide
from torch.vm._proof import compared


_FUNCTIONS = (types.FunctionType, types.MethodType, functools.partial)


def _name(fn: Any) -> str:
    for attr in ("name", "__qualname__", "__name__"):
        if isinstance(getattr(fn, attr, None), str):
            return getattr(fn, attr)
    return type(fn).__name__ if not isinstance(fn, type) else fn.__name__


def _programs(fn: Any, depth: int = 0, seen: set[int] | None = None) -> list[Any]:
    """The programs of torch.vm that ``fn`` is or calls through what it
    holds (its closure, the object it is bound to, the globals it names)."""
    seen = set() if seen is None else seen
    if id(fn) in seen or depth > 3:
        return []
    seen.add(id(fn))
    program = getattr(fn, "__vm_program__", None)
    if program is not None:
        return [program]
    inner = [getattr(fn, a, None) for a in ("func", "__wrapped__", "__func__")]
    bound = getattr(fn, "__self__", None)
    if bound is not None and not isinstance(bound, types.ModuleType):
        inner += list(getattr(bound, "__dict__", {}).values())
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            inner.append(cell.cell_contents)
        except ValueError:
            continue
    code = getattr(fn, "__code__", None)
    if code is not None:
        inner += [fn.__globals__.get(n) for n in code.co_names]
    found = []
    for f in inner:
        if isinstance(f, _FUNCTIONS):
            found += _programs(f, depth + 1, seen)
    return found


def _runs() -> dict[int, int]:
    """The runs so far of every region of the process, by its trace."""
    traces = torch._rust_inductor.traces
    return {id(t): t.runs for t in traces if t.state == "region"}


def _ran(before: dict[int, int]) -> int:
    """Region runs since ``before`` (a region that is gone ran none)."""
    return sum(max(0, n - before.get(key, 0)) for key, n in _runs().items())


def _fresh(t: torch.Tensor) -> torch.Tensor:
    return t.detach().clone().requires_grad_(t.requires_grad)


class _Run:
    def __init__(
        self, compiled, reference, inputs, model, calls, judge, rtol, atol, warm
    ):
        if not callable(compiled) or not callable(reference):
            raise TypeError("compiled and reference are callables")
        if calls < 1:
            raise ValueError(f"calls is at least 1, not {calls}")
        if not callable(inputs) and not (isinstance(inputs, (list, tuple)) and inputs):
            raise TypeError(
                "inputs is a callable of the call's number or a list of arguments"
            )
        self.compiled, self.reference, self.inputs = compiled, reference, inputs
        self.calls = calls
        self.programs = [p for p in _programs(compiled) if hasattr(p, "pipeline")]
        judges = [] if judge is None else judge
        self.judges = list(judges) if isinstance(judges, (list, tuple)) else [judges]
        given = [] if model is None else model
        given = list(given) if isinstance(given, (list, tuple)) else [given]
        if not all(isinstance(m, torch.nn.Module) for m in given):
            raise TypeError("model= is a torch.nn.Module or a list of them")
        # What is the program's: what the reference and model= lead to.
        # What only the compiled callable leads to (a counter or a buffer
        # of its own) is put back like the rest and not compared.
        self.program = [*state.holds(reference), *(("model", m) for m in given)]
        self.roots = [*state.holds(compiled), *self.program]
        found = state.find(self.roots)
        accepts = False
        if callable(inputs):
            try:
                accepts = "shape" in inspect.signature(inputs).parameters
            except (TypeError, ValueError):
                accepts = False
        passes = self.programs[0].passes if self.programs else torch.vm.DEFAULT_PASSES
        self.world = World(
            compiled, reference, given or found.modules, passes, calls, accepts
        )
        at = [p.regions.at for p in self.programs if p.regions is not None]
        self.world.warm = max(at, default=24) + 6
        self.warm = self.world.warm + 6 if warm is None else warm
        # A list that lowers keeps values within a tolerance, and neither
        # the number of writes nor the numbers drawn (vm.passes.Inductor).
        lowers = not self.programs or any(
            not p.pipeline.as_traced or p.trials for p in self.programs
        )
        rule = Rule(not lowers, rtol or 0.0, atol or 0.0, judged=bool(self.judges))
        if rtol is not None or atol is not None:
            judged = f"within rtol {rule.rtol:g} and atol {rule.atol:g} (the caller's)"
        elif lowers:
            rule.by_dtype = True
            why = "its list lowers" if self.programs else "no list was found for it"
            judged = f"within vm.tolerance of each dtype ({why})"
        else:
            judged = "bit for bit (its list lowers nothing)"
        if self.judges:
            names = ", ".join(_name(j) for j in self.judges)
            judged = f"floating point elements by {names}; all else bit for bit"
        self.rule = rule
        title = f"{_name(compiled)} against {WRITTEN} ({_name(reference)}), {calls} call(s) per change"
        self.report = Report(title, judged)
        self.base = self.grounded(found)
        if found.cut:
            self.report.notes.append(
                f"the walk stopped at {state.LIMIT} objects: state behind them is not put back"
            )
        self.baseline: dict[int, list[Any]] = {}
        # The float64 copy of the program a judge asked for, the call its
        # state is ready for, and the storages written since it was made.
        self.twin: Any = None
        self.twin_at: int | None = None
        self.dirty: set[int] = set()

    def grounded(self, found: Any = None) -> Ground:
        """The ground of what the callables lead to now, with which of its
        tensors and holders are the program's."""
        ground = Ground(state.find(self.roots) if found is None else found)
        mine = state.find(self.program)
        tensors = {id(t) for t in mine.tensors}
        holders = {id(h) for _, h in mine.holders}
        ground.own = [id(t) in tensors for t in ground.tensors]
        ground.own_counted = [
            own for own, t in zip(ground.own, ground.tensors) if not t.is_inference()
        ]
        ground.own_holders = [id(h) in holders for _, h in ground.holders]
        return ground

    # The arguments of call ``i`` for one side ("r" or "c").
    def fresh(self, i: int, side: str, held: dict[str, Any] | None = None):
        world = self.world
        if callable(self.inputs):
            if world.shape is not None:
                value = self.inputs(i, shape=world.shape)
            else:
                value = self.inputs(i)
            if side == "r" or world.reuse:
                # The reference's own tensors, also where inputs hands
                # back the same ones every time it is asked; and tensors
                # of the call's own where they are overwritten.
                value = _mapped(value, _fresh)
        else:
            value = _mapped(self.inputs[i % len(self.inputs)], _fresh)
        if isinstance(value, dict):
            args, kwargs = [], dict(value)
        elif isinstance(value, (list, tuple)):
            args, kwargs = list(value), {}
        else:
            args, kwargs = [value], {}
        if world.arguments is not None:
            args, kwargs = world.arguments(args, kwargs)
        if world.reuse and held is not None:
            mine = held.get(side)
            if mine is None:
                held[side] = (args, kwargs)
            else:
                with torch.no_grad():
                    for old, new in zip(_tensors(*mine), _tensors(args, kwargs)):
                        if old.shape != new.shape or old.dtype != new.dtype:
                            raise NotApplicable(
                                "the arguments of two calls differ in shape or dtype"
                            )
                        old.copy_(new)
                args, kwargs = mine
        return args, kwargs

    def warm_up(self) -> None:
        n = streak = 0
        while n < self.warm and streak < 2:
            args, kwargs = self.fresh(n, "c")
            if n == 0:
                first = _tensors(args, kwargs)
                if first:
                    self.world.first = tuple(first[0].shape)
                    self.world.device = first[0].device
                elif self.base.tensors:
                    self.world.device = self.base.tensors[0].device
            before = _runs()
            out = state.ran(self.compiled, args, kwargs, None)
            n += 1
            if out.raised is not None:
                break
            streak = streak + 1 if _ran(before) else 0
        self.report.warm = n
        self.report.checked = streak > 0

    def one(self, fn: Callable, given: Any, ground: Ground, compiled: bool) -> Outcome:
        args, kwargs = given
        world = self.world
        if world.between is not None and compiled:
            world.between()
        counts = world.counts() if world.counts is not None else None
        arguments = _tensors(args, kwargs)
        versions = [None if t.is_inference() else t._version for t in arguments]
        runs = _runs()
        out = state.ran(fn, args, kwargs, world.around)
        out.runs = _ran(runs)
        out.moved = [
            None if v is None else t._version - v for t, v in zip(arguments, versions)
        ]
        if counts is not None:
            now = world.counts()
            out.counts = {
                k: n - counts.get(k, 0) for k, n in now.items() if n != counts.get(k, 0)
            }
        values = [v for _, v in out.leaves]
        out.places = [
            state.where(v, arguments, ground, values[:k]) for k, v in enumerate(values)
        ]
        if not compiled:
            # The reference's results as it handed them out: the state is
            # put back under them.
            out.kept = [
                v.detach().clone() if isinstance(v, torch.Tensor) else v for v in values
            ]
        return out

    def judged(self, i, r, c, written, block, snap, ground) -> str | None:
        """What the caller's judges say of call ``i``."""
        names = [n for n, _ in r.leaves] + [f"{w[0]} after the call" for w in written]
        reference = [*r.kept, *(w[1] for w in written)]
        candidate = [*(v for _, v in c.leaves), *(w[2] for w in written)]

        def wide(dtype: torch.dtype = torch.float64) -> list[Any]:
            # The program as written has a float64 twin and no other: a
            # judge that asks for another dtype falls back, with its note.
            if dtype is not torch.float64:
                raise Unwide("torch.vm.check has a float64 run only")
            return self.wide(i, r, written, block, snap, ground)

        entry = Judged(
            i + 1,
            names,
            len(r.leaves),
            _wide=wide,
            _present=lambda: reference,
        )
        said = None
        for judge in self.judges:
            try:
                what = judge(reference, candidate, entry)
            except Exception as e:
                what = f"it raised {type(e).__name__}: {e}"
            if what is not None:
                said = f"by {_name(judge)}: {_worded(what)}"
                break
        for note in map(_worded, entry._notes):
            if note not in self.report.notes:
                self.report.notes.append(note)
        return said

    def wide(self, i, r, written, block, snap, ground) -> list[Any]:
        """The values a judge is handed, from a float64 run of the program
        as written (torch/vm/_check_wide.py): the copy is put into the state
        the block began in and makes the block's calls up to ``i``, each
        once (``block``: the calls' numbers and the reference's arguments)."""
        from torch.vm._check_wide import Twin

        numbers, givens = block
        if self.twin is None:
            self.twin, self.twin_at = Twin(self.reference), None
        twin = self.twin
        if self.twin_at != i:
            with torch.no_grad():
                for j in self.dirty:
                    for k in ground.within(j):
                        copy = twin.of(ground.tensors[k])
                        if copy is not None:
                            copy.copy_(state.over(snap.aside[j], ground.tensors[k]))
            for given in givens[: i - numbers[0]]:
                twin.run(*given, self.world.around)
        out = twin.run(*givens[i - numbers[0]], self.world.around)
        self.twin_at = i + 1
        if out.raised is not None:
            said = (str(out.raised).splitlines() or [""])[0][:160]
            raise Unwide(
                f"{WRITTEN} does not run in float64 ({type(out.raised).__name__}: {said})"
            )
        if [n for n, _ in out.leaves] != [n for n, _ in r.leaves]:
            raise Unwide(f"{WRITTEN} hands back something else in float64")
        values = [v for _, v in out.leaves]
        for name, _, _, own in written:
            copy = twin.of(own)
            if copy is None:
                raise Unwide(f"{name} is not among what {WRITTEN} holds")
            values.append(copy.detach().clone())
        return values

    def blocks(self, row: Row, ground: Ground, first_phase: bool) -> None:
        """The calls of one phase: see the module."""
        world = self.world
        snap = ground.take()
        kept: list[tuple[int, str, torch.Tensor, torch.Tensor]] = []
        held: dict[str, Any] = {}
        moved = False
        for start in range(0, self.calls, world.block):
            numbers = range(start, min(self.calls, start + world.block))
            given_r = [self.fresh(i, "r", held) for i in numbers]
            given_c = [self.fresh(i, "c", held) for i in numbers]
            for i, a, b in zip(numbers, given_r, given_c):
                ta, tb = _tensors(*a), _tensors(*b)
                same = len(ta) == len(tb) and all(
                    compared(x, y, 0.0)[0] is None for x, y in zip(ta, tb)
                )
                if not same:
                    raise ValueError(
                        f"inputs handed back other values the second time it was asked for call {i}: both sides need equal arguments (make them a function of the call's number)"
                    )
            rng = state.generators()
            ground.take(snap)
            outs_r = [self.one(self.reference, g, ground, False) for g in given_r]
            other_r, counters_r = ground.moved(snap)
            after_r = {j: ground.flats[j].clone() for j in other_r}
            bound_r = ground.rebound(snap)
            flags_r, grads_r = ground.flags(), ground.grads()
            rng_r = state.generators()
            ground.put(snap, only=other_r)
            state.generators(rng)
            outs_c = [self.one(self.compiled, g, ground, True) for g in given_c]
            other_c, counters_c = ground.moved(snap)
            bound_c = ground.rebound(snap)
            self.dirty |= other_r | other_c
            row.calls += len(numbers)
            row.runs += sum(c.runs for c in outs_c)
            row.as_written += sum(1 for c in outs_c if c.runs == 0)
            if not self.rule.strict and state.drawn(rng, rng_r):
                raise NotApplicable(
                    f"{WRITTEN} draws random numbers under it, and a list that lowers draws others"
                )
            both = [o for o in (*outs_r, *outs_c) if o.raised is not None]
            if len(both) == 2 * len(numbers) and not first_phase:
                e = outs_r[0].raised
                if all(type(o.raised) is type(e) for o in both):
                    raise NotApplicable(
                        f"{WRITTEN} raises under it ({type(e).__name__}: {str(e)[:120]})"
                    )
            what = None
            last = numbers[-1]
            for i, r, c, a, b in zip(numbers, outs_r, outs_c, given_r, given_c):
                what = self.rule.differs(r, c, a, b, ground)
                if what is not None:
                    last = i
                    break
                if first_phase:
                    self.baseline[i] = r.kept
                elif not moved and i in self.baseline:
                    was = self.baseline[i]
                    moved = len(was) != len(r.kept) or any(
                        compared(x, y, 0.0)[0] is not None for x, y in zip(was, r.kept)
                    )
            # What the block left: the tensors' bytes and counters, what
            # the holders hold, the generators.
            written = []
            for j in sorted(other_r | other_c):
                want = after_r[j] if j in after_r else snap.aside[j]
                for k in ground.within(j):
                    if ground.own[k]:
                        t = ground.tensors[k]
                        was = state.over(want, t)
                        written.append((ground.names[k], was, t.detach(), t))
            for name, want, have, _ in written if what is None else ():
                what = self.rule.value(f"{name} after the call", want, have)
                if what is not None:
                    break
            if what is None:
                moves = zip(
                    ground.counted_names,
                    ground.counted_storage,
                    ground.own_counted,
                    counters_r,
                    counters_c,
                )
                for name, j, own, was, now in moves:
                    if own and self.rule.counter(was, now, j in other_r):
                        what = f"the version counter of {name} moved by {now}, and by {was} as written"
                        break
            if what is None:
                what = self.rule.autograd(ground, flags_r, grads_r)
            if what is None:
                what = self.rule.bound(ground, bound_r, bound_c)
            if (
                what is None
                and self.rule.strict
                and state.drawn(rng_r, state.generators())
            ):
                what = f"it left the generators in another state than {WRITTEN} (another number of draws)"
            if what is None and self.judges:
                self.twin_at = None
                for i, r, c in zip(numbers, outs_r, outs_c):
                    if r.raised is not None:
                        continue
                    mine = written if i == numbers[-1] else []
                    block = (numbers, given_r)
                    what = self.judged(i, r, c, mine, block, snap, ground)
                    if what is not None:
                        last = i
                        break
            if what is None:
                for j, name, t, copy in kept:
                    if compared(copy, t.detach(), 0.0)[0] is not None:
                        what = f"{name} of call {j + 1}, which the caller still holds, was overwritten by a later call ({_worded(compared(copy, t.detach(), 0.0)[0])})"
                        break
            if what is not None:
                row.verdict, row.call, row.what = "differs", last + 1, what
                return
            for i, c in zip(numbers, outs_c):
                for (name, v), place in zip(c.leaves, c.places):
                    if isinstance(v, torch.Tensor) and place is None:
                        if v.layout == torch.strided:
                            kept.append((i, name, v, v.detach().clone()))
            if bound_c:
                # The program holds other objects now: they are found again.
                ground = self.grounded()
                snap = ground.take()
                self.twin, self.dirty = None, set()
        if not first_phase:
            row.moved = moved

    def phase(self, change: Any, start: Any) -> Row:
        world = self.world
        row = Row("nothing changed" if change is None else _name(change))
        row.says = getattr(change, "says", "") or ""
        row.moves = bool(getattr(change, "moves", False))
        began = time.perf_counter()
        self.base.put(start)
        self.twin, self.dirty = None, set()
        try:
            with contextlib.ExitStack() as stack:
                ground = self.base
                if change is not None:
                    if isinstance(change, Change):
                        made = change(world)
                    else:
                        try:
                            takes = len(inspect.signature(change).parameters)
                        except (TypeError, ValueError):
                            takes = 0
                        made = change(world.model) if takes else change()
                    stack.enter_context(made)
                    ground = self.grounded()
                self.blocks(row, ground, change is None)
        except NotApplicable as e:
            row.verdict, row.why = "not applicable", str(e)
        finally:
            world.reset()
            self.twin = None
            row.seconds = time.perf_counter() - began
        if change is not None and row.verdict != "not applicable":
            # With the change undone: do its regions run again?
            self.base.put(start)
            before = _runs()
            for i in range(2):
                state.ran(self.compiled, *self.fresh(i, "c"), None)
            row.after = _ran(before) / 2
            row.seconds = time.perf_counter() - began
        return row

    def go(self, changes: list[Any]) -> Report:
        report = self.report
        began = time.perf_counter()
        found, start = self.base, self.base.take()
        rng, modes = state.generators(), state.modes()
        try:
            self.warm_up()
            if report.checked:
                # What the program holds now (the first calls may have made
                # state: an optimizer's buffers, gradients) is found again.
                self.base = self.grounded()
                warmed = self.base.take()
                for change in (None, *changes):
                    row = self.phase(change, warmed)
                    report.rows.append(dataclasses.asdict(row))
                    if change is None and row.verdict == "differs":
                        break
        finally:
            self.world.reset()
            found.put(start)
            state.generators(rng)
            torch.set_grad_enabled(modes[0])
        report.seconds = time.perf_counter() - began
        report.ok = report.checked and all(
            r["verdict"] != "differs" for r in report.rows
        )
        return report


def check(
    compiled: Callable,
    reference: Callable,
    inputs: Any,
    *,
    model: Any = None,
    changes: Any = "all",
    calls: int = 8,
    judge: Any = None,
    rtol: float | None = None,
    atol: float | None = None,
    shapes: Any = None,
    warm: int | None = None,
) -> Report:
    """Runs ``compiled`` (a function from ``torch.vm``, or a callable built
    on one) beside ``reference`` (the same program as written) for
    ``calls`` calls, first with nothing changed and then under each of
    ``changes``, and reports per change whether the two did the same::

        step = torch.vm(model_step, passes=my_list)
        report = torch.vm.check(step, model_step, lambda i: (batch(i),))
        print(report)  # one line per change; the last: RIGHT under K of K changes
        assert report.ok

    It is a battery, not a proof: it finds a state that stops being right
    when the program does one of the listed things, and says nothing of
    what is not listed. ``python -m torch.vm check`` is the page: every
    change, what is compared, what is put back, what it cannot find.

    ``inputs``: ``inputs(i)`` returns the arguments of call ``i`` (a tuple,
    a dict of keywords, or one value), the same values whenever it is
    asked, since each side is handed its own; or a list of such arguments.
    With a parameter ``shape`` (``def inputs(i, shape=None)``) it is asked
    for other shapes of its first tensor argument by the changes
    ``batch_size`` and ``length``, and for each of ``shapes``.
    ``model``: the module, or modules, the changes act on, where none is
    found in what ``compiled`` and ``reference`` hold (their closures, the
    object a method is bound to, the globals they name); without one the
    changes of weights and modules are "not applicable".
    ``changes``: ``"all"`` (``torch.vm.check.CHANGES``), a name, or a list
    of names, of ``Change``s and of your own changes: a callable that
    returns a context manager, called with the model if it takes an
    argument (``changes=[*torch.vm.check.CHANGES, my_change]``).
    ``judge``, ``rtol``, ``atol``: how right is judged, as for
    ``torch.vm.trial``: without them bit for bit where the function's
    list lowers nothing, and within ``vm.tolerance`` of each dtype where
    it lowers; a judge (or a list of them) is asked once per call with
    the results and then the written tensors of both sides, and
    ``vm.no_worse`` holds the compiled side's error against a float64 run
    of the program as written to the reference's own.
    ``warm``: the most calls the warm-up makes (it stops when two calls in
    a row ran a region). A function no region of which ran is not
    checked: the report says "nothing compiled was checked".

    Returns a ``Report``: ``ok``, ``rows``, and the screen as ``str``.
    Raises ValueError where ``inputs`` hands back other values the second
    time it is asked for a call, or a name of ``changes`` is not known."""
    known = {c.name: c for c in CHANGES}
    if isinstance(changes, str):
        changes = CHANGES if changes == "all" else [changes]
    chosen = []
    for c in changes:
        if isinstance(c, str) and c not in known:
            raise ValueError(
                f"no change {c!r}: torch.vm.check.CHANGES has {list(known)}"
            )
        chosen.append(known[c] if isinstance(c, str) else c)
    chosen += [shaped(s) for s in shapes or ()]
    run = _Run(compiled, reference, inputs, model, calls, judge, rtol, atol, warm)
    if shapes and not run.world.shaped:
        raise ValueError(
            "shapes= needs an inputs that takes shape=: def inputs(i, shape=None)"
        )
    return run.go(chosen)


check.CHANGES = CHANGES  # type: ignore[attr-defined]
check.Change = Change  # type: ignore[attr-defined]
check.NotApplicable = NotApplicable  # type: ignore[attr-defined]
check.Report = Report  # type: ignore[attr-defined]
