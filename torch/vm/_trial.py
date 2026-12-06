# mypy: allow-untyped-defs
"""``torch.vm.trial``: one region of a running program lowered again with a
candidate, compared with the operators the region recorded and timed in
turn with what the region runs now, on calls the program made; kept or
taken out by a call. No other region is built again, nothing is traced
again, and the program is not built again.

    rows = vm.regions(fn)                       # after the warm-up
    t = vm.trial(fn, rows[0], passes=(my_pass,))    # the region keeps its next 8 entries
    for batch in more: fn(*batch)               # the program goes on
    print(t)                                    # right or not, both times, what each pass did
    t.keep()                                    # the region runs the candidate; t.revert() takes it out

TWO MOMENTS. ``trial`` arms the region: it keeps the inputs of its next
``entries`` runs for this trial (torch/_rust_inductor/bench.py says what an
entry holds: the call's inputs as the program's own tensors, a copy of every
storage the region's operators may write, and with ``copy=True`` a copy of
every input). The first ask of the trial (``str``, ``right``, ``rows``,
``keep``) SETTLES it, once, on the entries kept by then: the candidate is
made, proved and timed, and the entries are released. Asked where it
cannot settle (before the region ran, on a thread in another state than
the region is entered under, inside a call of a compiled function, while
another thread's call does not return) the trial says so and stays armed.

WHILE IT SETTLES, calls of compiled functions that begin on other threads
wait (torch/vm/_closed.py says why: what lowers a graph changes
``torch.nn.Module`` for the whole process while it traces, and a replay in
place has an entry's state in the program's memory). A compiled function
called inside a compiled function's call is part of a call in flight,
which the settle waits for, and is not held. The report says how many
calls waited, the longest wait and the sum. They go on when the settle
ends, HOWEVER IT ENDS: the door is made in front of the ``try`` whose
``finally`` opens it and is shut inside it, so an interrupt from a signal
handler, a ``SystemExit`` or any exception of a judge, a pass or a kernel,
while the settle waits, runs or ends, leaves no door shut; the program's
memory and counters are put back first (``Ground.put_back``). An
exception that arrives while the trial still waits for calls in flight
leaves it ARMED (``_waits`` says so); one that arrives later ends the
trial, and its report says, from a comparison, what of the program is not
as it was.

THE CANDIDATE is the region's traced graph, as block passes are handed it,
given to the block passes of ``passes`` in the place of the function's own
(the same ``Pipeline`` call a trace's close makes: versions, guards, notes,
the passes it drops). A whole list is taken as ``torch.vm`` takes it: its
block passes, ``Autograd`` and ``Partition``; every cfg pass in it must be
one the function was compiled with, since a cfg pass changes what a region
is. ``kernels``: a function of that graph that returns ``vm.Kernel``s, each
put in the place of its nodes in front of the passes, unchecked: the trial
is the check.

WHAT IS REMEMBERED. A region remembers what a candidate was lowered to
(its newest few): a later trial of the same candidate on the region, also
behind a ``revert``, runs no pass and lowers nothing. The same candidate:
the same block passes in the same order, each the same object or one equal
to it (a pass of ``torch.vm.passes`` compares by its parameters), and the
same ``kernels`` function. What that cannot see is code that changed
behind the same objects (a kernel's source edited where it stands):
``fresh=True`` lowers again. A remembered form that is bound to the
region's constants is bound anew where one of them moved since; one whose
passes read a weight's value is not used once a constant was written.
Below that, each block pass's output is remembered by the pass and the
graph it was handed (torch/vm/_pipeline.py ``_output_key``): a candidate
whose first passes make the graph an earlier candidate's made has the
passes behind them, a lowering among them, not called again.

THE PROOF. The reference is the region's recorded operators (its operator
log's graph), run on each entry. The candidate's results, each tensor of a
copied storage after the run (what the region writes in place, a buffer, a
cache), where each result is (an input itself, in which input's storage at
which offset and strides, or memory of its own), its strides, and whether
each requires grad are compared with the reference's: bit for bit, or
within the caller's ``rtol`` and ``atol``, or, where the candidate says it
is not exact, within a tolerance relative to the larger of the element and
the result's largest magnitude (torch/vm/_proof.py has the comparison and
the tolerance), or as the caller's ``judge`` says (torch/vm/_judge.py).
The stores a region makes at its exit (``vm.passes.Effects``) are made by
the executor from the region's results, which a candidate does not change:
no store is made by a replay, and every result is compared.

NOTHING THE PROGRAM CAN SEE IS COMPUTED A SECOND TIME. A replay hands a
form a tensor over the trial's own scratch memory for every tensor of a
copied storage, and everything else as the program holds it, read only. A
form that is bound to the region's constants (``vm.lower_to(gm, bind=)``)
cannot be handed scratch for a constant: where the region writes one, its
replays run IN PLACE (torch/vm/_inplace.py): the entry's state is written
into the program's memory, the form runs, and the program's bytes and
version counters are put back, also when the run raises. Its recording is
then one for the program's own addresses, which ``keep`` puts in as it
is. What is handed read only is held to that: behind every replay each
such tensor must have the version counter it had, behind the proof and
behind the timed rounds the digest of its bytes (bench.py
``storage_sum``: it depends on where each byte is), and behind the trial
the default generators their state. A candidate that moved one is stopped
at that replay, is not timed and is not right; EVERY tensor handed read
only is then compared (``Ground.compared``), and the report names each that
is not as it was, by one name, and says whether its contents are what
they were (then its counter is set back) or not (the trial has no copy of
it: it stays changed, and its counter stays moved). The last line of the
report ("nothing is changed", or what is) is that comparison's answer,
never the verdict's. The region's own operators moving one ends the
trial. Where no replay can be made the
trial refuses with the reason (bench.py ``Bench.refusal``; ``_try``): a
region that draws, that holds a call a cfg pass merged in, whose results
carry gradients, or whose writes no record names.

AN ENTRY IS USED ONLY IN THE STATE THE PROGRAM HAD AT IT: an entry one of
whose tensors was written since is dropped, and the report says so:
by its version counter, and an input also by the sum of its bytes at the
entry, a constant by the sum when the trial was made (a write through
``.data``, ``numpy()`` or C code moves no counter). ``copy=True`` is the
way out for inputs. ``storage_sum`` says which writes its digest does not
find (none of one or two words).

WHAT A SETTLE NEEDS IN MEMORY is measured and printed (torch/vm/_peak.py):
per device, the bytes above what the armed trial held, and how much of it
one wide run of a judge took.

WHAT A TRIAL DOES NOT PROVE: anything about inputs the program did not
make while the trial was armed; gradients; a candidate's guards on calls
that are not among the entries. ``keep`` covers the regions of the place that are alive then: a
region traced there later runs as built. ``held`` counts the bytes of the
copies, not the inputs that are kept alive.
"""

import gc
import time
import weakref
from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.fx
from torch.vm import (
    _candidate,
    _closed,
    _inplace,
    _peak,
    _pipeline,
    _proof,
    _trial_report,
)
from torch.vm._candidate import TrialRefused
from torch.vm._proof import Variant, Wrote


# How long a settle waits for the calls of compiled functions that are in
# flight on other threads.
DOOR_LIMIT = 30.0


class Trial:
    """A trial of one place (see the module). ``where``: the place.
    ``right``: the candidate is right on every entry that was used, in
    every region of the place that kept one. ``refused``: why there is no
    trial, or None. ``rows``: per region of the place a dict (``variant``,
    ``entries`` kept, ``used``, ``dropped``, ``right``, ``exact`` /
    ``rtol`` / ``atol`` / ``tolerance`` (by dtype) / ``judge``,
    ``largest`` difference and ``by_tensor``, ``differs`` (where first),
    ``wrote`` (tensors of the program the candidate left changed),
    ``results`` and ``writes`` compared per entry, ``counts`` (version
    counters that move by another count), ``passes``, ``notes``,
    ``remembered``, ``seconds`` (where the settle's time went),
    ``candidate_time`` and ``present_time`` (median, min and max in
    microseconds, and how many runs)). ``kept``: a region runs the
    candidate. ``held()``: the bytes the trial holds in copies, by device.
    ``str(trial)`` is the report, one screen; its lines that begin with
    "~" are timings of the machine."""

    def __init__(
        self,
        program: Any,
        where: str,
        benches: list[Any],
        pipe: Any,
        key: Any,
        entries: int,
        rounds: int,
        how: dict[str, Any],
    ) -> None:
        from torch._rust_inductor.bench import Keeping

        self.where = where
        self._program = program
        self._pipe = pipe
        self._key = key
        self._rounds = rounds
        self._exact = how["exact"]
        self._rtol, self._atol = how["rtol"], how["atol"]
        self._judge = how["judge"]
        self._fresh = how["fresh"]
        self._copy = how["copy"]
        self._variants = []
        for k, (record, b) in enumerate(benches):
            v = Variant(b, k + 1)
            v.record, v.judge = record, self._judge
            v.sums = _inplace.constant_sums(b)
            self._variants.append(v)
        self._keeping: Any = Keeping(entries, self._copy)
        self._state = "armed"
        self._waits = _trial_report.NO_ENTRY
        self._refused: str | None = None
        self._kept = False
        self._held: dict[str, int] = {}
        self._entry_ns = 0.0
        self._seconds = 0.0
        self._door_waits: list[int] = []
        self._peak: Any = None
        for _, b in benches:
            b.keeping = weakref.ref(self._keeping)

    # What a trial is asked.

    @property
    def refused(self) -> str | None:
        self._settle()
        return self._refused

    @property
    def right(self) -> bool:
        self._settle()
        tried = [v for v in self._variants if v.form is not None]
        return (
            self._state == "settled"
            and self._refused is None
            and bool(tried)
            and all(v.right for v in tried)
            and not any(v.refused for v in self._variants)
        )

    @property
    def rows(self) -> list[dict[str, Any]]:
        self._settle()
        return [v.row() for v in self._variants]

    @property
    def kept(self) -> bool:
        """Whether a region runs the candidate: ``keep`` put it into the
        regions of the place that were alive then, and one that the place
        dropped since (its weights are other tensors, of another dtype, or
        no longer require grad: the place is traced again and runs as it
        is built) runs it no more."""
        return self._kept and any(
            v.form is not None and v.record.state == "region" for v in self._variants
        )

    def held(self) -> dict[str, int]:
        """The bytes of the COPIES the trial holds now, by device: its
        entries' while it is armed, nothing once it is settled. The inputs
        an armed trial keeps alive as the program's own tensors (up to
        ``entries`` calls' worth) are not counted: they are the program's
        memory, held longer."""
        return self._keeping.held() if self._keeping is not None else {}

    def drop(self) -> None:
        """Ends a trial that is armed: the region keeps no entry more, and
        those kept are released."""
        if self._state == "armed":
            self._release()
            self._state = "dropped"
            self._refused = "the trial was dropped"

    def keep(self) -> None:
        """From its next entry each region of the place that the trial
        tried runs the candidate: the regions alive now. A region the
        place makes later (traced again for other weights, another dtype,
        another shape) runs as it is built; ``kept`` and
        ``torch.vm.explain`` say which run it. Raises ``TrialRefused``
        unless ``right``."""
        if not self._settle():
            raise TrialRefused(self._waits)
        if self._refused is not None:
            raise TrialRefused(self._refused)
        if not self.right:
            first = next(v for v in self._variants if v.refused or not v.right)
            why = first.refused or first.differs or "nothing was compared"
            raise TrialRefused(
                f"the candidate is not right on the kept entries ({why}): it is not kept"
            )
        if self._kept:
            return
        for v in self._variants:
            if v.form is not None:
                for version in v.report.versions:
                    version.hits = 0
                    version.misses.clear()
                v.bench.kept.append((self, v.bench.form))
                v.bench.put(v.form)
        self._program.pipeline.step_begins.extend(self._pipe.step_begins)
        self._program.trials.append(self)
        self._kept = True

    def revert(self) -> None:
        """Each region that runs the trial's candidate runs again what it
        ran before ``keep``: the same object. The runs the candidate made
        are a row of that region in ``torch.vm.explain``."""
        if not self._kept:
            raise TrialRefused("nothing to revert: the trial's candidate is not kept")
        tried = [v for v in self._variants if v.form is not None]
        if any(v.bench.kept[-1][0] is not self for v in tried):
            raise TrialRefused(
                "another trial was kept on this region after this one: revert that first"
            )
        reports = self._program.pipeline.reports.values()
        for v in tried:
            _, before = v.bench.kept.pop()
            v.bench.put(before)
            ran = sum(version.hits for version in v.report.versions)
            versions = getattr(before.call, "versions", None)
            own = next((r for r in reports if r.versions is versions), None)
            if own is not None:
                own.trial_runs += ran
        begins = self._program.pipeline.step_begins
        for begin in self._pipe.step_begins:
            begins.remove(begin)
        self._program.trials.remove(self)
        self._kept = False

    # The settling.

    def _release(self) -> None:
        keeping, self._keeping = self._keeping, None
        for v in self._variants:
            v.bench.keeping = None
        if keeping is not None:
            del keeping.entries[:]

    def _settle(self) -> bool:
        """Makes, proves and times the candidate on the entries kept so
        far, once; False while the trial is armed and cannot settle now
        (``_waits`` says why)."""
        if self._state != "armed":
            return True
        keeping = self._keeping
        entries = [e for e in keeping.entries if e.ran]
        if keeping.refused is None and not entries:
            self._waits = _trial_report.NO_ENTRY
            return False
        ri = torch._rust_inductor
        if keeping.refused is not None:
            self._state = "settled"
            self._held = keeping.held()
            self._refused = keeping.refused
            self._release()
            return True
        # Asked where it cannot settle, the trial stays armed.
        rust = ri._rust()
        words = {e.bench.word for e in entries}
        if ri.running.pipeline is not None:
            self._waits = "the trial is asked inside a call of a compiled function, and it settles between calls: ask where the function is called; the trial stays armed"
            return False
        if rust._not_neutral() is not None or rust._ambient_word() not in words:
            self._waits = _trial_report.OTHER_STATE
            return False
        # THE DOOR IS MADE HERE AND SHUT INSIDE THE TRY, whose finally opens
        # it: whatever is raised from the step that shuts it on (an
        # interrupt while it waits, an exception of a judge, a pass or a
        # kernel, a SystemExit), no call of another thread stays behind it.
        door = _closed.Door()
        began = time.perf_counter()
        collecting = False

        def end() -> None:
            # In this order: the program's memory, the door, the collector,
            # the trial's memory.
            for v in self._variants:
                if v.ground is not None:
                    v.ground.put_back()
            _closed.open(door)
            if collecting:
                gc.enable()
            self._door_waits = list(door.waits)
            if self._state == "settled":
                if self._peak is not None:
                    self._peak.end()
                self._release()
                for v in self._variants:
                    v.let_go()
                self._seconds = time.perf_counter() - began

        try:
            why = _closed.shut(door, torch.vm._running, DOOR_LIMIT)
            if why is not None:
                self._waits = f"{why}; the trial stays armed"
                return False
            self._state = "settled"
            self._held = keeping.held()
            self._entry_ns = keeping.ns / len(keeping.entries)
            # The trial's graph work runs with modes of its own on this
            # thread: as at a trace's close, the collector is not started
            # from it and the hooks a program registered for every module
            # are set aside.
            collecting = gc.isenabled()
            gc.disable()
            devices = sorted(
                {
                    x.device
                    for e in entries
                    for x in (*e.inputs, *e.bench.consts)
                    if isinstance(x, torch.Tensor) and x.is_cuda
                },
                key=str,
            )
            self._peak = _peak.Peak(
                devices, lambda: [t for v in self._variants for t in v.own()]
            )
            generators = _proof.generators(entries)
            with ri._OwnModules():
                for v in self._variants:
                    mine = [e for e in entries if e.bench is v.bench]
                    v.kept = len(mine)
                    v.peak = self._peak
                    if mine:
                        try:
                            self._try(v, mine, door)
                        except Wrote as e:
                            self._refused = f"the region's recorded operators wrote {e}, which its record does not say they write: the trial stopped, and {self._left(v) or 'the tensor is what it was (its version counter was set back)'}"
            drew = _proof.generators(None, generators)
            if drew is not None and self._refused is None:
                self._refused = drew
        except BaseException as e:
            if self._state == "armed":
                self._waits = f"the ask was ended by {type(e).__name__} while the trial waited for the calls of compiled functions on other threads to return: nothing of the trial ran, and the trial stays armed"
            else:
                # (Not an error of a pass or of a replay, which are rows of
                # the report: what ends the thread's work, an interrupt; a
                # judge that returns what is no answer.)
                said = (str(e).splitlines() or [""])[0][:300]
                left = [self._left(v) for v in self._variants]
                left = [x for x in left if x]
                self._refused = f"the settle was ended by {type(e).__name__}{f' ({said})' if said else ''}: nothing of the trial counts, and {'; '.join(left) or 'nothing of the program is changed'}"
            raise
        finally:
            # (No call in front of the try: an interrupt is taken where a
            # call begins or returns, so one that is raised inside ``end``
            # is answered by ``end`` once more, whole; every step of it can
            # be made twice.)
            try:
                end()
            except BaseException:
                end()
                raise
        if all(v.form is None for v in self._variants) and self._refused is None:
            whys = [v.refused for v in self._variants if v.refused]
            self._refused = whys[0] if whys else "no region of the place kept an entry"
        return True

    def _left(self, v: Variant) -> str:
        """Behind a settle that was ended: what of the program is not what
        it was in front of it, from a comparison ('' for nothing)."""
        if v.ground is None:
            return ""
        try:
            v.ground.put_back()
            found = v.ground.compared()
        except Exception as e:
            return f"whether the program's tensors are what they were could not be compared ({type(e).__name__})"
        v.set_back = [name for name, same, moved in found if same and moved]
        v.wrote = [name for name, same, moved in found if not (same and moved)]
        if not v.wrote:
            return ""
        return f"CHANGED AND NOT PUT BACK: {', '.join(v.wrote)} (the program's own: the trial holds no copy of what it hands read only)"

    def _try(self, v: Variant, entries: list[Any], door: Any) -> None:
        from torch._rust_inductor import bench as _bench

        rust = torch._rust_inductor._rust()
        bench = v.bench
        clock = v.clock
        if rust._ambient_word() != bench.word:
            v.refused = "the thread is not in the state this region of the place is entered under (grad mode, autocast, default dtype, a mode), and the trial settled under another region's: make a new trial and ask it under this one's"
            return
        used = []
        stale = []
        for k, e in enumerate(entries):
            why = e.stale()
            if why is None:
                used.append((k + 1, e))
            else:
                stale.append(why)
                v.dropped.append(f"entry {k + 1}: {why}")
        if not used:
            # The way out is by what was written: an input can be copied.
            way_out = "; a trial needs the region's constants to stand still while it is armed"
            if stale[0].startswith("input"):
                way_out = (
                    "" if self._copy else "; copy=True copies every input at its entry"
                )
            v.refused = f"no kept entry is in the state the program had at it ({v.dropped[0]}){way_out}"
            return
        ground = _inplace.Ground(bench, used, v.sums, door)
        v.ground = ground
        changed = [name for name, same, _ in ground.compared() if same is False]
        if changed:
            v.refused = f"{changed[0]} was written while the trial was armed and no version counter moved (.data, numpy(), C code), so no entry is known to be in the state the program had at it: make a new trial"
            return
        relation = bench.overlap
        loose = set()
        if relation is not None and relation.needed:
            loose = {k for k, e in used if not relation.holds(e.dry(ground.scratch)[0])}
        first = used[0][1]
        present = bench.form
        try:
            ref = _bench.reference(bench)
            wanted = {}
            began = time.perf_counter()
            for k, e in used:
                try:
                    wanted[k] = _proof.once(ref, e, ground, prove=True, places=True)
                except Wrote:
                    raise
                except Exception as x:
                    v.refused = f"the recorded operators raised on entry {k} ({type(x).__name__}: {x})"
                    return
            clock["the recorded operators' runs"] = time.perf_counter() - began
            v.wanted = wanted
            v.peak.look()
            seen = wanted[used[0][0]]
            made, v.remembered = _candidate.lowered(
                bench, self._pipe, self._key, self._fresh, first, seen, ground, clock
            )
            v.form, v.report, v.taken_over = made.form, made.report, made.taken_over
            moved = [(k, o.rekeyed) for k, o in wanted.items() if o.rekeyed]
            if moved and v.taken_over and not bench.lowered:
                k, places = moved[0]
                v.refused = f"the candidate takes the region's execution over, and the region's recorded operators leave {first.name(places[0])} with other sizes or strides than it came with (entry {k}): only the log's own calls leave in a call's tensors what the run left"
                v.form = None
                return
        except _bench.Refused as x:
            v.refused = str(x)
            v.form = None
            return
        bound = [f for f in (v.form, present) if f.bound is not None]
        if bound and first.shared:
            # In place: what a replay cannot put back.
            for k, o in wanted.items():
                stuck = [p for p in o.rekeyed if first.specs[p].group in first.shared]
                if stuck:
                    v.refused = f"the region's recorded operators leave {first.name(stuck[0])}, which shares its storage with a constant the region writes, with other sizes or strides than it came with (entry {k}), and a replay in the program's own memory cannot put that back: hand the function a tensor of its own there"
                    v.form = None
                    return
        if len(bound) < 2 and loose:
            # A form that is handed the constants runs such an entry on copies.
            for k in sorted(loose):
                v.dropped.append(
                    f"entry {k}: its tensors over copies do not stand in memory as the region is entered (an input shares memory with a constant, or is a tensor its trace also read by identity), and only forms bound to the region's constants (vm.lower_to(gm, bind=)) replay such an entry in place: hand the function a tensor of its own (x.clone())"
                )
            used = [(k, e) for k, e in used if k not in loose]
            if not used:
                v.refused = f"no kept entry can be run on copies ({v.dropped[-1]})"
                v.form = None
                return
        v.used = len(used)
        v.rtol, v.atol, v.by_dtype, v.why_rtol = _proof.tolerance_of(
            v.report, self._pipe, self._exact, self._rtol, self._atol
        )
        kept = None
        if hasattr(present.call, "versions"):
            kept = [(x, x.hits, dict(x.misses)) for x in present.call.versions]
        found: list[tuple[str, bool | None, bool]] = []
        try:
            began = time.perf_counter()
            _proof.prove(v, present, used, wanted, ground, False)
            clock["the present form's proof"] = time.perf_counter() - began
            v.peak.look()
            if v.present == "not run":
                # (It may have written what it was handed: set back, or the
                # candidate's first replay would answer for it.)
                found = ground.compared()
                theirs = [name for name, same, moved in found if not (same and moved)]
                if theirs:
                    v.wrote = theirs
                    v.refused = f"what the region runs now changed {_trial_report.listed(theirs)} on a replay of the trial's, which the region's record does not write, and it is not put back (the trial holds no copy of what it hands read only): no candidate is compared"
                    v.form = None
                    return
            began = time.perf_counter()
            v.right = _proof.prove(v, v.form, used, wanted, ground, True)
            found = ground.compared()
            clock["the candidate's proof"] = time.perf_counter() - began
            v.peak.look()
            if v.right and not found:
                began = time.perf_counter()
                forms = [("present", present)] if v.present != "not run" else []
                forms.append(("candidate", v.form))
                for which, _ in forms:
                    v.times[which] = []
                for r in range(self._rounds + 1):
                    for k, e in used:
                        order = forms if (r + k) % 2 else forms[::-1]
                        for which, form in order:
                            ns = _proof.once(form, e, ground, prove=False)
                            if r:
                                v.times[which].append(ns)
                found = ground.compared()
                clock["the timed rounds"] = time.perf_counter() - began
                v.peak.look()
        except Wrote:
            # Stopped at this replay. What the trial copied is where it was
            # (scratch, or put back in place); of what it hands read only
            # it holds no copy: EVERY such tensor is compared and named.
            found = ground.compared()
        finally:
            if kept is not None:
                for x, hits, misses in kept:
                    x.hits = hits
                    x.misses.clear()
                    x.misses.update(misses)
            clock["copies in and out of the program's memory"] = ground.seconds[
                "in place"
            ]
            clock["sums of what is handed read only"] = ground.seconds["sums"]
        if found:
            v.right = False
            v.times.clear()
            v.set_back, v.wrote, v.differs = _trial_report.written(found)

    def _explain(self) -> list[str]:
        """For ``torch.vm.explain``: the regions that run this trial's
        candidate, and those that took it and were dropped since."""
        lines = []
        for v in self._variants:
            if v.form is None:
                continue
            which = f"  {self.where} (region {v.number} of {len(self._variants)})"
            if v.record.state != "region":
                lines.append(
                    f"{which}: took a kept trial [{v.form.label}] and was dropped since ({v.record.why}): a region the place makes now runs as it is built"
                )
                continue
            how = _trial_report.how_right(v)
            before = next(form for t, form in v.bench.kept if t is self)
            lines.append(
                f"{which}: runs a kept trial: [{v.form.label}], right on {v.used} entries ({how}); before it: [{before.label}]"
            )
            text = _pipeline.explain({v.report.name: v.report})
            lines.extend(f"    {line}" for line in text.splitlines()[1:])
        mine = {id(v.bench) for v in self._variants}
        later = [
            t
            for t in torch._rust_inductor.traces
            if t.name == self.where and t.state == "region" and t.bench is not None
        ]
        later = [
            t for t in later if t.bench() is not None and id(t.bench()) not in mine
        ]
        if lines and later:
            lines.append(
                f"  {self.where}: {len(later)} more region(s) of the place, made since the trial was, run as they are built: keep() is of the regions alive then"
            )
        return lines

    def __str__(self) -> str:
        return _trial_report.text(self)


def trial(
    program: Any,
    row: dict[str, Any],
    passes: Iterable[Any],
    kernels: Callable | None,
    entries: int,
    rounds: int,
    how: dict[str, Any],
) -> Trial:
    """``torch.vm.trial`` for a program and a row of its report
    (torch/vm/__init__.py has the words): arms the place's live regions.
    ``how``: exact, rtol, atol, judge, copy, fresh."""
    if not 1 <= entries <= 64:
        raise ValueError(f"entries is 1 to 64, not {entries}")
    if rounds < 1:
        raise ValueError(f"rounds is at least 1, not {rounds}")
    for name in ("rtol", "atol"):
        if how[name] is not None and not how[name] >= 0:
            raise ValueError(f"{name} is not negative, not {how[name]}")
    if how["judge"] is not None:
        if not callable(how["judge"]):
            raise ValueError("judge is a callable of (reference, candidate, entry)")
        if how["rtol"] is not None or how["atol"] is not None or how["exact"]:
            raise ValueError(
                "a judge decides the elements: rtol, atol and exact=True are not given with one"
            )
    name, benches = _candidate.benches(program, row)
    pipe, key = _candidate.blocks(program, passes, kernels)
    for _, b in benches:
        why = b.refusal()
        if why is not None:
            raise TrialRefused(why)
        if b.keeping is not None and b.keeping() is not None:
            raise TrialRefused(
                "another trial is keeping entries of this region: ask it (print it), or drop it, first"
            )
    return Trial(program, name, benches, pipe, key, entries, rounds, how)
