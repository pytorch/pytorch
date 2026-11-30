"""The trace of a place: its region made from an ORDINARY run of its body.

The executor (exec/region.rs ``trace_log``) calls ``begin`` before the body
runs, runs the body itself under a window of the operator log (exec/oplog.rs:
no mode is on, nothing of the program is patched or stood in for, and no
frame of this file is on the stack), and calls ``end`` when the body is
over. ``end`` builds the graph AFTERWARDS from the log (build.py) and makes
the region of it, or says why the place has none. Whatever it says, the run
stands: nothing here runs the body again, takes back what it wrote or raises
into it.

What ``begin`` reads, off the arguments as the call hands them over: what
the region will check of a later call's arguments (``_plan`` with floats as
values to compare, ``_inputs``), and what was there before the run (the
containers among the arguments and what they hold). What it holds of the
program's is counted by the engine until the trace's gate (exec/foreign.rs).

WHICH ARGUMENT AN OUTPUT IS. ``begin`` is given the executor's word on it:
``unused``, the arguments no instruction of the body takes, and ``same``, by
output, the argument that the output IS (the body hands the value on
untouched: exec/run.rs, exec/spans.rs). An argument of ``unused`` reaches
what the body hands on in the outputs of ``same`` alone: nothing took it, so
it is in no container the body builds and in no store it makes. A region
therefore names an argument for what it hands on in two cases and no other:
the executor says the output is that argument; or the object is the object
of an argument the body READS (``_Open.read``), whose value or identity the
entry checks on every call, so that naming it hands on what the body's own
way to the object hands on (``_template``). The word decides the name and
nothing else: an output it names was there before the run like any argument
that is handed on, and ``_held``, ``_shared_container``, the plan of the
writes and ``_one_object`` are given it as they are given every output.

What ``end`` is given: the body's outputs (None: the run did not come to the
end its trace is for, ``left`` says how), the log as plain data (None where
no graph can come of it), ``why`` / ``later``: the reason the trace was
abandoned on the way (exec/trace_switch.rs) and whether its place is left
open, and ``wrote``: a row of the rule table said the run writes an operand
or draws, and ``floats``: the executor's table of the body's floats (None
where no graph can come of the log). It returns (func, outputs, objects,
checks, reads, quick checks, keys, writes), or None.

FLOATS. There are no stand-ins. A float argument is a value the region
compares at its entry, and a float an operator was handed is a constant of
the graph (``Built.floats``), as an int is, UNLESS the executor's table of
the body's floats (exec/floats.rs, floats.py) shows that the body did
nothing with the argument but arithmetic on numbers and handing the results
to operators: the entry then checks that the argument is a float, does that
arithmetic again on the call's value and hands the results to the graph as
scalar inputs (``_End.graph``, ``Floats.at_entry``).

THE STEPS. ``begin``: the allow-list, the neutral thread, the word,
``_plan`` / ``_inputs`` / ``_span_checks``, ``given``, ``pinned`` / ``old`` /
``placed`` / ``roots``, autocast, ``before``. ``_End.settle``:
``_region_settled``, ``written.record``, the change of a container it was
given, the length of the executor's word on the outputs, ``_held``,
``_shared_container``, the outputs' names (that word, or ``_template``),
``written.plan``, ``_one_object``.
``_End.graph``: the reads, the graph built from the log, dead code, unread
inputs, the count of operators. ``_End.region`` calls ``_region_of_graph``
in ``__init__.py`` (constants, where the results were, ``_overlap``,
``_compile``, the reads' pins, ``forget``, ``_lost`` and ``unreachable``,
the thread's state, the place's row, ``func``).
"""

from __future__ import annotations

import contextvars
import gc
import operator
import os
import re
from typing import Any

import torch
import torch._rust_inductor as _t
import torch.fx
from torch.vm import _writes

from . import build as _build, floats as _floats, stays as _stays


class _Open:
    """What ``begin`` read of a place's arguments, for ``end``."""

    def __init__(self, name: str, args: tuple[Any, ...], span: bool, asked: bool):
        self.name = name
        self.args = args
        # ``args`` with NULL for those the body does not read: the arguments
        # that an object the body hands on may be named as (``_template``).
        self.read: tuple[Any, ...] = args
        # By output: the argument the executor says it is, or None.
        self.same: list[int | None] = []
        self.span = span
        self.asked = asked
        self.types: list[Any] | None = None
        self.word: Any = None
        self.checks: list[tuple[Any, ...]] = []
        self.own_checks: list[Any] = []
        self.plan: list[Any] = []
        self.example: list[Any] = []
        # The args as the call found them (a list among them: a copy).
        self.given: tuple[Any, ...] = ()
        self.pinned: set[int] = set()
        # What was there before the run, by id: the lists, dicts and sets
        # the arguments reach (``begin``: a bounded walk; one inside an
        # argument read as a tree with its path), and what ``_held`` adds
        # when the body is over: every list, dict, set, iterator and
        # dataclass instance the run hands on that it did not make. A region
        # hands on the very object and builds nothing of it anew: the walks
        # that look for a container built twice pass over it, and a store
        # into it is a store the region makes again (``_writes``).
        self.old: dict[int, Any] = {}
        self.placed: Any = None
        self.unplaced: Any = None
        self.roots: list[Any] = []
        # The containers among the args with what they held.
        self.before: dict[int, Any] = {}
        self.autocast: Any = None


# While a body runs under its window: what ``build`` needs of each call that
# is no operator, by the number its record has. Per thread: a thread has a
# context of its own, and a body's run and its ``end`` are one call.
_calls: contextvars.ContextVar[list[Any] | None] = contextvars.ContextVar(
    "torch_vm_merged_calls", default=None
)


def merged(fn, args, kwargs):
    """A call that a cfg pass merged into a region to be run as it is
    (``torch.vm.Cfg.merge_across``), made by a body that runs under a window
    (the executor makes it through ``_opaque_call``). The call is made with
    the window paused: what it runs is none of the graph's operators, and
    the log gets ONE record of it (exec/oplog.rs ``call``) with the tensors
    it was handed and returned. ``build`` makes the node of that record,
    which calls ``fn`` again on every run of the region, under the autocast
    keys of this call. Where a node cannot be handed what the call was
    handed, or what the call returns is more than tensors (``build.shape``),
    the window is given up: the run stands and the place has no region."""
    rust = _t._rust()
    rows = _calls.get()
    if rows is None:
        return fn(*args, **kwargs)
    held = "it holds a call that a pass merged into it to be run as it is, and the call"
    handed: list[torch.Tensor] = []
    try:
        given = _build.shape(args, handed)
        named = {k: _build.shape(v, handed) for k, v in kwargs.items()}
    except _build.Unshaped as e:
        rust._oplog_abandon(f"{held} is handed {e}")
        return fn(*args, **kwargs)
    autocast = _t.autocast_on()
    out = rust._oplog_paused(fn, *args, **kwargs)
    returned: list[torch.Tensor] = []
    try:
        result = _build.shape(out, returned, result=True)
    except _build.Unshaped as e:
        rust._oplog_abandon(f"{held} returns {e}")
        return out
    rows.append((_t._effect(fn, autocast), given, named, result))
    rust._oplog_call(len(rows) - 1, handed, returned)
    return out


def _no_region(name: str, state: str, why: str) -> None:
    if state == "refused":
        _t.stats["refused"] += 1
    _t._traced(name, state, why)
    if _t.DEBUG:
        print(f"region {name}: {state}: {why}")


def begin(
    name: str,
    args: tuple[Any, ...],
    unused: list[int],
    same: list[int | None],
    span: bool,
    types: list[Any] | None,
    asked: bool,
) -> _Open | None:
    """Before the body runs. None: the place is not traced (its row says
    why), and the executor runs its code as usual."""
    allow = os.environ.get("TORCH_RUST_REGION_ALLOW")
    if allow is not None and not re.search(allow, name):
        return None
    rust = _t._rust()
    not_neutral = rust._not_neutral()
    if not_neutral is not None:
        _no_region(name, "refused", not_neutral)
        return None
    o = _Open(name, args, span, asked)
    o.types = types
    o.word = rust._ambient_word()
    try:
        o.checks, o.plan = _t._plan(args, set(unused), span)
        example = _t._inputs(args, o.plan)
        o.own_checks = _t._span_checks(o.checks) if span else []
    except _t._Refused as e:
        _no_region(name, "refused", str(e))
        return None
    if example is None:
        raise AssertionError(f"region {name}: the inputs don't match their own trace")
    o.example = example
    # An argument the body does not read gains no check, and nothing the
    # body hands on is found among the arguments as its object: nothing the
    # body builds or stores can hold what no instruction took. (`return y,
    # (u, state)`: the display takes `state`, which is therefore read, and
    # checked.) Where the body hands such an argument on untouched, ``same``
    # says so.
    o.read = tuple(_t.NULL if i in unused else a for i, a in enumerate(args))
    o.same = same
    o.given = tuple(list(a) if type(a) is list else a for a in args)
    # Counted by the engine until the trace's gate (exec/foreign.rs): an
    # object the body lets go of that this holds dies there.
    keep = rust._region_keep
    keep((args, o.given, o.checks, o.plan, example))
    o.pinned = {c[1] for c in o.checks if c[0] == "is"}
    unpinned = _t._old_containers([a for i, a in enumerate(args) if i not in o.pinned])
    o.old = {
        k: k not in unpinned for k in _t._old_containers([args[i] for i in o.pinned])
    }
    o.old.update(dict.fromkeys(unpinned, False))
    o.old.update(_t._paths(args, o.plan))
    o.placed, o.unplaced = _t._places(args, o.plan)
    o.roots = [*args, *(i for a in args if isinstance(a, (tuple, list)) for i in a)]
    o.before = _t._contents(args)
    keep((o.old, unpinned, o.roots, o.placed, o.before))
    o.autocast = _t.autocast_on()
    _calls.set([])
    return o


def _tensors_of(values, found: list[dict[str, Any]]) -> None:
    for v in values:
        if v[0] == "tensor":
            found.append(v[1])
        elif v[0] == "list":
            _tensors_of(v[1], found)


def _live(log, example) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """The tensors a log's records name that are alive (each once), and of
    those the ones an operator was handed that no earlier record returned
    and that are no input: what a graph can only have as constants. The
    records are left WITHOUT their tensors: from here on the log's data
    keeps nothing of the program's alive."""
    ident = _t._rust()._oplog_id
    known = {ident(t) for t in example}
    alive: dict[int, torch.Tensor] = {}
    handed: dict[int, torch.Tensor] = {}
    for op in log["ops"]:
        args: list[dict[str, Any]] = []
        outs: list[dict[str, Any]] = []
        _tensors_of(op["args"], args)
        _tensors_of(op["outs"], outs)
        for t in args:
            obj = t["obj"]
            if obj is not None:
                alive.setdefault(t["id"], obj)
                if t["id"] not in known:
                    handed.setdefault(t["id"], obj)
            t["obj"] = None
        for t in outs:
            obj = t["obj"]
            if obj is not None:
                alive.setdefault(t["id"], obj)
            known.add(t["id"])
            t["obj"] = None
    return list(alive.values()), list(handed.values())


def _more(n: torch.fx.Node) -> int:
    """How many operators more than one a node stands for where a place's
    minimum is counted: a ``_foreach_*`` operator runs one kernel per tensor
    of the list it is handed (an optimizer's step over every parameter is
    three such nodes)."""
    packet = getattr(n.target, "overloadpacket", None)
    if getattr(packet, "__name__", "").startswith("_foreach_") and n.args:
        handed = n.args[0]
        return len(handed) - 1 if isinstance(handed, (list, tuple)) and handed else 0
    return 0


class _End:
    """One ``end``: its steps in order, each None or the reason the place
    has no region."""

    def __init__(
        self, o: _Open, outs: tuple[Any, ...], log, wrote: bool, calls, table
    ) -> None:
        self.o = o
        self.outs = outs
        self.log = log
        # The body's floats by where each came from (floats.py).
        self.floats = _floats.Floats(table if table is not None else ([], []))
        # See ``merged``.
        self.calls = calls
        # A row of the rule table said the run writes an operand or draws.
        self.wrote = wrote
        # The calls of torch.tensor on Python numbers the run made: their
        # records in the log and a copy of their data (exec/built.rs).
        self.fills = _t._rust()._built_fills()
        self.written = _writes.Written()
        self.held: list[Any] = []
        # See ``_one_object``.
        self.one: list[tuple[int, int]] = []
        self.rebuilt: list[Any] = []
        self.outputs: list[Any] = []
        self.objects: list[Any] = []
        self.tensor_outs: list[Any] = []
        self.handed: list[torch.Tensor] = []
        self.reads: Any = None
        self.gm: Any = None
        self.repeatable = False
        self.unread: list[int] = []
        self.n_ops = 0
        # What a place's minimum counts: see ``_more``.
        self.kernels = 0

    def made(self, x) -> bool:
        # What a region builds anew, or what dies with the run.
        kind = isinstance(x, (list, dict, set)) or _t._init_fields(x)
        return bool(kind) and _t._rust()._region_made(x)

    def describe(self, x):
        o = self.o
        return _t._template(x, o.read, self.tensor_outs, self.objects, o.old)

    def filled(self, first: int, end: int, numbers) -> torch.Tensor | None:
        """A tensor of the tracer's own that equals what a call of
        ``torch.tensor`` on Python numbers made (exec/built.rs: ``numbers``
        is a copy of its data, and the records ``first`` to ``end`` of the
        log are the call's): made of the copy with the dtype and on the
        device the log read of the call's tensor. None where the records
        are not one such call's, or no tensor can be made."""
        t = _build.fill_facts(self.log["ops"][first:end], self.log["word"])
        if t is None:
            return None
        try:
            return torch.tensor(numbers, dtype=t["dtype"], device=t["device"])
        except Exception:
            return None

    def settle(self) -> str | None:
        """The body is over and its run stands: what it read is compared
        with what is there, its writes are taken, and what it hands on is
        described."""
        o, rust, written = self.o, _t._rust(), self.written
        alive, self.handed = _live(self.log, o.example)
        # The trace's own tensors: its inputs, whether or not an operator
        # took them, and what its operators were handed and returned.
        rust._region_settled([*o.example, *alive])
        del alive
        written.record(rust._region_writes())
        for x, items in o.before.values():
            if id(x) not in written.targets and _t._contents([x])[id(x)][1] != items:
                return f"it changes a {type(x).__name__} it was given"
        if len(o.same) != len(self.outs):
            return (
                "the executor's word on its outputs is not for the outputs of this run"
            )
        # The executor's word decides how an output is NAMED and nothing
        # else. An output it says is an argument is, like every other, among
        # what ``_held`` judges (by all the arguments: it is one of them) and
        # enters into ``old``: it was there before the run, and what follows
        # must not take it for something the region builds anew.
        try:
            stored = [
                v
                for _, target, vs in written.recorded
                if not self.made(target)
                for v in vs
            ]
            # ``self.held``: what the region hands back as the object it is,
            # of which ``_region_of_graph`` asks whether the entry finds it
            # again. An output the executor names is the call's own argument,
            # whole, on every run: what it holds is judged and entered into
            # ``old`` like the rest, and the region holds none of it.
            mine = [x for x, i in zip(self.outs, o.same) if i is None]
            named = [x for x, i in zip(self.outs, o.same) if i is not None]
            was = (o.old, o.roots, o.args, o.pinned, self.rebuilt)
            self.held = _t._held([*mine, *stored], *was, o.unplaced)
            _t._held(named, *was)
            # (Inside the ``try``: the walk asks an iterator the run made
            # what it is over, and that can refuse.)
            if _t._shared_container(self.outs, o.old):
                return "its outputs share a container"
        except _t._Refused as e:
            return str(e)
        try:
            # (NULL: no object, as before.)
            self.outputs = [
                self.describe(x) if i is None or x is _t.NULL else ("arg", i)
                for x, i in zip(self.outs, o.same)
            ]
            written.plan(
                self.outs,
                o.read,
                o.old,
                self.objects,
                self.describe,
                _t._shared_container,
                self.made,
            )
        except (_t._Refused, _writes.Unrepeatable) as e:
            return str(e)
        # Asked of every output that names an argument, by the executor's
        # word too, and against every argument, read or not: as before the
        # word was heard.
        self.one = _t._one_object(o.args, (self.outputs, written.templates))
        return None

    def graph(self) -> str | None:
        """The reads, and the graph built from the log."""
        o, rust = self.o, _t._rust()
        _t.stats["traced"] += 1
        reads, unchecked = rust._region_reads(_t._tree_holders(o.args, o.plan))
        if reads is None and unchecked is None:
            unchecked = "its reads were not recorded"
        if unchecked is not None:
            return unchecked
        self.reads = reads
        # A tensor no operator of the run returned is a constant of the
        # graph only where what the run read leads to it.
        led = [t for t in self.handed if reads.knows(t, o.roots)]
        self.handed = []
        floats = self.floats
        floats.shown(self.log)
        floats.settle()
        fills = [(a, b, self.filled(a, b, numbers)) for a, b, numbers in self.fills]
        while True:
            built = _build.build(
                self.log,
                o.example,
                self.tensor_outs,
                led,
                calls=self.calls,
                scalars=floats.at,
                values=floats.values(),
                fills=fills,
            )
            if isinstance(built, _build.Refused):
                at = "" if built.at is None else f" at operator {built.at}"
                return f"the operator log of its run is no graph{at}: {built.reason} ({built.detail})"
            gm = _build.normalize(built)
            if not built.lost:
                break
            # A scalar input the normalized graph does not show where the
            # log has it is known by value, and the graph is built again
            # (each round takes at least one input away).
            floats.lost(built.lost)
        # The arguments the body only computed with: the entry reads each as
        # a float of whatever value (``_inputs``) where it compared a value.
        read = set(floats.arguments())
        if read:
            o.checks = [c for c in o.checks if not (c[0] == "value" and c[1] in read)]
            for i in read:
                o.plan[i] = ("float", None)
            o.own_checks = _t._span_checks(o.checks) if o.span else []
        # Whether the place's code may run in the region's stead when its
        # graph raises: not where the run wrote what outlives it or drew (a
        # write no schema declares is only in the rule table's rows), nor
        # where it made a call that is run as it is (it would be made twice).
        self.repeatable = not (
            self.wrote or built.writes_inputs or built.draws or built.calls
        )
        # (A call that writes to an argument its schema does not mark is not
        # dead when nothing reads its results: stays.UNDECLARED.)
        gm.graph.eliminate_dead_code(lambda n: n.is_impure() or _stays.unmarked(n))
        gm.recompile()
        read = {n.target for n in gm.graph.find_nodes(op="get_attr")}
        for k in [*gm._parameters, *gm._buffers]:
            if k not in read:
                delattr(gm, k)
        pairs = list(zip(gm.graph.find_nodes(op="placeholder"), o.example))
        used = {id(x) for n, x in pairs if n.users}
        self.unread = [i for i, (_, x) in enumerate(pairs) if id(x) not in used]
        ops = [n for n in gm.graph.nodes if n.op == "call_function"]
        if any(n.target in _t._SKIP_OPS for n in ops):
            return "it reads a tensor's value"
        self.n_ops = sum(1 for n in ops if n.target is not operator.getitem)
        self.kernels = self.n_ops + sum(_more(n) for n in ops)
        self.gm = gm
        return None

    def region(self):
        """The region of the graph, or None (the place's row is written):
        ``_region_of_graph`` in ``__init__.py``."""
        o = self.o
        # The floats among the arguments: compared by value at every entry.
        values = [
            f"arg {c[1]} (float) == {c[2]!r}"
            for c in o.checks
            if c[0] == "value" and type(c[2]) is float
        ]
        result = {
            "tensors": self.tensor_outs,
            "outputs": self.outputs,
            "one": self.one,
            "objects": self.objects,
            "values": values,
            "repeatable": self.repeatable,
            # The graph's scalar inputs from the float arguments of a call.
            "floats": self.floats.at_entry if self.floats.inputs else None,
        }
        return _t._region_of_graph(
            name=o.name,
            gm=self.gm,
            example=[*o.example, *self.floats.values()],
            n_tensors=len(o.example),
            args=o.args,
            plan=o.plan,
            types=o.types,
            reads=self.reads,
            result=result,
            written=self.written,
            handed_on=self.held,
            n_ops=self.n_ops,
            own_checks=o.own_checks,
            unread=self.unread,
            rebuilt=self.rebuilt,
            placed=o.placed,
            unplaced=o.unplaced,
            word=o.word,
            autocast=o.autocast,
            below_autocast=bool(o.autocast.raw_repr()),
            given=o.given,
            checks=o.checks,
        )


def end(
    o: _Open,
    outs: tuple[Any, ...] | None,
    log,
    why: str | None,
    later: bool,
    left: str | None,
    wrote: bool,
    floats=None,
):
    """Behind the body. See the module."""
    rust = _t._rust()
    name = o.name
    calls = _calls.get() or []
    _calls.set(None)
    if outs is None or why is not None or log is None:
        # No region comes of this run, and it stands as it is: the records
        # of its reads and writes are let go of as those of a run that
        # stands are (parked until the trace's gate).
        rust._region_settled([])
        rust._region_writes()
        if why is not None:
            _no_region(name, "not yet" if later else "refused", why)
        elif outs is None:
            _no_region(name, "gave up", left or "its run did not come to its end")
        else:
            _no_region(name, "refused", "its run has no operator log")
        return None
    # The tracer's own graph work (normalize, the passes, the compiler) runs
    # with modes of its own on this thread: the collector is not started
    # from it, so that no callback or finalizer of the program's that a
    # collection runs meets those modes. Put back to what it was on every
    # way out; a collection the program switched off stays off.
    collecting = gc.isenabled()
    gc.disable()
    try:
        return _made(o, outs, log, wrote, calls, floats)
    finally:
        if collecting:
            gc.enable()


def _made(o: _Open, outs: tuple[Any, ...], log, wrote: bool, calls, floats):
    name = o.name
    with _t._OwnModules():
        step = _End(o, outs, log, wrote, calls, floats)
        refused = step.settle() or step.graph()
        if refused is not None:
            _no_region(name, "refused", refused)
            return None
        if step.kernels < _t.MIN_OPS and not o.asked:
            n_ops = step.n_ops
            _t.stats["small"] += 1
            _t._traced(
                name, "too small", f"{n_ops} ops, fewer than {_t.MIN_OPS}", ops=n_ops
            )
            if _t.DEBUG:
                print(f"region {name}: {n_ops} ops, too small")
            return None
        return step.region()
