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
values to compare, ``_inputs``; each tensor's KEY among it, which the body
may change in place: ``_End.rekeyed``), and what was there before the run
(the containers among the arguments and what they hold). What it holds of the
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
``placed`` / ``roots``, autocast, ``before``, and the two things a close is
decided by: the block passes of the function whose call the trace is in
(``torch._rust_inductor.running``, the thread's) and the switch of what a
region runs. ``_End.settle``:
``_region_settled``, ``written.record``, what a store taken for the run's
own went into (``_region_own``), the change of a container it was
given, the length of the executor's word on the outputs, ``_held``,
``_shared_container``, the outputs' names (that word, or ``_template``),
``written.plan``, ``_one_object``.
``_End.graph``: the reads, the graph built from the log, the inputs' keys
held against what its operators leave (``rekeyed``), its unread inputs and
the count of its calls; where a block pass is to be handed a graph, the
graph rebuilt from the log on stand-ins, with the calls of the program that
nothing reads (``_kept``).
``_End.region`` calls ``_region_of_graph``
in ``__init__.py`` (constants, where the results were, ``_overlap``,
``_compile``, the reads' pins, ``forget``, ``_lost`` and ``unreachable``,
the thread's state, the place's row, ``func``).

WHAT A REGION RUNS. The graph ``build`` makes of the log: the records in
their order, each the recorded overload on the recorded arguments that are
no tensors and on this call's tensors, under the thread's own grad mode and
autocast state (both are in the word a region is entered under). No record
is dropped, merged or taken apart: a call nobody reads the result of raises,
warns and draws as the program's does, and what a composite operator does on
the call's tensors is what its kernel does on them. Whether a trace is a
region is told from the log (``build``'s refusals, what it writes and draws)
and the executor's records. The graph that ``normalize`` rebuilds by calling
the logged operators again on stand-ins is made only for a list with block
passes, which are handed it with the calls nobody reads the result of
(``_kept``); a list whose passes all hand it back as given leaves the
region on its log, and one that takes the execution over runs what it
made. ``torch._rust._set_cfg_region_log(False)`` puts the rebuilt
graph in the log's place everywhere, to compare.

WHAT THE LOG'S GRAPH DOES NOT HOLD BY ITSELF. Each call of it is right for
the call's tensors; what the trace took for fixed AROUND a call (a size
Python read off a result, how many results there are) is right only where
the operator sizes its results by the keys of its arguments. A kernel that
reads an operand's memory for a size does not, and the log has no tag for
it where nothing is dispatched under the record. So wherever the log's
graph may run, ``build`` asks of every record whether its operator, in the
form it was called in, runs on stand-ins that have keys and no memory
(forms.py: once per form and process), and stops the trace at one that
does not as at an operator the log tags ``data_sized``.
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

from . import build as _build, floats as _floats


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
        # The key of each tensor of ``example`` before the body ran: what
        # the region's entry compares (``_plan``).
        self.keys: list[Any] = []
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
        # The block passes of the function whose call the trace began in
        # (``torch._rust_inductor.running``), and whether a region runs its
        # log (exec/region.rs ``_set_cfg_region_log``): both as they were
        # when the trace began. The close asks the trace, never the thread
        # or the process again.
        self.pipeline: Any = None
        self.on_log = True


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
    o.keys = [rust.TensorKey.of(t) for t in example]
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
    o.pipeline = _t.running.pipeline
    o.on_log = rust._cfg_region_log()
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


def _unread(gm: torch.fx.GraphModule, example) -> list[int]:
    """The inputs of ``gm``, by position, that nothing of its graph takes
    (one tensor given twice is its first placeholder)."""
    pairs = list(zip(gm.graph.find_nodes(op="placeholder"), example))
    used = {id(x) for n, x in pairs if n.users}
    return [i for i, (_, x) in enumerate(pairs) if id(x) not in used]


# The operators of which a call that nothing reads leaves a rebuilt graph:
# the two that the rebuilding itself puts there. Autograd calls ``detach``
# on every result it saves for a backward where the result is a stand-in,
# and a batch norm's kernel makes an ``empty`` tensor of no elements.
# Neither can raise by a value it is handed (``detach`` reads no element,
# ``empty`` is handed no tensor), and neither writes or draws.
UNREAD_GO = frozenset(
    {torch.ops.aten.detach.default, torch.ops.aten.empty.memory_format}
)


def _kept(n: torch.fx.Node, on_log: bool) -> bool:
    """Whether ``n`` stays in a rebuilt graph where nothing reads it. A
    CALL STAYS: the program made it, and whether it raises can follow from
    the values it is handed (an index out of range, an integer division by
    zero, a target that is no class), which a later call's need not be what
    the traced call's were. What goes: a call of an operator of UNREAD_GO,
    the taking of one result of a call that returned several, and a
    constant (not ``on_log``). Whatever is not named here stays."""
    if n.op == "get_attr":
        return on_log
    if n.op != "call_function":
        return True
    if n.target is operator.getitem:
        of = n.args[0]
        made = of.meta.get("val") if isinstance(of, torch.fx.Node) else None
        return not isinstance(made, (tuple, list))
    return n.target not in UNREAD_GO


def _trim(gm: torch.fx.GraphModule, on_log: bool) -> None:
    """Takes out of a graph that ``build.normalize`` rebuilt from a log,
    for the block passes, what nothing reads and ``_kept`` does not keep.
    ``on_log``: a constant stays, because the log's graph, whose inputs and
    constants the region has, is to run in this one's place."""
    gm.graph.eliminate_dead_code(lambda n: _kept(n, on_log))
    gm.recompile()
    read = {n.target for n in gm.graph.find_nodes(op="get_attr")}
    for k in [*gm._parameters, *gm._buffers]:
        if k not in read:
            delattr(gm, k)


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
        # The graph the pipeline is given, and its inputs that nothing of
        # it takes.
        self.gm: Any = None
        self.unread: list[int] = []
        # The graph of the log with its unread inputs, where the region
        # runs it (``graph``); None: the switch is off.
        self.logged: tuple[torch.fx.GraphModule, list[int]] | None = None
        self.repeatable = False
        # The log as ``build`` read it, where the region runs it: what a
        # trial of the region rebuilds a graph for its passes from
        # (bench.py). Its records hold no tensor (``_live``).
        self.built: Any = None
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
        rust._region_settled([*o.example, *alive], list(zip(o.example, o.keys)))
        del alive
        written.record(rust._region_writes())
        # A store that the optimizer took for one into an object the run
        # made and dropped (exec/dropped.rs) went into something that is
        # still there: asking marks the instructions, and this trace is no
        # region. Also where the region could build the object anew for its
        # result: an object that a call makes and hands back is for a pass
        # that carries stores, under which no store is taken at that guess
        # (the engine notes none: nothing is asked for here).
        outlived = [
            type(target).__name__
            for _, target, _ in written.recorded
            if rust._region_own(target)
        ]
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
        if outlived:
            return (
                f"it stores into a {outlived[0]} that was taken for an object its run "
                "makes and drops, and that was there before the run or outlives it: "
                "the store is no part of a region from now on"
            )
        return None

    def rekeyed(self, built, rebuilt: bool) -> str | None:
        """THE ENTRY COMPARES THE KEY AN INPUT HAD BEFORE THE BODY RAN
        (``_Open.keys``), so a run of the region must leave in the call's
        tensor what the traced body left in the trace's. It does where the
        operators the region runs made the change, and only those: held
        here, per input, against what the region will run.

        THE REGION RUNS ITS OPERATOR LOG (``rebuilt`` False), every record
        as the call the program made, on the call's own tensors (an
        ``out=`` is resized and written by the kernel itself), and no graph
        is asked. Only the log's operators changed the tensor where its
        LAST record says what is there now (``build``'s ``Built.ends``; the
        records in between are held to each other by ``build``): its sizes
        and strides, and whether it requires grad unless an operator wrote
        a tensor of its storage since. A record that does not say what its
        operator left (the operator writes the tensor and does not hand it
        back; a call that is no operator) is none to move a key by.

        A GRAPH REBUILT FROM THE LOG ON STAND-INS MAY RUN IN THE LOG'S
        PLACE (``rebuilt``: the switch is off, or a block pass is handed
        the graph and may take the execution over, or the graph is
        lowered): an input that is left with another key than it began
        with is no region. The nodes of that graph are what the kernels
        did on stand-ins, and a kernel may take another way there than on
        a tensor (the one of ``linalg.matrix_rank`` writes its ``out=``
        only where its operand is a plain tensor), on ANY of its tensors:
        nothing that is asked of the input whose key moved says that a run
        of the graph leaves in every tensor of the call what the run left.
        (A trace that moves no key has one key to be entered by, the
        begin's or the end's.) Nor is it one where the graph moved the key
        of an input's stand-in (``build.normalize``, ``Built.left``) and
        the run left the tensor's alone: that graph is not its run's.

        Both: the first record of an input must have found it as the trace
        began with it. Anything else changed the tensor by a way that is no
        operator of what runs (``requires_grad_``, an attribute of its
        own), or between the trace's start and the first operator that took
        it: no region. A tensor that is read from STATE and whose key an
        operator moved is no region either (below)."""
        o, key_of = self.o, _t._rust().TensorKey.of
        left: dict[int, Any] = {}
        if rebuilt:
            for t, facts, said in zip(o.example, built.inputs, built.left, strict=True):
                if facts is not None:
                    # (One tensor given twice is its first placeholder.)
                    left.setdefault(id(t), said)
        rows = zip(o.example, o.keys, built.inputs, built.ends, strict=True)
        for k, (t, began, facts, end) in enumerate(rows):
            if began is None:
                return f"input {k} has no key"
            if facts is not None:
                seen = (facts["sizes"], facts["strides"], facts["requires_grad"])
                if None in seen or began.moved(*seen) != began:
                    return f"input {k} was not as its trace began with it when the first operator took it, and no operator of its graph made the change"
            if not rebuilt:
                unsaid = False
                if end is None:
                    want = began
                else:
                    last, grad_held, unsaid = end
                    grad = last["requires_grad"] if grad_held else t.requires_grad
                    seen = (last["sizes"], last["strides"], grad)
                    if None in seen:
                        return f"input {k} is left with sizes, strides or requires_grad that its operator log does not say"
                    want = began.moved(*seen)
                if key_of(t) != want:
                    return f"input {k} is left with a class, sizes, strides, requires_grad or attributes of its own that the last operator of its log to take the tensor did not leave it with: something that is no operator of the region changed the tensor in place"
                if want != began and unsaid:
                    return f"its run moves the key of input {k} in place, and the last to take the tensor is an operator that writes it and does not hand it back, or a call that is no operator: its log does not say what that left"
                continue
            if key_of(t) != began:
                return f"its run leaves input {k} with another class, sizes, strides, requires_grad or attributes of its own than it began with, and a graph rebuilt from its operator log on stand-ins may run in the log's place: only the log's own calls leave in a call's tensors what the run left"
            said = left.get(id(t))
            if said is not None and began.moved(*said) != began:
                return f"the graph rebuilt from its operator log on stand-ins changes the sizes, strides or requires_grad of input {k} in place, and its run left the tensor as it came: the graph is not its run's"
        # A tensor the graph reads from state is compared as it is when the
        # trace is over (``Reads.constants``; one the body asked about also
        # as it was first asked: exec/reads.rs ``Keyed``, and a call that is
        # handed a tensor asks behind itself). That is the key the trace
        # first saw only where no operator moved it: the first operator
        # that took the tensor found what is there now.
        for k, (t, facts) in enumerate(
            zip(built.consts, built.const_facts, strict=True)
        ):
            now = key_of(t)
            seen = (facts["sizes"], facts["strides"], facts["requires_grad"])
            if now is not None and (None in seen or now.moved(*seen) != now):
                return f"a tensor it reads from outside its arguments (constant {k}) is left with other sizes, strides or requires_grad than the first operator that took it found: its entry would compare what the run left there"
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
        # WHAT THE REGION RUNS (the switch: exec/region.rs
        # ``_set_cfg_region_log``): the graph ``build`` makes of the log, one
        # call per record, the record's own overload on its own arguments
        # and this call's tensors, wherever no pass takes the execution
        # over. The log's records are the calls the run made; what
        # ``normalize`` rebuilds of them on stand-in tensors is what those
        # calls come to on tensors that are not the run's, and is made only
        # where a block pass is to be handed a graph.
        on_log, pipeline = o.on_log, o.pipeline
        rebuild = not (on_log and pipeline is not None and pipeline.as_traced)
        # Where the log's graph may run, its operators' forms are shown
        # (forms.py), under the thread's state: so only on a thread that is
        # as the trace found it. On any other no region comes of this trace
        # (``_region_of_graph``'s last question, which the executor asks
        # again where it takes a region).
        own = rust._not_neutral() is None and rust._ambient_word() == o.word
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
                shown=on_log and own,
            )
            if isinstance(built, _build.Refused):
                at = "" if built.at is None else f" at operator {built.at}"
                return f"the operator log of its run is no graph{at}: {built.reason} ({built.detail})"
            if not rebuild:
                break
            if built.pinned:
                return f"the graph rebuilt from its operator log on stand-ins copies what aten::pin_memory handed back as it was at operator {built.pinned[0]} (a tensor that is pinned already): the graph is not its run's"
            try:
                gm = _build.normalize(built)
            except Exception as e:
                # (Raised here it would end the trace with no row.)
                said = (str(e).splitlines() or [""])[0][:200]
                return f"the graph could not be rebuilt from its operator log on stand-ins ({type(e).__name__}: {said})"
            if not built.lost:
                break
            # A scalar input the normalized graph does not show where the
            # log has it is known by value, and the graph is built again
            # (each round takes at least one input away).
            floats.lost(built.lost)
        # The rebuilt graph's nodes are the calls the kernels made under
        # stand-ins that say what the log read of the run's tensors
        # (build.py ``normalize``). Held to where it shows: a result that
        # requires grad after the one run and not after the other is the
        # result of another graph (asked of the run's results as results.py
        # asks).
        grads = zip(self.tensor_outs, built.grads, strict=True) if rebuild else ()
        for k, (t, said) in enumerate(grads):
            if said is not None and said != t.requires_grad:
                mine, its = (
                    ("requires", "does not") if said else ("does not require", "does")
                )
                return f"the graph built from its operator log is not its run's: output {k} {mine} grad there, and the run's {its}"
        moved = self.rekeyed(built, rebuild)
        if moved is not None:
            return moved
        # The arguments the body only computed with: the entry reads each as
        # a float of whatever value (``_inputs``) where it compared a value.
        # (A span's own checks lose those and are not made anew: the one of
        # its tensors holds the keys they had before the body ran.)
        read = set(floats.arguments())
        if read:
            o.checks = [c for c in o.checks if not (c[0] == "value" and c[1] in read)]
            for i in read:
                o.plan[i] = ("float", None)
            o.own_checks = [
                c for c in o.own_checks if not (c[0] == "value" and c[1] in read)
            ]
        # Whether the place's code may run in the region's stead when its
        # graph raises: not where the run wrote what outlives it or drew (a
        # write no schema declares is only in the rule table's rows), nor
        # where it made a call that is run as it is (it would be made twice).
        self.repeatable = not (
            self.wrote or built.writes_inputs or built.draws or built.calls
        )
        if on_log:
            # NO RECORD IS DROPPED: one nothing reads still raises, warns
            # and draws as the program's call does.
            self.logged = (built.gm, _unread(built.gm, o.example))
            self.built = built
        if rebuild:
            _trim(gm, on_log)
            self.gm, self.unread = gm, _unread(gm, o.example)
        else:
            self.gm, self.unread = self.logged
        ops = [n for n in self.gm.graph.nodes if n.op == "call_function"]
        if any(n.target in _t._SKIP_OPS for n in ops):
            return "it reads a tensor's value"
        # What the place is counted by: the calls of its log where the
        # region runs it.
        if on_log:
            ops = [n for n in built.gm.graph.nodes if n.op == "call_function"]
        self.n_ops = sum(1 for n in ops if n.target is not operator.getitem)
        self.kernels = self.n_ops + sum(_more(n) for n in ops)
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
            "built": self.built,
            "wrote": self.wrote,
            # The graph's scalar inputs from the float arguments of a call.
            "floats": self.floats.at_entry if self.floats.inputs else None,
        }
        return _t._region_of_graph(
            name=o.name,
            gm=self.gm,
            logged=self.logged,
            pipeline=o.pipeline,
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
