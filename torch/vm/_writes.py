# mypy: allow-untyped-defs
"""The writes of a region's traced run, on the tracer's side.

While a region's body is traced, the executor records each write the run makes
to an object that outlives it (torch/_rust/src/exec/writes.rs): ``how(target,
*values)``, C code such as ``object.__setattr__`` or ``list.append``. This
module turns that record into what the region does again on every run: one
call per write, made in the run's order after the region's graph ran.

Given (by ``torch._rust_inductor.logtrace``)
  - the record of the recorder (``torch._rust._region_writes()``);
  - ``describe(value)``: the template by which a region makes ``value`` on a
    later run (a graph output, an argument, a constant, a container of
    those); it raises if there is none;
  - ``shared(values, old)``: whether a container the run made can be reached
    twice from ``values``;
  - ``args`` of the traced call, and ``old``: the containers that were there
    before the run, by id (those inside an argument with their path).

Guarantees
  - THE RULE: a region makes a recorded write again only where it FINDS THE
    TARGET AGAIN from what its entry checks, and a trace with a write whose
    target it cannot find again is no region (its code runs as written). No
    region leaves a recorded write out. ``plan`` and ``unreachable`` are the
    two halves of the decision, and every target is one of:
      1. made by the run (exec/made.rs saw the instruction that made it):
         no call. The region builds it as the run left it wherever it hands
         it on, and nothing else can see it;
      2. one of the region's arguments: the argument of the call;
      3. a list or a dict inside an argument that the region reads as a
         tree: found by its path there, through
         exact lists, tuples and dicts on every run;
      4. anything else (``pinned``): the object itself, held by the region,
         and only if ``unreachable`` finds that the reads the entry
         compares lead to it from an argument the entry compares by
         identity, a namespace or a cell.
    The default of the case nobody listed is 4, which refuses: what a C
    getter handed out (a field of a namedtuple, ``partial.args``, a
    function's ``__defaults__``), what a cell of a closure among the
    arguments holds, an item an iterator gave, are found again by no check,
    whatever the traced call's objects were.
  - ``plan`` gives one call template per write of 2 to 4, in the run's
    order, or raises ``Unrepeatable``.
  - WHICH OBJECT a target is, among the lists and dicts of a call's
    arguments, is part of the entry: a write changes what every other way
    to its target reads. The entry asks it of every holder it finds by its
    place (exec/identity.rs: one object where the trace had one, two where
    it had two) and of what the reads led to; ``unseen`` refuses a trace
    whose arguments hold, where the entry has no place to look, something
    that a target could be.

May not assume
  - that a target is one of the region's arguments;
  - that a written value is a tensor, or that it can be made again;
  - that a written value is the object the run stored: a store whose value
    nothing but the trace's own records referred to any more (it was stored
    over, deleted or popped again inside the run) is in the record with
    ``None`` for the value. The region makes that store too, because the
    writes behind it name their items by key and by position; but where
    the write recorded next to what holds its item is a store over it (the
    same call on the same target under the same key), it is not in the
    record: the second alone leaves what both left.
"""

import weakref
from typing import Any


class Unrepeatable(Exception):
    """A write of the traced run that a region cannot make again."""


def _built(values, old) -> set[int]:
    """The ids of the lists, dicts and sets a region builds anew for
    ``values`` (those not of ``old``, which were there before the run)."""
    seen: set[int] = set()
    todo = list(values)
    while todo:
        x = todo.pop()
        if isinstance(x, (list, dict, set)):
            if id(x) in seen or id(x) in old:
                continue
            seen.add(id(x))
        if isinstance(x, (list, tuple, set)):
            todo.extend(x)
        elif isinstance(x, dict):
            todo.extend(x.values())
    return seen


class Written:
    """The writes of one traced run, in the order it made them."""

    def __init__(self) -> None:
        # (how, target, values) as the recorder gave them.
        self.recorded: list[tuple[Any, Any, tuple[Any, ...]]] = []
        # What the region does again: a call template per write.
        self.templates: list[Any] = []
        # The same as text, for torch.vm.regions ("setattr 'grid' of a Layer").
        self.text: list[str] = []
        # The targets the region holds itself.
        self.pinned: list[Any] = []
        # Each target a region finds again, as its template names it, with
        # the class the traced run found it of (weakly: a region keeps no
        # class alive). How a store is carried out is decided by the
        # target's class, and an object can be given another.
        self.classes: list[tuple[Any, Any]] = []

    @property
    def targets(self) -> set[int]:
        return {id(target) for _, target, _ in self.recorded}

    def record(self, recorded) -> None:
        """Takes the recorder's list when the body is over."""
        self.recorded = recorded

    def plan(self, outs, args, old, objects, describe, shared, made) -> None:
        """Fills ``templates``, ``text`` and ``pinned`` (appending what the
        templates refer to to ``objects``, as ``describe`` does). ``outs``:
        the outputs of the traced run, which the region builds too.
        ``made(x)``: whether the run made ``x``, a list, dict or set, or an
        object that a region builds anew from its fields."""
        # What the run stored into an object it made is in that object as
        # the region builds it, and nowhere else.
        values = [
            v
            for _, target, vs in self.recorded
            if isinstance(target, (list, dict, set)) or not made(target)
            for v in vs
        ]
        if shared([*outs, *values], old):
            raise Unrepeatable("a container the run made is held in two places")
        for how, target, vs in self.recorded:
            # Case 1 of the rule, by what the run was SEEN to make and by
            # nothing else: a container the run made and hands to nobody
            # (the list a loop collects tensors in for one operator call)
            # dies with the run, and one it hands on is built as the run
            # left it. That a list is not among those that were there before
            # (``old``) does not make it one of the run's: a global's list
            # that the run also put into a list of its own is the program's.
            if made(target):
                continue
            inside = (
                isinstance(target, (list, dict, set))
                and type(old.get(id(target))) is tuple
            )
            if inside or any(target is a for a in args):
                where = describe(target)
            else:
                objects.append(target)
                self.pinned.append(target)
                where = ("obj", len(objects) - 1)
            self.classes.append((where, weakref.ref(type(target))))
            try:
                items = [where, *(describe(v) for v in vs)]
            except Exception as e:
                # Whatever describe raises for a value it has no template
                # for, said of a write.
                e.args = (f"it writes what a region cannot make again: {e}",)
                raise
            objects.append(how)
            self.templates.append(("call", len(objects) - 1, items))
            name = getattr(how, "__name__", "?").strip("_")
            key = f" {vs[0]!r}" if vs and type(vs[0]) in (str, int) else ""
            self.text.append(f"{name}{key} of a {type(target).__name__}")

    def unreachable(self, reads, given) -> str | None:
        """Why the region cannot hold one of its targets (case 4 of the
        module's rule), or None. ``reads``: what the trace read
        (torch._rust.Reads) once what a region does not compare of it is
        dropped (``forget``), or None for a trace that read nothing;
        ``given``: the arguments the entry compares by identity. A later
        call that passes the entry then comes by the same object; any other
        target would be the traced call's object on every run, whichever
        one the code writes to."""
        for target in self.pinned:
            if reads is None or not reads.knows(target, given):
                return f"it writes to a {type(target).__name__} that it cannot find again: nothing its entry compares leads to it"
        return None

    def unseen(self, hidden) -> str | None:
        """Why the entry cannot tell which object a target is (see the
        module's guarantees), or None. ``hidden``: the holders inside the
        region's arguments that the entry has no place for (inside a
        namedtuple or another pytree node, a function made of parts, a
        cell). One of the exact class of a target may be the target on a
        later call, or was on the traced one, and what the run read of it
        the other way would not be what the code reads then."""
        classes = {cls() for _, cls in self.classes}
        for h in hidden:
            if type(h) in classes:
                return f"it writes to a {type(h).__name__}, and its arguments hold a {type(h).__name__} where a region cannot ask which object it is"
        return None
