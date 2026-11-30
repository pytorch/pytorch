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
  - ``plan`` gives one call template per write that outlives the run, in the
    run's order, or raises ``Unrepeatable``. The target is an argument, a
    container inside one (found by its path on every run), or the object
    itself, which the region then holds (``pinned``). A write into a
    container or an object the region builds anew, for an output or for a
    written value, is none: it is built as the run left it.
  - ``unreachable`` names a held target that nothing the run read leads to:
    the checks of such a region would not notice that the program uses
    another object in its place.

May not assume
  - that a target is one of the region's arguments;
  - that a written value is a tensor, or that it can be made again.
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
        built = _built([*outs, *values], old)
        for how, target, vs in self.recorded:
            if id(target) in built:
                continue
            # A container the run made and hands to nobody (the list a loop
            # collects tensors in for one operator call): nothing of the
            # write outlives the run. An object the run made is built as the
            # run left it, if it is handed on at all.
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
        """Why the region cannot hold one of its targets (see the module's
        guarantees), or None. ``reads``: what the trace read
        (torch._rust.Reads), or None for a trace that read nothing;
        ``given``: the region's arguments, which were there before the run."""
        for target in self.pinned:
            if reads is None or not reads.knows(target, given):
                return f"it writes to a {type(target).__name__} that nothing it read leads to"
        return None
