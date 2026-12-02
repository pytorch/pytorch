# mypy: allow-untyped-defs
"""What the replays of a trial run on (torch/vm/_trial.py): the trial's
scratch memory, and, for a form that is bound to memory the region writes,
the program's own memory with an entry's state put in and taken out.

Given: the entries one region kept for a trial (torch/_rust_inductor/
bench.py ``Entry``: the copies taken in front of each kept run, the inputs
as the program's own tensors), the region's ``Bench``, and the door that
is shut while the trial settles (torch/vm/_closed.py).

Guarantees (``Ground``):
- ``tensors(form, entry)``: the inputs and constants a replay of ``form``
  is handed. A form that is called with the constants gets, for every
  copied storage, tensors over the trial's scratch, refilled from the
  entry's copy. A form that is bound to the constants (``Form.bound``)
  reads them where they are, so of every copied storage that holds a
  constant it gets the program's own tensors, and that storage is
  replayed IN PLACE.
- ``state(entry, storages)``, around one replay in place: the bytes the
  program has in each of those storages are copied aside, the entry's
  copy is written in, the replay runs, and the bytes aside are written
  back, whatever the replay raised. The four copies go through a tensor
  of the trial's own over the storage, which has a version counter of its
  own: none of the program's moves by them. What the form moves, the
  version counter of each tensor of the program in those storages, is set
  back to what it was (``torch._C._autograd._unsafe_set_version_counter``;
  an inference tensor has none). So behind a replay the program's memory
  and counters are what they were in front of it, and nothing else of the
  program is touched by this module.
- THE PUTTING BACK CANNOT BE LEFT HALF DONE. It is made again, whole
  (it is the same copies and the same counters each time), if an
  exception is raised inside it, an interrupt from a signal handler
  among them; what was raised is raised behind it. ``put_back()``, for
  the settle's ``finally``, makes it for a replay that never reached its
  own (an interrupt between the copy in and the ``try``).
- ``compared()``: every tensor a replay is handed as the program holds it
  (the inputs and constants that are only read, and those of a storage
  replayed in place), ONE NAME EACH ("constant 3", "input 0 of entry 2",
  the entry by its number in the trial), that is not what it was in
  front of the settle: by the digest of its storage's bytes (bench.py
  ``storage_sum``; the inputs from their entry, the constants from the
  moment the trial was made, what is replayed in place from the settle's
  start) and by its version counter. A counter that moved over bytes
  that are what they were is set back, and the row says so; over bytes
  that are not, it stays moved, as the write it counts stays.

May not assume: that what is in place cannot be seen. The door keeps
calls of compiled functions on other threads out; eager code of another
thread that reads those tensors during a replay reads the entry's state.

Costs: per storage in place, as many bytes aside as the storage has, for
the length of the settle; per replay in place, three copies of each such
storage (in, out, and the one that reads the result); per ``compared`` two
passes over every storage that is handed as the program holds it.
"""

import contextlib
import time
from collections.abc import Generator
from typing import Any

import torch


def _bench() -> Any:
    # (Imported when a trial is made: torch._rust_inductor loads torch.vm.)
    from torch._rust_inductor import bench

    return bench


class Ground:
    def __init__(
        self,
        bench: Any,
        used: list[tuple[int, Any]],
        sums: list[tuple[int, torch.Tensor]],
        door,
    ) -> None:
        """``used``: the entries the trial runs on, each with its number."""
        self.bench = bench
        self.door = door
        entries = [e for _, e in used]
        first = entries[0]
        with torch.no_grad():
            self.scratch = [
                torch.empty(
                    max(e.snaps[j].numel() for e in entries),
                    dtype=torch.uint8,
                    device=first.snaps[j].device,
                )
                for j in range(len(first.snaps))
            ]
        self.aside: dict[int, torch.Tensor] = {}
        # The putting back of the replay that has an entry's state in the
        # program's memory, or None.
        self.pending: Any = None
        self.devices = sorted(
            {
                t.device
                for t in (*first.dry(self.scratch)[0], *bench.consts)
                if isinstance(t, torch.Tensor) and t.is_cuda
            },
            key=str,
        )
        n = bench.n_inputs
        self.number = {id(e): k for k, e in used}
        # What is handed as the program holds it, a tensor once: (name,
        # tensor, its version counter or None, its storage). And of each
        # such storage a tensor in it and the digest it had.
        self.handed: list[tuple[str, torch.Tensor, int | None, int]] = []
        self.sums: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        seen: set[int] = set()

        def hand(e: Any, place: int, t: torch.Tensor, version: int | None) -> int:
            storage = t.untyped_storage()._cdata
            if id(t) not in seen:
                seen.add(id(t))
                self.handed.append((self.name(e, place), t, version, storage))
            return storage

        taking = _bench().SUMS
        was = dict(sums)
        for k, e in used:
            versions = dict(e.versions)
            for place, version in e.versions:
                t = e.inputs[place] if place < n else bench.consts[place - n]
                storage = hand(e, place, t, version)
                if place >= n and place - n in was:
                    self.sums.setdefault(storage, (t, was[place - n]))
            for place, digest in e.sums:
                t = e.inputs[place]
                self.sums.setdefault(t.untyped_storage()._cdata, (t, digest))
            for place, spec in e.specs.items():
                if spec.group not in e.shared:
                    continue
                # Replayed in place by a bound form: as it is now.
                t = e.inputs[place] if place < n else bench.consts[place - n]
                version = None if t.is_inference() else t._version
                storage = hand(e, place, t, versions.get(place, version))
                if taking and storage not in self.sums:
                    self.sums[storage] = (t, _bench().storage_sum(t))
        self.seconds = {"in place": 0.0, "sums": 0.0}
        self.replays = {"in place": 0, "on scratch": 0}

    def name(self, entry: Any, place: int) -> str:
        """The one name of a tensor of the program in the trial's words: a
        constant by its place, an input by its place and its entry."""
        if place >= self.bench.n_inputs:
            return entry.name(place)
        return f"{entry.name(place)} of entry {self.number[id(entry)]}"

    def held(self) -> dict[str, int]:
        """The bytes of the scratch and of what is aside, by device."""
        out: dict[str, int] = {}
        for t in (*self.scratch, *self.aside.values()):
            where = str(t.device)
            out[where] = out.get(where, 0) + t.numel()
        return out

    def sync(self) -> None:
        for d in self.devices:
            torch.cuda.synchronize(d)

    def tensors(self, form: Any, entry: Any) -> tuple[list[Any], list[Any], Any]:
        """See the module: the inputs, the constants, and the copied
        storages that this replay has in place."""
        bench = self.bench
        placed = entry.shared if form.bound is not None else frozenset()
        ins, consts = entry.dry(self.scratch)
        entry.fill(self.scratch, placed)
        n = bench.n_inputs
        for place, spec in entry.specs.items():
            if spec.group in placed:
                if place < n:
                    ins[place] = entry.inputs[place]
                else:
                    consts[place - n] = bench.consts[place - n]
        self.replays["in place" if placed else "on scratch"] += 1
        return ins, consts, placed

    @contextlib.contextmanager
    def state(self, entry: Any, placed: Any) -> Generator[None, None, None]:
        """See the module. Nothing is done for no storage."""
        if not placed:
            yield
            return
        bench = self.bench
        n = bench.n_inputs
        own = [
            entry.inputs[place] if place < n else bench.consts[place - n]
            for place, spec in entry.specs.items()
            if spec.group in placed
        ]
        counted = tuple(t for t in own if not t.is_inference())
        versions = tuple(t._version for t in counted)
        wholes = {}
        for place, spec in entry.specs.items():
            if spec.group in placed and spec.group not in wholes:
                t = entry.inputs[place] if place < n else bench.consts[place - n]
                wholes[spec.group] = _bench().whole(t)
        began = time.perf_counter()
        with torch.no_grad():
            # Nothing of the program is written before all of it is aside.
            for j, flat in wholes.items():
                if j not in self.aside:
                    self.aside[j] = torch.empty_like(flat)
            for j, flat in wholes.items():
                self.aside[j].copy_(flat)

        def restore() -> None:
            # The same copies and counters each time it is made.
            with torch.no_grad():
                for j, flat in wholes.items():
                    flat.copy_(self.aside[j])
            if counted:
                torch._C._autograd._unsafe_set_version_counter(counted, versions)
            self.door.in_place = False
            self.pending = None

        self.pending = restore
        self.door.in_place = True
        try:
            with torch.no_grad():
                for j, flat in wholes.items():
                    flat.copy_(entry.snaps[j])
            self.sync()
            self.seconds["in place"] += time.perf_counter() - began
            yield
        finally:
            # (No call in front of the first try: an interrupt is taken
            # where a call returns, and one taken inside ``restore`` leaves
            # storages and counters behind it that are made again here.)
            try:
                restore()
            except BaseException as first:
                raised: BaseException | None = first
                try:
                    restore()
                except BaseException:
                    restore()
            else:
                raised = None
            began = time.perf_counter()
            self.sync()
            self.seconds["in place"] += time.perf_counter() - began
            if raised is not None:
                raise raised

    def put_back(self) -> None:
        """See the module: for the ``finally`` of the settle."""
        pending = self.pending
        if pending is not None:
            pending()

    def compared(self) -> list[tuple[str, bool | None, bool]]:
        """See the module: (name, whether its bytes are what they were
        (None: no digest is taken), whether its version counter moved) of
        every tensor handed as the program holds it that is not what it
        was. A counter that moved over bytes that are what they were is
        set back."""
        bench = _bench()
        began = time.perf_counter()
        other = None
        if bench.SUMS:
            other = {
                storage
                for storage, (t, was) in self.sums.items()
                if not torch.equal(bench.storage_sum(t), was)
            }
        out: list[tuple[str, bool | None, bool]] = []
        back: list[tuple[torch.Tensor, int]] = []
        for name, t, version, storage in self.handed:
            moved = version is not None and t._version != version
            same = None
            if other is not None and storage in self.sums:
                same = storage not in other
            if moved and same and version is not None:
                back.append((t, version))
            if moved or same is False:
                out.append((name, same, moved))
        if back:
            torch._C._autograd._unsafe_set_version_counter(
                tuple(t for t, _ in back), tuple(v for _, v in back)
            )
        self.seconds["sums"] += time.perf_counter() - began
        return out


def constant_sums(bench: Any) -> list[tuple[int, torch.Tensor]]:
    """(place among the constants, ``storage_sum``) of every storage a
    constant of the region is in, once: taken when a trial is made."""
    if not _bench().SUMS:
        return []
    out, seen = [], set()
    for place, t in enumerate(bench.consts):
        storage = t.untyped_storage()._cdata
        if storage not in seen:
            seen.add(storage)
            out.append((place, _bench().storage_sum(t)))
    return out
