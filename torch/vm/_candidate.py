# mypy: allow-untyped-defs
"""A trial's candidate (torch/vm/_trial.py has the trial): the pipeline of
its block passes and the key it is remembered by (``blocks``), the live
regions of the place it is tried on (``benches``), and what it is lowered
to on one region, lowered now or remembered (``lowered``).

WHAT IS REMEMBERED, and when it is used again. A region keeps the newest
few candidates it was lowered with (bench.py ``Bench.remembered``), each
by its key: the ``kernels`` function and the block passes in order, each
the object itself or, for a pass that hashes by its parameters, one equal
to it. A later trial with the same key on the same region takes the form
as it is: no pass is called. Before that
- a form bound to the region's constants is bound anew if a constant is
  somewhere else than when it was bound and the form is not the one in
  use (only the form in use hears of a constant that moved);
- a form whose passes read a weight's value is not taken once the version
  counter of a constant moved: it is lowered again;
- what a form that takes the execution over needs of an entry is asked of
  this trial's first entry (bench.py ``needs``).
``fresh`` takes nothing remembered, of the candidate or of a pass
(``Bench.outputs``): code that changed behind the same objects is not
seen by a key of objects.
"""

import dataclasses
from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.fx
from torch.vm import _pipeline
from torch.vm._graph import put
from torch.vm._guards import address


class TrialRefused(RuntimeError):
    """Why a trial cannot be made of a region, or its candidate not kept."""


@dataclasses.dataclass(eq=False)
class _Lowered:
    """What a region remembers of a candidate (``Bench.remembered``): the
    form, the passes' report, whether the execution is taken over, the
    graph the passes were handed, the candidate's pipeline (it holds the
    passes the key names), where the constants were when a bound form was
    bound, and the constants' version counters where a pass read a value."""

    form: Any
    report: Any
    taken_over: bool
    gm: torch.fx.GraphModule
    pipe: Any
    addresses: list[tuple[int, int]]
    versions: list[int] | None


def _where(consts: list[torch.Tensor]) -> list[tuple[int, int]]:
    return [(id(c), address(c)) for c in consts]


def blocks(program: Any, pass_list: Iterable[Any], kernels: Callable | None) -> Any:
    """The ``Pipeline`` of a candidate list: its block passes, with
    ``Autograd`` and ``Partition``, and the candidate's key (see the
    module, "What is remembered"). A cfg pass in it must be one the
    function was compiled with."""
    import torch.vm as vm

    blocks: list[Any] = []
    positions: dict[int, int] = {}
    markers = 0
    autograd = partition = None
    if kernels is not None:

        def kernels_put(gm: torch.fx.GraphModule, input_types: list[Any]):
            put(gm, kernels(gm))
            return gm

        positions[0] = 0
        blocks.append(kernels_put)
    for p in pass_list:
        if vm.kind(p) == "block":
            positions[len(blocks)] = markers
            blocks.append(p)
            continue
        name = vm._pass_name(p)
        if isinstance(p, (vm.passes.Autograd, vm.passes.Partition)):
            if isinstance(p, vm.passes.Partition) != (markers == 1):
                raise ValueError(
                    "vm.passes.Autograd() comes once, then vm.passes.Partition()"
                )
            markers += 1
            if isinstance(p, vm.passes.Autograd):
                autograd = p
            else:
                partition = p
            continue
        if blocks[1:] if kernels is not None else blocks:
            raise ValueError(
                f"cfg pass {name} comes after block pass {vm._pass_name(blocks[-1])}: cfg passes change what a region is, so they come first"
            )
        builtin = isinstance(p, vm.passes._Builtin)
        if not any(p is q or (builtin and p == q) for q in program.passes):
            own = [q for q in program.passes if builtin and type(q) is type(p)]
            other = f" (it was compiled with {own[0]!r}, not {p!r})" if own else ""
            raise TrialRefused(
                f"{name} is a cfg pass the function was not compiled with{other}: a cfg pass changes what a region is, and a trial lowers one region again and builds no other"
            )
    if markers == 1:
        raise ValueError("vm.passes.Autograd() needs vm.passes.Partition() after it")

    def known(p: Any) -> Any:
        try:
            hash(p)
        except TypeError:
            return id(p)
        return p

    mine = blocks[1:] if kernels is not None else blocks
    key = (
        kernels,
        tuple((known(p), positions[blocks.index(p)]) for p in mine),
        known(autograd),
        known(partition),
    )
    return _pipeline.Pipeline(blocks, autograd, partition, positions), key


def benches(program: Any, row: dict[str, Any]) -> tuple[str, list[Any]]:
    """The place of ``row`` (of ``torch.vm.regions``) and its live regions
    of ``program``: (the place's record of the region, its bench)."""
    ri = torch._rust_inductor
    name = row["where"]
    if row["state"] != "region":
        raise TrialRefused(
            f"{name} is no region ({row['state']}: {row['why']}): a trial is of a region"
        )
    regions = [t for t in ri.traces if t.name == name and t.state == "region"]
    alive = [(t, t.bench()) for t in regions if t.bench is not None]
    alive = [
        (t, b) for t, b in alive if b is not None and b.pipeline is program.pipeline
    ]
    if not alive:
        raise TrialRefused(
            f"no region of {name} is alive in this function: its regions were dropped, or were traced in the calls of another compiled function"
        )
    return name, alive


def lowered(
    bench: Any,
    pipe: Any,
    key: Any,
    fresh: bool,
    first: Any,
    seen: Any,
    ground: Any,
    clock: dict[str, float],
) -> tuple[_Lowered, bool]:
    """What the candidate (``pipe``, ``key``) is lowered to on the region
    of ``bench``, and whether it was remembered. ``first``: the trial's
    first used entry; ``seen``: the recorded operators' outcome on it;
    ``ground``: what the replays run on. Raises bench.py's ``Refused``."""
    from torch._rust_inductor import bench as _bench

    inputs = first.dry(ground.scratch)[0]
    made = None if fresh else bench.remembered.get(key)
    if made is not None and made.versions is not None:
        if made.versions != [c._version for c in bench.consts]:
            made = None
    if made is not None:
        _bench.counts["remembered"] += 1
        if made.taken_over and not bench.lowered:
            _bench.needs(bench, made.gm, inputs)
        if made.form.bound is not None and made.addresses != _where(bench.consts):
            if made.form is not bench.form:
                made.form.bound.rebind()
            made.addresses = _where(bench.consts)
        return made, True
    if fresh:
        # Nothing a pass made before stands for what it makes now.
        bench.outputs.clear()
    first.fill(ground.scratch, frozenset())
    form, report, taken_over, gm = _bench.lower(
        bench, pipe, inputs, seen.places, seen.unlowered, clock
    )
    versions = [c._version for c in bench.consts] if report.const_read else None
    made = _Lowered(form, report, taken_over, gm, pipe, _where(bench.consts), versions)
    bench.remembered.pop(key, None)
    bench.remembered[key] = made
    using = {id(bench.form), *(id(form) for _, form in bench.kept)}
    for old in list(bench.remembered)[: -_bench.REMEMBERED]:
        if id(bench.remembered[old].form) not in using:
            del bench.remembered[old]
    return made, False
