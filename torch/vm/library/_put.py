"""ONE entry for "check my kernel before it goes in": ``put_checked``.

A kernel that is nearly right passes every look, so it goes into a region's
graph behind a check. Which check can run depends on the graph, and each
proves something else. ``put_checked`` holds every kernel to the strongest
one its graph allows and says in a row of ``torch.vm.explain`` which that
was. The checks, strongest first:

1. ON THE TRACED RUN (``vm.swap_checked``). The graph's operators run once
   more on the traced call's own values and the kernel is compared with
   the nodes it replaces. PROVES: on that call's values the kernel gives
   what its nodes gave. RUNS FOR a region that does not write what the
   kernel reads: no operator that writes memory the graph did not make is
   run a second time, so behind such a write nothing can be computed
   again. A step that reads its state and then writes it (a counter, a
   cache, the token it chose) has only such kernels.
2. ON COPIES (``checked_on_copies`` of the library's kernels for the rows
   that run). ONE run of the graph's operators on the traced run's inputs,
   with a copy in the place of every input the graph writes; the kernel is
   compared with its nodes where they have their value. PROVES: on that
   run, on these weights and the state the traced call LEFT, the kernel
   gives what its nodes give. DOES NOT PROVE anything about another state
   or other sizes. RUNS FOR a graph of operators that draws no numbers
   and writes only memory whose values the trace recorded, and for kernels
   whose arguments are values of the graph (no lists of them).
3. ON TENSORS MADE FOR IT (``launch_checked`` of the library's kernels for
   a decode step). The kernel is launched once per combination of shapes,
   dtype, device and parameters on tensors drawn for it and compared with
   the operators it says it stands for. PROVES: for this combination the
   kernel launches and computes those operators on one set of drawn
   values. DOES NOT PROVE that those operators are what the graph's nodes
   compute (the pass's match says so), nor anything about the program's
   values (infinities, a fully masked row). RUNS FOR any graph; asked for
   by ``launched``.

With ``launched``, a kernel is first held to check 3 (a reason leaves its
nodes as traced, with the reason as a row). Then every kernel is held to
check 1 where that can run, else to check 2 where that can run. A kernel
neither can run for goes in on check 3 alone if it passed it, and is left
out if it was not asked for: nothing goes in unchecked. One row per check
says how many kernels went in behind it and why the stronger one could
not run; ``torch.vm.trial`` is the proof on the program's own calls.
"""

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.fx


# How a reason of the run on copies begins when it is about the kernel
# (it differs, it raised, a value inside its nodes is used elsewhere); any
# other reason says that the run could not be made.
_OF_THE_KERNEL = ("its result", "it raised", "a value inside")


def put_checked(
    gm: torch.fx.GraphModule,
    kernels: Sequence[Any],
    launched: Sequence[tuple[Any, Callable, Callable, Callable] | None] | None = None,
) -> list[torch.fx.Node | None]:
    """Puts each ``vm.Kernel`` of ``kernels`` in the place of its nodes
    behind the strongest check its graph allows (see the module), and
    returns the new node of each, None where the nodes stayed.

    ``launched``: per kernel ``(key, make, kernel, plain)`` or None.
    ``make(generator)`` gives arguments of the traced shapes, dtype and
    device, drawn from a generator of the check's own; ``kernel(*args)``
    launches and returns the result (None: it does not launch for them);
    ``plain(*args)`` is the operators the kernel stands for; ``key`` names
    the combination (shapes, dtype, device, parameters): one comparison is
    made per key and process."""
    from torch.vm._examples import raw
    from torch.vm._graph import _Again, _args_nodes, put, SWAP_RTOL
    from torch.vm.library import _rows, _shared

    vm = torch.vm
    kernels = list(kernels)
    asked = list(launched) if launched is not None else [None] * len(kernels)
    if len(asked) != len(kernels):
        raise ValueError(
            f"put_checked takes one entry of `launched` per kernel: {len(asked)} for {len(kernels)}"
        )
    out: list[torch.fx.Node | None] = [None] * len(kernels)
    left: dict[int, str] = {}
    for i, launch in enumerate(asked):
        if launch is not None:
            why = _shared.launch_checked(*launch)
            if why is not None:
                left[i] = why
    inputs = raw(gm)
    if not inputs:
        raise ValueError(
            "put_checked needs the graph the VM gave the pass, while the pass runs (it carries the traced run's inputs until the passes are done)"
        )
    # Whether the traced run's values can be computed a second time for a
    # kernel is what vm.swap_checked decides by itself: asked here first.
    again = _Again(gm, inputs)
    held = {i: _shared._held(again, k) for i, k in enumerate(kernels) if i not in left}
    stands: dict[torch.fx.Node, torch.fx.Node] = {}

    def moved(i: int) -> Any:
        # An argument that a kernel placed above stood in for is that kernel's node by now.
        k = kernels[i]
        args = torch.fx.node.map_arg(k.args, lambda n: stands.get(n, n))
        return dataclasses.replace(k, args=args)

    def place(some: list[int], why: list[str | None]) -> None:
        for i, new in zip(some, put(gm, [moved(i) for i in some], why, SWAP_RTOL)):
            out[i] = new
            if new is not None:
                stands[kernels[i].nodes[-1]] = new

    traced = [i for i, why in held.items() if why is None]
    if traced:
        placed = vm.swap_checked(gm, [kernels[i] for i in traced])
        for i, new in zip(traced, placed):
            out[i] = new
            if new is not None:
                stands[kernels[i].nodes[-1]] = new
    rest = [i for i, why in held.items() if why is not None]
    # The run on copies takes values of the graph and constants as arguments.
    plain = [
        i
        for i in rest
        if all(
            isinstance(a, torch.fx.Node) or not _args_nodes(a) for a in kernels[i].args
        )
    ]
    on_copies: dict[int, str | None] = {}
    if plain:
        reasons = _rows.checked_on_copies(gm, [moved(i) for i in plain])
        on_copies = dict(zip(plain, reasons))
    copied = [i for i in plain if on_copies[i] is None]
    differs = [i for i in plain if (on_copies[i] or "").startswith(_OF_THE_KERNEL)]
    alone = [
        i for i in rest if i not in copied and i not in differs and asked[i] is not None
    ]
    unchecked = [i for i in rest if i not in (*copied, *differs, *alone)]
    place(differs, [on_copies[i] for i in differs])
    place(copied, [None] * len(copied))
    place(alone, [None] * len(alone))
    place(
        unchecked,
        [
            f"it cannot be compared with its nodes: {held[i]}"
            + (f"; {on_copies[i]}" if on_copies.get(i) else "")
            for i in unchecked
        ],
    )
    place(sorted(left), [left[i] for i in sorted(left)])
    if copied:
        vm.note(
            gm,
            f"{len(copied)} kernel(s) are compared with their nodes on one run of the graph on copies of the tensors it writes, and not on the traced run's own values, which cannot be computed a second time ({held[copied[0]]}); torch.vm.trial proves them on the program's calls",
        )
    if alone:
        vm.note(
            gm,
            f"{len(alone)} kernel(s) are compared with the operators they stand for on tensors of the traced shapes made for the check, and not with their nodes: the traced run's own values cannot be computed a second time ({held[alone[0]]}); torch.vm.trial proves them on the program's calls",
        )
    return out
