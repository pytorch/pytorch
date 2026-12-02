"""A cfg pass: a function (cfg: vm.Cfg) -> None that looks at each function's control-flow graph as the runs
observed it, and may ask for a region (merge_blocks), keep a call inside one (merge_across), or keep a block
out of any (split).

Run on the CPU with one argument:
    look     prints what a pass can see of `small`: blocks, calls, why a call is opaque, the engine's spans
    blocks   cfg.merge_blocks: `small` (two operations: "too small" by itself) asked for as one region
    across   cfg.merge_across: a helper that STORES is kept inside the caller's region as one opaque node,
             and runs on every call
"""

import sys

import torch

from ._look import EARLY, report, same


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":

    class Box:
        last = None

    box = Box()

    def small(x, more):
        y = x.sin()
        if more:
            y = y + 1
        return y

    def note(y):  # takes tensors only: an opaque node's arguments are graph values
        box.last = y

    def step(x):
        y = ((x.sin() * 2).cos() + 1).tanh()
        note(y)
        return (y * 3).relu() + y.sigmoid()

    shown = set()

    def look(
        cfg: vm.Cfg,
    ) -> None:  # called again each time the function is optimized again: printed once
        if (
            cfg.qualname not in ("small", "step")
            or cfg.path != ()
            or cfg.qualname in shown
        ):
            return
        shown.add(cfg.qualname)
        print(f"cfg of {cfg.qualname}: {cfg}")
        for b in cfg.blocks:
            print(
                f"  {b}: seen {b.seen}, ends in {b.term}, {sum(not v.movable for v in b.instrs)} instruction(s) not movable"
            )
        for c in cfg.calls():
            print(f"  call {c!r}: movable {c.movable}; why opaque: {cfg.why_opaque(c)}")
        print(f"  the engine's spans: {cfg.spans()}")

    def ask(cfg: vm.Cfg) -> None:
        if cfg.qualname == "small":
            cfg.merge_blocks(
                min((b for b in cfg.blocks if b.seen), key=lambda b: b.id), None
            )

    def keep_note(cfg: vm.Cfg) -> None:
        for call in cfg.calls(note):
            cfg.merge_across(
                call
            )  # trace=False: one node that calls `note` as it is, on every run

    which = sys.argv[1] if len(sys.argv) > 1 else "look"
    if which in ("look", "blocks"):
        g = vm(small, passes=(*EARLY, look if which == "look" else ask))
        for call in range(9):
            x = torch.randn(4, 8)
            if not same(g(x, True), small(x, True)):
                raise AssertionError(f"call {call} differs from eager")
        report(g, only=("small",))
    else:
        g = vm(step, passes=(*vm.configure(EARLY, pure_calls=3), look, keep_note))
        stores = 0
        for call in range(9):
            x = torch.randn(4, 8)
            box.last = None
            got = g(x)
            stores += box.last is not None and bool(
                torch.equal(box.last, ((x.sin() * 2).cos() + 1).tanh())
            )
            if not same(got, step(x)):
                raise AssertionError(f"call {call} differs from eager")
        print(f"the store was made, with that call's value, on {stores} of 9 calls")
        report(g, only=("step", "note"))
        print(vm.explain(g, block=1, view="fx"))
    print("cfg notes:", sorted(set(g.__vm_program__.cfg_notes)))
