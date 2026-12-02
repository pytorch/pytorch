"""The limits of cfg.merge_across(call), which keeps a call with an effect inside a region as one
opaque node (cfg_pass across shows it working).

Run on the CPU with one argument:
    object_arg   the helper takes the object it stores on as an ARGUMENT: the place is refused ("it holds a call
                 that a pass merged into it to be run as it is, and the call is handed a Box"): an opaque node's
                 arguments are graph values
    readback     the region reads back what the helper stored: regions are traced and none runs
    inductor     under vm.passes.Inductor() a region that holds an opaque node is refused ("its graph calls
                 opaque('note'), which is no operator, and what a lowering makes has its tensors' own elements")
"""

import sys
import warnings

import torch

from ._look import EARLY, inductor_cache


__all__: list[str] = []


if __name__ == "__main__":
    inductor_cache()

    vm = torch.vm

    class Box:
        last = None

    box = Box()

    def body(x):
        return ((x.sin() * 2).cos() + 1).tanh()

    def tail(y):
        return (y * 3).relu() + y.sigmoid()

    def note(y):
        box.last = y

    def note_on(where, y):
        where.last = y

    def object_arg(x):
        y = body(x)
        note_on(box, y)
        return tail(y)

    def readback(x):
        y = body(x)
        note(y)
        return tail(y) + box.last

    def inductor(x):
        y = body(x)
        note(y)
        return tail(y)

    def keep(cfg: vm.Cfg) -> None:
        for call in [*cfg.calls(note), *cfg.calls(note_on)]:
            cfg.merge_across(call)

    which = sys.argv[1] if len(sys.argv) > 1 else "object_arg"
    fn = globals()[which]
    lowering = (vm.passes.Inductor(),) if which == "inductor" else ()
    g = vm(fn, passes=(*vm.configure(EARLY, pure_calls=3), keep, *lowering))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for call in range(10):
            x = torch.randn(4, 8)
            if not torch.allclose(g(x), fn(x)):
                raise AssertionError(f"call {call} differs from eager")
    print(which + ":")
    for r in vm.regions(g):
        if r["function"] == which and r["state"] != "not movable":
            print(
                f"  {r['state']} {r['where']}: {r['ops']} ops, {r['variants']} variant(s), {r['runs']} runs, misses {r['misses']}, why {r['why']}"
            )
            for n in r["notes"]:
                print("  note:", n.splitlines()[0])
