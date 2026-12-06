"""Two more of the engine's own passes: vm.passes.Skip and vm.passes.Elide.

    skip    vm.passes.Skip(body): `body` and everything it calls run on CPython; there is no region in it and
            its call is "not movable" for the caller. For code the engine handles worse than CPython does, and
            for finding out what a function's regions are worth (take them away and measure).
    elide   vm.passes.Elide() (opt-in): calls to Python functions whose runs only did torch operations are
            inlined.

Run on the CPU with one argument: plain | skip | elide. Prints the report of the three functions.
"""

import sys

import torch

from ._look import EARLY, report, same


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":

    def body(x):
        return ((x.sin() * 2).cos() + 1).tanh()

    def tail(y):
        return (y * 3).relu() + y.sigmoid()

    def f(x):
        return tail(body(x))

    which = sys.argv[1] if len(sys.argv) > 1 else "skip"
    extra = {
        "plain": (),
        "skip": (vm.passes.Skip(body),),
        "elide": (vm.passes.Elide(),),
    }[which]
    g = vm(f, passes=(*EARLY, *extra))
    for call in range(9):
        x = torch.randn(4, 8)
        if not same(g(x), f(x)):
            raise AssertionError(f"call {call} differs from eager")
    print(which + ":")
    report(g, only=("f", "body", "tail"))
