"""PureCalls(pure=...): callables the pass list declares to only compute.

inspect.signature is C-implemented bookkeeping that a library calls in the middle of tensor code (to check
a callback's arity): the engine cannot see that it only reads, so it ends the region. Declared pure, a
region's trace runs it once and checks what it read before the region runs.

Run on the CPU with one argument: plain | pure. Prints the rows of the function.
"""

import inspect
import sys

import torch

from ._look import EARLY, report, same


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":

    def double(y):
        return y * 2

    def counted(fn, x):
        y = x.sin() + 1
        n = len(inspect.signature(fn).parameters)
        return fn(y).tanh().cos().exp() * n

    which = sys.argv[1] if len(sys.argv) > 1 else "pure"
    passes = (
        EARLY
        if which == "plain"
        else vm.configure(EARLY, pure_calls={"pure": (inspect.signature,)})
    )
    g = vm(counted, passes=passes)
    for call in range(9):
        x = torch.randn(4, 8)
        if not same(g(double, x), counted(double, x)):
            raise AssertionError(f"call {call} differs from eager")
    print(which + ":")
    report(g, only=("counted",))
