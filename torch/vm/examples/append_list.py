"""A list that a function makes and appends to in the SAME straight-line block as its first tensor work: the engine refuses the
block, "its outputs share a container", and every call equals eager.

Run on the CPU with one argument: lost | raises | ok_literal | ok_loop. On the stock schedule too (add `stock`).
    lost        out = []; out.append(a(x)); out.append(b(x)); return out      -> right; the block is refused
    raises      the same, then out[0] + out[1]                                 -> right
    ok_literal  return [a(x), b(x)]                                            -> right, one region
    ok_loop     out = []; for ...: out.append(...)                             -> right
Prints whether every call equals eager, and the report.
"""

import sys

import torch

from ._look import EARLY, report


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":

    def a(x):
        return ((x.sin() * 2).cos() + 1).tanh()

    def b(y):
        return (y * 3).relu() + y.sigmoid()

    def lost(x):
        out = []
        out.append(a(x))
        out.append(b(x))
        return out

    def raises(x):
        out = []
        out.append(a(x))
        out.append(b(x))
        return out[0] + out[1]

    def ok_literal(x):
        return [a(x), b(x)]

    def ok_loop(x):
        out = []
        for f in (a, b):
            out.append(f(x))
        return out

    fn = globals()[sys.argv[1] if len(sys.argv) > 1 else "lost"]
    stock = "stock" in sys.argv
    g = vm(fn, passes=vm.DEFAULT_PASSES if stock else EARLY)
    for call in range(40 if stock else 9):
        x = torch.randn(4, 8)
        want = fn(x)
        try:
            got = g(x)
        except IndexError as e:
            print(
                f"{fn.__name__}: call {call} raises IndexError: {e} (eager returns a tensor)"
            )
            break
        if isinstance(want, list) and (
            len(got) != len(want)
            or not all(torch.equal(p, q) for p, q in zip(got, want))
        ):
            print(
                f"{fn.__name__}: call {call} returns a list of {len(got)}, eager a list of {len(want)}; got[0] equals eager's LAST item: {torch.equal(got[0], want[-1])}"
            )
            break
        if not isinstance(want, list) and not torch.equal(got, want):
            print(f"{fn.__name__}: call {call} differs")
            break
    else:
        print(f"{fn.__name__}: every call equals eager")
    report(g, only=(fn.__name__,))
