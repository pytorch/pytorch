"""A store in a callee's branch that the TRACED call is the first to take: the engine refuses the place,
"it runs line N of count, which no call before it ran, and which did more than compute when it was observed",
and the store is made on every call, as in eager.

Run on the CPU with one argument:
    branch   the case above
    vmap     a function run through torch.func.vmap inside the function given to torch.vm: no region is made
             inside the transform, and every call equals eager.
"""

import sys

import torch

from ._look import EARLY, report


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":

    class Box:
        n = 0

    box = Box()

    def body(x):
        return ((x.sin() * 2).cos() + 1).tanh()

    def tail(y):
        return (y * 3).relu() + y.sigmoid()

    def count(y, on):
        if on:
            box.n = box.n + 1  # an effect in a branch that the first calls do not take
        return y

    def branch(x, on):
        return tail(count(body(x), on))

    def per_row(row):
        return ((row.sin() * 2).cos() + 1).tanh().sum()

    def vmap(x):
        return torch.func.vmap(per_row)(x)

    which = sys.argv[1] if len(sys.argv) > 1 else "branch"
    if which == "branch":
        g = vm(branch, passes=EARLY)
        mine = theirs = 0
        for call in range(10):
            x, on = (
                torch.randn(4, 8),
                call >= 3,
            )  # the fourth call, the traced one, is the first with on=True
            box.n = 0
            g(x, on)
            mine += box.n
            box.n = 0
            branch(x, on)
            theirs += box.n
        print(
            f"branch: the store was made {mine} time(s) on torch.vm, {theirs} time(s) in eager, over 10 calls"
        )
        report(g, only=("branch", "count"))
    else:
        g = vm(vmap, passes=EARLY)
        wrong, worst = 0, 0.0
        for call in range(10):
            x = torch.randn(4, 8)
            got, want = g(x), vmap(x)
            if got.shape != want.shape or not torch.allclose(got, want):
                wrong += 1
                worst = max(
                    worst,
                    (got - want).abs().max().item()
                    if got.shape == want.shape
                    else float("inf"),
                )
        print(
            f"vmap: {wrong} of 10 calls differ from eager (largest difference {worst:.3g})"
        )
        report(g, only=("per_row",))
