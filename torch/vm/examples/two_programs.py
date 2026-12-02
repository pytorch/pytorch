"""One compiled function per process: torch.vm.regions is process-wide, and so are a pass list's switches.

Run on the CPU. Two functions are compiled in one process: the report of each lists the places of both.
"""

import torch

from ._look import EARLY, report, same


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":

    def f(x):
        y = ((x.sin() * 2).cos() + 1).tanh()
        return (y * 3).relu() + y.sigmoid()

    def h(x):
        return ((x * 3).relu() + x.sigmoid()).exp().cos() + 1

    g1, g2 = vm(f, passes=EARLY), vm(h, passes=EARLY)
    for n in range(9):
        x = torch.randn(4, 8)
        if not (same(g1(x), f(x)) and same(g2(x), h(x))):
            raise AssertionError("a call differs from eager")
    first, second = (
        [r["where"] for r in vm.regions(g1)],
        [r["where"] for r in vm.regions(g2)],
    )
    print(
        f"rows of the first function's report: {len(first)}; of the second's: {len(second)}; the same list: {first == second}"
    )
    report(g1)
