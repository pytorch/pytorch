"""A profiler, a debugger or a coverage tool makes every frame run on CPython: what you measure under one is
not the engine. torch.vm.regions says so in one row.

Run on the CPU. Prints the row, and the region's runs (it ran on the calls before the tool was set, not after).
"""

import sys

import torch

from ._look import EARLY, report


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":

    def f(x):
        y = ((x.sin() * 2).cos() + 1).tanh()
        return (y * 3).relu() + y.sigmoid()

    g = vm(f, passes=EARLY)
    for n in range(6):
        g(torch.randn(4, 8))
    sys.setprofile(lambda *a: None)
    for n in range(6):
        g(torch.randn(4, 8))
    sys.setprofile(None)
    for r in vm.regions(g):
        if r["state"] == "on CPython":
            why = r["why"].split(" ", 1)
            print(
                f"{r['state']} | {r['where']} | N {why[1]}"
                if why[0].isdigit()
                else f"{r['state']} | {r['where']} | {r['why']}"
            )
    report(g, only=("f",))
