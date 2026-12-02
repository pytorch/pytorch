"""A loop of steps, each ended by a read of tensor data ("is any sequence finished"): how the code around the
step decides what the step's place holds.

A place whose block is first traced while its frame is running a loop gets one variant per iteration of that
call (the running frame keeps its old plan), and a `while` loop has two call sites (the test at the top and the
test at the bottom): two places. Under a list that lowers, every variant is compiled. The same step called from a
frame of its own, from one call site, is one variant.

Run on the CPU with one argument: for_in_frame | while_in_frame | own_frame. Prints the variants of the step's
place and the region runs per call (12 steps per call in each form).
"""

import sys
import warnings

import torch

from ._look import DEEP, region_runs, report, same


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":
    w = torch.randn(8, 8)

    def step(state):  # one step: all of its state is in tensors written in place
        h = torch.tanh(state["h"] @ w)
        state["h"].copy_(h * 0.5 + 0.1)
        state["n"].add_(1)
        return h.abs().sum() > 1e9  # a tensor: "is any sequence finished"

    def for_in_frame(state):
        for _ in range(12):
            if bool(step(state)):
                break
        return state["h"]

    def while_in_frame(state):
        t = 0
        while t < 12 and not bool(step(state)):
            t += 1
        return state["h"]

    def _more(state):  # a frame of its own for each iteration
        return bool(step(state))

    def own_frame(state):
        t = 0
        while True:  # one call site
            if _more(state) or t >= 11:
                break
            t += 1
        return state["h"]

    which = sys.argv[1] if len(sys.argv) > 1 else "own_frame"
    fn = globals()[which]
    g = vm(fn, passes=DEEP)

    def fresh():
        return {"h": torch.ones(4, 8), "n": torch.zeros((), dtype=torch.long)}

    wrong = 0
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in range(24):
            if n == 16:
                before = region_runs(g)
            wrong += not same(g(fresh()), fn(fresh()))
    print(
        f"{which}: {wrong} of 24 calls differ from eager; region runs per call {(region_runs(g) - before) / 8} (12 steps per call)"
    )
    report(g, only=(which, "step", "_more"), width=300)
