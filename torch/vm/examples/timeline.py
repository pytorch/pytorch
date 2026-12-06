"""Where a call's time goes: inside regions, or in the program's own Python between them.

A block pass that only wraps what a region runs in a timer (it changes no value) gives, per call: how many
regions ran, when each started after the call began, and how long each took. What is left of the call is
Python between regions (the model's own code on the executor) and the engine's checks at each entry.

Run on the CPU with one argument: original | rewritten (the two forwards of rewrite_stores).
Prints nine rounds of 30 calls each: the median, the spread, and the split of a call's time.
(CPU times of a toy model: the METHOD is the point. On a GPU, synchronize before you read a clock.)
"""

import statistics
import sys
import time

import torch

from . import _cellnet as cellnet
from ._look import same


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":
    clock = time.perf_counter
    began = [0.0]
    runs = []  # (label, started after the call began, took), one per region run

    def timed(gm, input_types):
        """A block pass for looking, never for a measured configuration: times what the region runs."""
        label = f"{sum(n.op == 'call_function' for n in gm.graph.nodes)} graph nodes"
        inner = gm.forward

        def run(*args):
            t = clock()
            out = inner(*args)
            runs.append((label, t - began[0], clock() - t))
            return out

        return vm.lower_to(gm, run)

    which = sys.argv[1] if len(sys.argv) > 1 else "rewritten"
    torch.set_num_threads(
        1
    )  # one thread: the rounds of a toy model on a shared machine stay comparable
    torch.manual_seed(0)
    model = cellnet.CellNet().eval()
    if which == "original":

        def forward(x):
            return model(x)

    else:
        from .rewrite_stores import (
            _make,  # the rewritten forward of rewrite_stores, without running its look
        )

        forward = _make(model)

    g = vm(forward, passes=(*vm.DEFAULT_PASSES, timed))
    x = torch.randn(2, 3, 8, 8)
    with torch.no_grad():
        for _ in range(40):  # the stock schedule forms regions at call 24
            if not same(g(x), model(x)):
                raise AssertionError("a call differs from eager")
        rounds, inside, count = [], [], []
        for _ in range(9):
            del runs[:]
            t0 = clock()
            for _ in range(30):
                began[0] = clock()
                g(x)
            rounds.append((clock() - t0) / 30)
            inside.append(sum(r[2] for r in runs) / 30)
            count.append(len(runs) / 30)
        eager = []
        for _ in range(9):
            t0 = clock()
            for _ in range(30):
                model(x)
            eager.append((clock() - t0) / 30)

    def us(s):
        return f"{s * 1e6:.0f} us"

    med, low, high = statistics.median(rounds), min(rounds), max(rounds)
    print(f"{which}: regions run per call: {statistics.median(count):.1f}")
    print(
        f"~ {which}: a call takes {us(med)} (nine rounds: {us(low)} to {us(high)}, spread {100 * (high - low) / med:.0f}% of the median); eager {us(statistics.median(eager))}"
    )
    print(
        f"~   inside regions {us(statistics.median(inside))}; outside (Python between regions, entry checks) {us(med - statistics.median(inside))}"
    )
    for label, start, took in runs[-int(statistics.median(count)) or len(runs) :]:
        print(
            f"~   in the last call: a region of {label} started {us(start)} after the call began and took {us(took)}"
        )
