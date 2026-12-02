"""What a region's entry costs: the engine's way to the region and its checks (the tensors' types, the weights,
the state the code read), without the region's work.

A model of N linear layers is one region; a block pass replaces its graph by a stub that computes nothing, so
the time of a call is the entry alone. More weights and more reads are a dearer entry.

Run on the CPU with one argument, N: 4 | 16 | 64. Prints the region's operators, weights (`constants`) and
`reads`, and (a line that begins with "~": a timing of this machine) the microseconds per call. `after_other_shape`
as a second argument: the same after the place has met another input shape (a second variant).
"""

import statistics
import sys
import time
import warnings

import torch
import torch.nn as nn

from ._look import DEEP


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":
    clock = time.perf_counter
    torch.set_num_threads(1)
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    other = "after_other_shape" in sys.argv[2:]
    model = nn.Sequential(
        *[m for _ in range(N) for m in (nn.Linear(8, 8), nn.Tanh())]
    ).eval()

    def call(x):
        return model(x)

    def stub(
        gm, input_types
    ):  # a lowering that computes nothing: what is left is the entry
        return vm.lower_to(gm, lambda *inputs: (inputs[0],))

    g = vm(call, passes=(*DEEP, stub))

    def timed(x):
        rounds = []
        for _ in range(9):
            t0 = clock()
            for _ in range(200):
                g(x)
            rounds.append((clock() - t0) / 200)
        return statistics.median(rounds) * 1e6, min(rounds) * 1e6, max(rounds) * 1e6

    x = torch.randn(4, 8)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in range(30):
            g(x)
        if other:
            for n in range(5):
                g(torch.randn(6, 8))
        med, low, high = timed(x)
    r = next(r for r in vm.regions(g) if r["state"] == "region")
    print(
        f"N = {N}{' after another shape' if other else ''}: one region of {r['ops']} operators, {r['constants']} weights, {r['reads']} reads, {r['variants']} variant(s)"
    )
    print(
        f"~ N = {N}{' after another shape' if other else ''}: {med:.1f} microseconds per call with the region's graph replaced by a stub (median of nine rounds; {low:.1f} to {high:.1f})"
    )
