"""Several steps per region: K steps of a loop made by ONE function are one region run instead of K, and the
read of "is any sequence finished" is made once per K steps.

Run on the CPU with one argument, K: 1 | 4 | 12. Prints the region runs per decode of 12 steps, the operators in
the region, and (a line that begins with "~": a timing of this machine) the microseconds per step.
"""

import statistics
import sys
import time

import torch

from ._look import DEEP, region_runs, same


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":
    clock = time.perf_counter
    torch.set_num_threads(1)
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    w = torch.randn(8, 8)

    def one(state):
        h = torch.tanh(state["h"] @ w)
        state["h"].copy_(h * 0.5 + 0.1)
        state["n"].add_(1)

    def steps(state, count):  # COUNT steps and one tensor that says whether to go on
        for _ in range(count):
            one(state)
        return state["n"] < 0

    g = vm(steps, passes=DEEP)

    def _more(state):
        return bool(g(state, K))

    def decode(state):
        for _ in range(12 // K):
            if _more(state):
                break
        return state["h"]

    def decode_eager(state):
        for _ in range(12 // K):
            if bool(steps(state, K)):
                break
        return state["h"]

    def fresh():
        return {"h": torch.ones(4, 8), "n": torch.zeros((), dtype=torch.long)}

    wrong = 0
    with torch.no_grad():
        for n in range(30):
            wrong += not same(decode(fresh()), decode_eager(fresh()))
        before = region_runs(g)
        rounds = []
        for _ in range(9):
            t0 = clock()
            for _ in range(20):
                decode(fresh())
            rounds.append((clock() - t0) / 20 / 12)
    regions = [r for r in vm.regions(g) if r["state"] == "region"]
    print(
        f"K = {K}: {wrong} of 30 decodes differ from eager; region runs per decode of 12 steps: {(region_runs(g) - before) / 180}; operators per region {[r['ops'] for r in regions]}, variants {[r['variants'] for r in regions]}"
    )
    print(
        f"~ K = {K}: {statistics.median(rounds) * 1e6:.1f} microseconds per step (median of nine rounds; {min(rounds) * 1e6:.1f} to {max(rounds) * 1e6:.1f})"
    )
