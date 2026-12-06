"""Rows of a batch that finish at different steps: what to hand a step so that ONE region serves every count.

A batch of 8 rows runs a step 12 times; from step to step fewer rows still run (8, 8, 7, 7, ... 3, 3), and a
row that is finished keeps its value. Three ways to tell the step which rows still run, one per mode:
    mask     a bool tensor with one element per row: an input of the region
    count    how many rows still run (they are the first ones), as a 0-d tensor: an input of the region
    sliced   the same count as a Python int that slices the batch: the region is found by that value and
             every count has another size, so each count is a region of its own, traced once
Run on the CPU with one argument. Prints how many of 30 decodes differ from eager, the region runs per step,
and the regions with their variants.
"""

import sys

import torch

from ._look import EARLY, region_runs, report, same


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "mask"
    torch.manual_seed(0)
    w = torch.randn(8, 8)

    def mask(h, alive):
        y = torch.tanh(h @ w) * 0.5 + 0.1
        return torch.where(alive[:, None], y, h)

    def count(h, n):
        alive = torch.arange(h.shape[0]) < n
        y = torch.tanh(h @ w) * 0.5 + 0.1
        return torch.where(alive[:, None], y, h)

    def sliced(h, n):
        y = torch.tanh(h[:n] @ w) * 0.5 + 0.1
        return torch.cat((y, h[n:]))

    fn = {"mask": mask, "count": count, "sliced": sliced}[which]
    g = vm(fn, passes=EARLY)

    def told(
        step,
    ):  # what the step is told at this step: 8, 8, 7, 7, ... rows still run
        n = 8 - step // 2
        if which == "mask":
            return torch.arange(8) < n
        return torch.tensor(n) if which == "count" else n

    def decode(step_fn):
        h = torch.ones(8, 8)
        for step in range(12):
            h = step_fn(h, told(step))
        return h

    wrong = 0
    with torch.no_grad():
        for n in range(30):
            if n == 20:
                before = region_runs(g)
            wrong += not same(decode(g), decode(fn))
    print(
        f"{which}: {wrong} of 30 decodes differ from eager; region runs per step {(region_runs(g) - before) / 120}"
    )
    report(g, only=(which,))
