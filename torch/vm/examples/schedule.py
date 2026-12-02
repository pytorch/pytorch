"""When regions form: the schedule in the pass list, and why a short one can show nothing.

PureCalls(rounds=5) widens "only computes" through calls, a level per round, in the calls just before
Regions(at=24, observe=4) starts looking; regions are traced from call 24 on. A look taken before that, or
with a list that cuts the rounds, reports every layer of a model as "too small" and no region above them.

Run on the CPU with one argument:
    one_round   regions at call 3 after ONE round (the short list of the engine's own tests): no region
    five_rounds regions at call 8 after five rounds: one region for the whole model
    stock       vm.DEFAULT_PASSES as they are, 40 calls: the same one region, from call 24
(How many rounds a model needs depends on its code: the same tower with a list of its layers' results,
where every second layer adds the result before it (`if len(seen) % 2: x = x + seen[-1]`, then
`seen.append(x)`), is one region after one round, as a span of its forward.)
"""

import sys

import torch
import torch.nn as nn

from ._look import DEEP, EARLY, report, same


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":

    class Layer(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(width, width, 3, padding=1)
            self.norm = nn.BatchNorm2d(width)

        def forward(self, x):
            return torch.relu(self.norm(self.conv(x)))

    class Tower(nn.Module):
        def __init__(self, depth=5, width=4):
            super().__init__()
            self.layers = nn.ModuleList([Layer(width) for _ in range(depth)])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    which = sys.argv[1] if len(sys.argv) > 1 else "stock"
    model = Tower().eval()

    def call(
        *args, **kwargs
    ):  # what a harness hands a compiler: a closure that calls the model
        return model(*args, **kwargs)

    passes, calls = {
        "one_round": (EARLY, 12),
        "five_rounds": (DEEP, 14),
        "stock": (vm.DEFAULT_PASSES, 40),
    }[which]
    g = vm(call, passes=passes)
    with torch.no_grad():
        for n in range(calls):
            x = torch.randn(2, 4, 8, 8)
            if not same(g(x), model(x)):
                raise AssertionError(f"call {n} differs from eager")
    listed = [r for r in vm.regions(g) if r["state"] == "region"]
    small = [r for r in vm.regions(g) if r["state"] == "too small"]
    print(
        f"{which}: {calls} calls, {len(listed)} region(s), {len(small)} place(s) too small"
    )
    report(g, only=("call", "Tower.", "Layer."))
