"""Diagnose with torch.vm.regions: one function with the usual things that end a region.

Run on the CPU, a few seconds. Prints, for the function `step` below: its regions (the five operators in front
of the `print`; the nine in front of the branch on a tensor; the callee that stores into a slice of a tensor it
made), and one line per place that is no region, with the engine's reason.
"""

import torch

from ._look import EARLY, report, same


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":

    class Box:
        scale = 2.0
        seen = None

    box = Box()

    def body(x):  # five operations: a region of its own if nothing above it takes it
        return ((x.sin() * 2).cos() + 1).tanh()

    def decode(y):  # stores into a slice of a tensor it made itself: a region
        made = y - 1
        made[:, :3] = made[:, :3].tanh() * 2
        return made

    def step(x):
        y = body(x)
        print(
            end=""
        )  # a C function the engine has no word about: the region ends in front of it
        y = (y * 3).relu() + y.sigmoid()
        y = (
            (y - 1).abs().sqrt()
        )  # these seven operators and the comparison are a region that ends at the read
        if (y > 0.5).any():  # a branch on a tensor's value: not movable
            y = y * box.scale  # one operation: too small
        box.seen = y.shape[
            -1
        ]  # a store on an object that was there before: the block is refused, with its line
        z = decode(y)
        return z.exp()  # one operation: too small

    g = vm(step, passes=EARLY)
    for call in range(9):
        x = torch.randn(4, 8)
        if not same(g(x), step(x)):
            raise AssertionError(f"call {call} differs from eager")
    report(g, only=("step", "body", "decode"))
