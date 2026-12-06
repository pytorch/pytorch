"""Regions(variants=, keys=): how many regions one place may hold.

A place whose regions differ by WHICH OBJECT an argument is, or by the value of an int (the body of a loop
over layers), keeps them by that key: up to `keys` keys, and up to `variants` input specializations per key.
A place without such a key holds `variants` regions. Past either bound the code runs as it is, uncompiled.

Run on the CPU with one argument: layers | keys | sizes. Prints the place's row.
"""

import sys

import torch

from ._look import EARLY, report, same


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":

    class Layer(torch.nn.Module):
        def __init__(self, k):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((8,), 1.0 + k / 16))

    def stack(layers, x, seen):
        for layer in layers:
            x = (x * layer.weight).tanh().cos().sin() + x
            seen.append(
                1
            )  # a list the caller holds: the loop is no region as a whole, its body is one per layer
        return x

    def shift(x, n):
        return (x + n).tanh().cos().sin().exp()

    which = sys.argv[1] if len(sys.argv) > 1 else "layers"
    if which in ("layers", "keys"):
        layers = [Layer(k) for k in range(12)]
        passes = (
            EARLY if which == "layers" else vm.configure(EARLY, regions={"keys": 5})
        )
        g = vm(stack, passes=passes)
        with torch.no_grad():
            for call in range(8):
                x = torch.randn(4, 8)
                if not same(g(layers, x, []), stack(layers, x, [])):
                    raise AssertionError(f"call {call} differs from eager")
        print(f"12 layers, keys={'128 (default)' if which == 'layers' else 5}:")
        report(g, only=("stack",))
    else:
        # Another input size on every call under one key (the int 5): the place stops at `variants` regions.
        g = vm(shift, passes=vm.configure(EARLY, regions={"variants": 2}))
        for call in range(9):
            x = torch.randn(2 + call, 8)
            if not same(g(x, 5), shift(x, 5)):
                raise AssertionError(f"call {call} differs from eager")
        print("9 input sizes, variants=2:")
        report(g, only=("shift",))
