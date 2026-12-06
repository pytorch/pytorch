"""What a pass list makes of a graph is SHARED by the regions that have the same graph: six layers of one
class are six regions, and a block pass runs once for all of them, unless it says that its output depends
on a weight: it reads `input_types[i].const`.

Run on the CPU with one argument:
    plain     a pass that only returns the graph: runs once for six layers
    const     a pass that closes over the weight it read through `.const`: runs once per layer, right
    example   WRONG ON PURPOSE: a pass that closes over the traced run's weight tensor taken from
              gm.meta["vm_example_inputs"]: runs once, and five layers compute with the first layer's weight
"""

import sys

import torch

from ._look import EARLY, same


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":
    ran = []

    class Layer(torch.nn.Module):
        def __init__(self, k):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((8,), 1.0 + k / 16))

    def stack(layers, x, seen):
        for layer in layers:
            x = (x * layer.weight).tanh().cos().sin() + x
            seen.append(
                1
            )  # keeps the loop from being one region: its body is one region per layer
        return x

    which = sys.argv[1] if len(sys.argv) > 1 else "const"

    def a_pass(gm, input_types):
        ran.append(1)
        if which == "plain":
            return gm
        i = next(i for i, t in enumerate(input_types) if t.is_const)
        weight = (
            gm.meta["vm_example_inputs"][i]
            if which == "example"
            else input_types[i].const
        )
        run = gm.forward

        def with_weight(
            *inputs,
        ):  # computes with the weight the pass saw, whatever it is handed
            return run(*inputs[:i], weight, *inputs[i + 1 :])

        return vm.lower_to(gm, with_weight)

    layers = [Layer(k) for k in range(6)]
    g = vm(stack, passes=(*EARLY, a_pass))
    wrong = 0
    with torch.no_grad():
        for call in range(8):
            x = torch.randn(4, 8)
            wrong += not same(g(layers, x, []), stack(layers, x, []))
    print(
        f"{which}: the pass ran {len(ran)} time(s) for 6 layers; {wrong} of 8 calls differ from eager"
    )
