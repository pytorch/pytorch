"""vm.Unwritten: a pass keeps what it derived from a weight's CONTENT while nothing wrote to the weight.

The pass below keeps a copy of each weight (standing for anything computed from it: a transposed or
concatenated weight, a folded normalization) and computes with the copies. It is a fast-mode pass.

Run on the CPU with one argument, the thing done to the weight before call 7:
    read | write | data | swap | bump | data_ptr | poke
Prints, per call, whether the result equals eager's (Y/N), and what the pass noted.
`poke` is the stated blind spot: a write through an address that left PyTorch BEFORE the guard was placed.
"""

import ctypes
import sys

import torch

from ._look import EARLY


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":
    log = []

    def keeps(gm, input_types):
        kept = {}
        for i, (ph, t) in enumerate(
            zip(gm.graph.find_nodes(op="placeholder"), input_types)
        ):
            if not t.is_const:
                continue
            try:
                vm.guard(gm, ph, vm.Unwritten())  # before the weight is read
            except vm.CannotGuard as e:
                log.append(f"cannot guard: {e}")
                continue
            kept[i] = (
                t.const.detach().clone()
            )  # t.const: the weight itself; the pass may read it, never write it
        if not kept:
            return gm
        log.append("kept a copy")
        run = gm.forward

        def with_copies(*inputs):
            return run(*[kept.get(i, x) for i, x in enumerate(inputs)])

        return vm.lower_to(gm, with_copies)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(8, 8))

        def forward(self, x):
            return (torch.mm(x, self.w).tanh() * 2 + 1).cos()

    which = sys.argv[1] if len(sys.argv) > 1 else "write"
    net = Net()
    address = (
        net.w.data_ptr() if which == "poke" else None
    )  # taken before any guard exists
    g = vm(net.forward, passes=(*EARLY, keeps))
    equal = ""
    with torch.no_grad():
        for call in range(12):
            if call == 7:
                if which == "read":
                    (net.w @ net.w).sum()
                if which == "write":
                    net.w.add_(1)
                if which == "data":
                    net.w.data.add_(1)
                if which == "swap":
                    net.w.data = torch.randn(8, 8)
                if (
                    which == "bump"
                ):  # what compiled code does after a write: the version counter alone
                    torch.autograd.graph.increment_version(net.w)
                if (
                    which == "data_ptr"
                ):  # the address handed out: from here on a write could not be seen
                    net.w.data_ptr()
                if which == "poke":
                    ctypes.memset(address, 0, net.w.numel() * net.w.element_size())
            x = torch.randn(4, 8)
            equal += "Y" if torch.equal(g(x), net(x)) else "N"
    print(f"{which}: equal to eager per call {equal}")
    print("the pass noted:", log)
    for r in vm.regions(g):
        if r["state"] == "region":
            print(f"region: {r['variants']} variant(s), misses {r['misses']}")
