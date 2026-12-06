"""A lowering bound to a region's weights: vm.lower_to(gm, bind=make).

`make(constants)` is called with the region's weights (the inputs whose type is_const) and returns the
callable of the OTHER inputs. The engine calls it when the region starts to use the lowering and again
before a call at which a weight's memory is somewhere else; a weight written in place causes no new bind.

Run on the CPU. Prints the order of the graph's inputs, then per call what the lowering was asked to do.
"""

import torch

from ._look import EARLY, same


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":
    log = []

    def bound(gm, input_types):
        print(
            "inputs of the graph:",
            [
                (p.name, "weight" if t.is_const else "input")
                for p, t in zip(gm.graph.find_nodes(op="placeholder"), input_types)
            ],
        )

        def make(constants):
            where = [
                vm.address(c) for c in constants
            ]  # vm.address: where a tensor is, without handing its memory out
            log.append(f"bind({len(constants)} weights)")

            def call(*inputs):
                # Between two binds the weights are the same tensors at the same addresses.
                if [vm.address(c) for c in constants] != where:
                    raise AssertionError("a weight is not where it was bound")
                log.append(f"call({len(inputs)} input)")
                return gm.forward(
                    *inputs, *constants
                )  # the graph takes its inputs first, then its weights

            return call

        return vm.lower_to(gm, bind=make)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(8, 8))
            self.b = torch.nn.Parameter(torch.randn(8))

        def forward(self, x):
            return ((torch.mm(x, self.w) + self.b).tanh() * 2 + 1).cos()

    net = Net()
    g = vm(net.forward, passes=(*EARLY, bound))
    with torch.no_grad():
        for call in range(12):
            what = ""
            if call == 6:
                net.w.add_(1)
                what = "  <- net.w.add_(1) before this call"
            if call == 9:
                net.w.data = torch.randn(8, 8)
                what = "  <- net.w.data = ... before this call"
            x = torch.randn(4, 8)
            del log[:]
            if not same(g(x), net(x)):
                raise AssertionError(f"call {call} differs from eager")
            print(f"call {call}: {', '.join(log) or 'no region yet'}{what}")
