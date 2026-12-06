"""The helpers a block pass has, exercised in one pass: what it is told about the inputs (types, weights,
float arguments), the values of the traced run, a pattern match, a segment replaced, and verify mode.

Run on the CPU. Prints one line per helper, then torch.vm.explain's view of the region.
"""

import torch

from ._look import EARLY


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(8, 8))

        def forward(self, x, t):
            h = torch.tanh(x @ self.w) * t
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
            return (h.relu() + h.sigmoid()).sum(-1)

    def rms(
        h, eps=1e-6
    ):  # a pattern: a function of tensors, written as the model writes it
        return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)

    def fused_rms(h, eps):
        return h / h.square().mean(-1, keepdim=True).add(eps).sqrt()

    def tour(gm: torch.fx.GraphModule, input_types) -> torch.fx.GraphModule:
        phs = list(gm.graph.find_nodes(op="placeholder"))
        print("vm.kind(tour):", vm.kind(tour))
        print(
            "inputs:",
            [(p.name, repr(t), type(t).__name__) for p, t in zip(phs, input_types)],
        )
        weight = next(
            t for t in input_types if isinstance(t, vm.TensorType) and t.is_const
        )
        print(
            "a weight's type gives the tensor itself: const is net.w:",
            weight.const is net.w,
        )
        x = vm.placeholder(gm, 0)
        print(
            "vm.placeholder(gm, 0):",
            x.name,
            "| dims of its type:",
            input_types[0].dims,
            "| dim 0 seen/lo/hi:",
            (
                input_types[0].dim(0).seen,
                input_types[0].dim(0).lo,
                input_types[0].dim(0).hi,
            ),
        )
        made = vm.materialize(input_types[0])
        print("vm.materialize(type of input 0):", tuple(made.shape), made.dtype)
        tanh = next(
            n
            for n in gm.graph.nodes
            if n.op == "call_function" and n.target is torch.ops.aten.tanh.default
        )
        try:
            print(
                "vm.type_of(gm, input_types, tanh node):",
                vm.type_of(gm, input_types, tanh),
            )
        except AttributeError as e:  # the traced value is still in the node's meta
            print(
                "vm.type_of(gm, input_types, tanh node) raises:",
                e,
                "| the traced value is in tanh.meta['val']:",
                tuple(tanh.meta["val"].shape),
            )
        print(
            "vm.type_of(gm, input_types, input 0):",
            vm.type_of(gm, input_types, x),
            "| vm.nbytes(tanh node):",
            vm.nbytes(tanh),
        )
        print(
            "vm.run_until(gm, tanh node): the traced run's value, shape",
            tuple(vm.run_until(gm, tanh).shape),
        )
        found = vm.match(gm, rms)
        print(
            "vm.match(gm, rms):",
            len(found),
            "match; its eps constant:",
            found[0]["eps"],
            "| nodes:",
            [n.name for n in found[0].nodes],
        )
        found[0].replace(
            fused_rms, (found[0].inputs[0], found[0]["eps"]), rtol=1e-4, atol=1e-6
        )
        segs = vm.segments(gm, split_at=[fused_rms])
        print(
            "vm.segments(gm, split_at=[fused_rms]):",
            [len(s.nodes) for s in segs],
            "nodes before and after the replaced run",
        )
        return gm

    net = Net()
    g = vm(net.forward, passes=(*EARLY, tour), verify=True)
    with torch.no_grad():
        for call in range(9):
            x, t = torch.randn(4, 8), (0.5, 0.75)[call % 2]
            if not torch.allclose(g(x, t), net(x, t), rtol=1e-4, atol=1e-5):
                raise AssertionError(f"call {call} differs from eager")
    print(vm.explain(g, block=1, view="fx"))
