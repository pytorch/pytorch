"""vm.swap_checked compares a kernel with the nodes it replaces on the traced run's own tensors. Those are the
program's tensors after the traced run, so the check runs no operator again that writes one of them (or draws): a
graph that writes a tensor of the program in place (a counter, a cache) leaves it as eager does, and a kernel
whose value depends on what such a tensor held BEFORE the write cannot be checked and is left out, with a row
in vm.explain.

Run on the CPU with one argument:
    plain          no such pass in the list (the control): the counter is eager's
    checked        a block pass that puts torch.sin in the place of the graph's sin through vm.swap_checked; the
                   sin does not read the counter: the kernel is put in, the counter is eager's
    before_write   the same pass on a forward whose sin reads the counter in front of the write: the kernel is
                   left out, the nodes run as traced, the counter is eager's
"""

import sys

import torch


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "checked"

    class Counted(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(()))
            self.w = torch.nn.Parameter(torch.ones(8))

        def forward(self, x):
            if which == "before_write":
                y = (x * self.count).sin()  # reads the counter in front of the write
                self.count.add_(1)
                return (y * self.w).cos().tanh().exp()
            self.count.add_(1)  # program state written in place
            return ((x * self.w).sin() * self.count).cos().tanh().exp()

    def same_sin(
        gm, input_types
    ):  # a kernel with the same values as the node it replaces
        kernels = [
            vm.Kernel([n], torch.sin, (n.args[0],))
            for n in gm.graph.nodes
            if n.op == "call_function" and "sin" in str(n.target)
        ]
        put = vm.swap_checked(gm, kernels)
        print(
            f"the pass asked for {len(kernels)} kernel(s); {sum(p is not None for p in put)} put in"
        )
        return gm

    torch.manual_seed(0)
    eager, compiled = Counted(), Counted()
    passes = vm.DEFAULT_PASSES if which == "plain" else (*vm.DEFAULT_PASSES, same_sin)
    g = vm(
        lambda x: compiled(x),
        passes=vm.configure(passes, regions={"at": 3, "observe": 1}, pure_calls=1),
    )
    rows = []
    with torch.no_grad():
        for call in range(12):
            x = torch.randn(4, 8)
            want, got = eager(x), g(x)
            rows.append(
                (
                    float(eager.count),
                    float(compiled.count),
                    bool(torch.equal(want, got)),
                )
            )
    print(
        f"{which}: the counter after 12 calls: eager {rows[-1][0]:.0f}, torch.vm {rows[-1][1]:.0f}; calls whose result differs from eager: {sum(not ok for _, _, ok in rows)} of 12"
    )
    for line in vm.explain(g).splitlines():
        if "not put in" in line:
            print("vm.explain:", line.strip())
