"""torch.vm.check: is a compiled state still right when the program changes afterwards?

`torch.vm.check(compiled, reference, inputs)` runs the compiled function beside the program as written, first as
they are and then under each change of `torch.vm.check.CHANGES` (a weight updated, a parameter replaced, a hook
registered late, other shapes, `train()`, thread state, ...), in the program's one state, and prints one line per
change. `python -m torch.vm check` is the page.

Run on the CPU with one argument:
    sound         a lowering bound to the weights where they are: every applicable change is `same`
    stale_weight  a kernel that took the weights' VALUES when it was built: right on every call until a weight
                  is updated; the lines of the three changes that update one say where
    hook          the default list and the one change `forward_hook`: the engine runs the program as written
                  once a hook is registered, which is right, and the line says what it costs
"""

import re
import sys

import torch

from ._look import EARLY


__all__: list[str] = []


vm = torch.vm


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.rand(8, 8) + 0.5)
        self.b = torch.nn.Parameter(torch.rand(8))

    def forward(self, x):
        return ((torch.mm(x, self.w) + self.b).tanh() * 2 + 1).cos()


def _bound(gm, input_types):
    # The weights are read where they are: an update in place is seen.
    def make(constants):
        return lambda *inputs: gm.forward(*inputs, *constants)

    return vm.lower_to(gm, bind=make)


def _stale(gm, input_types):
    # The weights' values as they were when the lowering was bound.
    def make(constants):
        frozen = [c.detach().clone() for c in constants]
        return lambda *inputs: gm.forward(*inputs, *frozen)

    return vm.lower_to(gm, bind=make)


def _inputs(i, shape=(4, 8)):
    return (torch.randn(*shape, generator=torch.Generator().manual_seed(i)),)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "sound"
    torch.manual_seed(0)
    model = _Net()

    def step(x):
        return model(x)

    block = {"sound": (_bound,), "stale_weight": (_stale,), "hook": ()}[which]
    compiled = vm(step, passes=(*EARLY, *block))
    how = {"changes": ["forward_hook"]} if which == "hook" else {}
    before = [(p.detach().clone(), p._version) for p in model.parameters()]
    with torch.no_grad():
        report = vm.check(compiled, step, _inputs, **how)
    # The seconds are the machine's: they go to a line of their own.
    text = re.sub(r"; \d+\.\d\d s\]", "]", str(report))
    print(re.sub(r"; \d+\.\d s\n$", "\n", text), end="")
    print(f"ok: {report.ok}; changes on the standard list: {len(vm.check.CHANGES)}")
    differ = [r["name"] for r in report.rows if r["verdict"] == "differs"]
    print(f"differs under: {differ}")
    same = all(
        torch.equal(p, was) and p._version == version
        for p, (was, version) in zip(model.parameters(), before)
    )
    print(f"the weights and their version counters are as they were: {same}")
    print(f"~ the check took {report.seconds:.1f} s")
