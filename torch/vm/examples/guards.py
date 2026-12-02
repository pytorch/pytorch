"""Guards a block pass can ask for: vm.guard(gm, node, *checks).

A check on what the region's own guard already pins (dtype, device, sizes, strides) is decided when the
pass runs: it holds (the pass's edit is merged into the current version) or it never can (the pass is
dropped for this region). A check that varies between calls with the same metadata (vm.Aligned, vm.Is,
vm.NotOverlapping, vm.Value) stacks a new version, tried first, with the version below as its fallback.

Run on the CPU with one argument: held | never | aligned | intermediate. Prints torch.vm.explain.
"""

import sys
import warnings

import torch

from ._look import EARLY, same


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":

    def f(x, w):
        return ((x @ w).tanh() * 2 + 1).cos().exp()

    def held(gm, input_types):  # true of every input this region runs on: costs nothing
        vm.guard(gm, vm.placeholder(gm, 0), vm.Dim(0, {4}), vm.Dtype(torch.float32))
        return gm

    def never(
        gm, input_types
    ):  # false for this region: the pass's version could never run
        vm.guard(gm, vm.placeholder(gm, 0), vm.Dim(0, {5}))
        return gm

    def aligned(gm, input_types):  # varies from call to call: a version of its own
        vm.guard(gm, vm.placeholder(gm, 0), vm.Aligned(64))
        return gm

    def intermediate(
        gm, input_types
    ):  # a varying check on a value inside the graph: not supported
        first = next(n for n in gm.graph.nodes if n.op == "call_function")
        vm.guard(gm, first, vm.Aligned(64))
        return gm

    which = sys.argv[1] if len(sys.argv) > 1 else "aligned"
    g = vm(
        f,
        passes=(
            *EARLY,
            {
                "held": held,
                "never": never,
                "aligned": aligned,
                "intermediate": intermediate,
            }[which],
        ),
    )
    w, buffer = torch.randn(8, 8), torch.randn(64)
    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore"
        )  # a pass that raises is skipped with a warning; the note below has it
        for call in range(12):
            # Every other call: a view that starts 16 bytes into a buffer, so not at a multiple of 64.
            x = buffer[4:36].view(4, 8) if call % 2 else torch.randn(4, 8)
            if not same(g(x, w), f(x, w)):
                raise AssertionError(f"call {call} differs from eager")
    for line in vm.explain(g).splitlines():
        # (The clock's lines hold times of this machine.)
        print(("~ " if " us a run " in line else "") + line)
    for v in vm.versions(g):
        print(
            f"version {v.number}: passes {v.passes}, guards {v.guards}, hits {v.hits}, misses {v.misses_by_guard}"
        )
