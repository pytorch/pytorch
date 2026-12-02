"""A training step: where vm.passes.Autograd() and vm.passes.Partition() sit in the list, and which graph a
block pass sees at each position.

    (*cfg passes, A, vm.passes.Autograd(), B, vm.passes.Partition(), C)
    A sees each region's forward graph; B the joint graph (forward and backward together); C the forward
    graph and the backward graph that Partition made of it, one at a time (vm.passes.Inductor goes here).

Run on the CPU. Prints the stages the same looking pass was called on, and that the gradients are eager's.
"""

import warnings

import torch

from ._look import EARLY


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":
    seen = []

    def stage(gm, input_types):  # a block pass that only notes which graph it was given
        seen.append(gm.meta.get("vm_stage"))
        return gm

    w = torch.randn(8, 8, requires_grad=True)

    def loss(x):
        y = (((x @ w).sin() * 2).cos() + 1).tanh()
        return ((y * 3).relu() + y.sigmoid()).sum()

    g = vm(
        loss,
        passes=(
            *EARLY,
            stage,
            vm.passes.Autograd(),
            stage,
            vm.passes.Partition(),
            stage,
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore"
        )  # AOT Autograd warns that a pass's graph takes no boxed arguments
        for call in range(9):
            x = torch.randn(4, 8)
            (mine,) = torch.autograd.grad(g(x), w)
            (eagers,) = torch.autograd.grad(loss(x), w)
            if not torch.allclose(mine, eagers, rtol=1e-4, atol=1e-5):
                raise AssertionError(f"call {call} differs from eager")
    print("the gradients of nine calls are eager's (rtol 1e-4)")
    print("stages the pass was called on:", seen)
    print(vm.explain(g, block=1))
