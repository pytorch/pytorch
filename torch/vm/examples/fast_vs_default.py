"""vm.DEFAULT_PASSES against vm.FAST: what each list is and what each promises.

The default list is the engine's own passes: regions run the aten operations of their trace, so results are
eager's bit for bit. vm.FAST is the default list plus two block passes: vm.passes.static_parameters and
vm.passes.Inductor({"triton.cudagraphs": True}); its results are Inductor's (close to eager, not equal).

Run on the CPU with one argument: default | fast | inductor. (No GPU here: on the CPU the CUDA-graph setting
has nothing to capture, so `fast` shows the lowering and its numerics, not its speed.)
Prints whether ten calls were bit for bit eager's, the largest difference, and the region's version.
"""

import sys

import torch

from ._look import inductor_cache


__all__: list[str] = []


if __name__ == "__main__":
    inductor_cache()

    vm = torch.vm

    def f(x, w):
        y = (x @ w).tanh() * 2 + 1
        return (y.cos().exp() / (1 + y * y)).sum(-1)

    which = sys.argv[1] if len(sys.argv) > 1 else "default"
    torch.manual_seed(0)
    base = {
        "default": vm.DEFAULT_PASSES,
        "fast": vm.FAST,
        "inductor": (*vm.DEFAULT_PASSES, vm.passes.Inductor()),
    }[which]
    print(
        which,
        "=",
        [
            getattr(p, "name", None) or getattr(p, "__name__", None) or repr(p)
            for p in base
        ],
    )
    g = vm(f, passes=vm.configure(base, regions={"at": 3, "observe": 1}, pure_calls=1))
    w = torch.randn(8, 8)
    exact, worst = True, 0.0
    for call in range(10):
        x = torch.randn(4, 8)
        got, want = g(x, w), f(x, w)
        exact &= bool(torch.equal(got, want))
        worst = max(worst, (got - want).abs().max().item())
    print(f"bit for bit eager's: {exact}; largest difference {worst:.3g}")
    print(vm.explain(g, block=1))
