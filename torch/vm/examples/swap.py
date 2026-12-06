"""vm.swap: a run of aten operations replaced by one call of a kernel, checked against the run it replaced.

Run on the CPU with one argument: right | wrong. Prints which calls ran the kernel and, for `wrong`, the
vm.Mismatch that the check raises out of the call.
"""

import sys

import torch

from ._look import EARLY


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":
    OPS = [
        "pow",
        "mean",
        "add",
        "rsqrt",
        "mul",
    ]  # as the dispatcher names them, overloads left out

    def model(x, w):
        h = torch.tanh(x @ w)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
        return (h.relu() + h.sigmoid()).sum(-1)

    calls = []

    def rms_norm(
        h,
    ):  # called with what the run takes from outside, returns what it gives to what follows
        calls.append(tuple(h.shape))
        out = h / h.square().mean(-1, keepdim=True).add(1e-6).sqrt()
        return out * 1.5 if WRONG else out

    WRONG = len(sys.argv) > 1 and sys.argv[1] == "wrong"
    torch.manual_seed(0)
    g = vm(
        model, passes=(*EARLY, vm.swap(OPS, rms_norm))
    )  # check=True: the first 8 calls of the region
    w = torch.randn(8, 8)
    for call in range(9):
        x = torch.randn(4, 8)
        before = len(calls)
        try:
            ok = torch.allclose(g(x, w), model(x, w), rtol=1e-4, atol=1e-5)
            print(
                f"call {call}: kernel ran {len(calls) - before} time(s), close to eager: {ok}"
            )
        except vm.Mismatch as e:
            print(f"call {call}: vm.Mismatch: {e}")
            break
    print(vm.explain(g, block=1))
