"""A repeated block compiled once: vm.passes.InductorSegments in the place of vm.passes.Inductor.

A stack of six layers alike is one region. vm.passes.Inductor hands all of its operators to Inductor;
vm.passes.InductorSegments cuts the graph into consecutive pieces, compiles each KIND of piece once (the
layer, what stands in front of the layers, what stands behind them) and runs the pieces in order. What it
did is a row of torch.vm.explain. A second stack of other layers of the same kind then compiles nothing.

What a cut costs: Inductor fuses no kernel across it. The row has the kernel calls of the pieces' code, and
with whole=True the count of the code for the whole graph beside it (that compiles the whole graph too, so
it is for a look, not for a build).

Run on the CPU. Prints the rows, that twelve calls give what the whole lowering gives bit for bit and what
eager gives, that the caches and counters the layers write are the whole lowering's, and what the second
stack compiled. Lines that begin with "~" are timings.
"""

import re
import time

import torch

from ._look import DEEP, inductor_cache


__all__: list[str] = []


vm = torch.vm
D = 8


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.LayerNorm(D)
        self.up, self.down = torch.nn.Linear(D, D), torch.nn.Linear(D, D)
        self.register_buffer("cache", torch.zeros(16, D))
        self.register_buffer("at", torch.zeros((), dtype=torch.long))

    def forward(self, x):
        h = self.down(torch.nn.functional.silu(self.up(self.norm(x))))
        self.cache.index_copy_(0, self.at.reshape(1), h[:1])  # a cache written by index
        self.at.add_(1).remainder_(16)
        return x + h + self.cache.mean(0)


class _Stack(torch.nn.Module):
    def __init__(self, count):
        super().__init__()
        self.embed = torch.nn.Linear(D, D)
        self.layers = torch.nn.ModuleList(_Layer() for _ in range(count))
        self.head = torch.nn.Linear(D, 3)

    def forward(self, x):
        x = self.embed(x)
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


class _Differ(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = (
            torch.nn.Linear(D, 12),
            torch.nn.Linear(12, 5),
            torch.nn.Linear(5, 3),
        )

    def forward(self, x):
        return self.c(self.b(self.a(x).tanh()).relu())


def _stacks(count, seed):
    made = []
    for _ in range(count):
        torch.manual_seed(seed)
        made.append(_Stack(6).eval())
    return made


def _row(fn):
    """The lowering's row of torch.vm.explain(fn), without its seconds."""
    said = [line for line in vm.explain(fn).splitlines() if "lowered" in line]
    return re.sub(r" in [0-9.]+ s", "", said[0].split("(forward): ")[1])


if __name__ == "__main__":
    inductor_cache()
    whole_stack, pieces_stack, eager = _stacks(3, seed=0)
    pieces = vm.passes.InductorSegments(whole=True)
    whole = vm(whole_stack.forward, passes=(*DEEP, vm.passes.Inductor()))
    lowered = vm(pieces_stack.forward, passes=(*DEEP, pieces))
    seconds = {whole: 0.0, lowered: 0.0}
    equal = close = 0
    with torch.no_grad():
        for call in range(24):
            x = torch.randn(2, D)
            got = []
            for fn in (whole, lowered):
                began = time.perf_counter()
                got.append(fn(x))
                seconds[fn] = max(seconds[fn], time.perf_counter() - began)
            if call >= 12:
                equal += bool(torch.equal(got[0], got[1]))
                close += bool(torch.allclose(got[1], eager(x), rtol=1e-4, atol=1e-5))
            else:
                eager(x)
            if call == 11:
                before = [
                    [b._version for b in s.buffers()]
                    for s in (whole_stack, pieces_stack)
                ]
    print("vm.passes.InductorSegments:", _row(lowered))
    print(
        f"its pieces: {pieces.compiled} compiled, {pieces.remembered} remembered; graphs lowered in pieces {pieces.in_pieces}, whole {pieces.whole_graphs}"
    )
    print(
        f"calls 13 to 24: equal to vm.passes.Inductor bit for bit: {equal} of 12; within 1e-4 of eager: {close} of 12"
    )
    moved = [
        [b._version - v for b, v in zip(s.buffers(), was)]
        for s, was in zip((whole_stack, pieces_stack), before)
    ]
    states = zip(whole_stack.buffers(), pieces_stack.buffers())
    print(
        "the layers' caches and counters after 24 calls are the whole lowering's:",
        all(bool(torch.equal(a, b)) for a, b in states),
        "and their version counters moved alike over calls 13 to 24:",
        moved[0] == moved[1],
    )
    print(
        f"~ the call that built the region: vm.passes.Inductor {seconds[whole]:.2f} s, vm.passes.InductorSegments {seconds[lowered]:.2f} s (it compiled the whole graph too, for the count)"
    )
    # Other layers of the same kind: every piece is one the process has compiled.
    (second_stack,) = _stacks(1, seed=1)
    again = vm.passes.InductorSegments()
    second = vm(second_stack.forward, passes=(*DEEP, again))
    with torch.no_grad():
        for _ in range(12):
            second(torch.randn(2, D))
    print("a second stack of six other layers:", _row(second))
    print(f"its pieces: {again.compiled} compiled, {again.remembered} remembered")
    # A stack without a repeat is lowered as vm.passes.Inductor lowers it, and the row says so.
    plain = _Differ().eval()
    third = vm(plain.forward, passes=(*DEEP, vm.passes.InductorSegments()))
    with torch.no_grad():
        for _ in range(12):
            third(torch.randn(2, D))
    print("layers that differ:", _row(third))
