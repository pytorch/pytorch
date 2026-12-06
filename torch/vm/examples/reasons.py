"""The reasons of reference/regions.md that no other example prints, one per mode.

Run on the CPU with one argument (a mode below). Prints the report of the mode's function.
"""

import sys

import torch

from ._look import EARLY, report


__all__: list[str] = []


vm = torch.vm


if __name__ == "__main__":

    def body(x):
        return ((x.sin() * 2).cos() + 1).tanh()

    def tail(y):
        return (y * 3).relu() + y.sigmoid()

    X = lambda call: (torch.randn(4, 8),)  # noqa: E731
    weight = torch.randn(8)
    weight.scale = 2.0  # an attribute the program put on a tensor object
    leaf = torch.randn(8, requires_grad=True)
    SCALE = 2

    def tensor_attr(x):  # refused: it reads a tensor's .scale
        return tail(body(x) * weight.scale)

    def out_range(x):  # refused: an output is a range
        y = tail(body(x))
        return y, range(y.shape[0])

    def nonzero(
        x,
    ):  # refused: it runs aten.nonzero.default, which makes a tensor whose size depends on the data
        y = body(x)
        return tail(y), torch.nonzero(y > 0)

    def mask_index(x):  # refused: it runs aten.index.Tensor, which ...
        y = body(x)
        return tail(y)[y > 0]

    def stand_in(x):  # refused: ... data-sized (aten::geqrf)
        # Before an operator is in a region the engine calls it once, as it was called here, on stand-ins
        # that have sizes and no memory. One that does not run there (its sizes follow memory its kernel
        # reads, or it has no kernel for stand-ins, as this one) is held out of every region.
        y = body(x)
        a, tau = torch.geqrf(y)
        return tail(a) + tau.sum()

    def tolist(x):  # refused: it branches on a value it reads from a tensor
        y = body(x)
        return tail(y) + y.sum().tolist()

    def backward(
        x,
    ):  # not movable: ... runs a backward, which writes .grad and frees the graph it went through
        y = (body(x) * leaf).sum()
        y.backward()
        return y.detach()

    class Double(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 2

        @staticmethod
        def backward(ctx, g):
            return g * 2

    def autograd_function(
        x,
    ):  # not movable: called <method 'apply' of 'torch._C._FunctionBase' objects>
        return tail(Double.apply(body(x)))

    def changing_int(
        x, n
    ):  # refused: it is found by which object (or value) an argument is, and that was another ...
        return (x + n).tanh().cos().sin().exp()

    def changing_size(
        x,
    ):  # refused: most regions traced at its place never ran again ...
        return ((x.sin() + 1).tanh() * x.cos()).exp().sum()

    def float_compared(
        x, t
    ):  # a region per value of t: `values`, and misses on "arg 1 (float)"
        y = body(x)
        if t > 0.6:
            y = y * t
        return tail(y)

    def global_read(
        x,
    ):  # a miss on "read: a namespace or a container" when the global changes
        return tail(body(x) * SCALE)

    def function_mode(x):  # refused: a torch function mode is on
        return tail(body(x))

    class Passes(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    ARGS = {
        "changing_int": (lambda call: (torch.randn(4, 8), call), 12),
        "changing_size": (lambda call: (torch.randn(8 + call),), 70),
        "float_compared": (
            lambda call: (torch.randn(4, 8), (0.5, 0.75, 1.0)[call % 3]),
            12,
        ),
    }
    mode = sys.argv[1] if len(sys.argv) > 1 else "tensor_attr"
    fn = globals()[mode]
    args, calls = ARGS.get(mode, (X, 10))
    g = vm(fn, passes=EARLY)
    for call in range(calls):
        if mode == "global_read":
            SCALE = 5 if call >= 6 else 2
        if mode == "function_mode":
            with Passes():
                g(*args(call))
        else:
            g(*args(call))
    report(g, only=(mode,), width=400)
