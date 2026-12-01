"""Measure OpOverload forwarding separately from the underlying callable."""

from statistics import median
from timeit import Timer
from unittest.mock import patch

import torch


def report(label, statement, namespace):
    timer = Timer(statement, globals=namespace)
    timer.timeit(20_000)
    samples = timer.repeat(repeat=7, number=200_000)
    print(f"{label}: {median(samples) * 1e9 / 200_000:.1f} ns/call")


def select_args(a, b, c, d, e, f, g, h, i, j):
    return a, e, j


def main():
    args = tuple(torch.tensor(i) for i in range(10))
    op = torch.ops.aten._assert_scalar.default
    # A cheap Python target isolates forwarding without timing an ATen kernel.
    with patch.object(op, "_op", select_args):
        report("direct Python callable", "f(*args)", {"f": select_args, "args": args})
        report("wrapped Python callable", "op(*args)", {"op": op, "args": args})

    alias = torch.ops.aten.alias.default
    namespace = {"op": alias, "x": args[0]}
    report("ATen alias, positional", "op(x)", namespace)
    report("ATen alias, keyword", "op(self=x)", namespace)


if __name__ == "__main__":
    main()
