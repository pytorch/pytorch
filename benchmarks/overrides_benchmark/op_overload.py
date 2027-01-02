"""Measure OpOverload forwarding separately from the underlying callable."""

import argparse
import timeit
from unittest.mock import patch

import torch
from torch.utils.benchmark import Timer


def report(label, statement, namespace, min_run_time):
    timer = Timer(stmt=statement, globals=namespace, timer=timeit.default_timer)
    # Exclude lazy imports in the first custom-op call from block size estimation.
    timer.timeit(1)
    sample = timer.blocked_autorange(min_run_time=min_run_time)
    print(
        f"{label}: {sample.median * 1e9:.1f} ns/call "
        f"(IQR {sample.iqr * 1e9:.1f} ns, {len(sample.times)} replicates)"
    )


def select_args(a, b, c, d, e, f, g, h, i, j):
    return a, e, j


def main(min_run_time):
    args = tuple(torch.tensor(i) for i in range(10))
    op = torch.ops.aten._assert_scalar.default
    # A cheap Python target isolates forwarding without timing an ATen kernel.
    with patch.object(op, "_op", select_args):
        for label, target in (("direct", select_args), ("wrapped", op)):
            namespace = {"fn": target, "args": args, "x": args[0]}
            report(f"{label} Python, unpacked", "fn(*args)", namespace, min_run_time)
            report(
                f"{label} Python, positional",
                "fn(x, x, x, x, x, x, x, x, x, x)",
                namespace,
                min_run_time,
            )
            report(
                f"{label} Python, keyword",
                "fn(x, x, x, x, x, x, x, x, x, j=x)",
                namespace,
                min_run_time,
            )

    alias = torch.ops.aten.alias.default
    namespace = {"op": alias, "x": args[0]}
    report("ATen alias, positional", "op(x)", namespace, min_run_time)
    report("ATen alias, keyword", "op(self=x)", namespace, min_run_time)

    @torch.library.custom_op("overrides_bench::clone_tensor", mutates_args=())
    def clone_tensor(x: torch.Tensor) -> torch.Tensor:
        return x.clone()

    report(
        "custom op, positional",
        "op(x)",
        {"op": torch.ops.overrides_bench.clone_tensor.default, "x": args[0]},
        min_run_time,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-run-time", type=float, default=1.0)
    main(parser.parse_args().min_run_time)
