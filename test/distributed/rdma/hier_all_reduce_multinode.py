# Checks the hierarchical all_reduce on more than one host. Run it with torchrun
# from this directory on each host, for example with 2 GPUs on each of 2 hosts:
#
#   torchrun --nnodes 2 --nproc-per-node 2 --node-rank N --master-addr HOST \
#     hier_all_reduce_multinode.py --traffic-class 224 --gid-index 3

from __future__ import annotations

import argparse
import os
import socket
import sys
import time
from datetime import timedelta
from typing import Any

from hier_all_reduce import HierAllReduce, NetConfig, ReduceOp, testing as T

import torch
import torch.distributed as dist


DTYPES: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float32, torch.float16)
SIZES: tuple[int, ...] = (
    1,
    2,
    3,
    1000,
    4096,
    32769,
    65537,
    300_000,
    1 << 20,
    3 << 20,
    9 << 20,
    17 << 20,
    33 << 20,
    67_108_871,
)
GRAPH_SIZES: tuple[int, ...] = (2048, 3 << 20, 40 << 20)


def make(rank: int, n: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(7919 * rank + 31 * n + seed)
    return torch.randn(n, generator=gen).to(dtype)


class Checker:
    def __init__(self, comm: HierAllReduce) -> None:
        self.comm = comm
        self.cases = 0
        self.failures = 0

    def expect(self, inputs: list[torch.Tensor], op: ReduceOp) -> torch.Tensor:
        groups = [[inputs[r] for r in g] for g in self.comm.nodes]
        return T.contract_levels(groups, op)

    def check(self, name: str, out: torch.Tensor, expect: torch.Tensor) -> None:
        torch.cuda.synchronize()
        err = self.comm.error()
        out = out.cpu()
        mismatch = T.first_mismatch(out, expect)
        digests: list[Any] = [None] * self.comm.world_size
        dist.all_gather_object(digests, T.digest(out))
        self.cases += 1
        if err is not None or mismatch is not None or len(set(digests)) != 1:
            self.failures += 1
            print(
                f"rank {self.comm.rank}: {name}: mismatch {mismatch}, error {err}, "
                f"{len(set(digests))} different results",
                flush=True,
            )
        if err is not None:
            raise err


def eager(c: Checker, sizes: tuple[int, ...]) -> None:
    comm = c.comm
    for dtype in DTYPES:
        for op in (ReduceOp.SUM, ReduceOp.AVG):
            for n in sizes:
                inputs = [make(r, n, dtype, int(op)) for r in range(comm.world_size)]
                offset = (comm.rank + n) % 3
                buf = torch.empty(n + offset, dtype=dtype, device=comm.device)
                x = buf[offset:]
                x.copy_(inputs[comm.rank])
                comm.all_reduce(x, op)
                c.check(
                    f"all_reduce/{dtype}/{op.name}/{n}/+{offset}",
                    x,
                    c.expect(inputs, op),
                )


def symmetric(c: Checker) -> None:
    comm = c.comm
    if comm.local_size == 1:
        return
    for n in (4096, 1 << 20, 8 << 20):
        inputs = [make(r, n, torch.bfloat16, 5) for r in range(comm.world_size)]
        x = comm.empty(n, torch.bfloat16)
        x.copy_(inputs[comm.rank])
        comm.all_reduce(x)
        c.check(f"symmetric/{n}", x, c.expect(inputs, ReduceOp.SUM))


def graphs(c: Checker) -> None:
    comm = c.comm
    for n in GRAPH_SIZES:
        x = torch.zeros(n, dtype=torch.bfloat16, device=comm.device)
        comm.all_reduce(x)
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            comm.all_reduce(x)
        torch.cuda.synchronize()
        for step in range(100 if n < (8 << 20) else 10):
            inputs = [
                make(r + 10 * step, n, torch.bfloat16, 1)
                for r in range(comm.world_size)
            ]
            x.copy_(inputs[comm.rank])
            graph.replay()
            if step % 10 == 0 or n < (1 << 20):
                c.check(f"graph/{n}/{step}", x, c.expect(inputs, ReduceOp.SUM))


def run_ahead(c: Checker) -> None:
    comm = c.comm
    for n in (1000, 1 << 20, 9 << 20):
        calls = 50 if n < (8 << 20) else 10
        inputs = [
            [make(r + 100 * k, n, torch.float32, 2) for r in range(comm.world_size)]
            for k in range(calls)
        ]
        xs = [inputs[k][comm.rank].to(comm.device) for k in range(calls)]
        torch.cuda.synchronize()
        dist.barrier()
        for x in xs:
            comm.all_reduce(x)
        for k, x in enumerate(xs):
            c.check(f"run_ahead/{n}/{k}", x, c.expect(inputs[k], ReduceOp.SUM))


def missing_rank(comm: HierAllReduce, missing: int) -> bool:
    x = torch.ones(4 << 20, device=comm.device)
    ok = True
    if comm.rank != missing:
        start = time.monotonic()
        comm.all_reduce(x)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        err = comm.error()
        ok = err is not None and elapsed < 30
        print(f"rank {comm.rank}: {elapsed:.1f} s: {err}", flush=True)
    dist.barrier()
    return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="*", default=list(SIZES))
    parser.add_argument("--node-per-rank", action="store_true")
    parser.add_argument("--nvls", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--missing-rank", type=int, default=-1)
    parser.add_argument("--traffic-class", type=int, default=0)
    parser.add_argument("--gid-index", type=int, default=None)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=300))
    node = f"{socket.gethostname()}/{local_rank}" if args.node_per_rank else None
    timeout = timedelta(seconds=5 if args.missing_rank >= 0 else 60)
    config = NetConfig(traffic_class=args.traffic_class, gid_index=args.gid_index)
    comm = HierAllReduce(node=node, timeout=timeout, nvls=args.nvls, config=config)
    if args.missing_rank >= 0:
        ok = missing_rank(comm, args.missing_rank)
        comm.close()
        dist.destroy_process_group()
        return 0 if ok else 1
    if comm.rank == 0:
        print(f"{comm}; nodes {comm.nodes}", flush=True)
    c = Checker(comm)
    eager(c, tuple(args.sizes))
    if not args.quick:
        symmetric(c)
        graphs(c)
        run_ahead(c)
    print(f"rank {comm.rank}: {c.cases} cases, {c.failures} failures", flush=True)
    comm.close()
    dist.destroy_process_group()
    return 1 if c.failures else 0


if __name__ == "__main__":
    sys.exit(main())
