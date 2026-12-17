# Checks HierReduceScatter.reduce_scatter_multi on more than one host. Run it
# with torchrun from this directory on each host, as
# hier_all_reduce_multinode.py.

from __future__ import annotations

import argparse
import os
import socket
import sys
from datetime import timedelta

from hier_all_reduce import HierReduceScatter, NetConfig, ReduceOp, testing as T

import torch
import torch.distributed as dist


DTYPES: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float32, torch.float16)
# The output shapes of each list. The input of an output of shape (n, ...) has
# shape (world * n, ...).
LISTS: dict[str, list[tuple[int, ...]]] = {
    "one": [(8, 128)],
    "small_64": [(8, 128)] * 64,
    "mixed": [(512,), (256, 64), (8,), (0,), (1024, 32), (64,), (8, 8)],
    "large": [(3 << 20,), (4096,), (1 << 20,)],
    "block": [(512, 2048), (256, 2048), (256, 2048), (1536, 2048), (512,)],
}


class Checker:
    def __init__(self, comm: HierReduceScatter) -> None:
        self.comm = comm
        self.cases = 0
        self.failures = 0

    def inputs(
        self, shapes: list[tuple[int, ...]], dtype: torch.dtype, seed: int
    ) -> list[list[torch.Tensor]]:
        w = self.comm.world_size
        out = []
        for r in range(w):
            gen = torch.Generator(device="cuda").manual_seed(7919 * r + 31 * seed)
            out.append(
                [
                    torch.randn((w * s[0], *s[1:]), generator=gen, device="cuda").to(
                        dtype
                    )
                    for s in shapes
                ]
            )
        return out

    def expect(self, xs: list[list[torch.Tensor]], op: ReduceOp) -> list[torch.Tensor]:
        c = self.comm
        want = []
        for i, x in enumerate(xs[c.rank]):
            groups = [
                [xs[r][i].view(c.world_size, -1)[c.rank] for r in g] for g in c.nodes
            ]
            want.append(
                T.contract_levels(groups, op).view(
                    x.shape[0] // c.world_size, *x.shape[1:]
                )
            )
        return want

    def check(
        self, name: str, outs: list[torch.Tensor], want: list[torch.Tensor]
    ) -> None:
        torch.cuda.synchronize()
        err = self.comm.error()
        bad = [
            (i, m)
            for i, (o, w) in enumerate(zip(outs, want))
            if (m := T.first_mismatch(o, w))
        ]
        self.cases += 1
        if err is not None or bad:
            self.failures += 1
            print(
                f"rank {self.comm.rank}: {name}: mismatch {bad[:2]}, error {err}",
                flush=True,
            )
        if err is not None:
            raise err


def eager(c: Checker) -> None:
    for dtype in DTYPES:
        for op in ReduceOp:
            for name, shapes in LISTS.items():
                xs = c.inputs(shapes, dtype, int(op))
                outs = [torch.empty(s, dtype=dtype, device="cuda") for s in shapes]
                c.comm.reduce_scatter_multi(outs, xs[c.comm.rank], op)
                c.check(f"{dtype}/{op.name}/{name}", outs, c.expect(xs, op))


def graphs(c: Checker) -> None:
    for name in ("mixed", "large"):
        shapes = LISTS[name]
        ins = [x.clone() for x in c.inputs(shapes, torch.bfloat16, 0)[c.comm.rank]]
        outs = [torch.empty(s, dtype=torch.bfloat16, device="cuda") for s in shapes]
        c.comm.reduce_scatter_multi(outs, ins)
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            c.comm.reduce_scatter_multi(outs, ins)
        torch.cuda.synchronize()
        for step in range(20):
            xs = c.inputs(shapes, torch.bfloat16, 1000 + step)
            for x, new in zip(ins, xs[c.comm.rank]):
                x.copy_(new)
            graph.replay()
            c.check(f"graph/{name}/{step}", outs, c.expect(xs, ReduceOp.SUM))


def run_ahead(c: Checker) -> None:
    for name in ("one", "mixed", "large"):
        shapes = LISTS[name]
        xss = [c.inputs(shapes, torch.float32, 100 + k) for k in range(10)]
        outss = [[torch.empty(s, device="cuda") for s in shapes] for _ in xss]
        torch.cuda.synchronize()
        dist.barrier()
        for xs, outs in zip(xss, outss):
            c.comm.reduce_scatter_multi(outs, xs[c.comm.rank])
        for k, (xs, outs) in enumerate(zip(xss, outss)):
            c.check(f"run_ahead/{name}/{k}", outs, c.expect(xs, ReduceOp.SUM))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--node-per-rank", action="store_true")
    parser.add_argument("--part-mib", type=int, default=0, help="0: the default")
    parser.add_argument("--traffic-class", type=int, default=0)
    parser.add_argument("--gid-index", type=int, default=None)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=300))
    node = f"{socket.gethostname()}/{local_rank}" if args.node_per_rank else None
    config = NetConfig(traffic_class=args.traffic_class, gid_index=args.gid_index)
    comm = HierReduceScatter(
        node=node,
        timeout=timedelta(seconds=60),
        part_bytes=(args.part_mib << 20) or None,
        config=config,
    )
    if comm.rank == 0:
        print(f"{comm}; nodes {comm.nodes}", flush=True)
    c = Checker(comm)
    eager(c)
    graphs(c)
    run_ahead(c)
    print(f"rank {comm.rank}: {c.cases} cases, {c.failures} failures", flush=True)
    comm.close()
    dist.destroy_process_group()
    return 1 if c.failures else 0


if __name__ == "__main__":
    sys.exit(main())
