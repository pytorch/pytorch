# Times the hierarchical all_reduce and NCCL in CUDA graphs. Run it with
# torchrun from this directory, as hier_all_reduce_multinode.py.

from __future__ import annotations

import argparse
import os
import socket
from datetime import timedelta
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

from hier_all_reduce import HierAllReduce, NetConfig

import torch
import torch.distributed as dist


SIZES: tuple[int, ...] = (4 << 10, 64 << 10, 1 << 20, 8 << 20, 64 << 20, 256 << 20)
DTYPES: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


def graph_us(op: Callable[[], None], iters: int) -> float:
    op()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(iters):
            op()
    graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iters


def communicators(args: argparse.Namespace, node: str | None) -> dict[str, Any]:
    timeout = timedelta(seconds=60)
    config = NetConfig(traffic_class=args.traffic_class, gid_index=args.gid_index)
    variants = {"hier_ls": (False, False), "hier_nvls": (True, False)}
    if args.inexact:
        variants["hier_nvls_inexact"] = (True, True)
    comms: dict[str, Any] = {}
    for name, (nvls, inexact) in variants.items():
        if nvls and not args.nvls:
            continue
        comms[name] = HierAllReduce(
            node=node, timeout=timeout, nvls=nvls, nvls_inexact=inexact, config=config
        )
    return comms


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-nvls", dest="nvls", action="store_false")
    parser.add_argument("--dtype", choices=list(DTYPES), default="bf16")
    parser.add_argument("--sizes", type=int, nargs="*", default=list(SIZES))
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--no-nccl", action="store_true")
    parser.add_argument("--inexact", action="store_true")
    parser.add_argument("--node-per-rank", action="store_true")
    parser.add_argument("--traffic-class", type=int, default=0)
    parser.add_argument("--gid-index", type=int, default=None)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=device)
    node = f"{socket.gethostname()}/{local_rank}" if args.node_per_rank else None
    comms = communicators(args, node)
    dtype = DTYPES[args.dtype]
    rank = dist.get_rank()
    if rank == 0:
        nccl = ".".join(str(v) for v in torch.cuda.nccl.version())
        print(f"torch {torch.__version__}, NCCL {nccl}, {list(comms)}", flush=True)
    for nbytes in args.sizes:
        n = nbytes // dtype.itemsize
        x = torch.randn(n, device=device).to(dtype)
        ops: dict[str, Callable[[], None]] = {
            name: (lambda c=c: c.all_reduce(x)) for name, c in comms.items()
        }
        if not args.no_nccl:
            ops["nccl"] = lambda: dist.all_reduce(x)
        best = dict.fromkeys(ops, float("inf"))
        for _ in range(args.rounds):
            for name, op in ops.items():
                best[name] = min(best[name], graph_us(op, args.iters))
        if rank == 0:
            for name, us in best.items():
                print(f"RESULT impl={name} bytes={nbytes} us={us:.1f}", flush=True)
    for c in comms.values():
        c.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
