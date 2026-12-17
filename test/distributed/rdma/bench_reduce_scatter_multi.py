# Times HierReduceScatter.reduce_scatter_multi against NCCL in CUDA graphs: a
# loop of reduce_scatter_tensor calls, the same calls in a coalescing manager
# (one NCCL group), and torch._chunk_cat into one buffer followed by one
# reduce_scatter_tensor (FSDP2). Run it with torchrun from this directory, as
# hier_all_reduce_multinode.py. Before each timed row, each variant must give
# the exact sum of integer-valued inputs.

from __future__ import annotations

import argparse
import os
import socket
import statistics
from datetime import timedelta
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

from hier_all_reduce import HierReduceScatter, NetConfig

import torch
import torch.distributed as dist


DTYPES: dict[str, torch.dtype] = {"bf16": torch.bfloat16, "fp32": torch.float32}


def _block(h: int, kv: int, ffn: int) -> list[tuple[int, ...]]:
    # q, k, v, o, gate, up, down and the two norms of a transformer block.
    return [(h, h), (kv, h), (kv, h), (h, h), (ffn, h), (ffn, h), (h, ffn), (h,), (h,)]


def _moe_block(h: int, q: int, kv: int, experts: int, ffn: int, local: int):
    # q, k, v, o, the router, the gate, up and down weights of the local
    # experts (stacked on dim 0) and the two norms of an MoE block.
    e = local * ffn
    return [
        (q, h),
        (kv, h),
        (kv, h),
        (h, q),
        (experts, h),
        (e, h),
        (e, h),
        (local * h, ffn),
        (h,),
        (h,),
    ]


# Each workload gives the shapes of the full tensors. Dim 0 is cut in world
# size shards, so the shards of the uniform workloads do not depend on it.
WORKLOADS: dict[str, Callable[[int], list[tuple[int, ...]]]] = {
    **{
        f"uniform_small:{n}": (lambda w, n=n: [(w * 8, 128)] * n)
        for n in (1, 2, 4, 8, 16, 32, 64)
    },
    **{f"uniform_mid:{n}": (lambda w, n=n: [(w * 512, 128)] * n) for n in (1, 8)},
    **{f"uniform_large:{n}": (lambda w, n=n: [(w * 1024, 2048)] * n) for n in (1, 4)},
    "qwen_block": lambda w: _block(2048, 1024, 6144),
    "llama3_8b_block": lambda w: _block(4096, 1024, 14336),
    # Qwen3-235B-A22B, 128 experts sliced for EP=8 (16 local experts).
    "qwen3_235b_block_ep8": lambda w: _moe_block(4096, 8192, 512, 128, 1536, 16),
}


def graph_us(op: Callable[[], None], iters: int, rounds: int) -> float:
    """
    Median over rounds of the slowest rank's time per call. A graph holds one
    call and replays ``iters`` times back to back. In NCCL 2.32.6, the time of
    each NCCL kernel grows with the number of NCCL kernels in the graph (64
    reduce-scatters of 4 KiB on 2 GPUs: 17 us each in a graph of one call, 95
    us each in a graph of 20 calls).
    """
    op()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        op()
    graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(rounds):
        dist.barrier()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            graph.replay()
        end.record()
        end.synchronize()
        us = torch.tensor([start.elapsed_time(end) * 1000 / iters], device="cuda")
        dist.all_reduce(us, op=dist.ReduceOp.MAX)
        times.append(float(us))
    return statistics.median(times)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=list(DTYPES), default="fp32")
    parser.add_argument("--workloads", nargs="*", default=list(WORKLOADS))
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--no-nccl", action="store_true")
    parser.add_argument("--part-mib", type=int, default=0, help="0: the default")
    parser.add_argument("--node-per-rank", action="store_true")
    parser.add_argument("--traffic-class", type=int, default=0)
    parser.add_argument("--gid-index", type=int, default=None)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    node = f"{socket.gethostname()}/{local_rank}" if args.node_per_rank else None
    config = NetConfig(traffic_class=args.traffic_class, gid_index=args.gid_index)
    comm = HierReduceScatter(
        node=node,
        timeout=timedelta(seconds=60),
        part_bytes=(args.part_mib << 20) or None,
        config=config,
    )
    dtype = DTYPES[args.dtype]
    if rank == 0:
        nccl = ".".join(str(v) for v in torch.cuda.nccl.version())
        print(f"torch {torch.__version__}, NCCL {nccl}, {comm}", flush=True)
    for name in args.workloads:
        shapes = WORKLOADS[name](world)
        # Integer values in [-8, 8): every partial sum is exact in bf16.
        gen = torch.Generator(device=device).manual_seed(17)
        full = [
            [
                torch.randint(-8, 8, s, generator=gen, device=device, dtype=torch.int16)
                for s in shapes
            ]
            for _ in range(world)
        ]
        ins = [t.to(dtype) for t in full[rank]]
        want = [
            sum(f[i] for f in full).chunk(world)[rank].to(dtype)
            for i in range(len(shapes))
        ]
        outs = [torch.empty_like(w) for w in want]
        ops: dict[str, Callable[[], None]] = {
            "hier": lambda: comm.reduce_scatter_multi(outs, ins)
        }
        if not args.no_nccl:
            packed_out = torch.empty(
                sum(w.numel() for w in want), dtype=dtype, device=device
            )

            def loop() -> None:
                for o, x in zip(outs, ins):
                    dist.reduce_scatter_tensor(o, x)

            def coalesced() -> None:
                with dist._coalescing_manager(device=device):
                    for o, x in zip(outs, ins):
                        dist.reduce_scatter_tensor(o, x)

            def packed() -> None:
                buf = torch._chunk_cat(ins, dim=0, num_chunks=world)
                dist.reduce_scatter_tensor(packed_out, buf.view(-1))

            def pack_copy() -> None:
                torch._chunk_cat(ins, dim=0, num_chunks=world)

            # The copy of packed alone, with no collective.
            ops.update(
                nccl_loop=loop,
                nccl_coalesced=coalesced,
                nccl_packed=packed,
                pack_copy=pack_copy,
            )
        nbytes = sum(w.numel() * w.element_size() for w in want)
        for impl, op in ops.items():
            for o in outs:
                o.fill_(-1)
            op()
            torch.cuda.synchronize()
            if impl == "pack_copy":
                exact = True
            elif impl == "nccl_packed":
                views = torch.split(packed_out, [w.numel() for w in want])
                exact = all(
                    torch.equal(v.view(w.shape), w) for v, w in zip(views, want)
                )
            else:
                exact = all(torch.equal(o, w) for o, w in zip(outs, want))
            flags = torch.tensor([int(exact)], device=device)
            dist.all_reduce(flags, op=dist.ReduceOp.MIN)
            if not int(flags):
                raise RuntimeError(f"{impl} {name}: a rank has a wrong result")
            us = graph_us(op, args.iters, args.rounds)
            if rank == 0:
                print(
                    f"RESULT workload={name} tensors={len(shapes)} shard_bytes={nbytes} "
                    f"dtype={args.dtype} impl={impl} us={us:.1f}",
                    flush=True,
                )
    comm.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
