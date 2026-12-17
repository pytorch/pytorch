# reduce_scatter_multi

`HierReduceScatter.reduce_scatter_multi(outputs, inputs)` is a reduce-scatter
of a list of tensors as one collective. The result is the same as
`reduce_scatter_tensor(outputs[i], inputs[i])` for each i. It does the job of
`ncclReduceScatterMulti` from the coalesced reduce-scatter prototype in NCCL,
but it uses only the two PyTorch parts of `hier_all_reduce` (see README.md):

- Inside a node: `torch.distributed._symmetric_memory` (NVLink through
  `buffer_ptrs`).
- Between nodes: `torch.distributed._rdma`. The GPU writes the mlx5 work
  requests, rings the doorbell and polls the completions.

All device code is CuTe DSL. The code does not use NCCL, NVSHMEM or DOCA.

| Path | Contents |
|---|---|
| `hier_all_reduce/_rs_comm.py` | The communicator. |
| `hier_all_reduce/_pack.py` | The table of the virtual pack. |
| `hier_all_reduce/_rs_local.py` | Level 1, the reduce-scatter on the node. |
| `hier_all_reduce/_rs_net.py` | Level 2, the reduce-scatter on the rail. |
| `../test_rdma_reduce_scatter_multi.py` | The tests on one host. |
| `reduce_scatter_multi_multinode.py` | The check on more than one host. |
| `bench_reduce_scatter_multi.py` | The check and the benchmark against NCCL. |

## Use

```python
import torch.distributed as dist
from hier_all_reduce import HierReduceScatter, ReduceOp  # from test/distributed/rdma

dist.init_process_group("gloo")          # any backend; the control path uses gloo
comm = HierReduceScatter()               # node from the host name
comm.reduce_scatter_multi(outputs, inputs)                 # SUM
comm.reduce_scatter_multi(outputs, inputs, ReduceOp.AVG)
comm.close()
```

The arguments `group`, `device`, `node`, `timeout`, `qps_per_nic` and `config`
are the same as for `HierAllReduce`. `part_bytes` is the part size (default
64 MiB on one node, 32 MiB between nodes).

The rules are the rules of `ncclReduceScatterMulti`:

- One dtype for all tensors: bf16, fp16 or fp32.
- Contiguous tensors on the device of the communicator.
- Input i has `world_size * outputs[i].numel()` elements.
- 16-byte aligned addresses, and each output is a multiple of 16 bytes.
- No output overlaps an input.

Empty tensors are permitted. There is no limit on the number of tensors. The
first call of a layout, dtype and op cannot be in a CUDA graph capture.

## The virtual pack

A reduce-scatter of one packed tensor needs a rank-major buffer: block r of
each tensor, then block r + 1 of each tensor. FSDP2 builds this buffer with
`torch._chunk_cat`. Here the buffer is virtual. Position p of a block is in
tensor i when `PREFIX_i <= p < PREFIX_i + COUNT_i`, in 16-byte vectors. A
16-byte vector is always in one tensor.

For each call, the host writes a table with one row for each tensor (input
address, output address, `PREFIX`, `COUNT`) and an end row. It copies the
table to the GPU on the stream from pinned memory. Thus a CUDA graph capture
records the copy, and the caller's lists can go after the call. A thread finds
the tensor of a position with one load when the position is in the tensor of
its last position. Otherwise it does a binary search of the next rows. The
kernels read the inputs and write the outputs through the table. No kernel
copies the inputs into a packed buffer.

## The two levels

The host cuts the blocks of the pack into parts. For each part:

1. Level 1, a reduce-scatter on the node (`_rs_local.py`). For each local peer
   and each node, each rank reads the peer's block from its inputs and writes
   it over NVLink into the peer's inbox in the symmetric buffer. A barrier
   follows. Then each rank adds the slices of all local ranks in local rank
   order in fp32 (its own slice comes from its inputs), and rounds one time.
   It writes one partial for each node into a send area. On one node, it
   writes the outputs instead. A second barrier follows.
2. Level 2, a reduce-scatter on the rail (`_rs_net.py`). CTA k of 16 (one CTA
   for each queue pair: 2 NICs x 8) sends slice k of each partial to its node.
   The slice goes in chunks of at least 64 KiB (at most 64 chunks), each one
   RDMA write with immediate, all posted at the start. For each chunk, the CTA
   waits for the receive completions of the peers, adds the partials in node
   order in fp32, divides one time for AVG, rounds one time, and writes the
   outputs through the table. Thus the reduce of a chunk overlaps the transfer
   of the next chunks. Before the CTA exits, it waits for its send
   completions, because a later level 1 writes the same send area.

The barrier is the barrier of `hier_all_reduce`. The pushes and the reduce
use the same index rule, so a CTA reads only the data that the same CTA of
each peer wrote.

Each CTA of level 2 counts its calls in device memory. The receive area of a
call is the count mod 2. A receive completion of call e + 1 tells that the
peer has finished call e, so two areas are sufficient. The count is in device
memory, so a CUDA graph replay uses the correct area.

With more than one part between nodes, level 1 of part c + 1 runs on the main
stream while level 2 of part c runs on a second stream. There are two send
areas, so level 1 of part c + 2 waits for level 2 of part c. Before the call
returns, the main stream waits for the last level 2.

The buffer (one `symm_mem.empty` buffer, registered with each NIC):

| Area | Size | Use |
|---|---|---|
| Inbox | local ranks x nodes x part | Level 1 pushes. Not present with one rank on each node. |
| Send | 2 x nodes x part | Level 1 partials, level 2 RDMA source. |
| Receive | 2 x nodes x part | Level 2 RDMA destination. |

### Differences from ncclReduceScatterMulti

- The NCCL op runs NCCL's ring over the virtual pack: W - 1 network steps,
  each a handshake. Level 2 here is one round of direct writes to the
  M - 1 other nodes of the rail, and level 1 is one round on the node.
- The NCCL op snapshots the table into NCCL's work storage. Here the table is
  a device tensor that a copy on the stream fills.
- Numerics: each level rounds one time (local rank order, then node order),
  as `hier_all_reduce`. The results are bit-identical to
  `testing.contract_levels` for each block. They are not bit-identical to
  NCCL's ring, which adds in a different order.

## Verification

`test_rdma_reduce_scatter_multi.py`, on one host with 2 GPUs. Each case
compares each output bit by bit with the oracle, examines guard bytes around
each output, and checks that the inputs did not change.

- 2 ranks, one node and each GPU a node: bf16, fp16 and fp32, SUM and AVG, a
  list of 1 tensor, 64 small tensors, 7 tensors of mixed shapes with an empty
  one, and 3 large tensors. The same with parts of 256 KiB. CUDA graphs with
  20 replays of new inputs. 20 calls with no sync while one rank starts late.
  One rank waits 30 ms before its pushes, or before its reduce, in each part.
  The rules of the arguments.
- 4 ranks on the 2 GPUs: a 2x2 (the rails use NIC loopback) and 4 nodes of
  one rank.
- 3 ranks on the 2 GPUs: one node of 3 ranks and 3 nodes of one rank. Only
  these layouts can find a wrong order of the sum.

A mutant changes one protocol step. The tests catch 7 of 8:

| Mutant | Caught by |
|---|---|
| No barrier after the pushes | One rank waits before its pushes. |
| No barrier after the reduce | One rank waits before its reduce; the next part pushes. |
| Local ranks added in reverse order | The node of 3 ranks. |
| Nodes added in reverse order | 3 nodes of one rank. |
| One receive area for all calls | One rank waits before its level 2 reduce; the peer runs ahead. |
| Level 1 of part c + 2 does not wait for level 2 of part c | Run-ahead and parts tests. |
| The table lookup keeps a tensor one position too long | All lists. |
| Level 2 does not wait for its send completions | Survives. |

The survivor: the NIC reads the send area long before a later level 1 writes
it, because the CTA waits for the peer's data and does its reduce first. No
test on this hardware makes the NIC read late. The wait stays, because the
NIC can read the send area until the send completion.

`reduce_scatter_multi_multinode.py` on two hosts, 2x2 (also with parts of
1 MiB) and 1x1: bf16, fp16 and fp32, SUM and AVG, 5 lists, CUDA graphs with 20
replays of new inputs, and 10 calls with no sync; 100 cases on each rank.

`bench_reduce_scatter_multi.py` checks each variant against the exact sum of
integer-valued inputs before it times the variant.

## Performance

GB200 GPUs and ConnectX-7 NICs (2 NICs for each GPU), fp32 unless the row
says bf16. A CUDA graph holds one call and replays 20 times. The time is the
median of 5 rounds of the slowest rank, in us. NCCL is 2.32.6 through
`torch.distributed` (torch 2.17.0a0):

- loop: one `reduce_scatter_tensor` for each tensor.
- coalesced: the same calls in `dist._coalescing_manager`. In this build the
  profiler shows one NCCL kernel for each tensor (8 kernels for 8 tensors), so
  its time is the loop's time.
- packed: `torch._chunk_cat` into one buffer, then one `reduce_scatter_tensor`
  (FSDP2). The outputs are views of the packed output.

The benchmark does not put more than one call in a graph. In NCCL 2.32.6, the
time of each NCCL kernel grows with the number of NCCL kernels in the graph:
64 reduce-scatters of 4 KiB on 2 GPUs took 17 us each in a graph of one call,
and 95 us each in a graph of 20 calls.

The workloads are those of the NCCL prototype: `small` is N tensors of [W x 8,
128] (4 KiB fp32 shards), `mid` is [W x 512, 128], `large` is [W x 1024,
2048], and the blocks are the gradients of a Qwen3-1.7B (9), a Llama-3-8B (9)
and a Qwen3-235B (10) transformer block. The last column is the best NCCL time
divided by the time of `reduce_scatter_multi`. Run-to-run differences of NCCL
are large in some rows: in an earlier 1x1 run with the same code, packed took
172.9 us for `mid, 8` (363.4 us below).

### Two hosts, 2x2 (NVLink in a host, RoCE between the hosts)

NCCL with its defaults. `reduce_scatter_multi` uses levels 1 and 2. "pack copy
alone" is the time of the `torch._chunk_cat` of packed, with no collective. The
Qwen3-235B block has 10 tensors: q, k, v, o, the router, the gate, up and down
weights of 16 of the 128 experts (EP=8), and the two norms.

| Workload | Shard bytes | reduce_scatter_multi | loop | coalesced | packed | pack copy alone | NCCL / this |
|---|---|---|---|---|---|---|---|
| small, 1 | 4 KiB | 88.0 | 138.4 | 138.0 | 137.7 | 10.8 | 1.56 |
| small, 2 | 8 KiB | 88.9 | 258.3 | 257.9 | 159.6 | 11.4 | 1.80 |
| small, 4 | 16 KiB | 91.0 | 465.6 | 471.0 | 166.6 | 11.0 | 1.83 |
| small, 8 | 32 KiB | 94.9 | 884.5 | 895.0 | 172.0 | 11.4 | 1.81 |
| small, 16 | 64 KiB | 98.6 | 1716.1 | 1711.3 | 181.8 | 11.8 | 1.84 |
| small, 32 | 128 KiB | 104.0 | 3454.2 | 3444.1 | 193.0 | 11.6 | 1.86 |
| small, 64 | 256 KiB | 111.3 | 6733.7 | 6849.6 | 191.1 | 11.5 | 1.72 |
| mid, 1 | 256 KiB | 102.9 | 190.6 | 187.3 | 190.0 | 11.5 | 1.82 |
| mid, 8 | 2 MiB | 137.5 | 1074.5 | 1091.8 | 227.5 | 19.6 | 1.65 |
| large, 1 | 8 MiB | 224.6 | 349.9 | 349.0 | 353.2 | 25.9 | 1.55 |
| large, 4 | 32 MiB | 620.3 | 1224.4 | 1241.3 | 733.8 | 74.3 | 1.18 |
| Qwen3-1.7B block | 48 MiB | 892.8 | 2129.0 | 2149.6 | 1071.9 | 110.9 | 1.20 |
| Llama-3-8B block | 208 MiB | 3556.9 | 4783.5 | 4784.5 | 4056.0 | 431.7 | 1.14 |
| Qwen3-235B block, EP=8 | 357 MiB | 5918.6 | 7421.7 | 7397.6 | 6882.2 | 727.4 | 1.16 |
| Qwen3-1.7B block, bf16 | 24 MiB | 481.6 | 1636.7 | 1643.8 | 603.2 | 61.5 | 1.25 |
| Llama-3-8B block, bf16 | 104 MiB | 1813.5 | 3020.4 | 2983.8 | 2158.4 | 221.6 | 1.19 |
| Qwen3-235B block, EP=8, bf16 | 178 MiB | 3013.4 | 4472.6 | 4492.8 | 3519.0 | 370.9 | 1.17 |

### Two hosts, 1x1 (one GPU on each host, RoCE)

| Workload | Shard bytes | reduce_scatter_multi | loop | coalesced | packed | NCCL / this |
|---|---|---|---|---|---|---|
| small, 1 | 4 KiB | 76.0 | 96.6 | 97.2 | 97.8 | 1.27 |
| small, 2 | 8 KiB | 77.4 | 177.9 | 175.9 | 118.5 | 1.53 |
| small, 4 | 16 KiB | 78.9 | 304.8 | 304.8 | 123.8 | 1.57 |
| small, 8 | 32 KiB | 81.9 | 562.7 | 562.1 | 132.1 | 1.61 |
| small, 16 | 64 KiB | 85.9 | 1100.9 | 1106.3 | 137.8 | 1.60 |
| small, 32 | 128 KiB | 88.2 | 2132.3 | 2118.1 | 150.3 | 1.70 |
| small, 64 | 256 KiB | 91.4 | 4283.4 | 4282.8 | 166.8 | 1.82 |
| mid, 1 | 256 KiB | 89.2 | 165.5 | 164.1 | 166.3 | 1.84 |
| mid, 8 | 2 MiB | 113.6 | 891.0 | 894.2 | 363.4 | 3.20 |
| large, 1 | 8 MiB | 176.9 | 391.5 | 343.6 | 306.6 | 1.73 |
| large, 4 | 32 MiB | 463.6 | 831.1 | 830.7 | 640.9 | 1.38 |
| Qwen3-1.7B block | 96 MiB | 1398.0 | 2269.3 | 2268.5 | 1817.0 | 1.30 |
| Llama-3-8B block | 416 MiB | 5729.4 | 7574.8 | 7579.3 | 6362.5 | 1.11 |

### Two hosts, 4 nodes of one rank (each transfer over RoCE)

NCCL with `NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_NVLS_ENABLE=0
NCCL_COLLNET_ENABLE=0`. `reduce_scatter_multi` with `--node-per-rank`: level 2
writes directly to the 3 other ranks, 2 of them on the other host.

| Workload | Shard bytes | reduce_scatter_multi | loop | coalesced | packed | NCCL / this |
|---|---|---|---|---|---|---|
| small, 1 | 4 KiB | 87.7 | 161.4 | 163.4 | 164.9 | 1.84 |
| small, 2 | 8 KiB | 88.4 | 303.2 | 271.1 | 167.3 | 1.89 |
| small, 4 | 16 KiB | 92.5 | 494.9 | 492.9 | 174.8 | 1.89 |
| small, 8 | 32 KiB | 94.3 | 937.7 | 935.4 | 185.0 | 1.96 |
| small, 16 | 64 KiB | 99.2 | 1836.6 | 1818.6 | 187.3 | 1.89 |
| small, 32 | 128 KiB | 100.5 | 3649.3 | 3658.1 | 200.1 | 1.99 |
| small, 64 | 256 KiB | 102.0 | 7271.3 | 7260.0 | 207.7 | 2.04 |
| mid, 1 | 256 KiB | 101.2 | 205.6 | 205.3 | 207.4 | 2.03 |
| mid, 8 | 2 MiB | 162.0 | 1235.5 | 1221.7 | 296.2 | 1.83 |
| large, 1 | 8 MiB | 424.1 | 435.9 | 434.5 | 437.2 | 1.02 |
| large, 4 | 32 MiB | 1617.5 | 1568.7 | 1607.2 | 1330.9 | 0.82 |
| Qwen3-1.7B block | 48 MiB | 2401.2 | 2710.5 | 2665.3 | 2015.9 | 0.84 |
| Llama-3-8B block | 208 MiB | 10276.0 | 8475.3 | 8494.4 | 7876.3 | 0.77 |

### One host, each GPU a node (RoCE through the local NICs)

NCCL with the settings of the previous table.

| Workload | Shard bytes | reduce_scatter_multi | loop | coalesced | packed | NCCL / this |
|---|---|---|---|---|---|---|
| small, 1 | 4 KiB | 26.4 | 65.0 | 65.7 | 67.2 | 2.46 |
| small, 2 | 8 KiB | 35.0 | 96.5 | 98.7 | 72.0 | 2.06 |
| small, 4 | 16 KiB | 28.3 | 111.5 | 111.2 | 73.9 | 2.61 |
| small, 8 | 32 KiB | 27.5 | 195.3 | 199.2 | 83.2 | 3.03 |
| small, 16 | 64 KiB | 36.1 | 419.9 | 418.6 | 90.8 | 2.52 |
| small, 32 | 128 KiB | 33.2 | 863.3 | 868.5 | 97.8 | 2.95 |
| small, 64 | 256 KiB | 37.2 | 1790.3 | 1780.8 | 116.2 | 3.12 |
| mid, 1 | 256 KiB | 36.4 | 115.2 | 113.3 | 116.0 | 3.11 |
| mid, 8 | 2 MiB | 61.8 | 590.4 | 589.2 | 112.1 | 1.81 |
| large, 1 | 8 MiB | 131.5 | 198.0 | 198.3 | 200.4 | 1.51 |
| large, 4 | 32 MiB | 438.1 | 665.2 | 664.1 | 561.7 | 1.28 |
| Qwen3-1.7B block | 96 MiB | 1326.2 | 1784.2 | 1790.4 | 1584.5 | 1.19 |
| Llama-3-8B block | 416 MiB | 5744.0 | 6536.6 | 6545.6 | 5655.6 | 0.98 |
| Qwen3-1.7B block, bf16 | 48 MiB | 684.8 | 1033.0 | 1073.3 | 841.2 | 1.23 |
| Llama-3-8B block, bf16 | 208 MiB | 2887.3 | 3485.6 | 3525.2 | 3160.3 | 1.09 |

### One host, one node of 2 GPUs (NVLink, NCCL with its defaults)

| Workload | Shard bytes | reduce_scatter_multi | loop | coalesced | packed | NCCL / this |
|---|---|---|---|---|---|---|
| small, 1 | 4 KiB | 19.0 | 11.9 | 12.2 | 22.7 | 0.63 |
| small, 2 | 8 KiB | 23.6 | 20.2 | 21.5 | 23.3 | 0.86 |
| small, 4 | 16 KiB | 24.5 | 41.9 | 43.8 | 23.0 | 0.94 |
| small, 8 | 32 KiB | 25.0 | 99.0 | 99.5 | 22.3 | 0.89 |
| small, 16 | 64 KiB | 25.1 | 245.8 | 248.8 | 23.3 | 0.93 |
| small, 32 | 128 KiB | 25.4 | 677.9 | 663.9 | 23.1 | 0.91 |
| small, 64 | 256 KiB | 26.6 | 1580.8 | 1578.3 | 23.5 | 0.88 |
| mid, 1 | 256 KiB | 25.0 | 13.5 | 13.6 | 23.6 | 0.54 |
| mid, 8 | 2 MiB | 28.5 | 112.2 | 114.5 | 37.5 | 1.32 |
| large, 1 | 8 MiB | 38.0 | 39.7 | 39.6 | 60.8 | 1.04 |
| large, 4 | 32 MiB | 99.2 | 161.2 | 161.3 | 142.6 | 1.44 |
| Qwen3-1.7B block | 96 MiB | 260.1 | 417.3 | 426.1 | 367.4 | 1.41 |
| Llama-3-8B block | 416 MiB | 1094.4 | 1204.2 | 1211.3 | 1399.7 | 1.10 |
| Qwen3-1.7B block, bf16 | 48 MiB | 136.4 | 312.1 | 307.2 | 212.2 | 1.56 |
| Llama-3-8B block, bf16 | 208 MiB | 553.9 | 721.8 | 728.7 | 771.3 | 1.30 |

### Notes

- On one node, NCCL is faster for one tensor (11.9 against 19.0 us at 4 KiB,
  13.5 against 25.0 us at 256 KiB). The cause is not measured. From 2
  tensors, the time of `reduce_scatter_multi` stays near the time of packed,
  and the loop grows with the number of tensors.
- With 4 nodes of one rank on 2 hosts, the model blocks are slower than
  packed (0.77 to 0.84). The cause is not measured.
- The wait for the send completions at the end of level 2 costs 23 to 25 us
  on the 2x2: 87.9 against 63.3 us for one 4 KiB shard, 109.9 against 86.8 us
  for 64 shards, measured with the wait removed. The version without the wait
  is not correct (see the mutants); the measurement shows what a protocol
  that keeps the wait off the critical path can get.

The part sizes come from these measurements (Llama-3-8B block, fp32):

| Configuration | 8 MiB | 16 MiB | 32 MiB | 64 MiB |
|---|---|---|---|---|
| One node of 2 GPUs | 1780.3 | | | 1094.4 |
| Two hosts, 1x1 | | 6784.6 | 5733.2 | 5522.3 |
| Two hosts, 2x2 | | 3851.8 | 3589.1 | 3502.4 |

A part costs a launch and two barriers on the node, and a launch and the wait
for the send completions between nodes. 64 MiB between nodes makes the buffer
of a 2x2 768 MiB, so the default is 32 MiB (384 MiB). The first level 2 sent
each CTA's slice in one write and did the reduce after the whole slice
arrived; on one host with each GPU a node, the Llama-3-8B block took 7340 us
with it, and 5777 us with the chunks and 16 MiB parts.
