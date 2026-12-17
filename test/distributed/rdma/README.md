# hier_all_reduce

`hier_all_reduce` is one collective: an `all_reduce` for more than one node of
GB200 GPUs. It uses only two PyTorch parts:

- Inside a node: `torch.distributed._symmetric_memory` with the CUDA backend.
  The kernels read and write peer memory over NVLink through `buffer_ptrs`, and
  can use NVLS (multimem) through `multicast_ptr`.
- Between nodes: `torch.distributed._rdma`, the PyTorch verbs library. The GPU
  writes the mlx5 work requests, rings the doorbell and polls the completions.
  No CPU thread is in the data path.

All device code is CuTe DSL (`nvidia-cutlass-dsl` 4.6.1). Driver calls use
`cuda.bindings`. The code does not use NCCL, NVSHMEM or DOCA.

The purpose is to show that these two PyTorch parts work together. One buffer
from `symm_mem.empty` holds the NVLink areas and the network areas, and the NIC
writes into it with RDMA. The code is a test of these parts. It is not a
PyTorch API.

| Path | Contents |
|---|---|
| `hier_all_reduce/` | The communicator and the kernels. |
| `../test_rdma_hier_all_reduce.py` | The tests on one host. |
| `hier_all_reduce_multinode.py` | The check on more than one host. |
| `bench_hier_all_reduce.py` | The benchmark. |
| `reduce_scatter_multi.md` | A reduce-scatter of a list of tensors as one collective, on the same two parts. |

## Use

```python
import torch.distributed as dist
from hier_all_reduce import HierAllReduce, ReduceOp  # from test/distributed/rdma

dist.init_process_group("gloo")          # any backend; the control path uses gloo
comm = HierAllReduce()                   # node from the host name
comm.all_reduce(x)                       # SUM; also ReduceOp.AVG
comm.close()
```

| Argument | Use |
|---|---|
| `group` | The process group (default `WORLD`). |
| `device` | The CUDA device (default the current device). |
| `node` | The node name (default the host name). Each rank with the same name is on the same node. |
| `timeout` | The time limit of each wait in a kernel (default 120 s). |
| `nvls` | Use multimem in levels 1 and 3 (default `False`, see "NVLS"). |
| `nvls_inexact` | Use the multimem sum also for bf16 and fp16. The result is not bit-identical to the contract (see "Numerics"). |
| `max_part_bytes`, `part_bytes` | The size limits of the parts (default 64 MiB and 32 MiB). |
| `net_chunk_bytes`, `net_lag`, `ll_bytes` | The network windows, the lag and the limit of the small-message kernel (default 4 MiB, 4 and 256 KiB). |
| `qps_per_nic`, `config` | The queue pairs for each NIC and peer node, and the fabric settings (`NetConfig`: traffic class, GID index, RDMA devices). |

The dtypes are bf16, fp16 and fp32. The ops are SUM and AVG. Any size and any
alignment is permitted. `comm.empty(n, dtype)` gives a tensor in the symmetric
buffer. An `all_reduce` of that tensor in one part does not copy the input in
level 1. With NVLS, it also does not copy the output in level 3.

## Setup

1. The ranks find their node from the node name. The nodes are in the order of
   their smallest rank. If the nodes have different numbers of ranks, each rank
   is a node of its own.
2. The communicator makes gloo groups: one for all ranks, one for each node
   and one for each rail. A rail is the set of ranks with the same local rank.
3. It allocates one buffer with `symm_mem.empty` and calls
   `symm_mem.rendezvous` on the node group. It reads `buffer_ptrs_dev`,
   `signal_pad_ptrs_dev` and `multicast_ptr` from the handle.
4. On more than one node, it opens the RDMA devices of
   `rdma.nearest_devices(device)` and takes the GID of
   `rdma.default_gid_index`. It makes one RC queue pair for each peer node and
   CTA, and registers the symmetric buffer with `register_cuda_memory` on each
   NIC. The queue pair data and the memory keys go to the rail with
   `all_gather_object`.
5. `mlx5.map_queues` exports the queues of all queue pairs and gives them to
   the GPU: it maps them, sets the owner bits of the completion queues, and
   fills the receive queues.

The buffer layout:

| Area | Size | Use |
|---|---|---|
| Input | `max_part_bytes` | Level 1 input. With NVLS, also the level 3 output. |
| Shards | 2 x `max_part_bytes / local_size` | Level 1 output, level 2 input and output. Parts use them in turns. |
| Network | 143 MiB for 2 nodes | Send, reduce-scatter, all-gather and small-message areas of level 2. |

## The three levels

The host pads the tensor to a multiple of `local_size` x 16 bytes. From 64 MiB,
it cuts the tensor into 2 to 4 parts of at least 32 MiB. For each part:

1. Level 1, a reduce-scatter on the node (main stream). Each rank copies its
   part into its input area. A barrier follows. Then each rank adds the slices
   of all local ranks in local rank order in fp32, rounds one time, and writes
   its shard. A second barrier follows.
2. Level 2, an all-reduce on the rail (the network stream). The kernel uses the
   shard as input and output.
3. Level 3, an all-gather on the node (main stream). After a barrier, each rank
   reads the shards of the local ranks over NVLink and writes the result.

CUDA events join the streams. Thus a call works in CUDA graph capture. With one
part, all three kernels run on the current stream.

### The barrier

The barrier uses the signal pad of the symmetric buffer. Each CTA has its own
counter for each phase and source rank. A signal is `fence.acq_rel.sys` and a
relaxed `red.add` of 1 at system scope on the counter of the peer. A wait reads
the own counter with `ld.acquire` until it is not 0, then adds -1. The counters
take a signal of a later call, so a rank can run ahead.

A CTA that waits for a peer reads only the data that the same CTA of the peer
wrote. Thus each copy and reduce loop goes over each segment with the same
index rule. Data of other CTAs comes from an earlier kernel on the stream.

### Level 2

The rail all-reduce is the network part. Both kernels do a reduce-scatter
between the nodes, add the partials in node order in fp32, divide one time for
AVG, round one time, and do an all-gather.

- To 256 KiB: one CTA of 1024 threads. Each 8-byte RDMA write holds 4 bytes of
  data and the 32-bit call number. The receiver reads each word until the call
  number is correct. Two buffers take the calls in turns.
- Above 256 KiB: one CTA for each queue pair (16 on 2 NICs with 8 queue pairs
  each). The data goes in windows of 4 MiB. The reduce of a window starts 4
  windows (the lag L) after its reduce-scatter, and each area has 2L + 2 slots.
  Each transfer is an RDMA write with immediate. The receive completions on a
  queue pair come in the order of the peer's writes. Thus a completion tells
  the CTA that the peer is done with an earlier slot, and no other credit is
  necessary.

### Hardware rules

1. This fabric can put an RDMA write in memory before an earlier write. A flag
   write after the data is thus not a signal. The kernels use only two
   signals: a write with immediate and its receive completion, and LL words.
2. All memory regions have `RELAXED_ORDERING` (the `register_cuda_memory`
   default). Without it, the NIC writes into GPU memory wait for each other on
   GB200 and the RoCE buffer drops packets.
3. A write of 0 bytes has no data segment. mlx5 reads a byte count of 0 as
   2 GiB.
4. The copy and reduce loops keep 4 vector loads in flight. The network kernel
   has `min_blocks_per_mp=1`.
5. A module load waits for kernels that spin. The host loads all kernels of a
   call after `torch.cuda.synchronize()`, before the first launch. The first
   call of a size, dtype and op cannot be in a CUDA graph capture.
6. The algorithm, vector width, windows and grid come from the sizes only. The
   copy flag of level 1 and level 3 comes from the pointer, but it changes only
   local work.
7. Each wait has a deadline (`globaltimer`). It examines the abort word and the
   deadline every 16 or 64 polls. On a timeout, the kernel writes a record to
   pinned host memory and exits. The next call raises `HierAllReduceError`
   with the rank that did not respond.

## Numerics

Each level rounds one time. A node adds its ranks in local rank order. Then the
nodes add the partials in node order. AVG divides the fp32 sum one time.
`testing.contract_levels` is the oracle. The results are bit-identical to the
oracle and the same on all ranks.

The oracle divides by a CUDA tensor. With a CPU scalar divisor, the CUDA
division multiplies by the reciprocal (`BinaryDivTrueKernel.cu:35`). For 3
ranks, that result was 1 ulp from the quotient in 6 of 42 fp32 AVG cases.

### NVLS

`multimem.ld_reduce` of fp32 on 2 GPUs is bit-identical to the fp32 sum. A
probe found this for 4096 values with subnormals, signed zeros, infinities,
NaN, overflow and exponents from -140 to 120.

`multimem.ld_reduce.add.acc::f32` of bf16 and fp16 is not bit-identical to an
fp32 sum with one rounding. The probe found 883 of 4096 bf16 sums and 928 of
4096 fp16 sums with an error of one unit in the last place. The `.acc::f32`
qualifier has no effect on the result. The errors occur also where the exact
sum is near a representable value. Thus the switch does not add the two values
exactly before it rounds.

Thus level 1 uses the multimem sum only for fp32. bf16 and fp16 use the
load and store sum. Level 3 with NVLS uses `multimem.st`, which is an exact copy.

The multicast address and the unicast address of a location are aliases. After
the barrier and before the unicast reads, each thread runs
`fence.proxy.alias`. In an earlier measurement on one node, a version with a
second alias fence before the signal took 52.6, 250.8 and 965.3 us at 8 MiB,
64 MiB and 256 MiB, and the version without it took 48.5, 240.6 and 942.7 us
(separate runs). The tests pass without it.

### NVLS against load and store

With 2 GPUs on each node, NVLS is slower than load and store from 8 MiB: by
2.9 % to 9.3 % on 2x2, and by 13 % to 35 % on one node. To 1 MiB, the 2x2
times are within 4 % (see "Performance"). Level 3 with NVLS
writes the shard to all ranks through the switch and then copies the input
area into the output. The load and store path reads one peer shard over NVLink
and writes the output. Thus the default is `nvls=False`.

## Verification

- `test_rdma_hier_all_reduce.py`, on one host with 2 GPUs:
  - `HierAllReduceTest` (2 ranks): bf16, fp16 and fp32, SUM and AVG, from 1
    element to 256 MiB, odd sizes and inputs that are not aligned, with guard
    bytes. The layouts are one node (load and store, NVLS) and each GPU a node.
    Also CUDA graphs with 100 replays of new inputs, 50 calls without a sync,
    the symmetric input, a missing rank, and the ordering tests below. Each
    thread of a push test writes to the peer buffer over NVLink, passes the
    barrier, and reads the value from the peer (10000 rounds of 32768
    threads). Two tests examine `multicast_ptr` and `register_cuda_memory` on
    the symmetric buffer.
  - `HierAllReduceFourRankTest` (4 ranks on the 2 GPUs): a 2x2 (each node has
    one rank on each GPU, so that the rails use NIC loopback) and 4 nodes of
    one rank.
  - `HierAllReduceThreeRankTest` (3 ranks on the 2 GPUs): one node of 3 ranks
    and 3 nodes of one rank. The node of 3 ranks needs
    `TORCH_SYMM_MEM_ALLOW_OVERLAPPING_DEVICES=1`, which also turns off
    multicast.
  - `HierAllReduceUnitTest`: the node order, the parts, the windows and the
    oracle.
- `hier_all_reduce_multinode.py` on two hosts (1x1 and 2x2). `--missing-rank
  R` checks that the other ranks stop with an error.
- `test/distributed/test_rdma.py` tests `mlx5.map_queues` with a kernel that
  posts RDMA writes with immediate and polls the completions.

### Mutants

A mutant changes one protocol step in the kernels. Before the move to the
PyTorch tree, the tests caught 22 of 24 one-host mutants. Two mutants survive:

- "barrier: no fence before the signal". With no fence, the signal is a
  relaxed `red` after `bar.sync`. No test found a wrong result: the level 1
  and level 3 reads, the multicast stores, and the push test, which writes to
  the peer over NVLink before each signal. On this hardware, the stores of a
  CTA before `bar.sync` became visible before the relaxed `red` in all tests.
  The fence stays, because the PTX memory model needs it.
- "net: data in a plain write, then a flag in an empty write with immediate".
  It also survives on two hosts (2x2, 308 cases on each rank). Its flag is the
  receive completion in host memory, which the NIC writes after the earlier
  data. Hardware rule 1 is about two writes into GPU memory. The mutant "net LL: wait
  for the call number of the last word only, then read the data" uses a flag
  word in GPU memory after the data, and the tests catch it.

### Ordering tests

| Protocol step | Test |
|---|---|
| Barrier after the level 1 copy | One rank waits 30 ms before its copy. |
| Barrier after the level 1 reduce | On the 2x2 with parts, one rank waits 30 ms before its reduce. The next part must not change its input. |
| Barrier before level 3 reads the shards | On the 2x2, one rank of the other node sleeps on its stream. Its rail peer gets its shard late. |
| Barrier after the NVLS stores | One rank waits 30 ms before its stores. |
| Receive completions and slots of level 2 | Each GPU a node, windows of 32 KiB, lag 0, 1 and 4, one rank sleeps before every second call. |
| LL call number | The same test with sizes to 256 KiB. |
| LL receive buffers | Each GPU a node. One rank waits 5 ms after its writes and before its reads, in 8 calls with no sync. |
| Multicast stores before the signal | NVLS, 50 calls with no sync, from 512 elements to 8 Mi elements. |
| Node order of the sum | 4 nodes of one rank, and 3 nodes of one rank. |
| Local rank order of the sum | A node of 3 ranks. |

A sum of 2 values does not depend on the order. Thus only the 3-rank and
4-node layouts can find a wrong order.

## Performance

2x2 (devgpu089 and devgpu033), bf16, CUDA graphs of 20 calls, the best of 5
rounds. One process runs the variants and NCCL in turns for each size. NCCL is
2.32.6 through `torch.distributed`. Time in us:

| Bytes | Load and store | NVLS | NVLS, bf16 multimem sum | NCCL | NCCL / load and store |
|---|---|---|---|---|---|
| 4 KiB | 58.5 | 60.6 | 63.0 | 132.2 | 2.26 |
| 64 KiB | 72.7 | 75.1 | 79.1 | 155.8 | 2.14 |
| 1 MiB | 140.0 | 138.1 | 147.5 | 187.9 | 1.34 |
| 8 MiB | 192.8 | 198.4 | 204.3 | 246.0 | 1.28 |
| 64 MiB | 593.7 | 645.5 | 683.3 | 720.0 | 1.21 |
| 256 MiB | 2009.0 | 2195.1 | 2383.6 | 2252.7 | 1.12 |

"NVLS, bf16 multimem sum" is `nvls_inexact=True`. Its results are not
bit-identical to the contract, and it is slower than the load and store sum.

Levels 1 and 3 only (one node of 2 GPUs, same method):

| Bytes | Load and store | NVLS | NCCL |
|---|---|---|---|
| 1 MiB | 30.3 | 27.5 | 19.0 |
| 8 MiB | 42.7 | 48.1 | 41.4 |
| 64 MiB | 189.0 | 240.8 | 149.3 |
| 256 MiB | 698.8 | 942.6 | 514.2 |

On 2x2, the network level takes most of the time from 1 MiB, and the parts
put the local levels in parallel with it.

## Environment

The tests need `nvidia-cutlass-dsl` 4.6.1 (with `apache-tvm-ffi`) and
`cuda-bindings`. The benchmark used `nvidia-nccl-cu13` 2.32.6. The fabric
settings of the tests come from `TORCH_RDMA_TEST_TC` and
`TORCH_RDMA_TEST_GID_INDEX`, as in `test_rdma.py`.

## Missing in PyTorch for this use

`torch.distributed._rdma` now maps the mlx5 queues into the GPU, makes them
ready for a GPU (`mlx5.map_queues`), and selects the NICs and the GID of a GPU
(`nearest_devices`, `default_gid_index`). These items remain:

1. `symm_mem.set_backend("CUDA")` raises "SymmetricMemory does not find
   allocation backend CUDA" when CUDA is already the default backend. The
   static registration in `CUDASymmetricMemory.cu:1373` registers the
   allocator directly and calls `register_availability` only for the other
   case (line 1376). `set_backend` (`SymmetricMemory.cpp:58`) then does not
   find the name. The communicator calls `set_backend` only when
   `get_backend(device)` is not `"CUDA"`.
2. `torch.distributed._rdma` has no device code. The WQE format, the byte order
   of the doorbell record, the BlueFlame write and the CQE owner bit are in the
   kernels (`hier_all_reduce/_mlx5.py`) and again in the test kernel of
   `test_rdma.py`. A small device library (CuTe DSL or a header) with
   `post_write`, `ring` and `poll` gives one tested copy.
3. `register_cuda_memory` works on a `symm_mem.empty` buffer with no allocator
   settings, because the symmetric memory allocator sets
   `gpuDirectRDMACapable` (`CUDASymmetricMemory.cu:475`) when the device
   reports GPUDirect RDMA with VMM. Its error message
   (`_rdma/__init__.py:183`) names only expandable segments. A method on the
   symmetric memory handle that registers the whole allocation with a
   protection domain makes the pairing explicit.
4. The signal pad has no API for external kernels. The only contract is a
   comment in `CUDASymmetricMemory.cu:436` ("index the pad as
   world_size * channel + src"). `set_signal_pad_size` is global and must come
   before the first allocation. An API that reserves a range of counters on a
   handle prevents overlap with other users of the pad.
5. The multimem sum of bf16 and fp16 is not an fp32 sum with one rounding (see
   "NVLS"). The symmetric memory documentation does not say this, and the
   multimem kernels of PyTorch have the same property.
