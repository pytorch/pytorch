# Distributed Triage Rubric

Detailed guidance for routing distributed issues to a sub-queue and module labels (SKILL.md Step 3.1). Use only labels from [labels.json](labels.json).

---

## 1. Sub-Oncall Routing Rules

Route each issue to exactly ONE sub-oncall. When in doubt, default to `oncall: distributed parallelisms`.

### `oncall: distributed parallelisms` (default)

Covers the parallel training APIs, compiler passes, and training tools that users interact with directly:
- **FSDP** (FSDP1 and FSDP2): `FullyShardedDataParallel`, `fully_shard`, sharding strategies, mixed precision
- **DDP**: `DistributedDataParallel`, gradient synchronization, parameter broadcasting, Inductor `ddp_fusion`
- **DTensor**: `distribute_tensor`, placements (`Shard`, `Replicate`), tensor redistribution
- **Tensor Parallel** (including **Async TP**): column/row parallel, sequence parallel, `torch.distributed.tensor.parallel`, Inductor `micro_pipeline_tp` (`_micro_pipeline_tp`, `micro_pipeline_tp_pass`, `fused_all_gather_matmul`, `fused_matmul_reduce_scatter`)
- **Context Parallel**: context parallelism for long sequences
- **Pipeline Parallel**: `PipelineSchedule`, `PipelineStage`, pipeline schedules
- **Activation Checkpointing** (when used with distributed training)
- **Distributed memory/runtime tools**: `torch.distributed._tools` (`FSDPMemTracker`, `MemTracker`, `RuntimeEstimator`, `SACEstimator`)

### `oncall: distributed infra`

Covers the communication infrastructure layer:
- **c10d / Process Groups**: `init_process_group`, `ProcessGroup`, `new_group`, stores (`TCPStore`, `FileStore`)
- **Collectives**: `all_reduce`, `all_gather`, `broadcast`, `reduce_scatter`, `all_to_all`, `barrier`
- **Backends**: NCCL, Gloo, MPI, UCC — backend-specific errors, configuration, initialization
- **Elastic / torchrun**: `torch.distributed.elastic`, `torchrun`, rendezvous, agent, worker management
- **RPC**: `torch.distributed.rpc`, RRef, distributed autograd
- **Flight recorder / c10d diagnostics**: `torch.distributed.flight_recorder`, collective debugging utilities, distributed logging (NOT `torch.distributed._tools` memory/runtime/FSDP trackers)
- **DeviceMesh**: `init_device_mesh`, mesh dimensions, multi-dimensional parallelism (when the bug is in `DeviceMesh` itself)
- **Symmetric Memory**: `SymmetricMemory`, `symm_mem` (when the bug is in `symm_mem` itself)

### `oncall: distributed checkpointing`

Covers saving/loading distributed model state:
- **DCP** (Distributed Checkpoint): `torch.distributed.checkpoint`, `save`, `load`, `state_dict`
- **State dict utilities**: `get_model_state_dict`, `get_optimizer_state_dict`, `set_model_state_dict`
- **Checkpoint format**: file system planner, HDF5, resharding across different world sizes
- **Async checkpointing**: non-blocking checkpoint operations

### Routing Precedence

Route by where the bug or feature request lives, not by lower-level primitives it calls:

1. `oncall: distributed checkpointing` — if the issue is about saving/loading distributed state (DCP, checkpointing APIs).
2. `oncall: distributed parallelisms` — if the issue is in a parallelism API, compiler pass, or training tool (FSDP, DDP, DTensor, TP / Async TP, CP, PP, activation checkpointing, `torch.distributed._tools`), even when it uses or fuses collectives (`all_gather`, `reduce_scatter`, `all_reduce`), `DeviceMesh`, or `symm_mem`.
3. `oncall: distributed infra` — if the root cause or request is in the communication/infra layer itself (c10d, ProcessGroup, NCCL/Gloo/MPI/XCCL backends, stores, elastic/`torchrun`, RPC, `flight_recorder`, `DeviceMesh` itself, or `symm_mem` itself).
4. Otherwise (when unsure) — default to `oncall: distributed parallelisms`.

### Edge Cases

- **NCCL timeout during FSDP training**: Route to `oncall: distributed infra`. The NCCL timeout is the bug, FSDP is just the user context.
- **FSDP state_dict saving**: Route to `oncall: distributed checkpointing` if about checkpoint save/load. Route to `oncall: distributed parallelisms` if about FSDP's internal state dict handling (e.g., `ShardedStateDictConfig`).
- **torchrun + DDP**: Route to `oncall: distributed infra` if the issue is about launching/rendezvous. Route to `oncall: distributed parallelisms` if the launch works but DDP training itself fails.
- **Async TP / Inductor collective fusion for TP or DDP** (`micro_pipeline_tp`, `fused_all_gather_matmul`, `fused_matmul_reduce_scatter`, `ddp_fusion`): Route to `oncall: distributed parallelisms` (with `oncall: pt2`, `module: inductor`, and `inductor: micro pipeline tp` or `module: ddp`), even though the pass lowers to collectives or `symm_mem`. Route to `oncall: distributed infra` only when the bug is inside `symm_mem` or `c10d` itself.
- **Distributed memory/runtime tools** (`torch.distributed._tools`, e.g., `FSDPMemTracker`, `MemTracker`, `RuntimeEstimator`): Route to `oncall: distributed parallelisms` (with `module: distributed_tool`, plus `module: fsdp` when FSDP-specific). Route `flight_recorder` and c10d diagnostics to `oncall: distributed infra`.
- **Backend selection errors at init_process_group**: Route to `oncall: distributed infra`.

---

## 2. Module Classification Signals

For each module label, here are the signals to look for:

### `module: fsdp`
- **Keywords**: FSDP, FullyShardedDataParallel, fully_shard, ShardingStrategy, MixedPrecision, fsdp_auto_wrap, FULL_SHARD, SHARD_GRAD_OP, NO_SHARD, BackwardPrefetch, CPUOffload
- **Import paths**: `torch.distributed.fsdp`, `torch.distributed._composable.fsdp`
- **Stack trace patterns**: frames in `torch/distributed/fsdp/`, `torch/distributed/_composable/fsdp/`
- **Confusions**: Issues mentioning "sharding" could be DTensor sharding, not FSDP. Check for FSDP-specific APIs.

### `module: ddp`
- **Keywords**: DDP, DistributedDataParallel, find_unused_parameters, gradient_as_bucket_view, static_graph, ddp_fusion
- **Import paths**: `torch.nn.parallel.DistributedDataParallel`, `torch._inductor.fx_passes.ddp_fusion`
- **Stack trace patterns**: frames in `torch/nn/parallel/distributed.py`, `torch/_inductor/fx_passes/ddp_fusion.py`
- **Confusions**: "data parallel" could mean legacy `DataParallel` (single-machine). Check for `DistributedDataParallel` specifically.

### `module: dtensor`
- **Keywords**: DTensor, distribute_tensor, Shard, Replicate, Placement, redistribute, DeviceMesh (when used with DTensor)
- **Import paths**: `torch.distributed.tensor`, `torch.distributed._tensor`
- **Stack trace patterns**: frames in `torch/distributed/tensor/`, `torch/distributed/_tensor/`
- **Confusions**: DTensor is the substrate for FSDP2 and TP. If the user is using FSDP2 and hits a DTensor error, label BOTH `module: fsdp` and `module: dtensor`.

### `module: c10d`
- **Keywords**: ProcessGroup, init_process_group, destroy_process_group, new_group, all_reduce, all_gather, broadcast, barrier, reduce_scatter, all_to_all, send, recv, isend, irecv, TCPStore, FileStore, PrefixStore, c10d, Work (as in collective Work handle)
- **Import paths**: `torch.distributed` (the base module, not subpackages)
- **Stack trace patterns**: frames in `torch/csrc/distributed/c10d/`, `torch/distributed/distributed_c10d.py`
- **Confusions**: Almost all distributed issues touch c10d indirectly. Only apply this label when the issue is specifically about the collective/PG/store layer, NOT when c10d just appears on the call path.

### `module: nccl`
- **Keywords**: NCCL error, ncclSystemError, ncclInternalError, NCCL timeout, NCCL watchdog, ProcessGroupNCCL, NCCL_SOCKET_IFNAME, NCCL_DEBUG, ncclAllReduce
- **Stack trace patterns**: frames mentioning `ProcessGroupNCCL`, `ncclCommInitRank`
- **Confusions**: "NCCL error at import" with no distributed code is a packaging issue (`module: binaries`), NOT `module: nccl`.

### `module: DeviceMesh`
- **Keywords**: DeviceMesh, init_device_mesh, mesh_dim, mesh["dp"], mesh["tp"]
- **Import paths**: `torch.distributed.device_mesh`
- **Confusions**: DeviceMesh is used by FSDP2, DTensor, and TP. Label `module: DeviceMesh` only if the bug is in DeviceMesh itself, not in code that uses it.

### `module: pipelining`
- **Keywords**: PipelineSchedule, PipelineStage, ScheduleGPipe, Schedule1F1B, ScheduleInterleaved1F1B, pipeline parallelism, pipeline_stage
- **Import paths**: `torch.distributed.pipelining`
- **Stack trace patterns**: frames in `torch/distributed/pipelining/`

### `module: rpc`
- **Keywords**: rpc, RRef, rpc_sync, rpc_async, remote, distributed autograd, dist_autograd, distributed optimizer
- **Import paths**: `torch.distributed.rpc`
- **Stack trace patterns**: frames in `torch/distributed/rpc/`
- **Note**: RPC is legacy and less actively maintained. Many RPC issues may be won't-fix.

### `module: elastic`
- **Keywords**: torchrun, elastic, elastic_launch, RendezvousHandler, elastic agent, worker group, torch.distributed.run
- **Import paths**: `torch.distributed.elastic`, `torch.distributed.run`
- **Stack trace patterns**: frames in `torch/distributed/elastic/`
- **Confusions**: "torchrun crashes" could be an elastic issue OR the user's script crashing via torchrun. Check the actual error.

### `module: data parallel`
- **Keywords**: DataParallel (NOT DistributedDataParallel), torch.nn.DataParallel, dp, replicas, scatter, gather
- **Import paths**: `torch.nn.DataParallel`
- **Note**: Legacy single-machine data parallel. Usually distinguish from DDP by checking: does the user call `init_process_group`? If no, it's legacy DataParallel.

### `module: symm_mem`
- **Keywords**: symmetric_memory, symm_mem, SymmetricMemory
- **Import paths**: `torch.distributed.tensor._symmetric_memory`, `torch._C._distributed_c10d`

### `module: context parallel`
- **Keywords**: context parallel, context_parallel, CP, sequence parallel (when referring to context parallelism)
- **Import paths**: `torch.distributed.tensor.parallel`

### `module: activation checkpointing`
- **Keywords**: checkpoint, activation checkpointing, gradient checkpointing, recomputation
- **Import paths**: `torch.utils.checkpoint`, `torch.distributed.algorithms._checkpoint`
- **Confusions**: Only label this if the issue is about activation checkpointing specifically, not about distributed checkpoints (saving model state). If it's "checkpoint saving", that's `oncall: distributed checkpointing`.

### `module: distributed_tool`
- **Keywords**: FSDPMemTracker, MemTracker, MemoryTracker, ModTracker, RuntimeEstimator, SACEstimator
- **Import paths**: `torch.distributed._tools`
- **Stack trace patterns**: frames in `torch/distributed/_tools/`
- **Note**: Route to `oncall: distributed parallelisms` (also add `module: fsdp` when FSDP-specific).

### `inductor: micro pipeline tp`
- **Keywords**: Async TP, micro_pipeline_tp, _micro_pipeline_tp, micro_pipeline_tp_pass, fused_all_gather_matmul, fused_matmul_reduce_scatter
- **Import paths**: `torch._inductor.fx_passes.micro_pipeline_tp`
- **Stack trace patterns**: frames in `torch/_inductor/fx_passes/micro_pipeline_tp.py`
- **Note**: Route to `oncall: distributed parallelisms` alongside `oncall: pt2` and `module: inductor`.

---

## 3. Confidence Calibration

Use API usage, code, and stack traces to identify the affected module. If the module remains
unclear, use `triage_review` as described in SKILL.md Step 3.1; do not guess from multi-GPU usage alone.

---

## 4. Common Mislabel Traps

### Distinguish distributed ownership from context

- **NCCL import error on single GPU**: `undefined symbol: ncclAlltoAll` at `import torch` is a packaging/build issue (`module: binaries`), not distributed.
- **CUDA errors on a single GPU**: `CUDA out of memory` or `CUDA error: device-side assert` without any distributed code.
- **torch.compile errors**: If the issue is purely about compilation failing (even on distributed code), it may belong to `oncall: pt2`. Check if the root cause is in the compiler or the distributed runtime.
- **Single-machine DataParallel**: `torch.nn.DataParallel` bugs are technically distributed but very low priority. Still label as `module: data parallel`.

### Label based on root cause, not keywords

- A stack trace through `c10d` doesn't mean `module: c10d` if the actual bug is in FSDP's use of collectives.
- An error mentioning "NCCL" might be a c10d watchdog timeout, not an NCCL bug.
- "distributed" in the title doesn't make it a distributed issue — read the actual content.

---

## 5. PT2 + Distributed Overlap

When an issue involves BOTH `torch.compile` and distributed:

- If the error is in the **compiler** (dynamo trace, inductor codegen, AOTAutograd) when compiling distributed ops, keep `oncall: pt2` and choose a distributed sub-queue with module labels using SKILL.md Step 3.1.
- If the error is in the **distributed runtime** but triggered after compilation → primarily distributed, still keep `oncall: pt2` if present.
- **Keep `oncall: pt2`** and add the distributed labels alongside it.
- Common pattern: "torch.compile breaks FSDP" needs `oncall: pt2` plus the distributed sub-queue and module labels from SKILL.md Step 3.1.
