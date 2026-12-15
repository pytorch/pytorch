# FSDP Review Guidelines

FSDP implements two mirrored dataflows: **unshard** (sharded parameter ->
copy-in -> all-gather -> copy-out -> unsharded parameter) and its autograd VJP,
**gradient reduction** (unsharded grad -> copy-in -> reduce-scatter [+ HSDP
all-reduce] -> sharded `.grad`). Design invariants sit on one public contract
(**Placement**) and three internal implementation axes (**Collective layout**,
**Ownership**, **Schedule**), plus gradient, rank-agreement, and activation
checkpointing contracts built on top.

## 1. Placement, Padding, and Parameter Identity

- **Placement is a public contract:** changes to shard boundaries, padding,
  alignment, `shard_placement_fn`, or DTensor specs break user code,
  optimizers, and distributed checkpoints (DCP). Verify both `Shard(0)` (stored
  padded so ranks contribute equal bytes) and uneven `Shard(i>0)` (stored
  compact and padded on unshard).
- **Shard before materializing:** FSDP2 keeps sharded DTensors on `meta` until
  `to_empty(device)`. Flag paths that materialize full unsharded parameters
  unnecessarily during construction or checkpoint load.
- **Re-binding replaced parameters:** `to_empty()`, `load_state_dict(assign=True)`,
  and dtype casts replace parameter tensors. Verify `reset_sharded_param` /
  `pre_unshard` re-binds parameters to the expected storage and handles tied or
  aliased parameters consistently across FSDP groups.

## 2. Collective Layout and Packing

- **Mirror unshard and reduction:** gradient reduction is the backward of
  unshard; placement slice mappings and padding rules must agree across both
  directions.
- **Keep collective layout invisible to users:** packing, grouped per-parameter
  collectives, or custom all-gather layouts must leave unsharded parameters,
  sharded `.grad`, and checkpoints identical to the default path.
- **Extension hooks:** `fsdp_pre_all_gather` / `fsdp_post_all_gather` tensor
  subclass hooks must produce identically shaped, padded collective inputs on
  every rank.
- **Device and backend neutrality:** do not assume views are zero-cost on every
  backend or introduce CUDA-only assumptions outside backend-specific code.

## 3. Stream Ownership and Unsharded Storage Lifetime

- **No `record_stream` in FSDP2/engine code:** FSDP2 intentionally dropped
  `record_stream` for deterministic peak memory without blocking the CPU.
  Release cross-stream buffers by holding a reference until the allocating
  stream enqueues `wait_event` on an event recorded after the consumer's last
  read, *before* dropping the reference. Flag any bare cross-stream buffer drop
  (race) or new `record_stream` on FSDP-owned buffers.
- **Allocation stream and lifetime:** buffers that outlive their collective
  (e.g., reduce-scatter outputs feeding HSDP all-reduce or user hooks, or
  sharded `.grad` tensors) must remain referenced until every consumer stream
  has waited on them, and should be allocated on the appropriate stream pool so
  later allocations can reuse memory cleanly.
- **Free unsharded storage via `resize_(0)`:** autograd holds references to
  unsharded parameters and their views across forward/backward. Resharding must
  resize the underlying `StorageImpl` to 0 bytes (never drop or replace the
  `nn.Parameter` object), and the pre-backward refill must re-allocate and write
  into the *same* `StorageImpl` under `no_grad` and
  `torch.autograd._unsafe_preserve_version_counter` so saved tensors and
  version checks stay valid.
- **CPU offload:** verify H2D copies order before compute and non-blocking D2H
  gradient copies synchronize via an event before the optimizer step reads CPU
  gradients.

## 4. Schedule, Hooks, State Machine, and Prefetching

- **Hook placement and output shapes:** forward hooks (`prepend=True`,
  `with_kwargs=True`) and backward triggers (output tensor/node hooks and input
  post-backward autograd Functions) must handle non-tensor inputs/outputs and
  view outputs (where in-place ops can drop tensor hooks) cleanly.
- **Avoid autograd reference cycles:** do not introduce `register_multi_grad_hook`
  patterns that create uncollectable cycles across inputs and `grad_fn`s or
  keep detached activations alive past backward.
- **Idempotent state transitions:** every hook may fire zero, one, or multiple
  times (unused outputs, repeated module calls, tied weights, recompute). Verify
  phase/residency guards (`IDLE`, `FORWARD`, `PRE_BACKWARD`, `POST_BACKWARD`)
  are idempotent and reset cleanly in the end-of-backward callback (or
  `reset_iter_state()` on error).
- **End-of-backward catch-all:** any module whose post-backward hook never
  fires (e.g., first layer whose inputs do not require grad, unused outputs,
  or modules skipped in backward) must still be reduced/resharded and finalized
  by the queued end-of-backward callback (or manual `finalize_backward` under
  pipeline schedules).
- **Prefetch ordering and cleanup:** backward prefetch must walk **reverse
  post-forward order** (not reverse pre-forward order), stop at forward
  boundaries under gradient accumulation, and skip units with
  `set_unshard_in_backward(False)`. For overlap, issue the next all-gather
  *before* the current reduce-scatter. Every prefetched buffer must be consumed
  or released at end of backward so memory is not pinned and stale pre-optimizer
  weights are not used in the next step.

## 5. Gradient Semantics, HSDP/TP, and Rank Agreement

- **Dtypes:** distinguish wire `reduce_dtype` from declared accumulation
  `grad_dtype`. Reduction dtype promotion must depend only on rank-invariant
  declared dtypes (never per-rank transient incoming gradient dtypes).
- **Scaling:** verify `set_gradient_divide_factor`, `set_force_sum_reduction_for_comms`,
  and fp16/bf16/fp32 pre/post-divide paths never double-divide, drop a divide
  factor, or mismatch between `PREMUL_SUM`, `AVG`, and `SUM`.
- **`.grad` output contract:** reduced `.grad` must match the sharded parameter
  in shape, DTensor placement spec, device, `sharded_grad_dtype`, and
  contiguous strides (clone padded `Shard(i>0)` views into compact tensors).
- **HSDP and TP composition:** ensure one sum per mesh dim on which a parameter
  is replicated and used differently per rank. For TP-replicated weights (e.g.,
  norm weights under sequence parallel), redistribute `Partial` non-dp dims
  before dp reduce-scatter. Respect flag-ordering invariants (e.g.,
  `set_requires_gradient_sync` overwrites `set_requires_all_reduce`) and handle
  partial RS output accumulation cleanly when `requires_all_reduce=False`.
- **Rank agreement (deadlock prevention):** every rank must issue the exact same
  collectives in the exact same order with identical shapes and dtypes. Flag any
  code path where participation, dtype choice, or collective ordering can
  diverge across ranks (e.g., conditional parameter use or unused-parameter
  reduction). Whole-model reductions (`clip_grad_norm_`, `ShardedGradScaler`)
  must count each sharded piece once and each replicated piece once, and ranks
  with empty shards must still participate in collectives.

## 6. Activation Checkpointing Composition

- **Same parameter objects and storage:** during non-reentrant activation
  checkpoint recomputation, the replayed forward must see the exact same
  unsharded `nn.Parameter` objects and refilled storage, already gathered before
  recompute begins.
- **Recompute-aware hooks:** forward hooks running inside backward (`PRE_BACKWARD`
  or active autograd graph task) may only unshard -- they must *not* reshard,
  mutate forward gradient dtype decisions, mark a new forward start, or alter
  `post_forward_order` (which would corrupt backward prefetch order).
- **Selective Activation Checkpointing (SAC):** when FSDP runs inside a
  checkpointed region, ensure FSDP's internal unshard ops do not desynchronize
  SAC's per-op cache/replay counts.
