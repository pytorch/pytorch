# Concrete capture frontend for parameterized CUDA graph replay

This experimental frontend uses two ordinary CUDA stream captures of Inductor's
compiled callable. Every allocation in the second capture is shifted by 256
bytes relative to the first. Matching parameter fields become relocations in a
concrete memory plan. The native runtime in `torch/csrc/cuda/graph_runtime`
allocates backing tensors, patches executable nodes, launches the graph, and
constructs outputs. The frontend does not import the symbolic host tracer, intercept tensor
operations, or require changes to operator C++ implementations.

The private `_HostTraceProgram` and `_HostTraceVariant` Python binding names are
retained for compatibility. Their implementation is the replay runtime only;
this branch does not include the symbolic tracer, its operator wrappers, or its
Python tape compiler.

Enable it with:

```sh
export PYTORCH_ALLOC_CONF=expandable_segments:True,graph_capture_record_stream_reuse:True
```

Set the allocator configuration before starting Python, then compile:

```python
compiled = torch.compile(
    model,
    options={
        "triton.cudagraphs": True,
        "triton.cudagraph_runtime": True,
        "triton.cudagraph_runtime_strict": True,
    },
)
```

`TORCHINDUCTOR_CUDAGRAPH_RUNTIME=1` also selects the policy when CUDA graphs are
enabled. Strict mode raises on a declined capture; the default records a
`cudagraph_runtime_decline` structured artifact and runs that specialization
uncaptured. `torch._dynamo.utils.counters["inductor"]` exposes
`cudagraph_runtime_captures`, `cudagraph_runtime_replays`, and
`cudagraph_runtime_declines`. Check replay counts when measuring benchmarks so
fallbacks cannot be mistaken for successful parameterized replay.

Each exact input layout, scalar value, storage extent, and input storage-alias
pattern has its own specialization. Input addresses can change between calls.
For each specialization, the first invocation runs the compiled callable directly
on the real inputs and returns its outputs. This real execution serves as warmup
and advances RNG and performs mutations normally. On the second invocation, two
captures use disposable placeholder inputs, then the memory plan is built and the
graph immediately replays against that invocation's real inputs. Later invocations
replay normally. Forward graphs, backward graphs, and CUDA partitions each follow
this sequence independently.

For frequently changing shapes, combine `graph_partition=True` with
`triton.cudagraph_skip_dynamic_graphs=True`. If new parent specializations still
recapture their static partitions, also set
`triton.cudagraph_skip_symbolic_parents=True`. A compiled FX/AOT parent containing
symbolic partition inputs then runs without CUDA graphs, including its static
partitions. Other static parents can still use parameterized replay. This
conservative policy has its own compiler cache key and preserves dimension,
stride, and interior-offset guards. It does not prevent Dynamo from compiling new
specializations. Keep the compiler policy options identical between comparison
arms when measuring this configuration.

Placeholder storages preserve input aliases, offsets, and strides. Neither capture
is replayed on its placeholder backing. Capture-time RNG state is restored before
real replay. Capture pools are released after instantiation and before replay.
Returned output aliases retain their backing storage. The boxed input list is
consumed by the direct callable or transferred to the native boxed replay. The
`cudagraph_runtime_direct_calls` counter records first invocations; verification
must also require positive captures and replays after subsequent invocations.

## Memory and runtime boundary

`CUDAGraph.get_mem_allocator()` provides the custom capture backing allocator
from `facebookexternal/param_graph_launch`. Its physical pages may alias, so
running either captured graph before patching is invalid. Two small allocator
adapters share its reservations and expose the second set 256 bytes later.

Exact capture logging disables block reuse and segment-size rounding for the
custom pool, preserving distinct logical allocations. Completed frees are also
recorded, without enabling or changing global allocator memory history.
The eager memory scheduler in `torch.cuda._host_trace_memory_plan` records the
capture pool's allocation and completed-free events. Each captured allocation receives its own replay base. The scheduler
requests tensors and scratch from the eager caching allocator, returning scratch
and eligible boxed inputs in their captured free order before the graph is queued. The allocator can then
coalesce their blocks with adjacent free space in the owning segment. No custom
arena, donated-input suballocator, or output-packing option remains. Fresh output
storages have independent ownership.

Concrete capture retains input metadata without retaining the placeholder CUDA
tensors. Their ordinary destruction therefore reaches the existing pool log.
The resulting allocation/free sequence accounts for a library operation that
puts an input pointer in a device workspace and reads it in a later kernel.
Inferring its lifetime from direct kernel arguments alone would free it early.
Cross-stream frees retain the allocator's capture-time completion rules.
Arguments whose storage is returned or viewed by an output are retained. Other
input aliases and external tensor/storage owners also prevent the allocator from
reusing live storage.

The native boxed call consumes the input list after validation and restores it
on a pre-execution decline. It drops eligible input Python objects before taking
the device allocator lock, retaining their storage until the scheduled free.
Early input release applies only to native allocations made on the replay stream.
Inputs allocated on another stream or by a foreign allocator stay alive until
the graph is queued.
Storage metadata queries avoid creating Python storage wrappers, which would
prevent this early release under the existing native safety check. The allocator
lock spans the allocation/free sequence and graph launch. Existing segment-release
checks and replay-hook fallbacks remain in effect: a segment released after a
reclaimed input raises rather than launching with invalid input bytes; ordinary
temporary-only fallback can use a run buffer. Allocation/free recording does not
discover pointers preinitialized in opaque workspace contents outside the graph.
Optional CUPTI observation discovers a subset of these pointers separately;
the allocator planner does not change.

Replay allocation uses raw tensor factories without initialization kernels.
Deterministic fills already captured from the callable stay in graph order;
an extra prelaunch fill could overwrite donated inputs before their graph reads.

The native runtime's integer program contains only constants and input pointer
reads; no symbolic analysis is performed. It receives the same allocation,
view, node-field, and step representation extracted from concrete captures. The runtime accepts
an optional `unpatched` spec flag so captures can start with parameter images
that differ from the planner's initial base addresses.

## Scope

The initial frontend handles reflected kernel argument images, memset nodes,
linear and two-dimensional pitched device-to-device copies, empty nodes, and ordinary completion
edges. It rejects host transfers, unsupported node types, and changing launch
geometry. Kernel bytes outside the observed pointer shifts retain the first
capture's values, including library padding and per-launch bookkeeping. This
matches Experiment 3; it cannot distinguish such bytes from an unrecognized
pointer or a changing scalar that affects computation. Input/output tensors must
be ordinary strided CUDA tensors. Empty outputs preserve their layouts and
storage aliases; fresh zero-byte storages receive independent replay backings.
Conjugate and negative view bits are included in specialization keys, preserved
on capture inputs, and restored on returned aliases.
Unpinned zero-dimensional CPU inputs are specialized on their exact value bytes.
Their disposable capture storages preserve values and aliases. This handles
SDPA's CPU seed/offset placeholders on the first uncaptured forward invocation.
A capture that mutates a CPU scalar or passes its storage as a kernel pointer
declines, since graph replay cannot reproduce that host-side behavior.
One-dimensional device copies retain their CUDA memcpy nodes and use native
executable-node parameter updates. Eager expandable segments provide VMM-backed
replay allocations compatible with the capture allocator. Multidimensional device
copies become Triton copy kernels because CUDA cannot update those memcpy nodes.
Copies using `cudaMemcpyDefault` require both endpoints to be device memory;
their direction is resolved before instantiation so native updates preserve it.
Programmatic dependencies become completion dependencies before planning. This
keeps lifetime reuse safe and gives up the overlap those edges would permit.
Constant `None`, boolean, integer, and float outputs are checked across captures and restored around the tensor-only
native result.

With Inductor graph partitioning enabled, the policy wraps each CUDA partition.
CPU computations and host transfers run outside capture, including complex
`prims.device_put` calls that use fallback kernels rather than `DeviceCopy` IR.

A single captured generator is supported: known seed/offset pointers stay bound
to the first graph, whose native replay advances RNG state. Multiple generators
are unsupported. Encoded tensor-map descriptors are not relocated.

The two-capture method is observational: matching a 256-byte change is not a
proof of pointer identity. It does not recursively patch pointers in arbitrary
device or host workspace contents. A pointer table rebuilt by captured kernels
can work when its address-producing arguments are relocated. Opt into
`triton.cudagraph_runtime_indirect_pointers=True` to snapshot host-created pointer
tables through optional `cupti-python`. Captured H2D nodes use owned pinned host
images; eager uploads to real-backed external workspaces receive pointer-field
updates before launch. Eager uploads into placeholder allocations are rejected.
This does not include SASS analysis or recursive pointer discovery. See
[README_digraphs3.md](README_digraphs3.md#optional-indirect-pointers-in-workspaces)
for dependencies, ownership requirements, and limitations. Use strict mode and
correctness checks for the intended workload.

## Changes to existing components

* `CUDACachingAllocator`: an optional exact-size mode on the existing pool log,
  limited to custom pools. It bypasses cached-block reuse and logs completed
  frees. Ordinary allocation and existing log callers retain their behavior.
  This extends the WIP `takePoolLog` virtual signature; an out-of-tree allocator
  overriding that method needs an updated override and rebuild.
* `CUDAGraph` and `Graph.cpp`: expose captured RNG state addresses and explicit
  capture-pool release, and bind the capture allocator, paired allocator
  adapters, and concrete node snapshots. Pool release requires instantiation;
  callers must relocate pointers before replay. No expandable-segment changes
  are needed.
* Native graph runtime: the optional `unpatched` initialization flag and a
  boxed variant call that transfers input ownership and restores pre-execution
  misses. The existing eager allocator execution and safety checks are reused.
* Memory planning: the allocation/free scheduler and plan dataclasses are shared
  in a lightweight module. Symbolic tape analysis, symbolic tracing, and symbolic
  arena planning are not part of this branch. The previous custom concrete arena planner is removed.
* `GraphRuntime.h`: storage identity, address, and extent queries without creating
  a Python storage wrapper. This is a private binding, not an allocator change.
* Inductor configuration and policy selection: opt-in routing to this frontend;
  CUDA graph tree backward-generation bookkeeping is bypassed for this policy.
  Existing CUDA partitions are preserved. CPU-source `prims.device_put` fallback
  nodes are partition boundaries, matching ordinary `DeviceCopy` nodes.

No operator-specific C++ changes or changes under `.ci/docker/` are required.

## Validation

Run the focused tests with the repository test runner:

```bash
python test/inductor/test_cudagraph_runtime.py -v
```

The suite checks planner lifetimes, shifted allocation identities, input/output
aliases, retained outputs, RNG reseeding, forward/backward numerics, boxed input
ownership, segment coalescing for larger outputs, parallel streams, replay hooks,
and cleanup after a declined capture. GPU tests also check
that the symbolic host-tracing modules were not imported by the execution path.
