# torch.cuda

```{eval-rst}
.. automodule:: torch.cuda
```

```{eval-rst}
.. currentmodule:: torch.cuda
```

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    StreamContext
    can_device_access_peer
    check_error
    current_blas_handle
    current_solver_handle
    current_device
    current_stream
    cudart
    default_stream
    device
    device_count
    device_memory_used
    device_of
    get_arch_list
    get_device_capability
    get_device_name
    get_device_properties
    get_gencode_flags
    get_stream_from_external
    get_sync_debug_mode
    init
    ipc_collect
    is_available
    is_bf16_supported
    is_initialized
    is_tf32_supported
    memory_usage
    set_device
    set_stream
    set_sync_debug_mode
    stream
    synchronize
    utilization
    temperature
    power_draw
    clock_rate
    AcceleratorError
    OutOfMemoryError
```

## Random Number Generator

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    get_rng_state
    get_rng_state_all
    set_rng_state
    set_rng_state_all
    manual_seed
    manual_seed_all
    seed
    seed_all
    initial_seed

```

## Communication collectives

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    comm.broadcast
    comm.broadcast_coalesced
    comm.reduce_add
    comm.reduce_add_coalesced
    comm.scatter
    comm.gather
```

## Streams and events

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    Stream
    ExternalStream
    Event
    execute_on_streams
```

### Fork/join execution

`torch.cuda.execute_on_streams(streams, fn, *inputs)` calls `fn` with corresponding
items from each input sequence on each supplied stream, and returns a list of
results in stream order. Each input sequence must have one item per stream.
Ordinary streams, green-context streams, and mixtures are supported.
Callbacks run sequentially on the host, but their CUDA work can run concurrently.
Each stream waits for work already queued on the caller's current stream;
subsequent caller-stream work waits for all work queued by the callbacks.
This also applies to a single stream and to work queued before a callback raises.

On the caller's device, the helper switches directly between streams and restores
the caller once. Cross-device execution uses `torch.cuda.stream` to restore
per-device stream state. Neither path synchronizes the host. After an exception,
remaining callbacks are not invoked. Callbacks must enqueue work on the supplied
stream or explicitly join other streams they use. The caller stream is the
fork/join point, not every device's current stream.

Keep tensors and any owning green contexts alive until their work completes;
the usual cross-stream tensor lifetime rules still apply.
Callbacks can enter `torch.cuda.use_mem_pool` themselves to choose the allocator
used for their results.

## Graphs (beta)

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    is_current_stream_capturing
    graph_pool_handle
    CUDAGraph
    graph
    make_graphed_callables
    export_dot
    export_graph_data
```

### CUDA graph lifecycle hooks

Register callbacks that fire at each point in any CUDA graph's lifecycle -- capture
start, capture end, instantiate, each replay, and destroy -- for example, a profiler
observing graph lifecycle without the graph code carrying any consumer knowledge, and
including graphs the consumer did not build. Registering a hook is the opt-in and the whole
API -- the graph fires them; with none registered they are no-ops. Each has a per-graph
counterpart on {class}`torch.cuda.CUDAGraph`. Live in `torch.cuda.graphs`.

{func}`torch.cuda.graphs.rewrite_small_memsets` returns a ready-made capture-end hook. It
replaces small memset nodes -- what `zero_()` on a small dense tensor records -- with
fill-kernel nodes, which can replay faster inside a graph of kernels.
{func}`torch.cuda.graphs.rewrite_d2d_memcpys` replaces intra-device 1-D device-to-device
memcpy nodes (and, with ``cuda-bindings >= 13.5`` on CUDA 13.5+ drivers, ``flags == 0``
local copies inside ``MEMCPY_BATCH`` nodes from ``cudaMemcpyWithAttributesAsync`` /
``cudaMemcpyBatchAsync`` as a per-entry chain of copy kernels) with single-kernel copy
nodes, avoiding CUDA's 2-exec-node lowering while keeping host, peer-to-peer, multicast,
and ``PreferOverlapWithCompute`` copies on copy engines. Both are opt-in: register
them on the graphs, or globally in the application, that were measured to benefit.

```{eval-rst}
.. currentmodule:: torch.cuda.graphs
.. autosummary::
    :toctree: generated
    :nosignatures:

    register_graph_capture_start_hook
    register_graph_capture_end_hook
    register_graph_instantiate_hook
    register_graph_replay_start_hook
    register_graph_replay_end_hook
    register_graph_destroy_hook
    rewrite_small_memsets
    rewrite_d2d_memcpys

.. currentmodule:: torch.cuda
```

## Graph Kernel Annotations (prototype)

`torch.cuda.graph_annotations` annotates the kernels captured in a CUDA
graph with user metadata, keyed so the annotations can be joined against
the ``graph node id`` field on kernel events in profiler traces. Enable
recording per capture with the ``enable_annotations`` argument of
{class}`torch.cuda.graph`, then wrap regions of the captured workload in
{func}`~torch.cuda.graph_annotations.mark_kernels` scopes.

These APIs require the `cuda-bindings` package and a CUDA driver that
supports ``cudaGraphNodeGetToolsId`` (CUDA 13.1 or newer, or an equivalent
cuda-compat package); recording silently degrades to a no-op otherwise, and
is not supported on ROCm. Use
{func}`~torch.cuda.graph_annotations.is_available` to check support.

The end-to-end workflow: annotate during capture, profile the replay,
then merge the annotations into the exported trace and view it in
[Perfetto](https://ui.perfetto.dev).

```{note}
Keep the graphs alive until all profiles using their annotations have been
exported. For asynchronous Cuspy exports, also call
`prof.wait_for_exports()` before resetting or destroying the graphs.
Stopping the profiler or synchronizing CUDA alone does not guarantee that
buffered profiling records have been processed. Resetting or destroying a
graph removes its annotations, so pending profiles can lose that metadata.
Save any Python launch stacks before graph cleanup as well.
```

During capture:

```python
import torch
from torch.cuda.graph_annotations import mark_kernels, get_kernel_annotations

x = torch.randn(1024, 1024, device="cuda")

# Warmup: run the workload once outside capture so lazy initialization
# (e.g. cuBLAS handles) does not end up in -- or invalidate -- the capture.
y = x @ x.t()
z = torch.relu(y) @ x
torch.cuda.synchronize()

g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g, enable_annotations=True):
    with mark_kernels("attention"):
        y = x @ x.t()
    with mark_kernels({"name": "mlp", "layer": 3}):
        z = torch.relu(y) @ x

with torch.profiler.profile() as prof:
    g.replay()
    torch.cuda.synchronize()
prof.export_chrome_trace("trace.json")
```

Each kernel event in the exported trace carries a ``graph node id`` in its
``args``; the recorded annotations are keyed by the same ids, so merging
them into the trace is a dictionary lookup:

```python
import json

annotations = get_kernel_annotations()
with open("trace.json") as f:
    trace = json.load(f)
for event in trace["traceEvents"]:
    node_id = event.get("args", {}).get("graph node id")
    for ann in annotations.get(node_id, []):
        event["args"].update(ann)
with open("trace_annotated.json", "w") as f:
    json.dump(trace, f)
```

Opening ``trace_annotated.json`` in [Perfetto](https://ui.perfetto.dev)
(or ``chrome://tracing``) and clicking a kernel from the graph replay now
shows the annotation fields -- ``name: attention`` or ``name: mlp``,
``layer: 3`` -- alongside the kernel's grid and block sizes, identifying
which region of the captured workload each kernel came from.

Because annotations live in a process-global registry keyed by ids that
match the profiler's, the pickle of ``dict(get_kernel_annotations())``
can equally be saved next to a trace and joined offline.

To capture Python launch stacks as well, set
``annotation_config={"record_py_stacks": True}`` with ``enable_annotations=True``.
Recording uses Cuspy's CUPTI node-creation callbacks, even when no profiler
session is running. It requires `cupti-python`, a CUDA >= 13.5 build, CUPTI >= 13.5,
and a CUPTI subscription not already held by Kineto, Nsight Systems, or another profiler.
Use Cuspy for subsequent GPU profiling in the same process. Disable autograd
multithreading during both warmup and capture.

Stacks contain user Python frames on the launching thread for kernel, memcpy,
memset, batch-memory, event, and host nodes. Framework and generated Inductor
frames are omitted by default; C++ autograd nodes do not recover their forward Python
stacks. Conditional and child-graph body stacks require ``key_by="source"``
(CUPTI and driver >= 13.4); they are omitted with ``key_by="exec"``.

```python
from torch.cuda.graph_annotations import dump_kernel_py_stacks

g = torch.cuda.CUDAGraph()
with (
    torch.autograd.grad_mode.set_multithreading_enabled(False),
    torch.cuda.graph(
        g, enable_annotations=True, annotation_config={"record_py_stacks": True}
    ),
):
    y = x @ x.t()
dump_kernel_py_stacks("graph_stacks.json.gz")
```

Use ``annotation_config["py_stack_filter_paths"]`` to customize filtering:
``None`` keeps the defaults, a list or tuple of directory paths replaces them,
and ``[]`` disables frame filtering. For example, ``{"record_py_stacks": True, "py_stack_filter_paths":
["/my_project/wrappers"]}`` excludes only frames in that directory. Paths match
on directory boundaries, and relative paths are resolved when capture begins.

Read stacks with {func}`~torch.cuda.graph_annotations.get_kernel_py_stacks`
or save them beside the trace with
{func}`~torch.cuda.graph_annotations.dump_kernel_py_stacks`. The gzip-compressed
JSON maps decimal node-id strings to newline-separated ``filename:line:function``
frames, innermost first. With the default ``key_by="exec"``, look up a Cuspy
Chrome trace event using ``str((args["graph id"] << 32) | args["graph node id"])``.
For consumers reading CUPTI's ``sourceGraphNodeId``, use ``key_by="source"``
and look up that ID directly.
Save after instantiation and before resetting or destroying the graph.

```{eval-rst}
.. currentmodule:: torch.cuda.graph_annotations
```

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    is_available
    mark_kernels
    get_kernel_annotations
    get_kernel_py_stacks
    dump_kernel_py_stacks
    clear_kernel_annotations
```

```{eval-rst}
.. currentmodule:: torch.cuda
```

(cuda-memory-management-api)=

```{eval-rst}
.. automodule:: torch.cuda.memory
```

```{eval-rst}
.. currentmodule:: torch.cuda.memory
```

## Memory management

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

     empty_cache
     get_per_process_memory_fraction
     list_gpu_processes
     mem_get_info
     memory_stats
     memory_stats_as_nested_dict
     reset_accumulated_memory_stats
     host_memory_stats
     host_memory_stats_as_nested_dict
     reset_accumulated_host_memory_stats
     memory_summary
     memory_snapshot
     memory_allocated
     max_memory_allocated
     reset_max_memory_allocated
     memory_reserved
     max_memory_reserved
     set_per_process_memory_fraction
     memory_cached
     max_memory_cached
     reset_max_memory_cached
     reset_peak_memory_stats
     reset_peak_host_memory_stats
     caching_allocator_alloc
     caching_allocator_delete
     get_allocator_backend
     CUDAPluggableAllocator
     change_current_allocator
     MemPool
     HostMemPool
     LocalizedAllocator
```

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    caching_allocator_disabled
    caching_allocator_enable
```

```{eval-rst}
.. currentmodule:: torch.cuda
```

```{eval-rst}
.. autoclass:: torch.cuda.use_mem_pool
```

```{eval-rst}
.. currentmodule:: torch.cuda.nccl
```

```{eval-rst}
.. autofunction:: version
```

```{eval-rst}
.. currentmodule:: torch.cuda.profiler

.. autosummary::
    :toctree: generated
    :nosignatures:

    profile
    start
    stop
```

```{eval-rst}
.. currentmodule:: torch.cuda
```

## NVIDIA Tools Extension (NVTX)

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    nvtx.mark
    nvtx.range_push
    nvtx.range_pop
    nvtx.range
    nvtx.range_end
    nvtx.range_start
```

## Jiterator (beta)

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    jiterator._create_jit_fn
    jiterator._create_multi_output_jit_fn
```

## TunableOp

Some operations could be implemented using more than one library or more than
one technique. For example, a GEMM could be implemented for CUDA or ROCm using
either the cublas/cublasLt libraries or hipblas/hipblasLt libraries,
respectively. How does one know which implementation is the fastest and should
be chosen? That's what TunableOp provides. Certain operators have been
implemented using multiple strategies as Tunable Operators. At runtime, all
strategies are profiled and the fastest is selected for all subsequent
operations.

See the {doc}`documentation <cuda.tunable>` for information on how to use it.

```{toctree}
:hidden: true

cuda.tunable
```

## Stream Sanitizer (prototype)

CUDA Sanitizer is a prototype tool for detecting synchronization errors between streams in PyTorch.
See the {doc}`documentation <cuda._sanitizer>` for information on how to use it.

```{toctree}
:hidden: true

cuda._sanitizer
```

## GPUDirect Storage (prototype)

The APIs in `torch.cuda.gds` provide thin wrappers around certain cuFile APIs that allow
direct memory access transfers between GPU memory and storage, avoiding a bounce buffer in the CPU. See the
[cufile api documentation](https://docs.nvidia.com/gpudirect-storage/api-reference-guide/index.html#cufile-io-api)
for more details.

These APIs can be used with CUDA 12.6 or newer. In order to use these APIs, one must
ensure that their system is appropriately configured to use GPUDirect Storage per the
[GPUDirect Storage documentation](https://docs.nvidia.com/gpudirect-storage/troubleshooting-guide/contents.html).

On ROCm, the same APIs are backed by [hipFile](https://rocm.docs.amd.com/projects/hipFile/en/latest/)
rather than cuFile and require ROCm 7.14 or newer. The hipFile entry points and the ROCm system
configuration steps, which differ from the CUDA ones, are covered in
{ref}`hipFile (GPUDirect Storage)<rocm-gds>`.

See the docs for {class}`~torch.cuda.gds.GdsFile` for an example of how to use these.

{meth}`~torch.cuda.gds.GdsFile.load_storage` and {meth}`~torch.cuda.gds.GdsFile.save_storage`
first wait for the work already enqueued on the current stream, then block the host until the
transfer completes. {meth}`~torch.cuda.gds.GdsFile.load_storage_async`
and {meth}`~torch.cuda.gds.GdsFile.save_storage_async` are instead enqueued on the current stream
and return without waiting, and follow the usual {ref}`stream semantics<cuda-stream-semantics>`.
All four raise an error during CUDA graph capture.

```{eval-rst}
.. currentmodule:: torch.cuda.gds
```

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    is_available
    gds_register_buffer
    gds_deregister_buffer
    GdsFile

```

## Green Contexts (experimental)

{class}`~torch.cuda.green_contexts.GreenContext` supports SM partitioning,
workqueue configuration, or both for CUDA execution. Green contexts require
CUDA user-mode driver and `cuda.bindings` 12.8+;
splitting and workqueue configuration require 13.1+, locality domains and
localized allocations require 13.4+, and supplemental locality-domain SMs require
13.5+. These are runtime requirements, not requirements to rebuild PyTorch.
See the [cuda.bindings installation instructions](https://nvidia.github.io/cuda-python/).
The loaded CUDA user-mode driver must also provide the required APIs; upgrading
the bindings alone does not upgrade it. If the system's user-mode driver is too
old, install the corresponding `cuda-compat` package for a supported GPU/kernel-driver
combination and prepend its library directory to `LD_LIBRARY_PATH` before
starting Python. For 13.5 functionality, use `cuda-compat-13-5` and bindings 13.5+:

```bash
python -m pip install 'cuda-bindings>=13.5,<14'
LD_LIBRARY_PATH=/path/to/cuda-13.5/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} python your_program.py
```

Replace the path with the installed or extracted compat library directory.
No compat override is needed when the system-installed user-mode driver already
supports the required APIs.

### Partitioning and execution

Create disjoint groups in one operation, then run work on their streams:

```python
from torch.cuda.green_contexts import GreenContext

a, b = GreenContext.split(num_sms=(8, 16), coscheduled_sm_count=2, device_id=0)
stream = a.Stream()
with torch.cuda.stream(stream):
    x = torch.ones(32, device="cuda:0")
stream.synchronize()
```

Use CUDA events to order work across streams, as with other custom streams.
Partitioning does not reserve SMs against other contexts or guarantee concurrent
execution. Use {meth}`~torch.cuda.green_contexts.SMPartition.split` to retain the
remainder or manage partitions directly; its API documentation describes
subdivision, co-scheduling constraints, discovery, and backfill.

### Locality domains

On multi-domain GPUs, select groups by locality domain. With user-mode driver and
bindings 13.5+, `include_supplemental_sms=True` also selects eligible domain-owned SMs
beyond the nominal count. Per-domain group sizes can therefore be uneven:

```python
from torch.cuda.green_contexts import get_num_locality_domains

contexts = GreenContext.split(
    locality_domain_ids=tuple(range(get_num_locality_domains(0))),
    coscheduled_sm_count=2,
    include_supplemental_sms=True,
    device_id=0,
)
```

Use {func}`~torch.cuda.green_contexts.is_localization_supported` to check
capability and {func}`~torch.cuda.green_contexts.get_num_sms_per_locality_domain`
for the nominal SM count; each context's `sm_count` reports its actual allocation.
See the API docs for per-group options, query initialization/fork behavior, and
locality guarantees when using `backfill`.

Green-context streams also work with
{func}`~torch.cuda.execute_on_streams` for fork/join execution.

### Localized allocations

On multi-domain GPUs, {class}`~torch.cuda.LocalizedAllocator` selects physical
memory from a locality domain. Pair it with a {class}`~torch.cuda.MemPool` to
cache allocations:

```python
with torch.cuda.device(0):
    allocator = torch.cuda.LocalizedAllocator(0, device="cuda:0")
    pool = torch.cuda.MemPool(allocator=allocator.allocator())
    with torch.cuda.use_mem_pool(pool, device="cuda:0"):
        x = torch.ones(1024, device="cuda:0")
```

Allocation locality does not localize execution; use a green-context stream when
both are needed. Use the allocator only on its owning device, and keep contexts,
pools, and tensors alive until their GPU work completes. The allocator API docs
cover ownership and cleanup behavior.

### Automatic localization of modules

```{warning}
`torch.cuda.localize` is experimental. It currently only localizes
`torch.nn.Linear` layers, supports exactly two locality domains, and supports
inference only. Whether it speeds up a model depends on the workload (see
Limitations below). Training with localization enabled is unsupported.
```

`torch.cuda.localize` applies the primitives above to a network. By default it
replaces the parameters of every supported layer (`torch.nn.Linear` by default)
with tensors split across the device's locality domains. Each forward call then
runs once per domain on that domain's green-context stream, reading weights from
that domain's memory.

Data and compute placement must agree for this to help. A kernel running on one
domain's SMs that reads memory from another domain still succeeds, but every such
read crosses domains and is slower. Localization is analogous to NUMA (non-uniform
memory access).

```python
import torch

mod = torch.nn.Linear(256, 256, device="cuda").eval()
x = torch.randn(8, 256, device="cuda")

with torch.inference_mode():
    mod = torch.cuda.localize(mod)
    compiled_mod = torch.compile(mod, mode="reduce-overhead")
    out = compiled_mod(x)
```

Localization and subsequent forward calls must run inside
`torch.inference_mode()`, and `TORCH_CUBLAS_WORKSPACE_CACHE` must not be set to
`1`. See {func}`torch.cuda.localize` for the full list of restrictions, including
that localized parameters are read-only.
Compiling the localized module with `mode="reduce-overhead"`, as shown above, is
strongly recommended.

#### How it works

`torch.cuda.localize` walks the module tree for module types registered as
localizable (`torch.nn.Linear` by default). For each match, it swaps the
parameters named by the registered op's localized argument positions (`weight`
and `bias` for a linear) with a `torch.Tensor` subclass. That subclass turns every
localizable op into a fork/join:

1. The weights are pre-split into per-domain allocations.
2. The op runs once per domain on a green-context stream.
3. The outputs are concatenated into a single non-localized tensor, so downstream
   ops are unaffected.

The internal `_register_localizable_op` helper can register custom operations
before calling `torch.cuda.localize`; it is not a public API. Registering a
`module_type` alongside the op lets `torch.cuda.localize` rewrite that module's
parameters when it walks a model, the same way it handles `torch.nn.Linear`.

#### Limitations

**CUDA graphs are necessary to reduce overhead.** For every localizable op,
localization does additional work:

* An event is enqueued in the caller stream.
* Two green streams each wait on that caller event.
* Two kernel launches run instead of one.
* Each green stream records an event on itself.
* The caller stream waits on both green events.
* A concatenate operation produces a non-localized tensor.
* The green streams wait for the caller to finish consuming their outputs before
  reusing the branch buffers.

This adds latency per localizable op and can dominate performance for small ops.
`torch.cuda.localize` itself is also slower than a plain weight copy, because it
reallocates weights through the localized allocator.

CUDA graphs reduce CPU launch overhead by replaying the captured work.
Inductor can capture localized modules when CUDA Graph Trees are enabled,
for example with `torch.compile(..., mode="reduce-overhead")`. With
`backend="cudagraphs"`, localized modules run without CUDA graphs.

**Reading localized parameters.** Using a localized parameter in operations
other than `F.linear` can cause a graph break in `torch.compile`, even if the
parameter is not shared across modules. Examples include embedding lookups,
`weight.sum()`, and `x @ weight.t()`. With `fullgraph=True`, a graph break
causes compilation to fail.

**No cost model.** Localization can speed up some layers and slow down others.
Use `filter_fn` to select layers by module or fully qualified name. For example,
`torch.cuda.localize(model, filter_fn=lambda mod, fqn: fqn != "lm_head")`
skips the top-level `lm_head` layer. Layers that share a parameter must agree
on whether to localize it when both are candidates for localization.

**Numerics change.** For linear operations, localization splits output channels.
Each branch computes complete output elements, and concatenation joins them
without additional arithmetic. Different GEMM shapes and execution resources can
change kernel selection and floating-point rounding, so results may differ
numerically.

**Single-threaded use.** Call `torch.cuda.localize` and run all localized
models on the same host thread, even across CUDA devices. The first call
binds localization to that thread for the lifetime of the process, even
if all parameters are skipped or parameter validation fails. Calls from
other threads raise a `RuntimeError`.

All localized modules on a device share one CUDA stream per
locality domain. Work from different caller streams can queue behind earlier
work on the same domain stream.

Each call to `torch.cuda.localize` creates separate weight and temporary
memory pools per device for the parameters it localizes. Those parameters
and their detached aliases keep the pools alive.

```{eval-rst}
.. currentmodule:: torch.cuda

.. autosummary::
    :toctree: generated
    :nosignatures:

    localize
```

```{eval-rst}
.. currentmodule:: torch.cuda.green_contexts
```

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    GreenContext
    SMPartition
    get_num_locality_domains
    get_num_sms_per_locality_domain
    is_localization_supported
```


% This module needs to be documented. Adding here in the meantime

% for tracking purposes

```{eval-rst}
.. py:module:: torch.cuda.comm
```

```{eval-rst}
.. py:module:: torch.cuda.gds
```

```{eval-rst}
.. py:module:: torch.cuda.graph_annotations
```

```{eval-rst}
.. py:module:: torch.cuda.green_contexts
```

```{eval-rst}
.. py:module:: torch.cuda.jiterator
```

```{eval-rst}
.. py:module:: torch.cuda.nccl

.. autofunction:: torch.cuda.nccl.is_available
```

```{eval-rst}
.. automodule:: torch.cuda.nvtx
```

```{eval-rst}
.. currentmodule:: torch.cuda.nvtx
```

```{eval-rst}
.. py:module:: torch.cuda.profiler
```

```{eval-rst}
.. py:module:: torch.cuda.sparse
```

```{eval-rst}
.. toctree::
    :hidden:

    cuda.aliases.md
```
