# Running runtime-only parameterized CUDA graphs

This branch adds a `torch.compile` frontend that discovers pointer relocations
with two CUDA captures, shifting allocations by 256 bytes for the second capture.
It uses the native parameterized graph runtime and its eager allocator scheduler.
It requires no symbolic host tracing or changes to C++ operator implementations.
See [README_cudagraph_runtime.md](README_cudagraph_runtime.md) for the implementation
and changes to existing PyTorch components.

## Environment

Use a CUDA-enabled PyTorch build from this branch, including its native libraries,
and the matching Triton and `cuda-bindings` dependencies. A Python source overlay
on an unrelated PyTorch installation is insufficient. The current H100 evaluation
uses CUDA 13; this document does not establish compatibility with other CUDA
versions. The allocator backend must be `native`.

Set these variables **before starting Python**, and propagate them into containers
and every distributed worker:

```bash
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_HIP_ALLOC_CONF
export PYTORCH_ALLOC_CONF=expandable_segments:True,graph_capture_record_stream_reuse:True
export TORCHINDUCTOR_CUDAGRAPHS=1
export TORCHINDUCTOR_CUDAGRAPH_RUNTIME=1
export TORCHINDUCTOR_CUDAGRAPH_RUNTIME_STRICT=1
export NCCL_GRAPH_REGISTER=0
```

| Variable | Purpose |
| --- | --- |
| `PYTORCH_ALLOC_CONF` | Selects eager expandable segments and capture-time record-stream reuse. Keep both flags. Expandable segments provide VMM-backed replay allocations compatible with the capture allocator's mappings for ordinary 1D memcpy parameter updates. Do not select `backend:cudaMallocAsync`. |
| `PYTORCH_CUDA_ALLOC_CONF`, `PYTORCH_HIP_ALLOC_CONF` | Unset these legacy aliases so they cannot override the intended allocator configuration. |
| `TORCHINDUCTOR_CUDAGRAPHS=1` | Enables Inductor CUDA graphs. Enabling the runtime flag alone does not enable graphing. |
| `TORCHINDUCTOR_CUDAGRAPH_RUNTIME=1` | Selects the runtime-only two-capture frontend instead of CUDA graph trees. |
| `TORCHINDUCTOR_CUDAGRAPH_RUNTIME_STRICT=1` | Recommended: enables `triton.cudagraph_runtime_strict`, raising when the frontend declines capture or replay so fallback cannot silently replace the intended execution. |
| `NCCL_GRAPH_REGISTER=0` | Required for correctness for multi-GPU and multi-node workloads in this evaluation. Set it in every rank; it can also stay set for single-GPU runs. |

For the existing core-models validation harness, also set:

```bash
export CORE_RUNTIME_VALIDATE=0
```

`CORE_RUNTIME_VALIDATE` belongs to that harness, not to the PyTorch runtime. The
harness uses separate original correctness and replay checks; this setting avoids
its extra instrumented validation path. It does not disable parameterized replay.
A standalone application does not need this variable.

`CUDA_VISIBLE_DEVICES` is optional device selection; retain the launcher's assigned
GPU binding in distributed jobs. No symbolic-tracing environment variables or
CUPTI workspace instrumentation are required for the default frontend.

## Optional indirect pointers in workspaces

To discover pointers inside host-initialized library workspaces, install the
optional `cupti-python` dependency in the execution environment and enable:

```bash
export TORCHINDUCTOR_CUDAGRAPH_RUNTIME_INDIRECT_POINTERS=1
```

The equivalent compiler option is
`triton.cudagraph_runtime_indirect_pointers=True`. It defaults to false. Disabling
it avoids importing `cupti-python` or subscribing to CUPTI. Enabling it requires
`cupti-python>=13.2`; the regression environment uses version 13.4.0. Keep strict
mode enabled to surface missing dependencies or unsupported captures.

During both captures, CUPTI snapshots host buffers at memcpy API entry. The
frontend compares their contents for the same observed 256-byte device-pointer
shift used for kernel arguments. Host allocations themselves do not shift.

* For a captured linear H2D memcpy node, graph traversal associates the snapshot
  with that node. Replay patches an owned pinned host image and leaves the device
  copy at its original position in the graph, with its original dependencies.
* For an eager H2D copy during capture, replay updates only the discovered
  pointer fields in the external device workspace before graph launch. The copy
  must have stream/event ordering evidence. Non-pointer workspace bytes are not
  restored. The external allocation must have real physical backing and remain
  alive while the graph can replay. Raw `cudaMalloc` allocations, or suitable
  separate allocators, meet the backing requirement; placeholder-pool
  destinations are rejected. The eager memory planner is unchanged.

Observed NCCL workspace uploads can use the same mechanism.
Keep `NCCL_GRAPH_REGISTER=0` in every rank and validate the actual library version
and collective. Pinned replay images are separately owned per invocation so
queued replays cannot overwrite each other's host buffers.

The NCCL regression uses one CTA and `NCCL_WORK_ARGS_BYTES=64` to force workspace
uploads with a small nonzero argument budget. The tested NCCL 2.31.2 rejects zero
bytes on its symmetric path and hangs on the legacy path before graph capture.
This frontend does not alter NCCL's settings or fix that library limitation.

This mechanism is experimental, unsound, and incomplete. It does not discover
pointer tables populated by arbitrary CUDA kernels, recursively chase unknown
pointers, interpret mutable non-pointer fields, or prove that pointer-shaped
bytes are addresses. Changing pointer offsets and unmatched captured copies
decline rather than relaxing guards. Only linear H2D copies are supported, with
snapshots limited to 64 MiB each. External workspaces must not be concurrently
repurposed. CUPTI subscriber conflicts can prevent capture; start optional
profiling after graph setup when possible. No SASS analysis is used.

## Compile and verify replay

The two activation flags also have per-compilation equivalents. Explicit options
make the selected behavior clear and allow strict capture checking:

```python
import torch
from torch._dynamo.utils import counters


def step(x):
    return x.sin() + x.cos()


compiled = torch.compile(
    step,
    options={
        "triton.cudagraphs": True,
        "triton.cudagraph_runtime": True,
        "triton.cudagraph_runtime_strict": True,
    },
)

before = counters["inductor"].copy()
for _ in range(4):
    x = torch.randn(1024, device="cuda")
    actual = compiled(x)
    torch.testing.assert_close(actual, step(x))
torch.cuda.synchronize()

names = ("direct_calls", "captures", "replays", "declines")
observed = {
    name: counters["inductor"]["cudagraph_runtime_" + name]
    - before["cudagraph_runtime_" + name]
    for name in names
}
print(observed)
if observed["captures"] == 0 or observed["replays"] == 0:
    raise RuntimeError("This run did not demonstrate parameterized capture and replay")
if observed["declines"]:
    raise RuntimeError("Parameterized capture or replay declined")
```

For each compiled specialization, the first real invocation runs the compiled
callable directly and returns its outputs. The second invocation captures twice
with disposable placeholders and immediately replays on its real inputs. Later
invocations replay. Forward graphs, backward graphs and compiled partitions each
have their own lifecycle. With one stable specialization, four calls normally
produce one direct call, two captures and three replays; partitioning can increase
the totals. Input addresses can change without requiring a new specialization.

Registered constant opaque inputs, including hoisted layer names, specialize
replay using their Python type and registered equality/hash contract. As in
`torch.compile`, these objects must represent immutable values. Different values
get separate graph variants. Mutable opaque inputs remain unsupported.

The first real call performs mutations and advances RNG once. Capture-time RNG
state is restored before replay. Keep ordinary training/backward/optimizer calls
in their original order; no separate application warmup execution or input clones
are required for correctness.

Set `TORCHINDUCTOR_CUDAGRAPH_RUNTIME_STRICT=1` before importing PyTorch to make
strict mode the default for compilations. Setting it to `0`, or leaving it unset,
defaults to `triton.cudagraph_runtime_strict=False`. Explicit compiler options
override this environment default.

Strict mode raises when this frontend declines capture or replay. With strict
mode disabled, it can fall back to compiled execution and
emit a `cudagraph_runtime_decline` structured artifact. Compiler-excluded regions
can still run uncaptured even with strict mode. Check positive replay counters
and steady-state counter deltas rather than treating a successful run as replay
proof. Do correctness checks and counter inspection outside timing windows.

## Preserve an existing compile mode

`torch.compile` accepts either `mode` or `options`, so expand an existing mode
before adding runtime options. Preserve any other existing options:

```python
import torch
from torch._inductor import list_mode_options

options = dict(list_mode_options("reduce-overhead"))
options.update({
    "triton.cudagraphs": True,
    "triton.cudagraph_runtime": True,
    "triton.cudagraph_runtime_strict": True,
})
compiled = torch.compile(model, options=options)
```

Pass the application's original `backend`, `fullgraph` and `dynamic` settings as
usual. Explicit compiler options can override the environment defaults. This
frontend owns the CUDA graph policy; do not install another `cudagraph_policy`
alongside it.

## Changing shapes and distributed workloads

For frequently changing dimensions, strides or interior offsets, first try adding
these existing compiler options to the application's options:

```python
options.update({
    "graph_partition": True,
    "triton.cudagraph_skip_dynamic_graphs": True,
})
```

This keeps excluded operations compiled while stable regions can replay. If
static partitions of changing parent graphs still repeatedly capture, the more
conservative `triton.cudagraph_skip_symbolic_parents=True` excludes the whole
FX/AOT parent when any partition needs symbolic inputs. It can exclude additional
work and does not prevent Dynamo recompilation. Report the excluded regions and
verify actual forward/backward replay and a compilation-free measurement window.
Keep this policy identical between comparison arms.
Do not relax dimension, stride or interior-pointer guards to suppress recapture.
CUDA graph trees' rerecord limits do not bound this frontend's variant cache.

Keep the original distributed topology and GPU binding, with
`NCCL_GRAPH_REGISTER=0` in every rank. Two-capture discovery does not recursively
relocate arbitrary pointers stored inside opaque workspaces. Captured kernels
that rebuild pointer tables can work; host-initialized pointer tables need the
optional indirect-pointer configuration above. Distributed correctness must be
checked for the actual workload rather than inferred from successful capture.

## Compiled baseline without graphs

Run the comparison in a fresh process, preserving the workload, compiler policy
and allocator settings. Disable **both** graph flags:

```bash
export TORCHINDUCTOR_CUDAGRAPHS=0
export TORCHINDUCTOR_CUDAGRAPH_RUNTIME=0
```

Also set `triton.cudagraphs=False` and `triton.cudagraph_runtime=False` in any
explicit options, after expanding the original mode. Otherwise a mode such as
`reduce-overhead` can turn CUDA graphs back on. Keep `torch.compile` enabled and
verify that the baseline's runtime capture/replay counts remain zero.

## Diagnostics and cleanup

`TORCH_LOGS=cudagraphs` enables CUDA graph diagnostics. For a CUDA memcpy-node
update failure, retry separately with `CUDA_LOG_FILE=stdout`. Keep diagnostic
instrumentation out of performance measurements. Ordinary 1D device copies retain
their memcpy nodes; genuinely multidimensional copies use kernels because CUDA
cannot update those memcpy nodes' parameters.

For explicit teardown after all work is complete, call
`torch._inductor.cudagraph_runtime.reset_cudagraph_runtime()` before destroying
distributed process groups. It clears variants owned by other threads as well.
Do not clear the cache inside a measured iteration loop.

The focused test suite is:

```bash
python test/inductor/test_cudagraph_runtime.py -v
```
