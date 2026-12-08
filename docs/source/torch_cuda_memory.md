(torch_cuda_memory)=

# Understanding CUDA Memory Usage

To debug CUDA memory use, PyTorch provides a way to generate memory snapshots that record the state of allocated CUDA memory
at any point in time, and optionally record the history of allocation events that led up to that snapshot.

The generated snapshots can then be drag and dropped onto the interactiver viewer hosted at [pytorch.org/memory_viz](https://pytorch.org/memory_viz) which
can be used to explore the snapshot.

```{note}
By default, the memory profiler only has visibility into CUDA device memory allocated and managed through the
PyTorch allocator (e.g., ``torch.empty(..., device='cuda')``, :func:`torch.cuda.memory.CUDAPluggableAllocator`).
CPU pinned memory (host memory) can optionally be included by passing ``record_pinned_host_memory=True``
to :func:`~torch.cuda.memory._record_memory_history`; see {ref}`pinned_host_memory` below.

Libraries such as NCCL can allocate directly through the CUDA driver, outside the
PyTorch allocator. To include successful driver allocation requests in a snapshot,
enable the optional driver history described in {ref}`non_pytorch_alloc`.
```

## Generating a Snapshot

The common pattern for recording a snapshot is to enable memory history, run the code to be observed, and then save a file with a pickled snapshot:

```python
# enable memory history, which will
# add tracebacks and event history to snapshots
torch.cuda.memory._record_memory_history()

run_your_code()
torch.cuda.memory._dump_snapshot("my_snapshot.pickle")
```

## Using the visualizer

Open <https://pytorch.org/memory_viz> and drag/drop the pickled snapshot file into the visualizer.
The visualizer is a javascript application that runs locally on your computer. It does not upload any snapshot data.


(pinned_host_memory)=
## Including Pinned (Host) Memory

By default, memory snapshots only include CUDA device memory. To also capture CPU pinned memory
allocations (e.g., tensors created with ``pin_memory=True``), pass ``record_pinned_host_memory=True``:

```python
torch.cuda.memory._record_memory_history(record_pinned_host_memory=True)

run_your_code()
snapshot = torch.cuda.memory._snapshot()
# Host allocator data is in snapshot["host_segments"] and snapshot["host_traces"]
torch.cuda.memory._dump_snapshot("my_snapshot.pickle")
```

To record only host pinned memory and skip the CUDA device allocator entirely, pair
``record_pinned_host_memory=True`` with ``record_cuda=False``:

```python
torch.cuda.memory._record_memory_history(record_pinned_host_memory=True, record_cuda=False)
```

```{note}
The [pytorch.org/memory_viz](https://pytorch.org/memory_viz) visualizer does not yet support
displaying host memory data. You can inspect ``host_segments`` and ``host_traces`` programmatically
from the snapshot dict.
```

## Active Memory Timeline

The Active Memory Timeline shows all the live tensors over time in the snapshot on a particular GPU. Pan/Zoom over the plot to look at smaller allocations.
Mouse over allocated blocks to see a stack trace for when that block was allocated, and details like its address. The detail slider can be adjusted to
render fewer allocations and improve performance when there is a lot of data.

```{image} _static/img/torch_cuda_memory/active_memory_timeline.png
```


## Allocator State History

The Allocator State History shows individual allocator events in a timeline on the left. Select an event in the timeline to see a visual summary of the
allocator state at that event. This summary shows each individual segment returned from cudaMalloc and how it is split up into blocks of individual allocations
or free space. Mouse over segments and blocks to see the stack trace when the memory was allocated. Mouse over events to see the stack trace when the event occurred,
such as when a tensor was freed. Out of memory errors are reported as OOM events. Looking at the state of memory during an OOM may provide insight into why
an allocation failed even though reserved memory still exists.

```{image} _static/img/torch_cuda_memory/allocator_state_history.png
```

The stack trace information also reports the address at which an allocation occurred.
The address b7f064c000000_0 refers to the (b)lock at address 7f064c000000 which is the "_0"th time this address was allocated.
This unique string can be looked up in the Active Memory Timeline and searched
in the Active State History to examine the memory state when a tensor was allocated or freed.

(non_pytorch_alloc)=
## Identifying Non-PyTorch allocations

On Linux, PyTorch built with CUDA 13.5 or later can capture driver allocations using libcupti 13.5 or later and NVIDIA's `cupti-python` package. Enable capture before the library initializes:

```python
torch.cuda.memory._record_memory_history(record_cuda_driver="native_stacks")
try:
    run_workload()
    history = torch.cuda.memory._snapshot()["cuda_driver_history"]
    for event in history["events"]:
        print(event["action"], event["api"], event.get("size"), event.get("frames"))
finally:
    torch.cuda.memory._record_memory_history(None)
```

Driver history records CUDA driver calls from every thread in the process. Direct, pitched, managed and stream-ordered allocations and frees carry their address and context device when available. Stream-ordered calls include the stream. Pool allocation calls include a pool handle. Pool creation and default-pool lookup can identify its location. The current context device can differ from the backing device. Managed-pool locations express a preference. Pitched calls include the requested dimensions. Virtual memory events cover address reservation and freeing, backing creation, import, retention and release, and mapping and unmapping. A map ties an address range and offset to a backing handle. A backing create records its size, allocation type, requested handle types, location type and ID, compression, GPU-direct RDMA capability, usage and flags. Dedicated host/pinned allocation APIs are outside the capture.

Each event includes its action, API, sequence, Linux thread ID, host time in microseconds since the Unix epoch, context and correlation IDs, and CUDA result (zero means success). Duration is in nanoseconds when entry and exit were both observed. Failed calls carry input scalars and omit undefined outputs. In `"native_stacks"` mode, `frames` contains innermost-first dictionaries with `name`, `filename`, `line` and shared-library `module`. Repeated stacks share their frame lists in a snapshot. In `"bytes"` mode, scalar fields are still available.

The optional `cuda_driver_history` dictionary holds the schema `version`, the captured `events`, and an `errors` count for collection failures. Use `record_cuda=False` to skip allocator tracing on a backend that supports snapshots. Reconfiguring allocator history preserves driver events. Take a snapshot before calling `_record_memory_history(None)` to stop recording, or use `clear_history=True` to start a fresh window. Host memory grows with the number of calls and captured frames. The allocator timeline viewer displays allocator events.

Use the same snapshot to compare driver memory with allocator segments offline. This also works on a CPU machine.

```python
import pickle

with open("snapshot.pickle", "rb") as f:  # A trusted snapshot from your run
    snapshot = pickle.load(f)
report = torch.cuda.memory._analyze_driver_history(snapshot)
for row in report["rows"]:
    if row["requester"] == "NCCL":
        print(row)
```

Rows group calls by the requesting native library and location. Recognized requesters include NCCL, cuBLAS, cuDNN and the PyTorch CUDA allocator. Missing or unrecognized frames yield `unknown`. A library's caller stack identifies who made the request. It cannot establish which tensors use the memory.

| Field | What it counts |
| --- | --- |
| `direct_requested_bytes`, `backing_requested_bytes` | Cumulative successful requests. For pitched allocations the direct request is width × height. |
| `direct_live_bytes` | Direct allocation extents (including pitch padding) with no observed free. |
| `backed_bytes` | Locally created backing with an observed outstanding handle or mapping. Multiple mappings of one backing count once. |
| `mapped_bytes`, `reserved_address_bytes` | Mapped and reserved virtual address space. Mapped aliases each count. Imported mappings have their own row and their physical size is unknown. |
| `direct_outside_allocator_bytes`, `mapped_outside_allocator_bytes` | Bytes in known-device address ranges outside that device's allocator segments at snapshot time. |
| `failed_calls` | Failed calls, excluded from all byte counts. |

Fields are omitted when no corresponding activity was observed. These views overlap and should be read separately. `collection_errors` and `unmatched_events` flag missing evidence, for example a free whose allocation predates recording. The report describes the observed process and capture window. Async frees take effect in stream order, graph replay and context destruction can change allocation lifetimes, and exported memory can outlive this process's references. Host and managed memory have separate rows. Allocator and driver state are sampled in succession, so concurrent activity can change the overlap. No GPU residency measurement is implied.

Driver history holds Cuspy's CUPTI subscription and can share it with a Cuspy trace. A tool already holding an incompatible subscription can prevent recording from starting. Starting a Kineto CUDA profiler while Cuspy holds the subscription can leave Kineto without GPU events, including in later traces in the same process. Run Kineto CUDA profiling in a separate process when using this feature. While the subscription is live, CUDA graph annotations with `annotation_backend="auto"` select CUPTI. Disabling driver history releases its callbacks. Other Cuspy consumers may keep the subscription alive.

If you suspect CUDA memory is being allocated outside of PyTorch, you can collect the raw CUDA allocation info using
the pynvml package, and compare that to the allocation reported by pytorch.


To collect raw memory usage outside pytorch, use {func}`device_memory_used`

```python
import torch
device_idx = ...
print(torch.cuda.device_memory_used(device_idx))
```

## Snapshot API Reference

```{eval-rst}
.. currentmodule:: torch.cuda.memory
```

```{eval-rst}
.. autofunction:: _record_memory_history
```

```{eval-rst}
.. autofunction:: _snapshot
```


```{eval-rst}
.. autofunction:: _dump_snapshot
```
