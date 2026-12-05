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
        print(event["api"], event["size"], event.get("native_stack"))
finally:
    torch.cuda.memory._record_memory_history(None)
```

The driver source records successful device, managed, pitched and async/pool allocation calls and virtual memory backing creates (`cuMemCreate`). It excludes frees, dedicated host/pinned allocation APIs and IPC imports. Request totals can describe the same storage more than once. Use `record_cuda=False` with the driver option to skip allocator tracing. The allocator backend must still support memory snapshots, as the default native allocator does. Reconfiguring the allocator preserves driver history. Use `clear_history=True` to clear both histories, or `_record_memory_history(None)` to stop recording and discard driver events.

The snapshot's optional `cuda_driver_history` contains every process-wide event captured since recording started or history was cleared, regardless of the device passed to `_snapshot`. Host memory use grows with the event count and stack depth. The `errors` field counts capture failures. Each event contains the driver API name, size in bytes, CPU time in microseconds since the Unix epoch (`time_us`), and Linux thread ID (`thread`). Direct allocations return an `addr`. A backing create returns a `handle` and a numeric CUDA `CUmemLocationType` (`location_type`), plus `device` for device memory. In `"native_stacks"` mode, `native_stack` is one formatted string. Use `"bytes"` to omit it. Inspect these fields in the snapshot dictionary. The allocator timeline viewer displays allocator events.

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
