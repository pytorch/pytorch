---
myst:
  html_meta:
    description: A guide to torch.xpu, a PyTorch module to run on Intel GPU (XPU)
    keywords: XPU, Intel GPU, torch.xpu
---

(xpu-guide)=

# XPU guide

## Device

PyTorch XPU device management APIs are primarily provided through the {mod}`torch.xpu` module.

### Device visibility

To restrict the set of visible XPU devices, set the `ZE_AFFINITY_MASK` environment variable before launching your application. Only the devices specified by this variable will be visible to the application.

If `ZE_AFFINITY_MASK` is not set, all available XPU devices are visible by default.

For example, on a system with eight XPU devices:

| ZE_AFFINITY_MASK | Device 0 | Device 1 | Device 2 | Device 3 | Device 4 | Device 5 | Device 6 | Device 7 |
|------------------|----------|----------|----------|----------|----------|----------|----------|----------|
| (not set)        | Visible  | Visible  | Visible  | Visible  | Visible  | Visible  | Visible  | Visible  |
| 0,1,2,3,4,5,6,7  | Visible  | Visible  | Visible  | Visible  | Visible  | Visible  | Visible  | Visible  |
| 0,2,4,6          | Visible  | Hidden   | Visible  | Hidden   | Visible  | Hidden   | Visible  | Hidden   |

For example:
```bash
# Make only devices 0 and 1 visible.
export ZE_AFFINITY_MASK=0,1

python train.py
```

### Device synchronization

Starting with PyTorch 2.14, {func}`torch.xpu.synchronize` performs device-wide synchronization—waiting for all work submitted to the specified XPU device, including work enqueued on external SYCL queues—on Intel® Arc™ B-Series GPUs or newer (Xe2 architecture or later) with a supported driver. Otherwise, it falls back to synchronizing only the streams in PyTorch's internal stream pools, leaving external SYCL queues unsynchronized.

### Device telemetry

The {mod}`torch.xpu` module provides telemetry APIs to query real-time hardware metrics directly from Python:

- {func}`torch.xpu.temperature`: GPU core temperature
- {func}`torch.xpu.clock_rate`: GPU clock frequency
- {func}`torch.xpu.power_draw`: Power consumption
- {func}`torch.xpu.utilization`: Compute engine utilization
- {func}`torch.xpu.memory_usage`: Memory bandwidth utilization
- {func}`torch.xpu.device_memory_used`: Global memory usage
- {func}`torch.xpu.memory.list_gpu_processes`: Memory usage per process

These telemetry APIs require the `pyzes` package. For full telemetry support, Intel® Arc™ B-Series GPUs or newer (Xe2 architecture or later) are recommended.

## Stream

{class}`torch.xpu.Stream` is a wrapper around a `sycl::queue` (analogous to `cudaStream_t`) that represents an in-order asynchronous execution queue on an XPU device. Operations submitted to the same stream are executed sequentially in submission order, while operations on different streams may execute concurrently, subject to hardware and runtime scheduling. To enforce ordering between operations on different streams, use explicit synchronization functions such as {func}`~torch.xpu.synchronize` or {meth}`~torch.xpu.Stream.wait_stream`. For example:

```python
import torch

x = torch.randn(1024, device="xpu")
s = torch.xpu.Stream()

# `x` was produced on the current stream, so `s` must wait for it.
s.wait_stream(torch.xpu.current_stream())
with s:
    y = x * 2

# Order the current stream after `s` without blocking the host.
torch.xpu.current_stream().wait_stream(s)
z = y + 1
```

{class}`torch.xpu.Stream` is fully compatible with the device-agnostic {class}`torch.Stream` interface, allowing you to write portable stream management code across different accelerator backends.

Use {func}`torch.xpu.get_stream_from_external` to create a {class}`torch.xpu.Stream` from an externally managed `sycl::queue`. This is useful when integrating PyTorch with existing SYCL applications or libraries that already manage their own queues, providing functionality similar to {class}`torch.cuda.ExternalStream`.

Unlike CUDA, XPU (SYCL) does not have a special default (null) stream with implicit cross-stream synchronization semantics. The initial stream returned by {func}`torch.xpu.current_stream` is a regular `sycl::queue` from PyTorch's stream pool, so operations submitted to it do not implicitly synchronize with other streams.

## Event

{class}`torch.xpu.Event` is a wrapper around a `sycl::event` (analogous to `cudaEvent_t`) synchronization primitive. It can be used to monitor XPU execution progress, measure elapsed execution time, and synchronize dependencies across {class}`torch.xpu.Stream` or {class}`torch.Stream` instances. For portable event synchronization across accelerator backends, use the device-agnostic {class}`torch.Event` interface.

To monitor XPU execution progress:

```python
import torch

x = torch.randn(1024, 1024, device="xpu")
event = torch.xpu.Event()

y = torch.matmul(x, x)
event.record()

# Non-blocking check for completion
done = event.query()
# Block the host until the recorded work completes
event.synchronize()
```

To measure elapsed execution time (in milliseconds):

```python
import torch

x = torch.randn(1024, 1024, device="xpu")
start = torch.xpu.Event(enable_timing=True)
end = torch.xpu.Event(enable_timing=True)

start.record()
y = torch.matmul(x, x)
end.record()

end.synchronize()
elapsed_ms = start.elapsed_time(end)
```

To synchronize dependencies across streams without blocking the host:

```python
import torch

s1 = torch.xpu.Stream()
s2 = torch.Stream()
event = torch.xpu.Event()

with s1:
    x = torch.randn(1024, device="xpu")
    y = x * 2
    event.record(s1)

# Make `s2` wait for `event` before reading `y`
s2.wait_event(event)
with s2:
    z = y + 1
```

Starting with PyTorch 2.16, {class}`torch.xpu.Event` supports inter-process communication (IPC) on Linux with Intel® Arc™ B-Series GPUs or newer (Xe2 architecture or later).

## Memory management

By default, PyTorch XPU uses a caching memory allocator to speed up memory allocations. This reduces runtime allocation and deallocation overhead as well as memory fragmentation. However, unused memory cached by the allocator remains reserved rather than being immediately returned to the GPU driver. You can use {func}`~torch.xpu.memory.memory_allocated` and {func}`~torch.xpu.memory.max_memory_allocated` to monitor memory occupied by tensors, {func}`~torch.xpu.memory.memory_reserved` and {func}`~torch.xpu.memory.max_memory_reserved` to monitor the total amount of memory managed by the caching allocator, and {func}`~torch.xpu.memory.mem_get_info` to query the free and total GPU memory. Calling {func}`~torch.xpu.memory.empty_cache` releases all **unused** cached memory from PyTorch so that it can be used by other GPU applications. However, memory currently occupied by tensors is not freed, so this does not increase the amount of GPU memory available to PyTorch.

Host pinned memory (e.g., tensors created with `pin_memory=True`) is also managed by a caching allocator to reuse pinned host allocations and reduce driver overhead.

The device-agnostic memory management APIs in {mod}`torch.accelerator.memory` are supported on XPU and are compatible with {mod}`torch.xpu.memory`.

Use of a caching allocator can interfere with memory checking tools. To debug memory errors, set `PYTORCH_NO_XPU_MEMORY_CACHING=1` in your environment to disable caching. {func}`~torch.xpu.memory.caching_allocator_enable` and {func}`~torch.xpu.memory.caching_allocator_disabled` switch caching at runtime; free memory in the mode it was allocated in.

### Allocator configuration

The behavior of the XPU caching allocator can be controlled via the `PYTORCH_ALLOC_CONF` environment variable using the format `PYTORCH_ALLOC_CONF=<option>:<value>,<option2>:<value2>...`.

Available options:

* `large_segment_size_mb`: Configures the default segment size (in MB) for the large pool (used for medium-sized allocations and as the segment granularity when `expandable_segments` is enabled). Default: `20`.
* `expandable_segments` (experimental, default: `False`): When set to `True`, instructs the allocator to create expandable XPU memory segments (for both the small and large pools) instead of fixed-size segments. This reduces unusable free slivers in workloads with frequently changing allocation sizes (such as dynamic batch sizes in inference) by allowing segments to grow in place as more memory is needed.
* `pinned_max_round_threshold_mb`: Sets the maximum pinned memory allocation size (in MB) that will be rounded up to the nearest power of 2. Allocations larger than this threshold use their exact requested size to reduce memory waste (e.g., with `128`, a 129 MB request allocates 129 MB instead of 256 MB). Default: disabled. Allocations exceeding `pinned_max_cached_size_mb` are never rounded up regardless of this setting.
* `pinned_max_cached_size_mb`: Sets the maximum pinned memory block size (in MB) that will be cached in the free list for reuse. Larger blocks are not rounded up to a power of 2 and are freed immediately when no longer in use, helping reduce peak host memory usage for infrequent large pinned allocations. Default: disabled (all blocks are cached).

### Understanding memory usage

To debug XPU memory usage, PyTorch lets you generate memory snapshots that record the state of allocated XPU memory at any point in time, along with an optional history of allocation events leading up to the snapshot. Use `torch.xpu.memory._record_memory_history` to start recording allocation history and `torch.xpu.memory._dump_snapshot` to save the snapshot to a pickle file:

```python
import torch

# Start recording memory allocation history
torch.xpu.memory._record_memory_history()

x = torch.randn(1024, 1024, device="xpu")
y = torch.matmul(x, x)

# Dump the snapshot to a file
torch.xpu.memory._dump_snapshot("xpu_snapshot.pickle")

# Stop recording memory history
torch.xpu.memory._record_memory_history(enabled=None)
```

You can drag and drop the generated `.pickle` file onto the interactive viewer at [pytorch.org/memory_viz](https://pytorch.org/memory_viz) to explore it.

Currently, the memory profiler only tracks XPU device memory allocated and managed through the PyTorch allocator. Memory allocated directly via non-PyTorch allocation APIs is not visible to the profiler.

For more detailed analysis, use {func}`~torch.xpu.memory.memory_stats` for memory allocator statistics and {func}`~torch.xpu.memory.memory_snapshot` to capture a complete snapshot of the allocator state and inspect your code's allocation patterns.

### Using custom memory allocators

You can define custom XPU memory allocators as C/C++ functions compiled into a shared library via {func}`torch.utils.cpp_extension.load_inline` (with `with_sycl=True` and `is_python_module=False`), and load them in Python using {class}`torch.xpu.memory.XPUPluggableAllocator`. You must supply the path to the shared library and the names of the `alloc` and `free` functions matching the signatures below.

The following example defines a basic custom allocator that traces memory allocations and frees:

```python
import torch
from torch.utils.cpp_extension import load_inline

allocator_source = """
#include <iostream>
#include <sycl/sycl.hpp>
#include <c10/macros/Export.h>

extern "C" {
C10_EXPORT void* my_malloc(size_t size, int device, sycl::queue* queue) {
    void* ptr = sycl::malloc_device(size, *queue);
    std::cout << "alloc " << ptr << " " << size << std::endl;
    return ptr;
}

C10_EXPORT void my_free(void* ptr, size_t size, int device, sycl::queue* queue) {
    std::cout << "free " << ptr << " " << queue << std::endl;
    sycl::free(ptr, *queue);
}
}
"""

alloc_lib = load_inline(
    name="my_xpu_allocator",
    cpp_sources=allocator_source,
    is_python_module=False,
    with_sycl=True,
)

# Load the custom allocator
new_alloc = torch.xpu.memory.XPUPluggableAllocator(
    alloc_lib, "my_malloc", "my_free"
)
# Swap the current allocator (must be called before XPU is initialized)
torch.xpu.memory.change_current_allocator(new_alloc)

# Allocate memory on XPU using the custom allocator
b = torch.zeros(10, device="xpu")
```

Note that {func}`torch.xpu.memory.change_current_allocator` must be called before XPU is initialized (any operation that triggers XPU lazy initialization—such as allocating a tensor, calling {func}`~torch.xpu.current_stream`, or calling {func}`~torch.xpu.synchronize`—initializes the default allocator); otherwise it raises an error:

```python
import torch

# Triggers XPU initialization and initializes the default allocator
b = torch.zeros(10, device="xpu")

# Load the custom allocator (using `alloc_lib` built as shown above)
new_alloc = torch.xpu.memory.XPUPluggableAllocator(
    alloc_lib, "my_malloc", "my_free"
)

# This will raise an error because the current allocator is already initialized
torch.xpu.memory.change_current_allocator(new_alloc)
```

### Memory pool usage

Depending on your use case, {func}`~torch.xpu.memory.change_current_allocator` may not be ideal because it replaces the XPU allocator for the entire program. For example, if the replacement allocator does not implement caching, you lose the benefits of PyTorch's `XPUCachingAllocator`. Instead, you can use {class}`torch.xpu.memory.MemPool` together with {class}`torch.xpu.use_mem_pool` to route allocations within a specific region of code to a separate memory pool or a custom {class}`torch.xpu.memory.XPUPluggableAllocator`, while keeping the caching allocator for the rest of the program.

You can define a new memory pool by passing an allocator to {class}`torch.xpu.memory.MemPool`:

```python
import torch

# Load the custom allocator (using `alloc_lib` built as shown above)
allocator = torch.xpu.memory.XPUPluggableAllocator(
    alloc_lib, "my_malloc", "my_free"
).allocator()

pool = torch.xpu.MemPool(allocator)
```

Use the {class}`torch.xpu.use_mem_pool` context manager to allocate tensors from that pool:

```python
with torch.xpu.use_mem_pool(pool):
    tensor = torch.arange(1024 * 1024 * 2, device="xpu")
```

To reclaim memory, delete all tensors allocated from the pool, then delete the pool. Deleting the pool internally triggers {func}`~torch.xpu.memory.empty_cache` for that pool and returns its cached memory to the system; memory from tensors still alive at that point is released only by a later {func}`~torch.xpu.memory.empty_cache` call after they are freed:

```python
del tensor, pool
```

You can optionally pass `use_on_oom=True` (default: `False`) when creating a {class}`torch.xpu.memory.MemPool`. When enabled, `XPUCachingAllocator` can reuse unused memory from this pool as a last resort before raising an out-of-memory error:

```python
pool = torch.xpu.MemPool(allocator, use_on_oom=True)
with torch.xpu.use_mem_pool(pool):
    a = torch.empty(40 * 1024 * 1024, dtype=torch.uint8, device="xpu")
del a

# Near the memory limit, this can reuse memory from `pool` to avoid OOM
b = torch.empty(40 * 1024 * 1024, dtype=torch.uint8, device="xpu")
```

You can optionally pass `no_split=True` (default: `False`) when creating a {class}`torch.xpu.memory.MemPool`. When enabled, cached segments in this pool are never split to serve smaller allocations, helping avoid fragmentation when reusing large buffers—at the cost of higher memory usage if a smaller allocation reuses a much larger cached block:

```python
pool = torch.xpu.MemPool(allocator, no_split=True)
with torch.xpu.use_mem_pool(pool):
    a = torch.empty(40 * 1024 * 1024, dtype=torch.uint8, device="xpu")
    del a
    # Reuses the whole 40 MB cached block without splitting it
    b = torch.empty(10 * 1024 * 1024, dtype=torch.uint8, device="xpu")
```

```{note}
{class}`torch.xpu.memory.MemPool` holds a `use_count` reference (`use_count() == 1`). Entering {class}`torch.xpu.use_mem_pool` increments `use_count` and releases it on exit, so `use_count()` returns to `1` as soon as the context manager exits—even while tensors allocated from the pool are still alive. Deleting the {class}`torch.xpu.memory.MemPool` object (`del pool`) returns only the pool's already-freed memory to the system; memory from tensors freed afterwards is released by a later {func}`~torch.xpu.memory.empty_cache` call.
```

## XPU graphs

An XPU graph ({class}`torch.xpu.XPUGraph`) records a sequence of GPU operations (kernels and their arguments) submitted to an XPU stream and its dependent streams, conceptually similar to CUDA graphs. During capture, submitted operations are recorded rather than executed; each subsequent `replay()` submits the entire graph at once, **greatly reducing CPU overhead** by skipping Python, C++, and driver dispatch.

Because each replay runs the same kernels with the same arguments and memory addresses, copy new input data into the captured input tensors before calling `replay()`, then read results from the captured output tensors. XPU graphs work best for CPU-bound workloads with static shapes and static control flow. For portable graph capture across accelerator backends, XPU also supports the device-agnostic {class}`torch.accelerator.Graph` interface. Note that {meth}`torch.xpu.XPUGraph.capture_begin` does not currently accept a `capture_error_mode` parameter; {class}`torch.accelerator.Graph` accepts one, but on XPU any value other than `"default"` emits a warning and falls back to the default behavior.

### Graph capture

PyTorch exposes XPU graphs through {class}`torch.xpu.XPUGraph` and two convenience wrappers: {class}`torch.xpu.graph` and {func}`torch.xpu.make_graphed_callables`. {class}`torch.xpu.graph` is a context manager that captures XPU work on a side stream. Before capture, warm up the workload on a side stream so lazy initializations and allocations are completed beforehand. Maintain references to the static input and output tensors used during capture:

```python
import torch

g = torch.xpu.XPUGraph()

# Placeholder input used for capture
static_input = torch.empty((5,), device="xpu")

# Warmup on a side stream before capture
s = torch.xpu.Stream()
s.wait_stream(torch.xpu.current_stream())
with s:
    for _ in range(3):
        static_output = static_input * 2
torch.xpu.current_stream().wait_stream(s)

# Capture on an internal side stream (unless `stream=` is passed)
with torch.xpu.graph(g):
    static_output = static_input * 2

# Fill the static input with new data and replay
static_input.copy_(torch.full((5,), 3, device="xpu"))
g.replay()
print(static_output)  # tensor([6., 6., 6., 6., 6.], device='xpu:0')

static_input.copy_(torch.full((5,), 4, device="xpu"))
g.replay()
print(static_output)  # tensor([8., 8., 8., 8., 8.], device='xpu:0')
```

For networks where only part of the model is capture-safe (for example, due to dynamic control flow or CPU synchronizations), use {func}`torch.xpu.make_graphed_callables` on individual functions or {class}`torch.nn.Module` instances. It handles warmup, static inputs/outputs, and separate forward/backward graph capture automatically.

### Capture constraints

Operations inside a graph capture must satisfy:

* **No host-device sync**: Avoid ops that synchronize CPU and GPU (e.g., `.item()`, `.cpu()`).
* **Static shapes & control flow**: Tensor shapes, layouts, and execution paths must remain fixed across replays.
* **No CPU work**: CPU-side logic is not captured and will not run on replay.
* **Overlapping captures**: To capture multiple graphs concurrently, call {meth}`~torch.xpu.XPUGraph.capture_begin` / {meth}`~torch.xpu.XPUGraph.capture_end` directly on distinct streams, making sure each graph's `capture_begin()` and `capture_end()` run with the same current stream. Avoid entering {class}`~torch.xpu.graph` while another capture is in progress.
* **RNG state**: Use {meth}`~torch.Generator.graphsafe_get_state` / {meth}`~torch.Generator.graphsafe_set_state` for {class}`torch.Generator` states.
* **Multiple streams**: Any side stream used during capture must fork from and rejoin the capturing stream before capture ends.

```python
with torch.xpu.graph(g):
    # Branch out from the capturing stream
    s.wait_stream(torch.xpu.current_stream())
    with s:
        y = x * 2
    # Rejoin the capturing stream before capture ends
    torch.xpu.current_stream().wait_stream(s)
```

Once captured, a graph can be replayed on any XPU stream.

### Graph memory management

Because a captured graph reads from and writes to fixed virtual addresses on every replay, the XPU caching allocator satisfies allocations made during capture from a graph-private memory pool. This private pool remains alive until the {class}`~torch.xpu.XPUGraph` object and all tensors created during capture are destroyed.

By default, each capture uses its own private pool. To reduce memory overhead across multiple graphs that are always replayed in the same order and never concurrently, you can share a pool via the `pool` argument using {meth}`~torch.xpu.XPUGraph.pool` or {func}`~torch.xpu.graph_pool_handle`:

```python
g1 = torch.xpu.XPUGraph()
g2 = torch.xpu.XPUGraph()

# Capture g1
with torch.xpu.graph(g1):
    static_out_1 = g1_workload(static_in_1)

# Share g1's memory pool with g2
with torch.xpu.graph(g2, pool=g1.pool()):
    static_out_2 = g2_workload(static_in_2)

static_in_1.copy_(real_data_1)
static_in_2.copy_(real_data_2)
g1.replay()
g2.replay()
```

```{warning}
Graphs that share a memory pool **must always be replayed in the exact same order they were captured and never concurrently**; otherwise, one graph's replay may silently overwrite memory still needed by another. Even when replayed sequentially, call {meth}`~torch.Tensor.clone` on any output tensor you need to preserve before replaying another graph in the same pool. The same ordering requirement applies when passing a tuple of callables to {func}`~torch.xpu.make_graphed_callables`, which shares a private pool across them automatically.
```

(xpu-dlpack)=

## DLPack (zero-copy interoperability)

PyTorch XPU supports zero-copy tensor exchange with other frameworks and C++/SYCL libraries via [DLPack](https://dmlc.github.io/dlpack/latest/) using the `kDLOneAPI` device type.

When producing or consuming XPU DLPack tensors, note these XPU-specific requirements:

* **Device index**: The DLPack `device_id` must match the PyTorch XPU device index (e.g., `0`, `1`, `2`, `3`), which equals the value returned by the SYCL extension [`ext_oneapi_index_within_platform()`](https://github.com/intel/llvm/blob/01ce96c913fdba06ed7c37c82ff040942c366da8/sycl/doc/extensions/supported/sycl_ext_oneapi_platform_device_index.asciidoc#new-member-function-in-the-device-class) on the corresponding `sycl::device` (`c10::xpu::get_raw_device(i)`).
* **SYCL context**: The underlying USM pointer (`DLTensor::data`) must be allocated within PyTorch's XPU SYCL context (`c10::xpu::get_device_context()`, which is the SYCL platform default context `platform.khr_get_default_context()`). Pointers allocated in a separate SYCL context cannot be used by PyTorch XPU operations.
* **`__dlpack__` `stream`**: Because the [Python array API specification](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__dlpack__.html) leaves the `__dlpack__` `stream` type unspecified for `kDLOneAPI`, PyTorch represents it as the integer address of an in-order `sycl::queue` (`sycl::queue*`, matching `torch.xpu.Stream.sycl_queue` and {func}`torch.xpu.get_stream_from_external`). As a consumer ({func}`~torch.utils.dlpack.from_dlpack`), PyTorch passes the current XPU stream as this integer handle; producers expecting a different type will reject it. As a producer, `Tensor.__dlpack__` accepts an integer `sycl::queue*` address, `-1`, or `None` for `stream` on XPU, and raises an error for any other invalid integer.
* **Synchronization**: When a valid `stream` is provided, PyTorch automatically synchronizes streams during `kDLOneAPI` DLPack exchange so the buffer is ready before the consumer accesses it. When `stream` is `None` or `-1`, no synchronization is performed; producers must ensure writes complete before handoff, and consumers must synchronize explicitly. Custom `deleter` callbacks in `DLManagedTensor` or `DLManagedTensorVersioned` must ensure the device memory is no longer in use before freeing it to avoid use-after-free.

The following example uses {func}`torch.utils.cpp_extension.load_inline` (with `with_sycl=True`) to allocate an XPU USM buffer in `c10::xpu::get_device_context()`, wrap it as a `kDLOneAPI` `DLManagedTensorVersioned` capsule, and import it zero-copy into PyTorch via {func}`torch.utils.dlpack.from_dlpack`:

```python
import torch
from torch.utils.cpp_extension import load_inline

dlpack_source = """
#include <ATen/dlpack.h>
#include <c10/xpu/XPUFunctions.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <torch/extension.h>

namespace py = pybind11;

static void dlpack_deleter(DLManagedTensorVersioned* self) {
    if (!self) {
        return;
    }
    if (self->dl_tensor.data) {
        c10::xpu::syncStreamsOnDevice(
            static_cast<c10::DeviceIndex>(self->dl_tensor.device.device_id));
        sycl::free(self->dl_tensor.data, c10::xpu::get_device_context());
    }
    delete[] self->dl_tensor.shape;
    delete[] self->dl_tensor.strides;
    delete self;
}

static void capsule_destructor(PyObject* cap) {
    if (PyCapsule_IsValid(cap, "dltensor_versioned")) {
        auto* managed = static_cast<DLManagedTensorVersioned*>(
            PyCapsule_GetPointer(cap, "dltensor_versioned"));
        if (managed && managed->deleter) {
            managed->deleter(managed);
        }
    }
}

py::object make_xpu_dlpack(int64_t numel, int device_index) {
    auto& raw_device = c10::xpu::get_raw_device(device_index);
    auto& ctx = c10::xpu::get_device_context();
    auto& queue = c10::xpu::getCurrentXPUStream(device_index).queue();

    // Allocate USM device memory in PyTorch's SYCL context
    float* ptr = sycl::malloc_device<float>(numel, raw_device, ctx);
    std::vector<float> host(numel, 3.0f);
    queue.memcpy(ptr, host.data(), numel * sizeof(float)).wait();

    auto* managed = new DLManagedTensorVersioned{};
    managed->version = DLPackVersion{DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
    managed->manager_ctx = nullptr;
    managed->deleter = dlpack_deleter;
    managed->flags = 0;
    managed->dl_tensor.data = ptr;
    managed->dl_tensor.device.device_type = kDLOneAPI;
    managed->dl_tensor.device.device_id =
        static_cast<int32_t>(device_index);
    managed->dl_tensor.ndim = 1;
    managed->dl_tensor.dtype = DLDataType{kDLFloat, 32, 1};
    managed->dl_tensor.shape = new int64_t[1]{numel};
    managed->dl_tensor.strides = new int64_t[1]{1};
    managed->dl_tensor.byte_offset = 0;

    PyObject* cap =
        PyCapsule_New(managed, "dltensor_versioned", capsule_destructor);
    return py::reinterpret_steal<py::object>(cap);
}
"""

ext = load_inline(
    name="xpu_dlpack_example",
    cpp_sources=dlpack_source,
    functions=["make_xpu_dlpack"],
    with_sycl=True,
)

# Allocate on XPU device 0 and import zero-copy via DLPack
capsule = ext.make_xpu_dlpack(8, 0)
t = torch.utils.dlpack.from_dlpack(capsule)
print(t)  # tensor([3., 3., 3., 3., 3., 3., 3., 3.], device='xpu:0')
```

## XPU vs CUDA: key differences

When porting code from CUDA to XPU, you can generally replace `torch.cuda.*` APIs with their `torch.xpu.*` counterparts—and `CUDA`-prefixed names with `XPU` (e.g., `CUDAGraph` -> `XPUGraph`). Deprecated CUDA APIs (such as `torch.cuda.FloatTensor`) are not supported on XPU. For portable code targeting multiple accelerator backends, prefer the device-agnostic APIs in {mod}`torch.accelerator` whenever possible. Key differences between CUDA and XPU are summarized below:

| Aspect | CUDA | XPU | Device-agnostic |
|---|---|---|---|
| Device visibility | `CUDA_VISIBLE_DEVICES` | `ZE_AFFINITY_MASK` | N/A |
| Default stream | {func}`torch.cuda.default_stream` | N/A | N/A |
| External stream | {class}`torch.cuda.ExternalStream` | {func}`torch.xpu.get_stream_from_external` | N/A |
| IPC collect | {func}`torch.cuda.ipc_collect` | N/A | {func}`torch.accelerator.ipc_collect` |

If you need an API that is not yet available on XPU and has no device-agnostic equivalent, please open an issue on the [PyTorch GitHub repository](https://github.com/pytorch/pytorch/issues) so we can prioritize it.
