# Inter-Process Communication (IPC)

## Background

In multi-process workloads using `torch.multiprocessing`, processes often need to coordinate asynchronous execution across streams and share accelerator tensors. Synchronizing streams through host-side barriers introduces unnecessary CPU overhead and stalls, and copying device memory through host RAM is prohibitively expensive. PyTorch provides Inter-Process Communication (IPC) for both **Events** (device-side cross-process stream synchronization) and **Tensors** (zero-copy device memory sharing) so processes can cooperate directly on the accelerator.

PyTorch's IPC design is **accelerator-agnostic**: the Python serialization layer, IPC bindings, and cross-process reference-counting runtime are shared across all backends. Enabling IPC for a new in-tree or out-of-tree (OOT) accelerator only requires implementing event IPC in [`c10::impl::DeviceGuardImplInterface`](https://github.com/pytorch/pytorch/blob/main/c10/core/impl/DeviceGuardImplInterface.h) and memory IPC in [`c10::DeviceAllocator`](https://github.com/pytorch/pytorch/blob/main/c10/core/CachingDeviceAllocator.h).

## Design

### Event IPC Sharing

Event IPC allows a producer process to export a backend event as an opaque byte handle and a consumer process to reconstruct an event pointing to the same underlying synchronization primitive:

- **Python reduction ([`torch/multiprocessing/reductions.py`](https://github.com/pytorch/pytorch/blob/main/torch/multiprocessing/reductions.py))**: `init_reductions()` registers `_reduce_event` for `torch.Event` (as well as `torch.cuda.Event` and `torch.xpu.Event`). `_reduce_event` calls `event.ipc_handle()` and pickles `(event.device, handle, type(event))`; the consumer calls `event_cls.from_ipc_handle(device, handle)`.
- **C++ abstraction ([`c10/core/Event.h`](https://github.com/pytorch/pytorch/blob/main/c10/core/Event.h), [`c10/core/impl/DeviceGuardImplInterface.h`](https://github.com/pytorch/pytorch/blob/main/c10/core/impl/DeviceGuardImplInterface.h))**: `torch.Event` delegates to `c10::Event`, which dispatches through `DeviceGuardImplInterface`:
  - `getEventIPCHandle(void** event, DeviceIndex device_index, EventFlag flag)`: Returns an opaque `std::string` IPC handle, lazily creating the backend event if needed. Events exported for IPC must be created with `EventFlag::INTERPROCESS`.
  - `reconstructEventFromIPCHandle(void** event, DeviceIndex device_index, const std::string& handle_string)`: Opens the handle on `device_index` and stores the newly created backend event in `*event`. The reconstructed event is released via `destroyEvent()` when the owning `c10::Event` is destroyed.

### Tensor IPC Sharing

Tensor IPC shares the underlying device storage zero-copy across processes. During pickling, `reduce_tensor` calls `storage._share_device_()` to export the IPC memory handle, byte offset, shared-memory reference counter, and sync event metadata; on the consumer side, `_rebuild_device_tensor` looks up `shared_cache` or calls `storage_cls._new_shared_device()` (after `torch._C._accelerator_init()`) to map the storage and reconstruct the tensor view.

The design addresses four core aspects:

#### 1. Device Caching Allocator Sub-Allocations

Device caching allocators typically sub-allocate many small storages from a single large device allocation, whereas driver IPC APIs export handles at the base-allocation granularity.

- On the **producer** side, `DeviceAllocator::getShareIpcHandle(void* ptr)` returns a `c10::CachingDeviceAllocator::ShareableHandle` containing the base allocation's opaque IPC `handle` (`std::string`) and the byte `offset` (`ptrdiff_t`) of `ptr` within it.
- On the **consumer** side, `DeviceAllocator::getIpcDevPtr(std::string handle)` opens the IPC handle and returns a `std::shared_ptr<void>` to the mapped base pointer. PyTorch then computes `devPtr = static_cast<char*>(basePtr.get()) + storage_offset_bytes` to reconstruct the exact storage view. `getIpcDevPtr` takes no device argument; PyTorch calls it under `at::DeviceGuard({acc_type, device})`, so implementations must map the handle on the current device.
- Because the consumer's `shared_cache` is keyed by `(device, handle, offset)`, multiple storages from the same base allocation will invoke `getIpcDevPtr` repeatedly with the same handle while earlier mappings are still alive; `getIpcDevPtr` must handle this safely.

#### 2. Cross-Process Reference Counting and Limbo

The producer's caching allocator must not recycle the underlying memory block while any consumer process is still using it. Manually keeping memory alive via host-side `event.wait()` would block the producer and quickly become error-prone with multiple consumers; instead, PyTorch uses cross-process reference counting (implemented in [`aten/src/ATen/DeviceIPC.h`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/DeviceIPC.h) and [`aten/src/ATen/DeviceIPC.cpp`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/DeviceIPC.cpp)):

- `at::detail::GetNewRefCountedSentData(void* data, at::Device device)` replaces the producer storage's `DataPtr` with a reference-counted wrapper holding an `at::detail::IPCSentData` context, storing the original `DataPtr` in `IPCSentData::original_ptr_`.
- Reference counts live in shared-memory files (`IPCRefCountersFile`, `IPC_REF_COUNTER_FILE_SIZE` slots per file) created via `at::RefcountedMapAllocator`. Each file serves multiple tensors by sequentially allocating the next available slot via an increasing `offset` (creating a new file when full, and reclaiming a file once all its slots are returned).
- If the producer releases its local tensor while the shared-memory counter is still greater than zero, the `IPCSentData` is moved into the global `IPCSentDataLimbo` instead of freeing `original_ptr_`.
- On the consumer side, the mapped `basePtr` is wrapped in `at::detail::IPCReceivedData`. When the consumer destroys its reconstructed storage, its deleter releases `IPCReceivedData`, synchronizes the consumer's current stream (`at::accelerator::getCurrentStream(device).synchronize()`), and decrements the shared-memory counter. If the consumer already had the storage in Python's `shared_cache`, `_rebuild_device_tensor` reuses the cached storage and immediately calls `_release_ipc_counter` to decrement the extra counter slot.
- `IPCSentDataLimbo` is scanned to free blocks whose reference count has reached zero (returning `original_ptr_` to the producer's caching allocator) on three triggers: when any shared block is deleted, when the caching allocator retries after failing to find a free block (OOM), and when `at::detail::IPCCollect()` is invoked explicitly (exposed in Python as `torch.accelerator.ipc_collect()`).

#### 3. Producer-to-Consumer Synchronization

To prevent the consumer from reading uninitialized or stale data from asynchronous producer kernels:

- When `IPCSentData` is constructed, PyTorch records a `c10::Event` created with `EventFlag::INTERPROCESS | EventFlag::BLOCKING` on the producer's current stream and serializes its handle via `event_->ipcHandle()`.
- Once the live interprocess event limit (`IPC_MAXIMUM_EVENTS_TO_USE`) is reached, PyTorch falls back to synchronizing the producer's current stream (`stream.synchronize()`) and sets `event_sync_required` to `false`.
- On the consumer side, if `event_sync_required` is `true`, `THPStorage_newSharedDevice` reconstructs the `c10::Event` from `event_handle` and inserts a device-side wait on the consumer's current stream (`event.block(at::accelerator::getCurrentStream(device))`).

#### 4. Safety Invariants on Received Storages

Reconstructed IPC storages in the consumer are marked:
- `set_resizable(false)`: Prevents resizing a sub-allocated IPC storage past its bounds, which would corrupt neighboring blocks in the producer's caching allocator.
- `set_received_ipc(true)`: Prevents re-sharing a received IPC tensor directly to a third process (users must `clone()` first).

## Accelerator Integration

To enable Event and Tensor IPC for an accelerator backend (including `PrivateUse1` OOT backends), implement the following C++ interfaces:

| Component | Base Class | Required Methods | Purpose |
|---|---|---|---|
| **Event IPC** | `c10::impl::DeviceGuardImplInterface` | `getEventIPCHandle`, `reconstructEventFromIPCHandle`, `record`, `block`, `destroyEvent`, `synchronizeStream` | Export/import interprocess events and synchronize producer/consumer streams |
| **Memory IPC** | `c10::DeviceAllocator` | `getShareIpcHandle`, `getIpcDevPtr` | Export base allocation handle + byte offset; open mapped base pointers |
| **OOM Reclamation (Recommended)** | Allocator OOM retry path | Call `at::detail::IPCCollect()` | Reclaim released `IPCSentData` blocks from limbo before failing on OOM |

### 1. Implement Event IPC in `DeviceGuardImpl`

Override `getEventIPCHandle`, `reconstructEventFromIPCHandle`, `record`, `block`, `destroyEvent`, and `synchronizeStream` in your `c10::impl::DeviceGuardImplInterface` implementation. `synchronizeStream` is needed because the producer falls back to `stream.synchronize()` once `IPC_MAXIMUM_EVENTS_TO_USE` is reached and the consumer's storage deleter synchronizes its current stream on free; `destroyEvent` defaults to a no-op, so omitting it may leak reconstructed events.

In `getEventIPCHandle`, test `flag & c10::EventFlag::INTERPROCESS` rather than checking `flag` for exact equality (since other flags such as `EventFlag::BLOCKING` may also be set), and lazily create the backend event if `*event == nullptr`.

See [`c10/cuda/impl/CUDAGuardImpl.h`](https://github.com/pytorch/pytorch/blob/main/c10/cuda/impl/CUDAGuardImpl.h) and [`c10/xpu/impl/XPUGuardImpl.h`](https://github.com/pytorch/pytorch/blob/main/c10/xpu/impl/XPUGuardImpl.h) for reference implementations.

### 2. Implement Memory IPC in `DeviceAllocator`

Override `getShareIpcHandle(void* ptr)` and `getIpcDevPtr(std::string handle)` in your `c10::DeviceAllocator` implementation (registered via `c10::SetAllocator`). `getShareIpcHandle` returns the base allocation's IPC handle and byte offset (`c10::CachingDeviceAllocator::ShareableHandle`), and `getIpcDevPtr` opens the handle and returns a `std::shared_ptr<void>` managing the mapped base pointer's lifetime.

See [`c10/cuda/CUDACachingAllocator.cpp`](https://github.com/pytorch/pytorch/blob/main/c10/cuda/CUDACachingAllocator.cpp) and [`c10/xpu/XPUCachingAllocator.cpp`](https://github.com/pytorch/pytorch/blob/main/c10/xpu/XPUCachingAllocator.cpp) for reference implementations.

```{note}
The base-class method is named `getShareIpcHandle` rather than `shareIpcHandle` to avoid conflicting return types with existing OOT `DeviceAllocator` subclasses that already declare a backend-specific `shareIpcHandle(void*)`.
```

### 3. Trigger `at::detail::IPCCollect()` on OOM (Recommended)

When your caching allocator fails to find a free block and is about to run out of memory, invoke `at::detail::IPCCollect()` (declared in [`aten/src/ATen/DeviceIPC.h`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/DeviceIPC.h)) before giving up. This releases any `IPCSentData` blocks in limbo whose consumers have already exited or dropped their tensors. Users can also trigger collection explicitly from Python via `torch.accelerator.ipc_collect()`.

See [`aten/src/ATen/cuda/IPCCollectCallback.cpp`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/cuda/IPCCollectCallback.cpp) and [`aten/src/ATen/xpu/IPCCollectCallback.cpp`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/xpu/IPCCollectCallback.cpp) for how CUDA and XPU hook `at::detail::IPCCollect()` into their OOM retry paths.

### 4. Python Multiprocessing Integration

No extra Python reduction code is required for standard `torch.Event` and `torch.Tensor` objects:

- [`torch/multiprocessing/reductions.py`](https://github.com/pytorch/pytorch/blob/main/torch/multiprocessing/reductions.py) automatically handles `torch.Event`, `torch.cuda.Event`, `torch.xpu.Event`, and all non-CPU, non-meta `torch.Tensor` instances via `storage._share_device_()` and `_new_shared_device()`.
- Before calling `_new_shared_device()`, `_rebuild_device_tensor` invokes `torch._C._accelerator_init()` so backends that rely on lazy initialization are initialized in the consumer process.
- Because `ForkingPickler` dispatches by exact `type(obj)` without walking the MRO (and `torch.Event` does not define `__reduce__`), any other Python `Event` class—including subclasses of `torch.Event`—must be registered explicitly via `multiprocessing.reduction.register`. Subclasses of `torch.Event` inherit `device`, `ipc_handle()`, and `from_ipc_handle(device, handle)`; standalone classes must implement all three.

### 5. Testing

Validate your Event and Tensor IPC integration against the upstream multiprocessing test suite in [`test/test_multiprocessing.py`](https://github.com/pytorch/pytorch/blob/main/test/test_multiprocessing.py) (see {doc}`testing` for running upstream tests with OOT backends).

## Constraints and Best Practices

- **Use `spawn` or `forkserver`**: Most accelerator runtimes do not support `fork` after device initialization. Configure `torch.multiprocessing.set_start_method("spawn")` before spawning workers.
- **Producer lifetime**: Keep the producer process alive until all consumers have finished using the shared tensors. Terminating the producer early logs a warning and invalidates the shared memory backing the tensors.
- **No direct re-sharing**: A tensor received over IPC cannot be sent directly to a third process; call `tensor.clone()` before forwarding it.
