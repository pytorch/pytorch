# torch.distributed._ibverbs

```{note}
`torch.distributed._ibverbs` is experimental and subject to change.
```

`torch.distributed._ibverbs` provides low-level Python and C++ bindings to Linux
`libibverbs` (`libibverbs.so.1`) and `libmlx5` (`libmlx5.so.1`) for RDMA
communication and GPU-initiated queue driving.

Both shared libraries are loaded lazily at runtime with `dlopen` using versioned
symbols, so PyTorch has no build-time dependency on `rdma-core` and importing
this module (in non-Windows builds with `USE_DISTRIBUTED=1`) is safe on machines
without RDMA hardware. Call
{func}`~torch.distributed._ibverbs.is_available` (and
{func}`~torch.distributed._ibverbs.mlx5.is_available` for mlx5 direct verbs) to
check runtime availability, or
{func}`~torch.distributed._ibverbs.unavailable_reason` to inspect why loading
failed.

## Resource lifetime and errors

Every resource holds an intrusive reference to its parent
(`Context` -> `ProtectionDomain` / `CompletionQueue` -> `MemoryRegion` /
`QueuePair` -> `mlx5.ExportedQueue`). All resource classes support `close()` and
the `with` context-manager protocol:

- Calling `close()` on a parent while child resources remain open raises
  `RuntimeError` (close children first, e.g. `ExportedQueue` -> `QueuePair` ->
  `MemoryRegion` -> `ProtectionDomain` / `CompletionQueue` -> `Context`).
- Destructors release the GIL before invoking `libibverbs` teardown functions.
- Failed verbs calls raise {exc}`~torch.distributed._ibverbs.IbVerbsError`,
  which inherits both `OSError` (preserving `errno`) and
  `torch.distributed.DistNetworkError` (a `RuntimeError` subclass).
- Memory registrations do not retain the backing Python buffer or tensor; keep
  the buffer alive until the {class}`~torch.distributed._ibverbs.MemoryRegion`
  is closed and peers have stopped accessing it. Always pass `mr.iova` (rather
  than `mr.addr`) in work requests so host (`reg_mr`) and DMA-BUF
  (`reg_dmabuf_mr`) regions behave uniformly.
- `DEFAULT_QP_ACCESS` and `DEFAULT_MR_ACCESS` enable remote read, write, and
  atomic access. Use `torch.distributed._ibverbs` only on trusted networks and
  exchange `QPInfo` and `rkey` values only with authorized peers; pass a
  narrower {class}`~torch.distributed._ibverbs.AccessFlags` mask to restrict
  remote access.

## Example: Reliable Connected RDMA write

```python
import time
import torch
from torch.distributed import _ibverbs as ibverbs

assert ibverbs.is_available(), ibverbs.unavailable_reason()
devices = ibverbs.get_device_list()
assert devices, "no RDMA devices found"
dev_name = devices[0].name
port = 1

with ibverbs.open_device(dev_name) as ctx:
    gid_index = ibverbs.default_gid_index(ctx, port)
    with ctx.alloc_pd() as pd, ctx.create_cq(16) as cq:
        src = torch.arange(16, dtype=torch.int32)
        dst = torch.zeros_like(src)
        rw = ibverbs.AccessFlags.LOCAL_WRITE | ibverbs.AccessFlags.REMOTE_WRITE
        with (
            pd.reg_mr(src.data_ptr(), src.nbytes, ibverbs.AccessFlags.LOCAL_WRITE) as src_mr,
            pd.reg_mr(dst.data_ptr(), dst.nbytes, rw) as dst_mr,
            pd.create_qp(cq, cq, max_send_wr=16, max_recv_wr=16) as qp_a,
            pd.create_qp(cq, cq, max_send_wr=16, max_recv_wr=16) as qp_b,
        ):
            qp_a.to_init(port, access=rw)
            qp_b.to_init(port, access=rw)
            # In multi-node setups, exchange QPInfo.to_bytes() plus remote MR
            # iova/rkey out-of-band across ranks.
            info_a = ibverbs.QPInfo.from_bytes(qp_a.local_info(port, gid_index).to_bytes())
            info_b = ibverbs.QPInfo.from_bytes(qp_b.local_info(port, gid_index).to_bytes())
            qp_a.to_rtr(info_b, gid_index)
            qp_b.to_rtr(info_a, gid_index)
            qp_a.to_rts()
            qp_b.to_rts()

            qp_a.post_write(
                wr_id=1,
                local_addr=src_mr.iova,
                length=src.nbytes,
                lkey=src_mr.lkey,
                remote_addr=dst_mr.iova,
                rkey=dst_mr.rkey,
            )
            deadline = time.monotonic() + 5.0
            wcs = []
            while not wcs and time.monotonic() < deadline:
                wcs = cq.poll()
            assert wcs and wcs[0].status == ibverbs.WCStatus.SUCCESS
            assert torch.equal(dst, src)
```

## API reference

```{eval-rst}
.. currentmodule:: torch.distributed._ibverbs

.. autofunction:: is_available
.. autofunction:: unavailable_reason
.. autofunction:: has_dmabuf
.. autofunction:: get_device_list
.. autofunction:: open_device
.. autofunction:: default_gid_index
.. autofunction:: nearest_devices

.. autoexception:: IbVerbsError

.. py:data:: DEFAULT_QP_ACCESS
   :type: AccessFlags

   Default :class:`AccessFlags` bitmask for :meth:`QueuePair.to_init`
   (``LOCAL_WRITE | REMOTE_WRITE | REMOTE_READ | REMOTE_ATOMIC``).

.. py:data:: DEFAULT_MR_ACCESS
   :type: AccessFlags

   Default :class:`AccessFlags` bitmask for :meth:`ProtectionDomain.reg_mr`
   and :meth:`ProtectionDomain.reg_dmabuf_mr`
   (``DEFAULT_QP_ACCESS | AccessFlags.RELAXED_ORDERING``).

.. autoclass:: AccessFlags
   :members:
   :undoc-members:
.. autoclass:: QPState
   :members:
   :undoc-members:
.. autoclass:: MTU
   :members:
   :undoc-members:
.. autoclass:: PortState
   :members:
   :undoc-members:
.. autoclass:: LinkLayer
   :members:
   :undoc-members:
.. autoclass:: WCStatus
   :members:
   :undoc-members:
.. autoclass:: WCOpcode
   :members:
   :undoc-members:

.. autoclass:: Device
   :members:
.. autoclass:: DeviceAttr
   :members:
.. autoclass:: PortAttr
   :members:
.. autoclass:: Context
   :members:
.. autoclass:: ProtectionDomain
   :members:
.. autoclass:: MemoryRegion
   :members:
.. autoclass:: CompletionQueue
   :members:
.. autoclass:: WorkCompletion
   :members:
.. autoclass:: QPInfo
   :members:
   :special-members: __init__
   :exclude-members:
.. autoclass:: QueuePair
   :members:
```

## torch.distributed._ibverbs.mlx5

`torch.distributed._ibverbs.mlx5` exposes Mellanox/NVIDIA `libmlx5` queue
internals so device code (such as a CUDA kernel) can write WQEs, ring the
doorbell, and poll CQEs directly without host involvement.

- {func}`~torch.distributed._ibverbs.mlx5.export_queue` permanently hands off a
  queue pair's data path and returns host addresses in an
  {class}`~torch.distributed._ibverbs.mlx5.ExportedQueue`. A queue pair can be
  exported at most once, must not have had host work requests posted on its CQs,
  and its CQs cannot be shared with any other queue pair. Host `post_*` / `poll`
  calls on the exported QP and its CQs raise `RuntimeError` (including after
  `ExportedQueue.close()`), and `qp.close()` fails until the export closes.
- {func}`~torch.distributed._ibverbs.mlx5.map_queues` requires the
  `cuda.bindings` package (from `cuda-python`). It exports a batch of queue
  pairs on a context, registers their queue/doorbell pages and UAR doorbell
  registers with CUDA, initializes CQE owner bits, and pre-posts receive WQEs.
  Map all queue pairs of a context in a single call (doorbell records share
  pages, and CUDA registers each page only once). Keep the returned
  {class}`~torch.distributed._ibverbs.mlx5.GpuQueues` alive and synchronize any
  CUDA streams using the queues before calling `GpuQueues.close()`.
- `libmlx5` alternates between two BlueFlame buffers per doorbell (`bf_reg` /
  `bf_size`); set `MLX5_SHUT_UP_BF=1` before opening the device if host-driven
  and GPU-driven queue pairs share a UAR on the same context so both sides use
  the 8-byte doorbell register.

```python
import torch
from torch.distributed import _ibverbs as ibverbs
from torch.distributed._ibverbs import mlx5

assert ibverbs.is_available() and mlx5.is_available(), mlx5.unavailable_reason()
devices = ibverbs.get_device_list()
assert devices, "no RDMA devices found"
dev_name = devices[0].name
port = 1

with ibverbs.open_device(dev_name) as ctx:
    assert mlx5.is_supported(ctx)
    with ctx.alloc_pd() as pd, ctx.create_cq(512) as cq, pd.create_qp(cq, cq) as qp:
        qp.to_init(port)
        # Call map_queues() before to_rtr() / to_rts() when peers may begin
        # sending immediately.
        with mlx5.map_queues([qp], device=0) as gpu:
            q = gpu.queues[0]
            # Transition qp through to_rtr / to_rts, pass q.sq_buf, q.sq_dbrec,
            # q.bf_reg, q.send_cq.buf, etc. to a GPU kernel, and synchronize
            # before exiting the context manager.
            torch.cuda.synchronize()
```

```{eval-rst}
.. currentmodule:: torch.distributed._ibverbs.mlx5

.. autofunction:: is_available
.. autofunction:: unavailable_reason
.. autofunction:: is_supported
.. autofunction:: export_queue
.. autofunction:: map_queues

.. autoclass:: CqInfo
   :members:
.. autoclass:: ExportedQueue
   :members:
.. autoclass:: GpuCq
   :members:
.. autoclass:: GpuQueue
   :members:
.. autoclass:: GpuQueues()
   :members:
```
