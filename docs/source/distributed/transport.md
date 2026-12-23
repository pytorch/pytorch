# One-sided tensor transports (experimental)

`torch.distributed._transport` moves registered tensor byte ranges between
independently managed workers. It does not require a process group, global rank
assignment, or matching receives.

An endpoint may connect to multiple peers; remote descriptors identify their
peer. Exchange `bind()` bytes and remote memory descriptors through a trusted
application control plane, or connect peers by rank through a trusted Store with
`Transport.connect_rank`. Exchange descriptors only with authorized peers. A write copies from a local view to the remote base; a read
copies from the remote base to a writable local view. Offsets and lengths are bytes;
shape and dtype agreement is the application's responsibility.

Synchronous reads/writes, including `read_batch`/`write_batch`, return zero;
`async_op=True` returns {class}`torch.distributed.Work`. Successful completion means
the transfer completed, not that the remote application consumed or acknowledged
the data. Asyncio callers can use `read_async`, `write_async`, `read_batch_async`,
`write_batch_async`, or `wait_all`. Registration remains valid
until unregistration or close, and tensors must not be resized or have their storage replaced.

A batch transfers a sequence of `(local view, remote buffer)` pairs as one
operation. Pairs may name different peers and complete in any order;
zero-length pairs are validated but not transferred. The built-in backends
check every pair before starting any, so invalid buffers, unconnected peers,
oversized views, and inactive registrations raise with nothing in flight. A
batch is not atomic: its Work completes once every transfer is terminal and fails if any
transfer failed, leaving every destination range unspecified. A transfer can
still fail to start after others have, for example if the backend rejects it or
memory is concurrently unregistered; the Work waits for the started transfers
to settle before reporting the error (backend failure and buffer-pinning rules
still apply). `timeout` bounds the wait for the whole batch, including,
for `read_batch_async`/`write_batch_async`, time spent waiting for an executor
thread. No transfer starts once the deadline has passed; the batch fails with
`TimeoutError` after any started transfers settle.

Backends that support reusable request handles (such as NIXL) implement
`prepare_write_batch` and `prepare_read_batch`, returning a `Batch`
handle that can be passed repeatedly to `write_batch`/`write_batch_async` or
`read_batch`/`read_batch_async`; other backends raise `NotImplementedError`.
At most one submission may be in flight per `Batch` (after a wait timeout the
batch stays busy until its transfers settle), and a failed transfer invalidates
the batch (prepare a new batch after failure). Wait for any in-flight
submission before unregistering a referenced local registration; unregistering
while a submission is in flight raises `RuntimeError`. Backend resources are
released automatically when the batch is garbage collected, when a referenced
local registration is unregistered while idle (invalidating the batch), or when
the transport closes.

Ordinary reads and writes are not ordered on CUDA streams. The API does not
provide tracing. Views and remote buffers support `slice(offset, length)`
and step-1 `[a:b]` byte ranges. Like Python sequences, `[a:b]` counts negative
bounds from the end and clamps out-of-range ones, while `slice` raises; a
transfer of a clamped view copies fewer bytes. Non-slice keys raise `TypeError`
and steps other than 1 raise `ValueError`. A remote slice does not
restrict the peer's access to the rest of the registration. Descriptor classes define explicit
`serialize()`/`deserialize()` methods.
The built-in backends declare their fields in a versioned JSON envelope; binary
metadata is base64-encoded. Unknown fields, versions, backends, and invalid field
types are rejected. Tensor contents and native handles are never serialized.

```{eval-rst}
.. autofunction:: torch.distributed._transport.new_transport
.. autoclass:: torch.distributed._transport.Transport
   :members:
.. autoclass:: torch.distributed._transport.Memory
   :members:
.. autoclass:: torch.distributed._transport.MemoryView
   :members:
.. autoclass:: torch.distributed._transport.MutableMemoryView
.. autoclass:: torch.distributed._transport.RemoteBuffer
   :members:
.. autoclass:: torch.distributed._transport.Storage
   :members:
.. autoclass:: torch.distributed._transport.StorageView
   :members:
.. autoclass:: torch.distributed._transport.Batch
   :members:
.. autofunction:: torch.distributed._transport.wait_all
.. autofunction:: torch.distributed._transport.available_transports
.. autofunction:: torch.distributed._transport.register_transport
```

## CUDA streams

`read_stream` and `write_stream` order a transfer on `stream`, or the
current CUDA stream if `None`. The transfer starts after prior work on the
stream; later work waits for it to complete. Calls return after enqueueing and
no kernel runs while the transfer is in flight.

```python
with torch.cuda.stream(stream):
    source.copy_(producer)
    transport.write_stream(source_view, remote_destination)
    transport.read_stream(destination_view, remote_source)
    consume(destination)
```

Stream transfers can be captured with `torch.cuda.graph`; each replay submits
a new transfer. Register buffers and warm up transfers before capture. Captured
memory buffers stay registered until `close`; replaying after `close` terminates
the process. See [storage](#transport-storage) for captured storage transfers.

```python
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    source.copy_(producer)
    transport.write_stream(source_view, remote_destination)
graph.replay()
```

The default implementation awaits `write_async`/`read_async` on a shared
asyncio loop thread and gates the stream with a CUDA stream memory wait. It requires Linux
and GPUDirect RDMA write ordering, and allows 64 outstanding transfers per
stream; captured transfers hold their slot until `close`. Since consumers may
already be enqueued, a failed transfer terminates the process. Backends with
native stream support may override these methods.

(transport-storage)=
## Storage

Backends that support storage move registered tensors to and from files,
objects, or block devices. `register_storage(memory_type, location, length)`
returns a {class}`~torch.distributed._transport.Storage` whose `to_view()`
returns a local-only {class}`~torch.distributed._transport.StorageView`
addressing byte offsets in that storage, so the same `read`, `write`,
`read_batch`, `write_batch`, and stream calls work for peers and storage.
`location` is a path (`str` or `os.PathLike`) or open file descriptor for
`"FILE"`, an object key for `"OBJ"`, and a device id for `"BLOCK"`. Backends
own their file descriptor reference, so callers may close a passed file
descriptor after registration.

Storage views cannot be serialized or exchanged with peers, and belong only to
the transport that registered them. Storage transfers raise `ValueError` when
given a notification. Release storage with `unregister_storage` after its
transfers complete; later transfers using its views raise `RuntimeError`. Like
`unregister_memory`, `unregister_storage` raises `RuntimeError` while
transfers, including enqueued `read_stream`/`write_stream` transfers and
captured CUDA graphs, use the storage.

| Backend | Memory types |
| --- | --- |
| NIXL (storage plugin) | `"FILE"`, `"OBJ"`, `"BLOCK"`; see [storage plugins](#storage-plugins) |
| Mooncake (`MC_USE_TENT=1` or `MC_USE_TEV1=1`) | `"FILE"` |

Write a tensor to a file and read it back:

```python
import os
import torch
from torch.distributed._transport.nixl import NIXLTransport

tensor = torch.randn(1 << 20, device="cuda")
fd = os.open("/mnt/nvme/shard0.bin", os.O_RDWR | os.O_CREAT | os.O_DIRECT)
os.ftruncate(fd, tensor.nbytes)
with NIXLTransport("cuda", plugin="GDS") as transport:
    memory = transport.register_memory(tensor)
    storage = transport.register_storage("FILE", fd, tensor.nbytes)
    os.close(fd)
    file = storage.to_view()
    transport.write(memory.to_view(), file)  # tensor -> file offset 0
    transport.read(memory.to_mutable_view(), file)  # file offset 0 -> tensor
    transport.unregister_storage(storage)
```

`transport.write_stream(memory.to_view(), file)` instead writes after prior
work on the current CUDA stream.

With Mooncake, set `MC_USE_TENT=1` or `MC_USE_TEV1=1` and use
`MooncakeTransport("cpu")` with a CPU tensor instead; with `O_DIRECT`, align
the tensor. Slices address offsets:
`transport.write(view, file.slice(offset, view.size()))`.

## NIXL backend

The initial backend is NIXL, installed separately with `pip install nixl`.
Its default UCX plugin supports CPU and CUDA memory, subject to the installed
NIXL/UCX build and hardware.

Peers are identified by NIXL agent name. Connecting again with the same
`bind()` bytes is a no-op. While NIXL holds a peer, connecting a restarted peer
under the same agent name raises the backend error. A descriptor whose
well-formed metadata names a different connected peer is rejected without
unloading that peer. Malformed metadata naming a connected peer, even in a
descriptor carrying the sender's own `agent_name`, drops that peer's
descriptors: its pending transfers never complete, `connected()` stays True,
and `close` times out with memory still registered. An endpoint serving
several peers must therefore trust every peer's descriptor metadata; checking
`agent_name` does not prevent this. Peer state grows with each connected peer
and is released only by `close`, which waits for pending transfers to all
peers. The transport does not tie a descriptor to the peer that sent it, so
such an endpoint must also authorize each request, for example by assigning
each client an `agent_name` and checking that the request's
`remote_buffer.agent_name` matches.

`unregister_memory(memory)` deregisters a local allocation without closing the
transport. Wait for local transfers first and coordinate with peers to stop remote
access; the backend cannot detect incoming DMA. All handles sharing a registration,
including previously created views, exported descriptors, their slices, and
prepared batches referencing it, become invalid.
Register again and exchange fresh descriptors before resuming transfers.

Ordinary NIXL transfers return Work objects that retain their request handles
until completion; prepared `Batch` transfers reuse the batch's handles instead
of releasing them on Work completion. `wait_all` and the `*_async` methods
await Work futures. The NIXL adapter resolves those futures by checking native
transfer status. Each live transfer owns a distinct request handle.
Independent requests may overlap; explicitly wait before issuing dependent or
overlapping reads/writes. Completion ordering is not implicit.

NIXL's default wait timeout is 30 seconds. `timeout` is in seconds; `None`
selects the backend default and zero polls without waiting. `Work.wait` instead
takes a `datetime.timedelta`; its zero default selects the transfer's timeout.
Timeout and asyncio cancellation stop waiting, not DMA. The transport retains
pending requests and buffers, even if the caller drops its Work. Wait again or
successfully close before reusing buffers. Coordinate with peers before closing
exposed memory; close only drains locally submitted operations.

`NIXLTransport.close_async` awaits pending transfers before native cleanup.
A timed-out or cancelled close rejects new work and retains resources; retry
close to finish cleanup. Registrations keep the transport alive even after its last outgoing transfer,
because peers may still access exposed memory. Forgotten registrations may retain
resources indefinitely:
call `unregister_memory` or `close` after coordinating with peers.
Checking `is_completed` also releases completed non-prepared requests.
For pending NIXL work, `get_future` requires a running asyncio loop; the loop
must remain running to drive that future. Completed work needs no event loop.

Native metadata, registration, request submission, status checks, and cleanup
calls execute synchronously on the calling thread, except that
`read_batch_async`/`write_batch_async` submit from a worker thread. Their timeouts bound
waiting for that thread, lock acquisition, and transfer completion waits, not execution inside NIXL. Python
cannot interrupt a blocked native call, even when it releases the GIL.

```{eval-rst}
.. autoclass:: torch.distributed._transport.nixl.NIXLTransport
   :members: close_async, register_storage
.. autoclass:: torch.distributed._transport.nixl.NIXLStorage
   :members:
.. autoclass:: torch.distributed._transport.nixl.NIXLStorageView
   :members:
```

(storage-plugins)=
### Storage plugins

A transport constructed with a NIXL storage plugin supports
{meth}`~torch.distributed._transport.Transport.register_storage` (see
[Storage](#transport-storage)). Plugin availability depends on the NIXL build; check
`nixl_agent.get_plugin_list()`. `GUSLI` requires a `config_file` backend option
and `AZURE_BLOB` requires `AZURE_STORAGE_CONTAINER_NAME` with an account URL or
connection string.

| Plugin | Storage | Tensors | `register_storage` location |
| --- | --- | --- | --- |
| `POSIX` | Local or network files | CPU | `"FILE"`, path or file descriptor |
| `GDS`, `GDS_MT` | Files via GPUDirect Storage (cuFile), including NVMe-oF and parallel file systems | CPU, CUDA | `"FILE"`, `O_DIRECT` file descriptor (paths open without `O_DIRECT`) |
| `OBJ` | S3-compatible objects | CPU | `"OBJ"`, object key |
| `AZURE_BLOB` | Azure Blob Storage | CPU | `"OBJ"`, blob name |
| `GUSLI` | NVMe block devices | CPU | `"BLOCK"`, device id |

Use `plugin="POSIX"` with CPU tensors when GPUDirect Storage is unavailable;
`backend_options={"use_uring": "true"}` selects io_uring. With `O_DIRECT`,
offsets, sizes, and buffers must meet the file system's alignment. Object
plugins write whole objects: writes must start at offset 0, while reads may use
any offset. Credentials follow the AWS SDK defaults unless `access_key` and
`secret_key` are set in `backend_options`.

Store a CPU tensor as an S3 object:

```python
tensor = torch.randn(1 << 20)
with NIXLTransport(
    "cpu",
    plugin="OBJ",
    backend_options={
        "bucket": "checkpoints",
        "endpoint_override": "https://s3.example.com",  # @lint-ignore
        "region": "us-east-1",
    },
) as transport:
    memory = transport.register_memory(tensor)
    storage = transport.register_storage("OBJ", "step100/shard0", tensor.nbytes)
    transport.write(memory.to_view(), storage.to_view())
```

## Mooncake backend

{class}`~torch.distributed._transport.mooncake.MooncakeTransport` uses Mooncake's
Transfer Engine. Peers exchange metadata directly by default
(`metadata_server="P2PHANDSHAKE"`) or through an etcd, Redis, or HTTP metadata
server, where each endpoint publishes a segment named `segment_name`.

With Mooncake's TENT engine (`MC_USE_TENT=1` or `MC_USE_TEV1=1`, set before
constructing the transport), `register_storage("FILE", ...)` registers a local
file. The file must already hold the registered length. TENT may open files
with `O_DIRECT`; file offsets, lengths, and local buffers should then be
aligned to the file system's direct I/O block size. TENT does not support
notifications. Each FILE registration holds file descriptors until the
transport closes, so scope a transport to a bounded set of files.

```{eval-rst}
.. autoclass:: torch.distributed._transport.mooncake.MooncakeTransport
   :members: register_storage
.. autoclass:: torch.distributed._transport.mooncake.MooncakeStorage
   :members:
.. autoclass:: torch.distributed._transport.mooncake.MooncakeStorageView
   :members:
```
