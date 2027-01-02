from __future__ import annotations

import asyncio
import builtins
import contextlib
import numbers
import operator
import threading
import time
from abc import ABC, abstractmethod
from datetime import timedelta
from typing import (
    Any,
    cast,
    Literal,
    NamedTuple,
    Protocol,
    runtime_checkable,
    Self,
    TYPE_CHECKING,
)

import torch
import torch.distributed as dist
from torch.distributed import Work

from ._work import _BatchWork, _validate_timeout, wait_all


if TYPE_CHECKING:
    import os
    from collections.abc import Callable, Coroutine, Sequence

    from ._stream_ordering import _StreamOrdering


# TCPStore polls with an int millisecond timeout.
_MAX_STORE_TIMEOUT = (2**31 - 1) / 1000


# Shared by backends so every view and descriptor implements the slice contract
# below with the same bounds and error messages.
def _subrange(
    size: int, offset: int | None, length: int | None, name: str = "registered memory"
) -> tuple[int, int]:
    offset = 0 if offset is None else operator.index(offset)
    if offset < 0 or offset > size:
        raise ValueError(f"offset is outside the {name}")
    length = size - offset if length is None else operator.index(length)
    if length < 0 or length > size - offset:
        raise ValueError(f"range exceeds the {name}")
    return offset, length


def _remaining(deadline: float | None) -> float | None:
    return None if deadline is None else max(0.0, deadline - time.monotonic())


PeerId = str
StorageType = Literal["FILE", "OBJ", "BLOCK"]


class Notification(NamedTuple):
    """A message from ``peer``, as returned by ``Transport.wait_notifications``."""

    peer: PeerId
    payload: bytes


def _slice_range(size: int, key: builtins.slice) -> tuple[int, int]:
    if not isinstance(key, builtins.slice):
        raise TypeError("expected a slice such as [a:b]")
    start, stop, step = key.indices(size)
    if step != 1:
        raise ValueError("slice step must be 1")
    return start, max(stop - start, 0)


@runtime_checkable
class MemoryView(Protocol):
    """A read-only view of registered memory."""

    def size(self) -> int: ...

    def slice(self, offset: int | None = None, length: int | None = None) -> Self:
        """Return a view of a byte range of this one.

        ``offset`` is relative to this view and defaults to 0; ``length``
        defaults to the rest. Raises ``ValueError`` unless the range lies within
        this view.
        """
        ...

    def __getitem__(self, key: builtins.slice) -> Self:
        """Return ``view[a:b]``, a byte range of this one.

        Negative bounds count from the end and out-of-range bounds are clamped.
        Raises ``TypeError`` for a non-slice key and ``ValueError`` for a step
        other than 1.
        """
        ...


@runtime_checkable
class MutableMemoryView(MemoryView, Protocol):
    """A view explicitly permitting writes to its registered memory."""

    @property
    def writable(self) -> Literal[True]: ...


@runtime_checkable
class RemoteBuffer(Protocol):
    """A backend-defined wire descriptor, excluding tensor contents/native handles.

    Exchange ``serialize()`` bytes and reconstruct them with
    ``Transport.deserialize_remote_buffer()`` (or the matching backend
    descriptor class's ``deserialize()``). Decoders validate their schema and
    version without executing code or importing classes named by the payload.
    Descriptors grant memory access: exchange them only with authorized peers.
    """

    @property
    def peer_id(self) -> PeerId:
        """The peer that registered this memory, as addressed by notifications."""
        ...

    def serialize(self) -> bytes: ...

    @classmethod
    def deserialize(cls, data: bytes) -> Self: ...

    def slice(self, offset: int | None = None, length: int | None = None) -> Self:
        """Return a descriptor for a byte range of this one.

        ``offset`` is relative to this descriptor and defaults to 0; ``length``
        defaults to the rest. Raises ``ValueError`` unless the range lies within
        this descriptor. The result shares this descriptor's registration and
        lifetime, and does not restrict access to the rest of the registration.
        """
        ...

    def __getitem__(self, key: builtins.slice) -> Self:
        """Return ``buffer[a:b]``, a byte range of this one.

        Negative bounds count from the end and out-of-range bounds are clamped.
        Raises ``TypeError`` for a non-slice key and ``ValueError`` for a step
        other than 1.
        """
        ...


@runtime_checkable
class Memory(Protocol):
    """Memory registered with a transport."""

    def to_view(
        self, offset: int | None = None, length: int | None = None
    ) -> MemoryView: ...

    def to_mutable_view(
        self, offset: int | None = None, length: int | None = None
    ) -> MutableMemoryView: ...

    def to_remote_buffer(self, *, timeout: float | None = None) -> RemoteBuffer: ...


@runtime_checkable
class StorageView(Protocol):
    """A local-only byte range in storage registered with a transport.

    Cannot be serialized or exchanged with peers.
    """

    @property
    def memory_type(self) -> StorageType:
        """``"FILE"``, ``"OBJ"``, or ``"BLOCK"``."""
        ...

    @property
    def offset(self) -> int:
        """Byte offset of this view from the start of the registered storage."""
        ...

    @property
    def length(self) -> int:
        """Length of this view in bytes."""
        ...

    def slice(self, offset: int | None = None, length: int | None = None) -> Self:
        """Return a view of a byte range of this one.

        ``offset`` is relative to this view and defaults to 0; ``length``
        defaults to the rest. Raises ``ValueError`` unless the range lies within
        this view.
        """
        ...

    def __getitem__(self, key: builtins.slice) -> Self:
        """Return ``view[a:b]``, a byte range of this one.

        Negative bounds count from the end and out-of-range bounds are clamped.
        Raises ``TypeError`` for a non-slice key and ``ValueError`` for a step
        other than 1.
        """
        ...


@runtime_checkable
class Storage(Protocol):
    """A file, object, or block range registered with a transport.

    Views from ``to_view`` address local byte offsets in the storage and cannot
    be serialized or exchanged with peers.
    """

    @property
    def memory_type(self) -> StorageType:
        """``"FILE"``, ``"OBJ"``, or ``"BLOCK"``."""
        ...

    @property
    def length(self) -> int:
        """Registered length in bytes."""
        ...

    def to_view(
        self, offset: int | None = None, length: int | None = None
    ) -> StorageView:
        """Return a local-only view addressing a byte range of this storage."""
        ...


class _StreamTransfer(NamedTuple):
    """A transfer enqueued on a CUDA stream, retaining its buffers."""

    start: Callable[..., Coroutine[Any, Any, None]]
    local: MemoryView
    remote: RemoteBuffer | StorageView
    timeout: float | None

    async def run(self) -> None:
        await self.start(self.local, self.remote, timeout=self.timeout)


class Batch:
    """Opaque handle for a batch of reads or writes prepared for repeated submission.

    Obtain an instance from :meth:`Transport.prepare_write_batch` or
    :meth:`Transport.prepare_read_batch` and pass it to
    :meth:`Transport.write_batch` / :meth:`Transport.write_batch_async` or
    :meth:`Transport.read_batch` / :meth:`Transport.read_batch_async`.
    At most one submission may be in flight per batch (after a wait timeout the
    batch stays busy until its transfers settle), and a failed transfer
    invalidates the batch (prepare a new batch after failure). Prepared
    resources are managed by the backend and released automatically when the
    batch is garbage collected, when a referenced local registration is
    unregistered (after the caller waits for any in-flight submission), or when
    the transport closes.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        if cls is Batch:
            raise TypeError(
                "Batch cannot be instantiated directly; "
                "use Transport.prepare_write_batch or Transport.prepare_read_batch"
            )
        return super().__new__(cls)


class Transport(ABC):
    """Base class for one-sided tensor transports.

    ``read`` and ``write`` return zero on synchronous success. With
    ``async_op=True``, they return a :class:`torch.distributed.Work` whose
    ``wait`` blocks until completion and propagates transfer errors.
    ``is_completed`` includes failed operations. Work futures resolve to an
    empty list on success.

    ``read_async`` and ``write_async`` are asyncio coroutines. Cancellation or
    timeout may leave transfers pending. ``wait_all`` awaits their completion
    futures without blocking the event loop.

    ``write_batch`` and ``read_batch`` transfer a sequence of ``(local view,
    remote buffer)`` pairs as one operation, returning zero or one Work like
    ``write``/``read``. The built-in backends check every pair before starting
    any, so a pair with the wrong buffer type, an unconnected peer, a view
    larger than the remote buffer, or an inactive registration raises with
    nothing in flight. Pairs may name different peers and complete in any order;
    zero-length pairs are skipped. A batch is not atomic: the Work completes
    only once every transfer is terminal and fails if any transfer failed, in
    which case the contents of every destination range are unspecified. A
    transfer can still fail to start after others have, for example if the
    backend rejects it or memory is concurrently unregistered; the Work then
    waits for the started transfers and fails with that error. ``timeout`` bounds the wait for the
    whole batch, and no transfer starts once it has passed: the batch raises
    ``TimeoutError``, or fails its Work with it after the started transfers
    finish. For ``read_batch_async``/``write_batch_async`` it also covers time
    spent waiting for an executor thread.

    Operations use byte ranges, not tensor shapes or dtypes. An endpoint may
    connect to multiple peers, and remote descriptors identify their peer. No
    process group, ranks, or matching receives are needed.
    Exchange connection bytes and remote descriptors through a trusted control
    plane. Registration is valid until unregistration or close, including after bind/connect.

    ``timeout`` is a nonnegative, finite number of seconds; ``None`` selects the
    backend default. A timeout bounds the caller's wait, not the transfer's
    lifetime: it does not cancel DMA. Pending work retains its local buffers.
    After a timeout, wait for the Work or successfully close the transport before
    reusing buffers. A timed-out close rejects new operations but retains resources
    until close is retried successfully.
    Independent transfers may overlap; wait before submitting dependent or
    overlapping reads/writes. There is no implicit completion ordering.

    Never resize, replace storage, or modify buffers while registered/exposed to
    a peer. The application must coordinate remote access and notify peers before
    unregistering memory or closing; local completion does not establish that a peer has stopped accessing
    this endpoint. Descriptors are invalid after unregistration or their owner closes.

    ``read_stream`` and ``write_stream`` order transfers on the current CUDA or
    XPU stream: the transfer starts after prior work on the stream, and later
    work waits for it to complete. They return after enqueueing. On CUDA no
    kernel runs while the transfer is in flight, and transfers can be captured
    in CUDA graphs. XPU transfers cannot be captured, and pending transfers on
    different XPU streams of a process run one at a time. Transfer failures
    terminate the process, since consumers may already be enqueued. Ordinary
    ``read`` and ``write`` do not interact with streams.

    Backends with a nonzero ``max_notification_size`` exchange small byte
    messages with peers. ``send_notification`` sends one to a connected peer;
    ``notification=`` on ``write``/``read`` sends one to the remote buffer's
    peer once the transfer succeeds, so a written range is visible in the
    destination's host memory when its notification arrives. Receivers see
    messages from all senders, including peers they never connected to.
    Messages are not duplicated or ordered with each other or with unrelated
    transfers. A successful send does not guarantee delivery: backends may drop
    messages a receiver leaves undrained (see each backend). Peer ids are
    asserted by the sender, not authenticated. Storage transfers reject
    notifications with ``ValueError``; backends make this check before raising
    ``NotImplementedError`` for unsupported notifications.
    """

    def __init__(self, device: torch.device | str | None = None) -> None:
        self.device = torch.device(device) if device is not None else None
        self._default_timeout: float | None = None
        self._cuda_streams_lock = threading.Lock()
        self._cuda_streams_closing = False
        self._cuda_streams: dict[tuple[int, int, int], _StreamOrdering] = {}

    def _check_device(self, device: torch.device) -> None:
        if self.device is not None and (
            device.type != self.device.type
            or (self.device.index is not None and device.index != self.device.index)
        ):
            raise ValueError(f"expected a tensor on {self.device}, got {device}")

    @staticmethod
    @abstractmethod
    def supported() -> bool:
        """Return whether the transport can be used in this process."""

    @abstractmethod
    def bind(self, *, timeout: float | None = None) -> bytes:
        """Bind the endpoint and return its opaque connection URL.

        Implementations must support repeated calls on an open transport,
        returning its current connection bytes; ``connect_rank`` binds on each
        call.
        """

    @abstractmethod
    def connect(self, peer_url: bytes, *, timeout: float | None = None) -> int:
        """Connect to a bound peer and return zero on success.

        Connecting to additional peers keeps existing connections; reconnecting
        with the same connection bytes is a no-op. There is no per-peer
        disconnect; ``close`` releases all peers. Transfers to descriptors naming
        an unconnected peer raise ``ValueError``.

        Peers are addressed by opaque connection bytes; ``connect_rank``
        exchanges them through a Store by rank.
        """

    def connect_rank(
        self,
        peer_rank: int,
        *,
        store: dist.Store | None = None,
        rank: int | None = None,
        tag: str,
        timeout: float | timedelta | None = None,
    ) -> int:
        """Connect to the peer identified by ``peer_rank`` through a Store.

        Both peers call this with each other's identity. It binds, exchanges
        connection bytes through the Store, connects, and returns zero on
        success. It blocks until the peer makes the matching call or a timeout
        expires.

        Args:
            peer_rank: Nonnegative integer identifying the peer in this Store namespace.
            store: Trusted rendezvous Store, such as ``torch.distributed.TCPStore``;
                defaults to the default process group's Store. No collectives are
                performed. ``bind()`` bytes may describe registered memory, such
                as NIXL agent metadata; each peer deletes the peer bytes it reads,
                best effort. Per-pair attempt counters persist, as can endpoint
                bytes and small markers after timeouts and other failures. The
                Store must implement an atomic ``compare_set``.
            rank: Local identity; defaults to ``torch.distributed.get_rank()``. An
                explicit override requires no initialized process group. Identities
                need not be contiguous, but must be distinct for the two peers.
            tag: Rendezvous namespace; both peers must pass the same tag. Use
                a distinct tag for each component connecting the same rank pair.
            timeout: Timeout for each of bind, the Store wait, and connect, in
                seconds or as a ``timedelta``, from 1 ms to about 24.8 days (Store
                waits use 32-bit milliseconds). ``None`` uses the transport's
                default timeout, such as NIXL's constructor ``timeout``, which must
                then be in this range. Without one, the backend's and the Store's
                timeouts apply; with ``store=None``, the wait then holds the
                default Store's client, shared with the default process group, for
                up to the Store's timeout.

        Calls are matched in order per rank pair and tag: the Nth call on each
        peer connects to the other's Nth call, including calls that failed after
        validating their arguments. When connecting to several peers, call in a
        consistent order on all ranks, such as ascending peer rank, or from
        separate threads if the backend's ``bind`` and ``connect`` are
        thread-safe, as NIXL's are. Give each thread its own Store client, such
        as ``store.clone()``: a ``TCPStore`` client blocks other calls while it
        waits, and ``store=None`` shares the default Store's client. Cyclic
        waits time out. A call whose wait fails, such as by timing out, claims
        the peer's slot, so the peer's matching call fails too, unless the peer
        already published and both proceed. Other failures, such as in
        ``connect``, do not imply that the peer's call failed.
        """
        if type(tag) is not str:
            raise TypeError("tag must be a string")
        timeout = self._default_timeout if timeout is None else timeout
        wait = None
        if timeout is not None:
            if isinstance(timeout, timedelta):
                timeout = timeout.total_seconds()
            if isinstance(timeout, bool) or not isinstance(timeout, numbers.Real):
                raise TypeError("timeout must be seconds or a timedelta")
            timeout = float(timeout)
            if not 0.001 <= timeout <= _MAX_STORE_TIMEOUT:
                raise ValueError(
                    f"timeout must be in [1 ms, 2**31 - 1 ms], got {timeout} s"
                )
            wait = timedelta(seconds=timeout)
        rank = dist.get_rank() if rank is None else rank
        store = dist.distributed_c10d._get_default_store() if store is None else store
        if type(rank) is not int or rank < 0:
            raise ValueError("rank must be a nonnegative integer")
        if type(peer_rank) is not int or peer_rank < 0:
            raise ValueError("peer_rank must be a nonnegative integer")
        if peer_rank == rank:
            raise ValueError("peer_rank must differ from the local rank")
        pair = f"transport_connect_rank/{tag}/{min(rank, peer_rank)}/{max(rank, peer_rank)}"
        attempt = store.add(f"{pair}/attempts/{rank}", 1)
        root, store = store, dist.PrefixStore(f"{pair}/{attempt}", store)
        url = b"\x01" + self.bind(timeout=timeout)

        def discard(*keys):
            # Best effort: some Stores do not implement delete_key or raise
            # for missing keys, and PrefixStore's deleteKey does not reach
            # Python overrides.
            for key in keys:
                with contextlib.suppress(Exception):
                    root.delete_key(f"{pair}/{attempt}/{key}")

        # compare_set decides whether our bytes or the b"\x00" of a peer that
        # stopped waiting land; the prefix keeps them distinct. Waiters wait on
        # a separate flag: not every Store's compare_set wakes them.
        # pyrefly: ignore [bad-argument-type]
        if store.compare_set(str(rank), b"", url) != url:
            discard(rank)
            raise RuntimeError(f"peer {peer_rank} stopped waiting for this call")
        store.set(f"{rank}/ready", "1")
        try:
            store.wait([f"{peer_rank}/ready"], *([] if wait is None else [wait]))
        except Exception:
            # Fail the peer's late call too, keeping attempts matched.
            # pyrefly: ignore [bad-argument-type]
            peer_url = store.compare_set(str(peer_rank), b"", b"\x00")
            if peer_url == b"\x00":
                discard(rank, f"{rank}/ready")
                raise
        else:
            peer_url = store.get(str(peer_rank))
        # Only this call reads the peer's bytes; later calls use new attempts.
        discard(peer_rank, f"{peer_rank}/ready")
        return self.connect(peer_url[1:], timeout=timeout)

    @abstractmethod
    def connected(self) -> bool:
        """Return whether the endpoint is connected to any peer."""

    @property
    def peer_id(self) -> PeerId:
        """This endpoint's id, as peers see it in notifications and descriptors."""
        raise NotImplementedError("transport does not support notifications")

    def max_notification_size(self) -> int:
        """Return the largest notification payload in bytes; 0 if unsupported."""
        return 0

    def send_notification(
        self, peer: PeerId, payload: bytes, *, timeout: float | None = None
    ) -> Work:
        """Send a nonempty ``payload`` to the connected ``peer``.

        The Work completes once the backend accepted the message, not when the
        peer receives it. Raises ``ValueError`` for an unconnected peer.
        """
        raise NotImplementedError("transport does not support notifications")

    def wait_notifications(self, *, timeout: float | None = None) -> list[Notification]:
        """Return received notifications, waiting up to ``timeout`` for one.

        Each notification is returned to exactly one caller. Returns an empty
        list on timeout; ``timeout=0`` returns without waiting. Raises
        ``RuntimeError`` if the transport closes.
        """
        raise NotImplementedError("transport does not support notifications")

    async def wait_notifications_async(
        self, *, timeout: float | None = None
    ) -> list[Notification]:
        """Like ``wait_notifications``, yielding to asyncio while waiting.

        Cancellation loses no notifications.
        """
        _validate_timeout(timeout)
        timeout = self._default_timeout if timeout is None else timeout
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        delay = 1e-6
        while True:
            received = self.wait_notifications(timeout=0)
            if received or (deadline is not None and loop.time() >= deadline):
                return received
            # Backends cannot signal arrivals to the loop, so poll with backoff.
            await asyncio.sleep(delay)
            delay = min(delay * 2, 1e-3)

    def _check_notification(self, payload: bytes) -> None:
        limit = self.max_notification_size()
        if not limit:
            raise NotImplementedError("transport does not support notifications")
        if not isinstance(payload, bytes):
            raise TypeError("notification payload must be bytes")
        if not 0 < len(payload) <= limit:
            raise ValueError(f"notification payload must be 1 to {limit} bytes")

    @abstractmethod
    def register_memory(
        self, tensor: torch.Tensor, *, timeout: float | None = None
    ) -> Memory:
        """Register a contiguous tensor, including after bind/connect or transfers.

        Exchange its remote-buffer descriptor with peers before remote access.
        """

    def unregister_memory(
        self, memory: Memory, *, timeout: float | None = None
    ) -> None:
        """Unregister memory after coordinating with peers to stop remote access.

        Wait for locally submitted transfers using this registration first.
        Reused registrations share one lifetime: unregistering any handle
        invalidates all aliases, existing views, exported descriptors, and
        prepared batches referencing it. Register the tensor again and exchange
        fresh descriptors before reuse. Repeating unregistration on the same
        handle is a no-op while open. Backends without this operation raise
        ``NotImplementedError``.
        """
        raise NotImplementedError("transport does not support memory unregistration")

    def deserialize_remote_buffer(self, data: bytes) -> RemoteBuffer:
        """Reconstruct a remote buffer descriptor from ``RemoteBuffer.serialize()`` bytes.

        Decoders validate their schema and version without executing code or
        importing classes named by the payload. Raises ``TypeError`` if ``data``
        is not ``bytes``, ``ValueError`` if malformed or for another backend,
        and ``NotImplementedError`` if unsupported by this transport.
        """
        raise NotImplementedError(
            "transport does not support remote buffer deserialization"
        )

    def register_storage(
        self,
        memory_type: StorageType,
        location: int | str | os.PathLike[str],
        length: int,
        *,
        timeout: float | None = None,
    ) -> Storage:
        """Register ``length`` bytes of storage for local reads and writes.

        ``memory_type`` is ``"FILE"`` with a path or open file descriptor,
        ``"OBJ"`` with an object key, or ``"BLOCK"`` with a block device id.
        ``write`` stores a registered local view at a :class:`StorageView`'s
        byte offset and ``read`` loads from it. Backends own their file
        descriptor reference, so callers may close a passed file descriptor
        after registration. Backends reject notifications on storage transfers
        with ``ValueError``, and check ``memory_type`` first, raising
        ``ValueError`` for types other than these and ``NotImplementedError``
        for types the backend or its configuration does not support. Backends
        without storage support raise ``NotImplementedError`` for every input.
        """
        raise NotImplementedError("transport does not support storage")

    def unregister_storage(
        self, storage: Storage, *, timeout: float | None = None
    ) -> None:
        """Unregister storage returned by ``register_storage``.

        Wait for locally submitted transfers using this storage first. Backends
        raise ``RuntimeError`` while transfers using the storage are pending,
        including enqueued stream transfers and captured CUDA graphs. The
        storage and its views become invalid; later transfers using them on an
        open transport raise ``RuntimeError``. Repeating unregistration on the
        same handle is a no-op while open. Backends without storage support
        raise ``NotImplementedError``.
        """
        raise NotImplementedError("transport does not support storage")

    @abstractmethod
    def write(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        async_op: bool = False,
        timeout: float | None = None,
        notification: bytes | None = None,
    ) -> int | Work:
        """Write a local view; return Work for async_op=True, otherwise zero.

        A ``notification`` is sent to the destination after the write succeeds;
        the transfer completes once it has been sent. Storage transfers reject
        notifications with ``ValueError``.
        """

    @abstractmethod
    def read(
        self,
        local_buffer: MutableMemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        async_op: bool = False,
        timeout: float | None = None,
        notification: bytes | None = None,
    ) -> int | Work:
        """Read into a local view; return Work for async_op=True, otherwise zero.

        A ``notification`` is sent to the source after the read succeeds; the
        transfer completes once it has been sent. Storage transfers reject
        notifications with ``ValueError``.
        """

    def write_batch(
        self,
        transfers: Sequence[tuple[MemoryView, RemoteBuffer | StorageView]] | Batch,
        *,
        async_op: bool = False,
        timeout: float | None = None,
    ) -> int | Work:
        """Write each local view to its remote buffer or storage view as one batch.

        ``transfers`` may be a sequence of ``(local_view, remote_buffer)`` pairs
        or a :class:`Batch` returned by :meth:`prepare_write_batch`.
        Backends with native batching may override ``write_batch``/``read_batch``
        directly (for example, to return a single backend-specific ``Work``;
        overrides receive ``Sequence | Batch`` and should reject unsupported
        ``Batch`` handles with ``TypeError``), or override ``_submit_batch``
        (and ``_submit_prepared_batch`` when supporting :class:`Batch`) to reuse
        ``_BatchWork``. Overrides must validate every pair before starting any,
        honor ``timeout``, and follow the non-atomic batch contract on
        ``Transport``.
        """
        return self._transfer_batch(
            "WRITE", transfers, async_op=async_op, timeout=timeout
        )

    def read_batch(
        self,
        transfers: Sequence[tuple[MutableMemoryView, RemoteBuffer | StorageView]]
        | Batch,
        *,
        async_op: bool = False,
        timeout: float | None = None,
    ) -> int | Work:
        """Read each remote buffer or storage view into its local view as one batch.

        ``transfers`` may be a sequence of ``(local_view, remote_buffer)`` pairs
        or a :class:`Batch` returned by :meth:`prepare_read_batch`. See
        ``write_batch`` for backend override requirements.
        """
        return self._transfer_batch(
            "READ", transfers, async_op=async_op, timeout=timeout
        )

    def prepare_write_batch(
        self,
        transfers: Sequence[tuple[MemoryView, RemoteBuffer]],
        *,
        timeout: float | None = None,
    ) -> Batch:
        """Prepare a write batch for repeated submission when supported.

        Validates every ``(local_view, remote_buffer)`` pair up front and
        bounds preparation by ``timeout`` (``None`` uses the transport default).
        At most one submission may be in flight per returned :class:`Batch`
        (after a wait timeout it stays busy until its transfers settle), and a
        failed transfer invalidates it. Raises ``NotImplementedError`` on
        backends without prepared-batch support.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support prepared batches"
        )

    def prepare_read_batch(
        self,
        transfers: Sequence[tuple[MutableMemoryView, RemoteBuffer]],
        *,
        timeout: float | None = None,
    ) -> Batch:
        """Prepare a read batch for repeated submission when supported.

        See :meth:`prepare_write_batch` for validation, ``timeout``, and
        lifetime semantics. Raises ``NotImplementedError`` on backends without
        prepared-batch support.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support prepared batches"
        )

    def _transfer_batch(
        self,
        operation: Literal["WRITE", "READ"],
        transfers: Sequence[tuple[MemoryView, RemoteBuffer | StorageView]] | Batch,
        *,
        async_op: bool,
        timeout: float | None,
    ) -> int | Work:
        _validate_timeout(timeout)
        timeout = self._default_timeout if timeout is None else timeout
        deadline = None if timeout is None else time.monotonic() + timeout
        # A batch is not atomic. If dispatch fails partway, the started Works
        # settle before the error is reported, though some destinations may
        # already be written and a failed backend Work may still pin buffers.
        # Backends must not promise more, so callers behave the same on all of them.
        if isinstance(transfers, Batch):
            works, dispatch_error = self._submit_prepared_batch(
                operation, transfers, deadline
            )
        else:
            works, dispatch_error = self._submit_batch(
                operation, list(transfers), deadline
            )
        remaining = _remaining(deadline)
        batch = _BatchWork(works, dispatch_error, timeout if async_op else remaining)
        if async_op:
            return batch
        batch.wait()
        return 0

    def _submit_prepared_batch(
        self,
        operation: Literal["WRITE", "READ"],
        batch: Batch,
        deadline: float | None,
    ) -> tuple[list[Work], Exception | None]:
        """Submit a backend-prepared :class:`Batch` before ``deadline``.

        Implementations must reject foreign and wrong-operation batches with
        ``TypeError``, enforce at most one submission in flight, re-validate
        local registrations before posting, honor ``deadline``, and raise when
        nothing was started.
        """
        raise TypeError("batch does not belong to this transport")

    def _submit_batch(
        self,
        operation: Literal["WRITE", "READ"],
        transfers: list[tuple[MemoryView, RemoteBuffer | StorageView]],
        deadline: float | None,
    ) -> tuple[list[Work], Exception | None]:
        """Validate every pair, then start each non-empty one.

        Backends that want to reuse ``_BatchWork`` may override this; backends
        returning a custom ``Work`` should override ``write_batch``/``read_batch``
        directly. Returns the started Works and the error that stopped dispatch;
        raises if nothing started. Overrides must run ``_check_transfer`` on every
        pair before starting any, and must not start a transfer once ``deadline``
        has passed.
        """
        mutable = operation == "READ"
        transfer: Callable[..., int | Work] = self.read if mutable else self.write
        for local, remote in transfers:
            self._check_transfer(local, remote, mutable=mutable)
        works: list[Work] = []
        for local, remote in transfers:
            if local.size() == 0:
                continue
            timeout = _remaining(deadline)
            try:
                if timeout == 0:
                    raise TimeoutError("transport batch timed out before dispatch")
                work = transfer(local, remote, async_op=True, timeout=timeout)
            except Exception as error:
                if not works:
                    raise
                return works, error
            works.append(cast(Work, work))
        return works, None

    def write_stream(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        stream: torch.Stream | None = None,
        timeout: float | None = None,
    ) -> None:
        """Write a local view in order on ``stream`` (default: current).

        Returns once enqueued. Backends with native stream support may override this.
        """
        _validate_timeout(timeout)
        if timeout == 0:
            raise ValueError("stream transfers require a positive timeout")
        self._check_transfer(local_buffer, remote_buffer, mutable=False)
        transfer = _StreamTransfer(
            self.write_async, local_buffer, remote_buffer, timeout
        )
        self._cuda_stream(stream or torch.accelerator.current_stream()).enqueue(
            transfer
        )

    def read_stream(
        self,
        local_buffer: MutableMemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        stream: torch.Stream | None = None,
        timeout: float | None = None,
    ) -> None:
        """Read into a local view in order on ``stream`` (default: current)."""
        _validate_timeout(timeout)
        if timeout == 0:
            raise ValueError("stream transfers require a positive timeout")
        self._check_transfer(local_buffer, remote_buffer, mutable=True)
        transfer = _StreamTransfer(
            self.read_async, local_buffer, remote_buffer, timeout
        )
        self._cuda_stream(stream or torch.accelerator.current_stream()).enqueue(
            transfer
        )

    def _check_transfer(  # noqa: B027
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        mutable: bool,
    ) -> None:
        """Validate a transfer before it is enqueued on a CUDA stream or batched.

        Must not have side effects. Backends should reject here everything they
        can detect up front; failures only detectable at submit time fall under
        the non-atomic batch contract in ``_transfer_batch``.
        """

    def _cuda_stream(self, stream: torch.Stream) -> _StreamOrdering:
        key = (stream.device_type, stream.device_index, stream.stream_id)
        with self._cuda_streams_lock:
            if self._cuda_streams_closing:
                raise RuntimeError("transport is closed")
            ordering = self._cuda_streams.get(key)
            if ordering is None:
                device_type = stream.device.type
                if device_type == "cuda":
                    from ._cuda_stream import _CudaStreamOrdering

                    ordering = _CudaStreamOrdering(stream)
                elif device_type == "xpu":
                    from ._xpu_stream import _XPUStreamOrdering

                    ordering = _XPUStreamOrdering(stream)
                else:
                    raise RuntimeError(
                        f"stream transfers support CUDA and XPU streams, got {device_type}"
                    )
                self._cuda_streams[key] = ordering
            return ordering

    def _cuda_stream_transfers(self) -> list[_StreamTransfer]:
        """Return transfers retained by enqueued or captured stream work."""
        with self._cuda_streams_lock:
            orderings = list(self._cuda_streams.values())
        return [
            transfer
            for ordering in orderings
            for transfer in ordering.retained_transfers()
        ]

    def _close_cuda_streams(self) -> None:
        with self._cuda_streams_lock:
            self._cuda_streams_closing = True
            orderings = list(self._cuda_streams.values())
        for ordering in orderings:
            ordering.close()
        with self._cuda_streams_lock:
            self._cuda_streams.clear()

    async def write_async(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        timeout: float | None = None,
        notification: bytes | None = None,
    ) -> None:
        """Write a local view, yielding to asyncio until the transfer finishes."""
        _validate_timeout(timeout)
        timeout = self._default_timeout if timeout is None else timeout
        started = asyncio.get_running_loop().time()
        work = cast(
            Work,
            self.write(
                local_buffer,
                remote_buffer,
                async_op=True,
                timeout=timeout,
                notification=notification,
            ),
        )
        remaining = (
            None
            if timeout is None
            else max(0.0, timeout - (asyncio.get_running_loop().time() - started))
        )
        await wait_all((work,), timeout=remaining)

    async def read_async(
        self,
        local_buffer: MutableMemoryView,
        remote_buffer: RemoteBuffer | StorageView,
        *,
        timeout: float | None = None,
        notification: bytes | None = None,
    ) -> None:
        """Read into a local view, yielding to asyncio until the transfer finishes."""
        _validate_timeout(timeout)
        timeout = self._default_timeout if timeout is None else timeout
        started = asyncio.get_running_loop().time()
        work = cast(
            Work,
            self.read(
                local_buffer,
                remote_buffer,
                async_op=True,
                timeout=timeout,
                notification=notification,
            ),
        )
        remaining = (
            None
            if timeout is None
            else max(0.0, timeout - (asyncio.get_running_loop().time() - started))
        )
        await wait_all((work,), timeout=remaining)

    async def write_batch_async(
        self,
        transfers: Sequence[tuple[MemoryView, RemoteBuffer | StorageView]] | Batch,
        *,
        timeout: float | None = None,
    ) -> None:
        """Write a batch, yielding to asyncio until every transfer finishes."""
        await self._transfer_batch_async(self.write_batch, transfers, timeout)

    async def read_batch_async(
        self,
        transfers: Sequence[tuple[MutableMemoryView, RemoteBuffer | StorageView]]
        | Batch,
        *,
        timeout: float | None = None,
    ) -> None:
        """Read a batch, yielding to asyncio until every transfer finishes."""
        await self._transfer_batch_async(self.read_batch, transfers, timeout)

    async def _transfer_batch_async(
        self,
        transfer_batch: Callable[..., int | Work],
        transfers: Sequence[tuple[MemoryView, RemoteBuffer | StorageView]] | Batch,
        timeout: float | None,
    ) -> None:
        _validate_timeout(timeout)
        timeout = self._default_timeout if timeout is None else timeout
        # Time spent queued for an executor thread counts against the timeout.
        deadline = None if timeout is None else time.monotonic() + timeout

        def dispatch() -> int | Work:
            return transfer_batch(
                transfers, async_op=True, timeout=_remaining(deadline)
            )

        # Dispatch may wait on backend locks, so keep it off the event loop.
        work = cast(Work, await asyncio.to_thread(dispatch))
        await wait_all((work,), timeout=_remaining(deadline))

    @abstractmethod
    def close(self, *, timeout: float | None = None) -> None:
        """Drain outstanding operations and release transport resources."""

    async def close_async(self, *, timeout: float | None = None) -> None:
        """Await cleanup when supported by the backend.

        Unlike ``close``, this must not block the event loop while waiting for
        transfers. Blocking prototype backends do not implement this method.
        """
        raise NotImplementedError("async close is unsupported by this transport")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
