from __future__ import annotations

import asyncio
import base64
import importlib
import json
import selectors
import socket
import struct
import threading
import time
import uuid
from concurrent.futures import Future as _ThreadFuture
from contextlib import contextmanager
from datetime import timedelta
from typing import Any, cast, Literal, TYPE_CHECKING

import torch

from .._api import (
    _remaining,
    MemoryView,
    MutableMemoryView,
    PeerId,
    RemoteBuffer,
    Transport,
)
from .._work import _FutureWork, _validate_timeout, wait_all
from ._device import _query_capabilities, _select_rdma_device, DeviceCapabilities
from ._memory import (
    _PeerUrl,
    _Registration,
    IBVerbsMemory,
    IBVerbsMemoryView,
    IBVerbsMutableMemoryView,
    IBVerbsRemoteBuffer,
)
from ._progress import _load_ibverbs_cuda, _ProgressEngine


if TYPE_CHECKING:
    from collections.abc import Iterator

    from torch.distributed import Work

    from .._api import Memory


# Keeps transports with active memory registrations alive until explicit
# unregister_memory() or close(), since peers may still perform one-sided DMA.
_live_transports: set[IBVerbsTransport] = set()
_live_lock = threading.Lock()
_FRAME_HEADER = struct.Struct("!I")
_MAX_FRAME_BYTES = 64 * 1024
_MAX_CONCURRENT_HANDSHAKES = 64


def _load_ibverbs() -> Any:
    try:
        return importlib.import_module("ibverbs")
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "ibverbs transport requires the 'ibverbs' package from rdma4py"
        ) from error


def _completed_work() -> _FutureWork:
    future: _ThreadFuture[None] = _ThreadFuture()
    future.set_result(None)
    return _FutureWork(future, None)


def _apply_socket_deadline(sock: socket.socket, deadline: float | None) -> None:
    if deadline is None:
        sock.settimeout(None)
        return
    rem = deadline - time.monotonic()
    if rem <= 0:
        raise TimeoutError("handshake timed out")
    sock.settimeout(rem)


def _send_frame(
    sock: socket.socket, payload: dict[str, Any], *, deadline: float | None = None
) -> None:
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    if len(body) > _MAX_FRAME_BYTES:
        raise ValueError("handshake frame exceeds maximum size")
    _apply_socket_deadline(sock, deadline)
    sock.sendall(_FRAME_HEADER.pack(len(body)) + body)


def _recv_frame(
    sock: socket.socket, *, deadline: float | None = None
) -> dict[str, Any]:
    def recv_exact(size: int) -> bytes:
        buf = bytearray()
        while len(buf) < size:
            _apply_socket_deadline(sock, deadline)
            chunk = sock.recv(size - len(buf))
            if not chunk:
                raise ConnectionError("peer closed handshake socket unexpectedly")
            buf.extend(chunk)
        return bytes(buf)

    (length,) = _FRAME_HEADER.unpack(recv_exact(_FRAME_HEADER.size))
    if length == 0 or length > _MAX_FRAME_BYTES:
        raise ValueError(f"invalid handshake frame length: {length}")
    value = json.loads(recv_exact(length).decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("invalid handshake payload")
    return value


def _shutdown_socket(sock: socket.socket) -> None:
    # Only shut down cross-thread; the thread holding ``with sock:`` owns FD close.
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def _bind_listen_socket(
    family: int, addr: Any, *, dual_stack: bool = False
) -> socket.socket:
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if dual_stack:
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        sock.bind(addr)
        sock.listen(128)
        sock.setblocking(False)
        return sock
    except Exception:
        sock.close()
        raise


def _create_listen_socket(host: str) -> socket.socket:
    try:
        infos = socket.getaddrinfo(
            host.strip("[]"), 0, type=socket.SOCK_STREAM, flags=socket.AI_NUMERICHOST
        )
    except OSError:
        infos = None
    if infos:
        return _bind_listen_socket(infos[0][0], infos[0][4])
    if socket.has_ipv6:
        try:
            return _bind_listen_socket(socket.AF_INET6, ("::", 0), dual_stack=True)
        except OSError:
            pass
    return _bind_listen_socket(socket.AF_INET, ("0.0.0.0", 0))


def _connect_tcp_socket(
    host: str,
    port: int,
    *,
    deadline: float | None,
    on_socket: Any = None,
) -> socket.socket:
    last_error: OSError | None = None
    infos = socket.getaddrinfo(host.strip("[]"), port, type=socket.SOCK_STREAM)
    for idx, (family, socktype, proto, _, sockaddr) in enumerate(infos):
        sock: socket.socket | None = None
        try:
            sock = socket.socket(family, socktype, proto)
            remaining = len(infos) - idx
            attempt_deadline = deadline
            if deadline is not None and remaining > 1:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("handshake timed out")
                attempt_deadline = time.monotonic() + rem / remaining
            _apply_socket_deadline(sock, attempt_deadline)
            if on_socket is not None:
                on_socket(sock, True)
            sock.connect(sockaddr)
            return sock
        except OSError as error:
            if on_socket is not None and sock is not None:
                on_socket(sock, False)
            if sock is not None:
                sock.close()
            last_error = error
        except BaseException:
            if on_socket is not None and sock is not None:
                on_socket(sock, False)
            if sock is not None:
                sock.close()
            raise
    if last_error is not None:
        raise last_error
    raise OSError(f"could not resolve handshake address {host!r}:{port}")


def _close_qp_handles(qp: Any, send_cq: Any, recv_cq: Any) -> None:
    for handle in (qp, send_cq, recv_cq):
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass


def _create_rc_qp(
    ib: Any, context: Any, pd: Any, caps: DeviceCapabilities
) -> tuple[Any, Any, Any, Any]:
    send_cq: Any = None
    recv_cq: Any = None
    qp: Any = None
    try:
        send_cq = context.create_cq(caps.cq_depth)
        recv_cq = context.create_cq(16)
        qp = pd.create_qp(
            ib.QPInitAttr(
                send_cq=send_cq,
                recv_cq=recv_cq,
                qp_type=ib.QPType.RC,
                max_send_wr=caps.queue_depth,
                max_recv_wr=1,
                max_send_sge=1,
                max_recv_sge=1,
                sq_sig_all=False,
            )
        )
        info = ib.local_qp_info(qp, caps.port_attr, caps.gid_obj, port=caps.port)
    except Exception:
        _close_qp_handles(qp, send_cq, recv_cq)
        raise
    return qp, send_cq, recv_cq, info


def _connect_rc_qp(
    qp: Any,
    remote: Any,
    caps: DeviceCapabilities,
    *,
    access: int,
    max_rd_atomic: int,
) -> None:
    mtu = min(caps.active_mtu, int(remote.mtu))
    qp.to_init(caps.port, access)
    qp.to_rtr(
        remote,
        sgid_index=caps.gid_index,
        mtu=mtu,
        max_dest_rd_atomic=max_rd_atomic,
    )
    qp.to_rts(0, max_rd_atomic=max_rd_atomic)


class _Peer:
    """Single-QP per-peer RC connection."""

    def __init__(self, engine_id: str, qp: Any, send_cq: Any, recv_cq: Any) -> None:
        self.engine_id = engine_id
        self.qp: Any = qp
        self.send_cq: Any = send_cq
        self.recv_cq: Any = recv_cq
        self.failed = False
        self.error: Exception | None = None
        self.closed = False
        self.lock = threading.Lock()

    def check_healthy(self) -> None:
        with self.lock:
            if self.closed:
                raise RuntimeError("peer connection is closed")
            if self.failed:
                raise RuntimeError(f"peer {self.engine_id} failed") from self.error

    def post_send(self, wr: Any) -> None:
        with self.lock:
            if self.closed:
                raise RuntimeError("peer connection is closed")
            if self.failed:
                raise RuntimeError(f"peer {self.engine_id} failed") from self.error
            self.qp.post_send(wr)

    def mark_failed(self, error: Exception, ib: Any = None) -> None:
        attr_mask = getattr(ib, "QPAttrMask", None)
        qp_state = getattr(ib, "QPState", None)
        with self.lock:
            if not self.failed:
                self.error = error
                self.failed = True
            qp = self.qp
            if qp is not None and attr_mask is not None and qp_state is not None:
                modify = getattr(qp, "modify", None)
                if callable(modify):
                    try:
                        modify(attr_mask.STATE, qp_state=qp_state.ERR)
                    except Exception:
                        pass

    def close(self) -> None:
        first_error: Exception | None = None
        with self.lock:
            handles = [self.qp, self.send_cq, self.recv_cq]
        for idx, handle in enumerate(handles):
            if handle is None or (idx > 0 and handles[0] is not None):
                continue
            try:
                handle.close()
                handles[idx] = None
            except Exception as error:
                if first_error is None:
                    first_error = error
        with self.lock:
            self.qp, self.send_cq, self.recv_cq = handles
            if all(h is None for h in handles):
                self.closed = True
        if first_error is not None:
            raise first_error


class IBVerbsTransport(Transport):
    """One-sided RDMA transport backed by the ``ibverbs`` package (rdma4py).

    Backend options accepted by :func:`new_transport`:
        - ``hca``: RDMA device name (auto-selected by PCIe affinity if ``None``).
        - ``host``: Hostname or IP advertised in ``bind()`` URLs for the TCP
          QP-exchange side channel (defaults to ``socket.gethostname()``).
        - ``ib_port``: InfiniBand/RoCE HCA port number (``1..255``, default ``1``).
        - ``gid_index``: GID table index on ``ib_port`` (auto-selected if ``None``).
        - ``queue_depth``: Maximum send work requests per QP (default ``128``).
        - ``timeout``: Default timeout in seconds for operations (default ``30.0``).

    ``ibverbs`` is an optional dependency imported lazily on use. Supports
    multi-peer RC connections with simultaneous or one-sided ``connect(url)``
    over TCP, CPU and CUDA (dma-buf / GPUDirect) tensor registration, and
    asynchronous ``Work`` / ``asyncio`` operations. A completion error
    transitions the affected peer's QP to ``ERR`` and fails its pending
    transfers.
    """

    def __init__(
        self,
        device: torch.device | str | None = None,
        *,
        hca: str | None = None,
        host: str | None = None,
        ib_port: int = 1,
        gid_index: int | None = None,
        queue_depth: int = 128,
        timeout: float = 30.0,
    ) -> None:
        super().__init__(device)
        if self.device is not None and self.device.type not in ("cpu", "cuda"):
            raise ValueError("ibverbs transport requires a CPU or CUDA device")
        if not 1 <= ib_port <= 255:
            raise ValueError(f"ib_port must be between 1 and 255, got {ib_port}")
        if queue_depth <= 0:
            raise ValueError("queue_depth must be positive")
        host = socket.gethostname() if host is None else host
        if not host:
            raise ValueError("host cannot be empty")
        _validate_timeout(timeout)

        self._ib = _load_ibverbs()
        devices = self._ib.get_device_list()
        if not devices:
            raise RuntimeError("ibverbs found no RDMA devices")
        if hca is None:
            select_device = self.device
            if (
                select_device is not None
                and select_device.type == "cuda"
                and select_device.index is None
                and torch.cuda.is_available()
            ):
                select_device = torch.device("cuda", torch.cuda.current_device())
            rdma_device = _select_rdma_device(devices, select_device)
        else:
            rdma_device = next((d for d in devices if d.name == hca), None)
            if rdma_device is None:
                names = ", ".join(d.name for d in devices)
                raise RuntimeError(f"RDMA device {hca!r} not found; available: {names}")

        self._engine_id = uuid.uuid4().hex
        self._host = host
        self._timeout = float(timeout)
        self._default_timeout = self._timeout

        self._context = rdma_device.open()
        self._pd: Any = None
        try:
            self._pd = self._context.alloc_pd()
            self._caps = _query_capabilities(
                self._context, rdma_device.name, ib_port, gid_index, queue_depth
            )
        except Exception:
            if self._pd is not None:
                self._pd.close()
                self._pd = None
            self._context.close()
            self._context = None
            raise

        self._lock = threading.RLock()
        self._close_lock = threading.Lock()
        self._peer_cv = threading.Condition(self._lock)
        self._peers: dict[str, _Peer] = {}
        self._connecting: set[str] = set()
        self._inbound_connecting: set[str] = set()
        self._handshake_threads: set[threading.Thread] = set()
        self._handshake_socks: set[socket.socket] = set()
        self._registrations: dict[tuple[int, int, str], _Registration] = {}
        self._progress = _ProgressEngine(self._ib)

        self._bound_url: bytes | None = None
        self._listen_sock: socket.socket | None = None
        self._wake_r: socket.socket | None = None
        self._wake_w: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._closing = False
        self._closed = False

    @staticmethod
    def supported() -> bool:
        try:
            ib = _load_ibverbs()
            get_devices = getattr(ib, "get_device_list", None)
            return callable(get_devices) and bool(get_devices())
        except Exception:
            return False

    @property
    def peer_id(self) -> PeerId:
        return self._engine_id

    def _ensure_open(self) -> None:
        if self._closed or self._closing:
            raise RuntimeError("transport is closed")

    @contextmanager
    def _locked(self, timeout: float | None = None) -> Iterator[None]:
        effective = self._timeout if timeout is None else timeout
        _validate_timeout(effective)
        if not self._lock.acquire(timeout=effective):
            raise TimeoutError("transport lock wait timed out")
        try:
            yield
        finally:
            self._lock.release()

    def _access_flags(self) -> int:
        flags = self._ib.AccessFlags
        return int(flags.LOCAL_WRITE | flags.REMOTE_WRITE | flags.REMOTE_READ)

    def bind(self, *, timeout: float | None = None) -> bytes:
        with self._locked(timeout):
            self._ensure_open()
            if self._bound_url is not None:
                return self._bound_url
            sock: socket.socket | None = None
            wake_r: socket.socket | None = None
            wake_w: socket.socket | None = None
            try:
                sock = _create_listen_socket(self._host)
                listen_port = sock.getsockname()[1]
                wake_r, wake_w = socket.socketpair()
                wake_r.setblocking(False)
                wake_w.setblocking(False)
                bound_url = _PeerUrl(
                    engine_id=self._engine_id,
                    host=self._host,
                    port=listen_port,
                ).serialize()
                accept_thread = threading.Thread(
                    target=self._accept_loop,
                    args=(sock, wake_r),
                    name="ibverbs-accept",
                    daemon=True,
                )
                accept_thread.start()
            except Exception:
                for handle in (sock, wake_r, wake_w):
                    if handle is not None:
                        handle.close()
                raise

            self._listen_sock = sock
            self._wake_r, self._wake_w = wake_r, wake_w
            self._bound_url = bound_url
            self._accept_thread = accept_thread
            return self._bound_url

    def _accept_loop(self, listen_sock: socket.socket, wake_r: socket.socket) -> None:
        selector = selectors.DefaultSelector()
        selector.register(listen_sock, selectors.EVENT_READ, data="accept")
        selector.register(wake_r, selectors.EVENT_READ, data="wake")
        try:
            while True:
                for key, _ in selector.select():
                    if key.data == "wake":
                        return
                    while True:
                        try:
                            conn, _ = listen_sock.accept()
                        except BlockingIOError:
                            break
                        except OSError:
                            if self._closing or self._closed:
                                return
                            break
                        worker: threading.Thread | None = None
                        with self._lock:
                            if (
                                self._closing
                                or self._closed
                                or len(self._handshake_threads)
                                >= _MAX_CONCURRENT_HANDSHAKES
                            ):
                                conn.close()
                                continue
                            worker = threading.Thread(
                                target=self._handle_inbound,
                                args=(conn,),
                                name="ibverbs-handshake",
                                daemon=True,
                            )
                            self._handshake_socks.add(conn)
                            self._handshake_threads.add(worker)
                        try:
                            worker.start()
                        except Exception:
                            with self._lock:
                                self._handshake_socks.discard(conn)
                                self._handshake_threads.discard(worker)
                            conn.close()
        finally:
            selector.close()

    def _handle_inbound(self, conn: socket.socket) -> None:
        deadline = time.monotonic() + self._timeout
        qp = send_cq = recv_cq = None
        installed = False
        remote_id: str | None = None
        tracked_inbound = False
        try:
            with conn:
                try:
                    req = _recv_frame(conn, deadline=deadline)
                    req_id = req.get("engine_id")
                    remote_rd_atomic = req.get("max_rd_atomic", 1)
                    qp_b64 = req.get("qp")
                    if (
                        req.get("v") != 1
                        or not isinstance(req_id, str)
                        or not req_id
                        or not isinstance(remote_rd_atomic, int)
                        or remote_rd_atomic <= 0
                        or not isinstance(qp_b64, str)
                    ):
                        _send_frame(
                            conn,
                            {"v": 1, "error": "invalid handshake request"},
                            deadline=deadline,
                        )
                        return
                    if req_id == self._engine_id:
                        _send_frame(
                            conn,
                            {"v": 1, "error": "cannot connect to self over TCP"},
                            deadline=deadline,
                        )
                        return
                    remote_id = req_id
                    remote_info = self._ib.QPInfo.from_bytes(
                        base64.b64decode(qp_b64, validate=True)
                    )
                    eff_rd_atomic = max(
                        1, min(self._caps.max_rd_atomic, remote_rd_atomic)
                    )
                    reject: dict[str, Any] | None = None
                    local_info: Any = None
                    with self._lock:
                        if self._closing or self._closed:
                            reject = {"v": 1, "error": "peer transport is closed"}
                        elif remote_id in self._peers:
                            reject = {"v": 1, "status": "already_connected"}
                        elif (
                            remote_id in self._connecting
                            and self._engine_id < remote_id
                        ):
                            reject = {"v": 1, "status": "yield"}
                        elif remote_id in self._inbound_connecting:
                            reject = {"v": 1, "status": "busy"}
                        else:
                            self._inbound_connecting.add(remote_id)
                            tracked_inbound = True
                            qp, send_cq, recv_cq, local_info = _create_rc_qp(
                                self._ib, self._context, self._pd, self._caps
                            )
                    if reject is not None:
                        _send_frame(conn, reject, deadline=deadline)
                        return

                    _connect_rc_qp(
                        qp,
                        remote_info,
                        self._caps,
                        access=self._access_flags(),
                        max_rd_atomic=eff_rd_atomic,
                    )
                    _send_frame(
                        conn,
                        {
                            "v": 1,
                            "engine_id": self._engine_id,
                            "max_rd_atomic": eff_rd_atomic,
                            "qp": base64.b64encode(local_info.to_bytes()).decode(
                                "ascii"
                            ),
                        },
                        deadline=deadline,
                    )
                    ack = _recv_frame(conn, deadline=deadline)
                    if ack.get("v") != 1 or ack.get("status") != "ready":
                        return
                    peer = _Peer(remote_id, qp, send_cq, recv_cq)
                    final_reply: dict[str, Any]
                    with self._lock:
                        if self._closing or self._closed:
                            final_reply = {"v": 1, "error": "peer transport is closed"}
                        elif remote_id in self._peers:
                            final_reply = {"v": 1, "status": "already_connected"}
                        else:
                            self._peers[remote_id] = peer
                            installed = True
                            final_reply = {"v": 1, "status": "ok"}
                    try:
                        _send_frame(conn, final_reply, deadline=deadline)
                    except Exception:
                        if installed:
                            with self._lock:
                                if self._peers.get(remote_id) is peer:
                                    del self._peers[remote_id]
                            try:
                                peer.close()
                            except Exception:
                                pass
                        raise
                except Exception as error:
                    try:
                        _send_frame(
                            conn, {"v": 1, "error": str(error)}, deadline=deadline
                        )
                    except (OSError, ValueError):
                        pass
        finally:
            if not installed:
                _close_qp_handles(qp, send_cq, recv_cq)
            with self._lock:
                if tracked_inbound and remote_id is not None:
                    self._inbound_connecting.discard(remote_id)
                self._handshake_socks.discard(conn)
                self._handshake_threads.discard(threading.current_thread())
                self._peer_cv.notify_all()

    def _connect_self(self, timeout: float) -> int:
        with self._locked(timeout):
            self._ensure_open()
            if self._engine_id in self._peers:
                return 0
            qp, send_cq, recv_cq, info = _create_rc_qp(
                self._ib, self._context, self._pd, self._caps
            )
            try:
                _connect_rc_qp(
                    qp,
                    info,
                    self._caps,
                    access=self._access_flags(),
                    max_rd_atomic=self._caps.max_rd_atomic,
                )
            except Exception:
                _close_qp_handles(qp, send_cq, recv_cq)
                raise
            self._peers[self._engine_id] = _Peer(self._engine_id, qp, send_cq, recv_cq)
            self._peer_cv.notify_all()
            return 0

    def _wait_for_peer_locked(self, remote_id: str, deadline: float) -> None:
        while remote_id not in self._peers or remote_id in self._inbound_connecting:
            self._ensure_open()
            rem = _remaining(deadline)
            if rem is not None and rem <= 0:
                raise TimeoutError("timed out waiting for peer connection")
            self._peer_cv.wait(timeout=rem)

    def connect(self, peer_url: bytes, *, timeout: float | None = None) -> int:
        _validate_timeout(timeout)
        timeout = self._timeout if timeout is None else timeout
        deadline = time.monotonic() + timeout
        with self._locked(timeout):
            self._ensure_open()
        parsed = _PeerUrl.deserialize(peer_url)
        remote_id = parsed.engine_id
        if remote_id == self._engine_id:
            return self._connect_self(max(0.0, deadline - time.monotonic()))

        with self._locked(max(0.0, deadline - time.monotonic())):
            self._ensure_open()
            while (
                remote_id in self._connecting or remote_id in self._inbound_connecting
            ):
                rem = _remaining(deadline)
                if rem is not None and rem <= 0:
                    raise TimeoutError("timed out waiting for peer connection")
                self._peer_cv.wait(timeout=rem)
                self._ensure_open()
            if remote_id in self._peers:
                return 0
            self._connecting.add(remote_id)

        qp = send_cq = recv_cq = None
        sock: socket.socket | None = None
        installed = False
        wait_inbound = False

        def track_sock(candidate: socket.socket, add: bool) -> None:
            with self._lock:
                if add:
                    self._ensure_open()
                    self._handshake_socks.add(candidate)
                else:
                    self._handshake_socks.discard(candidate)

        try:
            while True:
                with self._lock:
                    self._ensure_open()
                    if (
                        remote_id in self._peers
                        and remote_id not in self._inbound_connecting
                    ):
                        return 0
                    qp, send_cq, recv_cq, local_info = _create_rc_qp(
                        self._ib, self._context, self._pd, self._caps
                    )
                retry_busy = False
                try:
                    with _connect_tcp_socket(
                        parsed.host,
                        parsed.port,
                        deadline=deadline,
                        on_socket=track_sock,
                    ) as conn_sock:
                        sock = conn_sock
                        _send_frame(
                            conn_sock,
                            {
                                "v": 1,
                                "engine_id": self._engine_id,
                                "max_rd_atomic": self._caps.max_rd_atomic,
                                "qp": base64.b64encode(local_info.to_bytes()).decode(
                                    "ascii"
                                ),
                            },
                            deadline=deadline,
                        )
                        resp = _recv_frame(conn_sock, deadline=deadline)
                        if resp.get("v") != 1:
                            raise RuntimeError("unsupported handshake protocol version")
                        status = resp.get("status")
                        if status == "busy":
                            retry_busy = True
                        elif status in ("already_connected", "yield"):
                            wait_inbound = True
                        else:
                            if "error" in resp:
                                raise RuntimeError(
                                    f"peer rejected handshake: {resp['error']}"
                                )
                            if resp.get("engine_id") != remote_id:
                                raise RuntimeError(
                                    "handshake engine_id mismatch: peer URL may be stale"
                                )
                            resp_rd_atomic = resp.get("max_rd_atomic", 1)
                            qp_b64 = resp.get("qp")
                            if (
                                not isinstance(resp_rd_atomic, int)
                                or resp_rd_atomic <= 0
                                or not isinstance(qp_b64, str)
                            ):
                                raise RuntimeError("invalid handshake response")
                            eff_rd_atomic = max(
                                1, min(self._caps.max_rd_atomic, resp_rd_atomic)
                            )
                            remote_info = self._ib.QPInfo.from_bytes(
                                base64.b64decode(qp_b64, validate=True)
                            )
                            _connect_rc_qp(
                                qp,
                                remote_info,
                                self._caps,
                                access=self._access_flags(),
                                max_rd_atomic=eff_rd_atomic,
                            )
                            _send_frame(
                                conn_sock,
                                {"v": 1, "status": "ready"},
                                deadline=deadline,
                            )
                            done = _recv_frame(conn_sock, deadline=deadline)
                            if done.get("v") != 1:
                                raise RuntimeError(
                                    "unsupported handshake protocol version"
                                )
                            done_status = done.get("status")
                            if done_status == "already_connected":
                                wait_inbound = True
                            elif done_status != "ok":
                                raise RuntimeError(
                                    done.get(
                                        "error", "peer failed to finalize handshake"
                                    )
                                )
                            else:
                                peer = _Peer(remote_id, qp, send_cq, recv_cq)
                                replaced: _Peer | None = None
                                with self._lock:
                                    self._ensure_open()
                                    replaced = self._peers.get(remote_id)
                                    self._peers[remote_id] = peer
                                    installed = True
                                    self._peer_cv.notify_all()
                                if replaced is not None:
                                    try:
                                        replaced.close()
                                    except Exception:
                                        pass
                except OSError as error:
                    if self._closing or self._closed:
                        raise RuntimeError("transport is closed") from error
                    raise
                finally:
                    if sock is not None:
                        track_sock(sock, False)
                        sock = None
                if not retry_busy:
                    break
                _close_qp_handles(qp, send_cq, recv_cq)
                qp = send_cq = recv_cq = None
                rem = _remaining(deadline)
                if rem is not None and rem <= 0:
                    raise TimeoutError("handshake timed out")
                time.sleep(min(0.01, rem) if rem is not None else 0.01)
            if wait_inbound:
                with self._lock:
                    self._wait_for_peer_locked(remote_id, deadline)
        finally:
            if sock is not None:
                track_sock(sock, False)
            if not installed:
                _close_qp_handles(qp, send_cq, recv_cq)
            with self._lock:
                self._connecting.discard(remote_id)
                self._peer_cv.notify_all()
        return 0

    def connected(self) -> bool:
        with self._lock:
            return bool(self._peers) and not self._closed and not self._closing

    def register_memory(
        self, tensor: torch.Tensor, *, timeout: float | None = None
    ) -> IBVerbsMemory:
        with self._locked(timeout):
            self._ensure_open()
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"expected a torch.Tensor, got {type(tensor).__name__}")
            if not tensor.is_contiguous():
                raise ValueError("registered tensor must be contiguous")
            if tensor.device.type not in ("cpu", "cuda"):
                raise ValueError(
                    f"ibverbs transport supports CPU and CUDA tensors, got {tensor.device}"
                )
            self._check_device(tensor.device)
            nbytes = tensor.numel() * tensor.element_size()
            if nbytes <= 0:
                raise ValueError("cannot register an empty tensor")

            addr = int(tensor.data_ptr())
            key = (addr, nbytes, str(tensor.device))
            existing = self._registrations.get(key)
            if existing is not None and existing.active:
                if (
                    existing.tensor.data_ptr() == addr
                    and existing.tensor.numel() * existing.tensor.element_size()
                    == nbytes
                ):
                    return IBVerbsMemory(self, existing)
                if any(
                    cast(IBVerbsMemoryView, view)._memory._registration is existing
                    for view in self._cuda_stream_views()
                ):
                    raise RuntimeError(
                        "existing registration at this address is retained by CUDA streams"
                    )
                if self._progress.has_pending_for_registration(existing):
                    raise RuntimeError(
                        "existing registration at this address has pending transfers"
                    )
                existing.mr.close()
                existing.active = False
                del self._registrations[key]
                if not self._registrations:
                    with _live_lock:
                        _live_transports.discard(self)

            access = self._access_flags()
            if tensor.is_cuda:
                mr = _load_ibverbs_cuda().register_tensor(self._pd, tensor, access)
                device_index: int | None = tensor.device.index
            else:
                mr = self._ib.reg_tensor(self._pd, tensor, access)
                device_index = None

            reg = _Registration(
                tensor=tensor,
                storage=tensor.untyped_storage(),
                mr=mr,
                address=addr,
                length=nbytes,
                device_index=device_index,
            )
            self._registrations[key] = reg
            with _live_lock:
                _live_transports.add(self)
            return IBVerbsMemory(self, reg)

    def unregister_memory(
        self, memory: Memory, *, timeout: float | None = None
    ) -> None:
        with self._locked(timeout):
            self._ensure_open()
            if not isinstance(memory, IBVerbsMemory) or memory._transport is not self:
                raise TypeError("memory was not registered by this transport")
            reg = memory._registration
            if not reg.active:
                return
            if any(
                cast(IBVerbsMemoryView, view)._memory._registration is reg
                for view in self._cuda_stream_views()
            ):
                raise RuntimeError(
                    "memory is retained by CUDA stream transfers or graphs"
                )
            if self._progress.has_pending_for_registration(reg):
                raise RuntimeError("cannot unregister memory with pending transfers")
            reg.mr.close()
            reg.active = False
            key = next(
                (k for k, value in self._registrations.items() if value is reg), None
            )
            if key is not None:
                del self._registrations[key]
            if not self._registrations:
                with _live_lock:
                    _live_transports.discard(self)

    def _remote_buffer(
        self, registration: _Registration, *, timeout: float | None = None
    ) -> IBVerbsRemoteBuffer:
        with self._locked(timeout):
            self._ensure_open()
            registration.ensure_valid()
            return IBVerbsRemoteBuffer(
                engine_id=self._engine_id,
                address=registration.address,
                length=registration.length,
                rkey=int(registration.mr.rkey),
            )

    def _check_transfer_locked(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer,
        *,
        mutable: bool,
    ) -> tuple[IBVerbsMemoryView, IBVerbsRemoteBuffer, _Registration, _Peer]:
        self._ensure_open()
        expected = IBVerbsMutableMemoryView if mutable else IBVerbsMemoryView
        if (
            not isinstance(local_buffer, expected)
            or local_buffer._memory._transport is not self
        ):
            raise TypeError(
                f"transfer requires an {expected.__name__} from this transport"
            )
        if not isinstance(remote_buffer, IBVerbsRemoteBuffer):
            raise TypeError("remote buffer must be an IBVerbsRemoteBuffer")
        reg = local_buffer._memory._registration
        reg.ensure_valid()
        if local_buffer.size() > remote_buffer.length:
            raise ValueError("local view does not fit in remote buffer")
        if local_buffer.size() > self._caps.max_msg_sz:
            raise ValueError("transfer size exceeds HCA max_msg_sz")
        peer = self._peers.get(remote_buffer.engine_id)
        if peer is None:
            raise ValueError("remote buffer belongs to an unconnected peer")
        peer.check_healthy()
        return local_buffer, remote_buffer, reg, peer

    def _check_transfer(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer,
        *,
        mutable: bool,
    ) -> None:
        with self._locked():
            self._check_transfer_locked(local_buffer, remote_buffer, mutable=mutable)

    def _submit_async(
        self,
        operation: Literal["WRITE", "READ"],
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer,
        *,
        mutable: bool,
        timeout: float | None,
        notification: bytes | None,
        deadline: float | None = None,
    ) -> _FutureWork:
        _validate_timeout(timeout)
        effective_timeout = self._timeout if timeout is None else timeout
        if deadline is not None:
            rem = deadline - time.monotonic()
            if rem <= 0 and effective_timeout > 0:
                raise TimeoutError("transfer timed out")
            rem = max(0.0, rem)
        else:
            rem = effective_timeout
        opcode = (
            self._ib.WROpcode.RDMA_READ
            if operation == "READ"
            else self._ib.WROpcode.RDMA_WRITE
        )
        with self._locked(rem):
            self._ensure_open()
            if notification is not None:
                self._check_notification(notification)
            view, remote, reg, peer = self._check_transfer_locked(
                local_buffer, remote_buffer, mutable=mutable
            )
            if view.size() == 0:
                return _completed_work()
            sge = reg.mr.sge(view._length, view._offset)
            rkey = remote.rkey
            cuda_device = reg.device_index if operation == "READ" else None
            work_timeout = (
                max(0.0, deadline - time.monotonic())
                if deadline is not None
                else effective_timeout
            )
            transfer = self._progress.register_transfer(
                peer, reg, view, cuda_device=cuda_device, timeout=work_timeout
            )
        try:
            self._progress.ensure_started()
            wr = self._ib.SendWR(
                wr_id=transfer.wr_id,
                sg_list=[sge],
                opcode=opcode,
                send_flags=self._ib.SendFlags.SIGNALED,
                remote_addr=remote.address,
                rkey=rkey,
            )
            peer.post_send(wr)
        except BaseException as error:
            self._progress.cancel_unposted(transfer, error)
            raise
        self._progress.notify_posted()
        return transfer.work

    def _submit(
        self,
        operation: Literal["WRITE", "READ"],
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer,
        *,
        mutable: bool,
        async_op: bool,
        timeout: float | None,
        notification: bytes | None,
    ) -> int | Work:
        _validate_timeout(timeout)
        effective_timeout = self._timeout if timeout is None else timeout
        deadline = None if async_op else time.monotonic() + effective_timeout
        work = self._submit_async(
            operation,
            local_buffer,
            remote_buffer,
            mutable=mutable,
            timeout=effective_timeout,
            notification=notification,
            deadline=deadline,
        )
        if async_op:
            return work
        rem = max(0.0, (deadline - time.monotonic()) if deadline is not None else 0.0)
        work.wait(timedelta(seconds=rem) or timedelta(microseconds=1))
        return 0

    async def _transfer_async(
        self,
        operation: Literal["WRITE", "READ"],
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer,
        *,
        mutable: bool,
        timeout: float | None,
        notification: bytes | None,
    ) -> None:
        effective_timeout = self._timeout if timeout is None else timeout
        _validate_timeout(effective_timeout)
        deadline = time.monotonic() + effective_timeout
        work = await asyncio.to_thread(
            self._submit_async,
            operation,
            local_buffer,
            remote_buffer,
            mutable=mutable,
            timeout=effective_timeout,
            notification=notification,
            deadline=deadline,
        )
        await wait_all([work], timeout=max(0.0, deadline - time.monotonic()))

    def write(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer,
        *,
        async_op: bool = False,
        timeout: float | None = None,
        notification: bytes | None = None,
    ) -> int | Work:
        return self._submit(
            "WRITE",
            local_buffer,
            remote_buffer,
            mutable=False,
            async_op=async_op,
            timeout=timeout,
            notification=notification,
        )

    def read(
        self,
        local_buffer: MutableMemoryView,
        remote_buffer: RemoteBuffer,
        *,
        async_op: bool = False,
        timeout: float | None = None,
        notification: bytes | None = None,
    ) -> int | Work:
        return self._submit(
            "READ",
            local_buffer,
            remote_buffer,
            mutable=True,
            async_op=async_op,
            timeout=timeout,
            notification=notification,
        )

    async def write_async(
        self,
        local_buffer: MemoryView,
        remote_buffer: RemoteBuffer,
        *,
        timeout: float | None = None,
        notification: bytes | None = None,
    ) -> None:
        await self._transfer_async(
            "WRITE",
            local_buffer,
            remote_buffer,
            mutable=False,
            timeout=timeout,
            notification=notification,
        )

    async def read_async(
        self,
        local_buffer: MutableMemoryView,
        remote_buffer: RemoteBuffer,
        *,
        timeout: float | None = None,
        notification: bytes | None = None,
    ) -> None:
        await self._transfer_async(
            "READ",
            local_buffer,
            remote_buffer,
            mutable=True,
            timeout=timeout,
            notification=notification,
        )

    def _begin_close(self, timeout: float) -> list[_FutureWork]:
        self._closing = True
        with self._locked(timeout):
            self._peer_cv.notify_all()
            return self._progress.pending_works()

    def _release_resources(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            # Fail fast if invoked from the progress thread before mutating state.
            self._progress.stop()
            with self._lock:
                self._closing = True
                self._peer_cv.notify_all()
                wake_w, wake_r = self._wake_w, self._wake_r
                listen_sock, accept_thread = self._listen_sock, self._accept_thread
                self._wake_w = self._wake_r = self._listen_sock = None
                self._accept_thread = None

            if wake_w is not None:
                try:
                    wake_w.send(b"\x01")
                except OSError:
                    pass
            if (
                accept_thread is not None
                and accept_thread is not threading.current_thread()
            ):
                accept_thread.join()
            for handle in (listen_sock, wake_r, wake_w):
                if handle is not None:
                    handle.close()

            while True:
                with self._lock:
                    socks = list(self._handshake_socks)
                    threads = [
                        t
                        for t in self._handshake_threads
                        if t is not threading.current_thread()
                    ]
                    in_flight = bool(self._connecting)
                for sock in socks:
                    _shutdown_socket(sock)
                for thread in threads:
                    thread.join()
                with self._lock:
                    if not self._connecting and not [
                        t
                        for t in self._handshake_threads
                        if t is not threading.current_thread()
                    ]:
                        break
                    if in_flight:
                        self._peer_cv.wait(timeout=0.05)

            first_error: Exception | None = None
            with self._lock:
                peer_items = list(self._peers.items())
                reg_items = list(self._registrations.items())
                pd, context = self._pd, self._context

            for peer_id, peer in peer_items:
                try:
                    peer.close()
                except Exception as error:
                    if first_error is None:
                        first_error = error
                    continue
                with self._lock:
                    self._peers.pop(peer_id, None)

            for key, reg in reg_items:
                if reg.active:
                    try:
                        reg.mr.close()
                    except Exception as error:
                        if first_error is None:
                            first_error = error
                        continue
                with self._lock:
                    reg.active = False
                    self._registrations.pop(key, None)

            with self._lock:
                can_close_pd = not self._registrations and not self._peers
            if can_close_pd and pd is not None:
                try:
                    pd.close()
                except Exception as error:
                    if first_error is None:
                        first_error = error
                else:
                    with self._lock:
                        self._pd = None
                        pd = None
            if can_close_pd and pd is None and context is not None:
                try:
                    context.close()
                except Exception as error:
                    if first_error is None:
                        first_error = error
                else:
                    with self._lock:
                        self._context = None
                        context = None

            with self._lock:
                if (
                    not self._registrations
                    and not self._peers
                    and self._pd is None
                    and self._context is None
                ):
                    self._closed = True
            if self._closed:
                with _live_lock:
                    _live_transports.discard(self)
            if first_error is not None:
                raise first_error

    def close(self, *, timeout: float | None = None) -> None:
        if self._closed:
            return
        self._progress.check_not_on_progress_thread()
        timeout = self._timeout if timeout is None else timeout
        _validate_timeout(timeout)
        deadline = time.monotonic() + timeout
        self._close_cuda_streams()
        pending = self._begin_close(max(0.0, deadline - time.monotonic()))
        error: BaseException | None = None
        for work in pending:
            rem = max(0.0, deadline - time.monotonic())
            try:
                work.wait(timedelta(seconds=rem) or timedelta(microseconds=1))
            except BaseException as failure:
                if not work.is_completed():
                    raise
                if error is None:
                    error = failure
        self._release_resources()
        if error is not None:
            raise error

    async def close_async(self, *, timeout: float | None = None) -> None:
        if self._closed:
            return
        self._progress.check_not_on_progress_thread()
        timeout = self._timeout if timeout is None else timeout
        _validate_timeout(timeout)
        deadline = time.monotonic() + timeout
        await asyncio.to_thread(self._close_cuda_streams)
        pending = await asyncio.to_thread(
            self._begin_close, max(0.0, deadline - time.monotonic())
        )
        error: BaseException | None = None
        try:
            await wait_all(pending, timeout=max(0.0, deadline - time.monotonic()))
        except BaseException as failure:
            if isinstance(failure, asyncio.CancelledError) or any(
                not w.is_completed() for w in pending
            ):
                raise
            error = failure
        await asyncio.to_thread(self._release_resources)
        if error is not None:
            raise error
