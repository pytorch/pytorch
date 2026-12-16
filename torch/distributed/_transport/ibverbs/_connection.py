from __future__ import annotations

import base64
import json
import selectors
import socket
import struct
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING, TypeGuard

from .._work import _validate_timeout
from ._memory import _PeerUrl


if TYPE_CHECKING:
    from collections.abc import Iterator

    from ._device import DeviceCapabilities


_FRAME_HEADER = struct.Struct("!I")
_MAX_FRAME_BYTES = 64 * 1024
_MAX_CONCURRENT_HANDSHAKES = 64
_MAX_QPS_PER_PEER = 1024


def _is_positive_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_protocol_v1(frame: dict[str, Any]) -> bool:
    version = frame.get("v")
    return type(version) is int and version == 1


def _close_peer_quietly(peer: _Peer | None) -> None:
    if peer is not None:
        try:
            peer.close()
        except Exception:
            pass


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
        except BaseException as error:
            if on_socket is not None and sock is not None:
                on_socket(sock, False)
            if sock is not None:
                sock.close()
            if isinstance(error, OSError):
                last_error = error
                continue
            raise
    if last_error is not None:
        raise last_error
    raise OSError(f"could not resolve handshake address {host!r}:{port}")


def _encode_qp_infos(infos: list[Any]) -> list[str]:
    return [base64.b64encode(info.to_bytes()).decode("ascii") for info in infos]


def _decode_qp_infos(ib: Any, encoded: Any) -> list[Any]:
    if not isinstance(encoded, list) or not encoded:
        raise ValueError("handshake payload missing QP info list")
    infos = []
    for item in encoded:
        if not isinstance(item, str):
            raise ValueError("invalid QP info entry in handshake")
        infos.append(ib.QPInfo.from_bytes(base64.b64decode(item, validate=True)))
    return infos


def _close_qp_handles(qps: list[Any], send_cq: Any, recv_cq: Any) -> None:
    for qp in qps:
        try:
            qp.close()
        except Exception:
            pass
    for handle in (send_cq, recv_cq):
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass


def _create_qp_set(
    ib: Any,
    context: Any,
    pd: Any,
    caps: DeviceCapabilities,
    num_qps: int,
) -> tuple[list[Any], Any, Any, list[Any], int]:
    if caps.max_cqe > 0 and num_qps > caps.max_cqe:
        raise ValueError(f"num_qps ({num_qps}) exceeds HCA max_cqe ({caps.max_cqe})")
    desired_cqe = max(num_qps * caps.queue_depth, 64)
    cqe_depth = min(desired_cqe, caps.max_cqe) if caps.max_cqe > 0 else desired_cqe
    recv_cqe = (
        min(max(num_qps, 16), caps.max_cqe) if caps.max_cqe > 0 else max(num_qps, 16)
    )
    qp_depth = (
        min(caps.queue_depth, cqe_depth // num_qps)
        if caps.max_cqe > 0
        else caps.queue_depth
    )
    send_cq: Any = None
    recv_cq: Any = None
    qps: list[Any] = []
    try:
        send_cq = context.create_cq(cqe_depth)
        recv_cq = context.create_cq(recv_cqe)
        for _ in range(num_qps):
            qps.append(
                pd.create_qp(
                    ib.QPInitAttr(
                        send_cq=send_cq,
                        recv_cq=recv_cq,
                        qp_type=ib.QPType.RC,
                        max_send_wr=qp_depth,
                        max_recv_wr=1,
                        max_send_sge=1,
                        max_recv_sge=1,
                        sq_sig_all=False,
                    )
                )
            )
        infos = [
            ib.local_qp_info(qp, caps.port_attr, caps.gid_obj, port=caps.port)
            for qp in qps
        ]
    except Exception:
        _close_qp_handles(qps, send_cq, recv_cq)
        raise
    return qps, send_cq, recv_cq, infos, qp_depth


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


@dataclass(slots=True)
class _QueuedChunk:
    wrs: list[Any]
    signaled_wr_id: int = 0


class _Peer:
    """Multi-QP per-peer RC connection with SQ credit pacing and overflow FIFO."""

    def __init__(
        self,
        engine_id: str,
        qps: list[Any],
        send_cq: Any,
        recv_cq: Any,
        *,
        queue_depth: int,
        max_msg_sz: int,
        stripe_threshold: int,
        token: int = 0,
    ) -> None:
        self.engine_id = engine_id
        self.qps: list[Any] = qps
        self.send_cq: Any = send_cq
        self.recv_cq: Any = recv_cq
        self.queue_depth = queue_depth
        self.max_msg_sz = max_msg_sz
        self.stripe_threshold = stripe_threshold
        self.token = token
        self.sq_in_flight = [0] * len(qps)
        self.pending_wrs: list[deque[_QueuedChunk]] = [deque() for _ in qps]
        self.next_qp = 0
        self.failed = False
        self.error: Exception | None = None
        self.closing = False
        self.closed = False
        self.lock = threading.Lock()

    def _check_usable_locked(self) -> None:
        if self.closed or self.closing or not self.qps:
            raise RuntimeError("peer connection is closed")
        if self.failed:
            raise RuntimeError(f"peer {self.engine_id} failed") from self.error

    def check_healthy(self) -> None:
        with self.lock:
            self._check_usable_locked()

    def build_transfer_chunks(
        self,
        ib: Any,
        opcode: int,
        local_mr: Any,
        local_offset: int,
        remote_addr: int,
        rkey: int,
        length: int,
        *,
        signaled_flag: int,
    ) -> list[tuple[int, _QueuedChunk]]:
        with self.lock:
            self._check_usable_locked()
            num_qps = len(self.qps)
            lanes = min(num_qps, length) if length >= self.stripe_threshold else 1
            start_qp = self.next_qp
            self.next_qp = (self.next_qp + lanes) % num_qps

        stripe_len = (length + lanes - 1) // lanes
        max_chunk_wrs = max(1, self.queue_depth // 2)
        per_lane: list[list[tuple[int, _QueuedChunk]]] = []

        for lane in range(lanes):
            lane_off = lane * stripe_len
            lane_len = min(stripe_len, length - lane_off)
            if lane_len <= 0:
                break
            qp_idx = (start_qp + lane) % num_qps
            lane_chunks: list[tuple[int, _QueuedChunk]] = []
            pos = 0
            while pos < lane_len:
                wrs: list[Any] = []
                while pos < lane_len and len(wrs) < max_chunk_wrs:
                    seg_len = min(self.max_msg_sz, lane_len - pos)
                    seg_local_off = local_offset + lane_off + pos
                    seg_remote_addr = remote_addr + lane_off + pos
                    is_last = (pos + seg_len >= lane_len) or (
                        len(wrs) + 1 >= max_chunk_wrs
                    )
                    wrs.append(
                        ib.SendWR(
                            wr_id=0,
                            sg_list=[local_mr.sge(seg_len, seg_local_off)],
                            opcode=opcode,
                            send_flags=signaled_flag if is_last else 0,
                            remote_addr=seg_remote_addr,
                            rkey=rkey,
                        )
                    )
                    pos += seg_len
                lane_chunks.append((qp_idx, _QueuedChunk(wrs=wrs)))
            per_lane.append(lane_chunks)

        if len(per_lane) == 1:
            return per_lane[0]
        # Interleave chunks across lanes so every QP starts DMA before any lane
        # queues follow-up chunks.
        chunks: list[tuple[int, _QueuedChunk]] = []
        max_depth = max(len(lane_chunks) for lane_chunks in per_lane)
        for chunk_idx in range(max_depth):
            for lane_chunks in per_lane:
                if chunk_idx < len(lane_chunks):
                    chunks.append(lane_chunks[chunk_idx])
        return chunks

    def post_chunks(
        self, chunks: list[tuple[int, _QueuedChunk]]
    ) -> tuple[BaseException | None, list[int], bool]:
        """Post or enqueue chunks under one lock acquisition.

        On failure, purges any chunks from this call that were only software-queued
        (never handed to ``post_send``) and returns ``(error, unposted_wr_ids,
        nothing_posted)``.
        """
        posted_hw = False
        queued: list[tuple[int, _QueuedChunk]] = []
        with self.lock:
            try:
                self._check_usable_locked()
            except BaseException as error:
                return error, [c.signaled_wr_id for _, c in chunks], True
            for idx, (qp_idx, chunk) in enumerate(chunks):
                queue = self.pending_wrs[qp_idx]
                wr_count = len(chunk.wrs)
                if (
                    not queue
                    and self.sq_in_flight[qp_idx] + wr_count <= self.queue_depth
                ):
                    try:
                        self.qps[qp_idx].post_send(chunk.wrs)
                    except BaseException as error:
                        unposted = [c.signaled_wr_id for _, c in chunks[idx:]]
                        for q_idx, q_chunk in reversed(queued):
                            self.pending_wrs[q_idx].pop()
                            unposted.append(q_chunk.signaled_wr_id)
                        return error, unposted, not posted_hw
                    self.sq_in_flight[qp_idx] += wr_count
                    posted_hw = True
                else:
                    queue.append(chunk)
                    queued.append((qp_idx, chunk))
        return None, [], False

    def on_sq_completions(self, completions: dict[int, int]) -> None:
        with self.lock:
            for qp_idx, wr_count in completions.items():
                self.sq_in_flight[qp_idx] = max(0, self.sq_in_flight[qp_idx] - wr_count)
            if self.failed or self.closed or self.closing or not self.qps:
                return
            for qp_idx in completions:
                queue = self.pending_wrs[qp_idx]
                while (
                    queue
                    and self.sq_in_flight[qp_idx] + len(queue[0].wrs)
                    <= self.queue_depth
                ):
                    nxt = queue.popleft()
                    self.qps[qp_idx].post_send(nxt.wrs)
                    self.sq_in_flight[qp_idx] += len(nxt.wrs)

    def mark_failed(self, error: Exception, ib: Any = None) -> None:
        attr_mask = getattr(ib, "QPAttrMask", None)
        qp_state = getattr(ib, "QPState", None)
        with self.lock:
            if not self.failed:
                self.error = error
                self.failed = True
            for queue in self.pending_wrs:
                queue.clear()
            # Transition every QP on this peer to ERR so sibling QPs abort
            # in-flight DMA before pending transfers are marked terminal.
            if attr_mask is not None and qp_state is not None:
                for qp in self.qps:
                    modify = getattr(qp, "modify", None)
                    if callable(modify):
                        try:
                            modify(attr_mask.STATE, qp_state=qp_state.ERR)
                        except Exception:
                            pass

    def close(self) -> None:
        first_error: Exception | None = None
        with self.lock:
            self.closing = True
            for queue in self.pending_wrs:
                queue.clear()
            remaining_qps: list[Any] = []
            for qp in self.qps:
                try:
                    qp.close()
                except Exception as error:
                    remaining_qps.append(qp)
                    if first_error is None:
                        first_error = error
            self.qps = remaining_qps
            if not remaining_qps:
                if self.send_cq is not None:
                    try:
                        self.send_cq.close()
                        self.send_cq = None
                    except Exception as error:
                        if first_error is None:
                            first_error = error
                if self.recv_cq is not None:
                    try:
                        self.recv_cq.close()
                        self.recv_cq = None
                    except Exception as error:
                        if first_error is None:
                            first_error = error
            if not self.qps and self.send_cq is None and self.recv_cq is None:
                self.closed = True
        if first_error is not None:
            raise first_error


# Note [ibverbs handshake protocol]
# Length-prefixed JSON v1 over TCP, assuming a trusted internal cluster network
# (same threat model as TCPStore): peer_token is a concurrency guard, not auth.
#   1. A -> B: req(engine_id, max_rd_atomic, max_msg_sz, qps, optional replace_token)
#      B -> A: resp | busy | yield (tie-break B.id < A.id)
#              | already_connected(peer_token) | error
#   2. Both move local QPs: RESET -> INIT -> RTR -> RTS.
#   3. A -> B: ready  =>  B -> A: ok | already_connected | error
#   4. A enters _outbound_committing (disjoint from _inbound_connecting) and
#      sends ack => B installs _Peer, closes any replaced peer unlocked, and
#      replies committed => A installs _Peer.
# Neither side publishes an uncommitted _Peer. If "committed" is lost (residual
# Two-Generals case), A closes its QP and retries: B returns already_connected(T)
# and A re-dials with replace_token=T to replace only that stale peer without
# clobbering a newer healthy link. Until A retries (or a CQ error marks it
# failed), B.connect(A) treats its orphaned peer as connected.


class _ConnectionManager:
    """Manages per-peer RC QPs and the TCP QP-exchange handshake side channel."""

    def __init__(
        self,
        ib: Any,
        context: Any,
        pd: Any,
        caps: DeviceCapabilities,
        *,
        engine_id: str,
        host: str,
        timeout: float,
        access_flags: int,
        num_qps: int = 4,
        stripe_threshold: int = 1 << 20,
        lock: threading.RLock | None = None,
    ) -> None:
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ValueError("timeout must be a finite, nonnegative number")
        _validate_timeout(timeout)
        if not _is_positive_int(num_qps):
            raise ValueError("num_qps must be a positive integer")
        if num_qps > _MAX_QPS_PER_PEER:
            raise ValueError(
                f"num_qps ({num_qps}) exceeds maximum ({_MAX_QPS_PER_PEER})"
            )
        if caps.max_cqe > 0 and num_qps > caps.max_cqe:
            raise ValueError(
                f"num_qps ({num_qps}) exceeds HCA max_cqe ({caps.max_cqe})"
            )
        if not _is_positive_int(stripe_threshold):
            raise ValueError("stripe_threshold must be a positive integer")
        self._ib = ib
        self._context = context
        self._pd = pd
        self._caps = caps
        self._engine_id = engine_id
        self._host = host
        self._timeout = float(timeout)
        self._access_flags = access_flags
        self._num_qps = num_qps
        self._stripe_threshold = stripe_threshold
        # Shared lock= must not be held across connect() or close()/drain_handshakes():
        # handshake threads acquire it in finally while drain_handshakes() joins them.
        self.lock = threading.RLock() if lock is None else lock
        self._peer_cv = threading.Condition(self.lock)
        self._peers: dict[str, _Peer] = {}
        self._next_peer_token = 0
        self._connecting: set[str] = set()
        self._inbound_connecting: set[str] = set()
        self._outbound_committing: set[str] = set()
        self._handshake_threads: set[threading.Thread] = set()
        self._handshake_socks: set[socket.socket] = set()
        self._bound_url: bytes | None = None
        self._listen_sock: socket.socket | None = None
        self._wake_r: socket.socket | None = None
        self._wake_w: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._accept_paused = False
        self._closing = False
        self._closed = False

    def _ensure_open(self) -> None:
        if self._closed or self._closing:
            raise RuntimeError("transport is closed")

    @contextmanager
    def _locked(self, timeout: float | None = None) -> Iterator[None]:
        effective = self._timeout if timeout is None else timeout
        _validate_timeout(effective)
        if not self.lock.acquire(timeout=effective):
            raise TimeoutError("transport lock wait timed out")
        try:
            yield
        finally:
            self.lock.release()

    def get_peer(self, engine_id: str) -> _Peer | None:
        with self.lock:
            return self._peers.get(engine_id)

    def has_peers(self) -> bool:
        with self.lock:
            return (
                not self._closed
                and not self._closing
                and any(
                    not peer.failed and peer_id not in self._inbound_connecting
                    for peer_id, peer in self._peers.items()
                )
            )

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

    def _wake_accept_locked(self) -> None:
        if self._wake_w is not None:
            try:
                self._wake_w.send(b"\x01")
            except OSError:
                pass

    def _accept_loop(self, listen_sock: socket.socket, wake_r: socket.socket) -> None:
        selector = selectors.DefaultSelector()
        selector.register(listen_sock, selectors.EVENT_READ, "accept")
        selector.register(wake_r, selectors.EVENT_READ, "wake")
        watching = True
        backoff_until: float | None = None

        def pause_accept(backoff: float | None = None) -> None:
            nonlocal watching, backoff_until
            if watching:
                selector.unregister(listen_sock)
                watching = False
            if backoff is not None:
                backoff_until = time.monotonic() + backoff

        try:
            while True:
                cap = _MAX_CONCURRENT_HANDSHAKES
                if not watching:
                    with self.lock:
                        if self._closing or self._closed:
                            return
                        under_cap = len(self._handshake_threads) < cap
                        re_register = backoff_until is None and under_cap
                        self._accept_paused = not re_register
                    if re_register:
                        selector.register(listen_sock, selectors.EVENT_READ, "accept")
                        watching = True

                rem = (
                    max(0.0, backoff_until - time.monotonic())
                    if backoff_until is not None
                    else None
                )
                events = selector.select(timeout=rem)
                if backoff_until is not None and time.monotonic() >= backoff_until:
                    backoff_until = None

                if any(key.data == "wake" for key, _ in events):
                    while True:
                        try:
                            if not wake_r.recv(1024):
                                return
                        except BlockingIOError:
                            break
                        except OSError:
                            return
                    with self.lock:
                        if self._closing or self._closed:
                            return
                    backoff_until = None
                if not any(key.data == "accept" for key, _ in events):
                    continue

                while True:
                    with self.lock:
                        if self._closing or self._closed:
                            return
                        at_cap = len(self._handshake_threads) >= cap
                    if at_cap:
                        pause_accept()
                        break
                    try:
                        conn, _ = listen_sock.accept()
                    except BlockingIOError:
                        break
                    except OSError:
                        if self._closing or self._closed:
                            return
                        pause_accept(0.05)
                        break
                    started = False
                    with self.lock:
                        if self._closing or self._closed:
                            conn.close()
                            return
                        worker = threading.Thread(
                            target=self._handle_inbound,
                            args=(conn,),
                            name="ibverbs-handshake",
                            daemon=True,
                        )
                        try:
                            worker.start()
                        except Exception:
                            conn.close()
                        else:
                            self._handshake_socks.add(conn)
                            self._handshake_threads.add(worker)
                            started = True
                    if not started:
                        pause_accept(0.05)
                        break
        finally:
            selector.close()

    def _make_peer(
        self,
        engine_id: str,
        qps: list[Any],
        send_cq: Any,
        recv_cq: Any,
        qp_depth: int,
        max_msg_sz: int,
        *,
        token: int = 0,
    ) -> _Peer:
        return _Peer(
            engine_id,
            qps,
            send_cq,
            recv_cq,
            queue_depth=qp_depth,
            max_msg_sz=max_msg_sz,
            stripe_threshold=self._stripe_threshold,
            token=token,
        )

    def _handle_inbound(self, conn: socket.socket) -> None:
        qps: list[Any] = []
        send_cq = recv_cq = None
        installed = False
        remote_id: str | None = None
        tracked_inbound = False
        try:
            with conn:
                deadline = time.monotonic() + self._timeout
                try:
                    req = _recv_frame(conn, deadline=deadline)
                    req_id = req.get("engine_id")
                    remote_rd_atomic = req.get("max_rd_atomic", 1)
                    remote_max_msg = req.get("max_msg_sz", self._caps.max_msg_sz)
                    raw_qps = req.get("qps")
                    replace_token = req.get("replace_token")
                    if (
                        not _is_protocol_v1(req)
                        or not isinstance(req_id, str)
                        or not req_id
                        or not _is_positive_int(remote_rd_atomic)
                        or not _is_positive_int(remote_max_msg)
                        or not isinstance(raw_qps, list)
                        or not raw_qps
                        or (
                            replace_token is not None
                            and not _is_positive_int(replace_token)
                        )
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
                    remote_infos = _decode_qp_infos(self._ib, raw_qps)
                    eff_qps = min(self._num_qps, len(remote_infos))
                    eff_rd_atomic = max(
                        1, min(self._caps.max_rd_atomic, remote_rd_atomic)
                    )
                    eff_max_msg = min(self._caps.max_msg_sz, remote_max_msg)
                    reject: dict[str, Any] | None = None
                    with self.lock:
                        existing = self._peers.get(remote_id)
                        if self._closing or self._closed:
                            reject = {"v": 1, "error": "peer transport is closed"}
                        elif (
                            remote_id in self._inbound_connecting
                            or remote_id in self._outbound_committing
                        ):
                            reject = {"v": 1, "status": "busy"}
                        elif (
                            existing is not None
                            and not existing.failed
                            and existing.token != replace_token
                        ):
                            reject = {
                                "v": 1,
                                "status": "already_connected",
                                "peer_token": existing.token,
                            }
                        elif (
                            remote_id in self._connecting
                            and self._engine_id < remote_id
                        ):
                            reject = {"v": 1, "status": "yield"}
                        else:
                            self._inbound_connecting.add(remote_id)
                            tracked_inbound = True
                    if reject is not None:
                        _send_frame(conn, reject, deadline=deadline)
                        return

                    qps, send_cq, recv_cq, local_infos, qp_depth = _create_qp_set(
                        self._ib, self._context, self._pd, self._caps, eff_qps
                    )
                    for qp, remote_info in zip(qps, remote_infos[:eff_qps]):
                        _connect_rc_qp(
                            qp,
                            remote_info,
                            self._caps,
                            access=self._access_flags,
                            max_rd_atomic=eff_rd_atomic,
                        )
                    _send_frame(
                        conn,
                        {
                            "v": 1,
                            "engine_id": self._engine_id,
                            "max_rd_atomic": eff_rd_atomic,
                            "max_msg_sz": eff_max_msg,
                            "qps": _encode_qp_infos(local_infos),
                        },
                        deadline=deadline,
                    )
                    ready = _recv_frame(conn, deadline=deadline)
                    if not _is_protocol_v1(ready) or ready.get("status") != "ready":
                        return
                    ready_reply: dict[str, Any]
                    with self.lock:
                        existing = self._peers.get(remote_id)
                        if self._closing or self._closed:
                            ready_reply = {"v": 1, "error": "peer transport is closed"}
                        elif (
                            existing is not None
                            and not existing.failed
                            and existing.token != replace_token
                        ):
                            ready_reply = {
                                "v": 1,
                                "status": "already_connected",
                                "peer_token": existing.token,
                            }
                        else:
                            ready_reply = {"v": 1, "status": "ok"}
                    _send_frame(conn, ready_reply, deadline=deadline)
                    if ready_reply.get("status") != "ok":
                        return
                    commit = _recv_frame(conn, deadline=deadline)
                    if not _is_protocol_v1(commit) or commit.get("status") != "ack":
                        return
                    final_reply: dict[str, Any]
                    replaced: _Peer | None = None
                    with self.lock:
                        existing = self._peers.get(remote_id)
                        if self._closing or self._closed:
                            final_reply = {"v": 1, "error": "peer transport is closed"}
                        elif (
                            existing is not None
                            and not existing.failed
                            and existing.token != replace_token
                        ):
                            final_reply = {
                                "v": 1,
                                "status": "already_connected",
                                "peer_token": existing.token,
                            }
                        else:
                            self._next_peer_token += 1
                            peer = self._make_peer(
                                remote_id,
                                qps,
                                send_cq,
                                recv_cq,
                                qp_depth,
                                eff_max_msg,
                                token=self._next_peer_token,
                            )
                            replaced = existing
                            self._peers[remote_id] = peer
                            installed = True
                            self._inbound_connecting.discard(remote_id)
                            tracked_inbound = False
                            self._peer_cv.notify_all()
                            final_reply = {"v": 1, "status": "committed"}
                    _close_peer_quietly(replaced)
                    _send_frame(conn, final_reply, deadline=deadline)
                except Exception as error:
                    try:
                        _send_frame(
                            conn, {"v": 1, "error": str(error)}, deadline=deadline
                        )
                    except (OSError, ValueError):
                        pass
        finally:
            if not installed:
                _close_qp_handles(qps, send_cq, recv_cq)
            with self.lock:
                if tracked_inbound and remote_id is not None:
                    self._inbound_connecting.discard(remote_id)
                self._handshake_socks.discard(conn)
                self._handshake_threads.discard(threading.current_thread())
                if (
                    self._accept_paused
                    and len(self._handshake_threads) < _MAX_CONCURRENT_HANDSHAKES
                ):
                    self._accept_paused = False
                    self._wake_accept_locked()
                self._peer_cv.notify_all()

    def _connect_self(self) -> int:
        qps: list[Any] = []
        send_cq = recv_cq = None
        installed = False
        try:
            qps, send_cq, recv_cq, infos, qp_depth = _create_qp_set(
                self._ib, self._context, self._pd, self._caps, self._num_qps
            )
            for qp, info in zip(qps, infos):
                _connect_rc_qp(
                    qp,
                    info,
                    self._caps,
                    access=self._access_flags,
                    max_rd_atomic=self._caps.max_rd_atomic,
                )
            replaced: _Peer | None = None
            with self.lock:
                self._ensure_open()
                existing = self._peers.get(self._engine_id)
                if existing is None or existing.failed:
                    self._next_peer_token += 1
                    self._peers[self._engine_id] = self._make_peer(
                        self._engine_id,
                        qps,
                        send_cq,
                        recv_cq,
                        qp_depth,
                        self._caps.max_msg_sz,
                        token=self._next_peer_token,
                    )
                    replaced = existing
                    installed = True
            _close_peer_quietly(replaced)
        finally:
            if not installed:
                _close_qp_handles(qps, send_cq, recv_cq)
            with self.lock:
                self._connecting.discard(self._engine_id)
                self._peer_cv.notify_all()
        return 0

    def _wait_for_peer_locked(self, remote_id: str, deadline: float) -> None:
        while True:
            peer = self._peers.get(remote_id)
            if (
                peer is not None
                and not peer.failed
                and remote_id not in self._inbound_connecting
            ):
                return
            self._ensure_open()
            rem = deadline - time.monotonic()
            if rem <= 0:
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
            while (
                remote_id in self._connecting or remote_id in self._inbound_connecting
            ):
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("timed out waiting for peer connection")
                self._peer_cv.wait(timeout=rem)
                self._ensure_open()
            existing = self._peers.get(remote_id)
            if existing is not None and not existing.failed:
                return 0
            self._connecting.add(remote_id)
        if remote_id == self._engine_id:
            return self._connect_self()

        qps: list[Any] = []
        send_cq = recv_cq = None
        sock: socket.socket | None = None
        installed = False
        wait_inbound = False
        replace_token: int | None = None
        tried_tokens: set[int] = set()

        def track_sock(candidate: socket.socket, add: bool) -> None:
            with self.lock:
                if add:
                    self._ensure_open()
                    self._handshake_socks.add(candidate)
                else:
                    self._handshake_socks.discard(candidate)

        try:
            while True:
                with self.lock:
                    self._ensure_open()
                    existing = self._peers.get(remote_id)
                    if (
                        existing is not None
                        and not existing.failed
                        and remote_id not in self._inbound_connecting
                    ):
                        return 0
                qps, send_cq, recv_cq, local_infos, qp_depth = _create_qp_set(
                    self._ib, self._context, self._pd, self._caps, self._num_qps
                )
                retry_busy = False
                retry_replace = False
                retry_inbound = False
                committing_outbound = False

                def handle_already_connected(frame: dict[str, Any]) -> None:
                    nonlocal wait_inbound, retry_inbound, replace_token, retry_replace
                    with self.lock:
                        cur = self._peers.get(remote_id)
                        if (
                            cur is not None
                            and not cur.failed
                            and remote_id not in self._inbound_connecting
                        ):
                            wait_inbound = True
                            return
                        if remote_id in self._inbound_connecting:
                            retry_inbound = True
                            return
                    peer_token = frame.get("peer_token")
                    if (
                        not _is_positive_int(peer_token)
                        or peer_token in tried_tokens
                        or len(tried_tokens) >= 2
                    ):
                        raise RuntimeError("peer rejected handshake reconnect")
                    tried_tokens.add(peer_token)
                    replace_token = peer_token
                    retry_replace = True

                try:
                    with _connect_tcp_socket(
                        parsed.host,
                        parsed.port,
                        deadline=deadline,
                        on_socket=track_sock,
                    ) as conn_sock:
                        sock = conn_sock
                        req_payload: dict[str, Any] = {
                            "v": 1,
                            "engine_id": self._engine_id,
                            "max_rd_atomic": self._caps.max_rd_atomic,
                            "max_msg_sz": self._caps.max_msg_sz,
                            "qps": _encode_qp_infos(local_infos),
                        }
                        if replace_token is not None:
                            req_payload["replace_token"] = replace_token
                        _send_frame(conn_sock, req_payload, deadline=deadline)
                        resp = _recv_frame(conn_sock, deadline=deadline)
                        if not _is_protocol_v1(resp):
                            raise RuntimeError("unsupported handshake protocol version")
                        status = resp.get("status")
                        if status == "busy":
                            retry_busy = True
                        elif status == "yield":
                            wait_inbound = True
                        elif status == "already_connected":
                            handle_already_connected(resp)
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
                            resp_max_msg = resp.get("max_msg_sz", self._caps.max_msg_sz)
                            if not _is_positive_int(
                                resp_rd_atomic
                            ) or not _is_positive_int(resp_max_msg):
                                raise RuntimeError("invalid handshake response")
                            eff_rd_atomic = max(
                                1, min(self._caps.max_rd_atomic, resp_rd_atomic)
                            )
                            eff_max_msg = min(self._caps.max_msg_sz, resp_max_msg)
                            remote_infos = _decode_qp_infos(self._ib, resp.get("qps"))
                            eff_qps = len(remote_infos)
                            if eff_qps > len(qps):
                                raise RuntimeError(
                                    "peer returned more QPs than requested"
                                )
                            while len(qps) > eff_qps:
                                qps[-1].close()
                                qps.pop()
                            for qp, remote_info in zip(qps, remote_infos):
                                _connect_rc_qp(
                                    qp,
                                    remote_info,
                                    self._caps,
                                    access=self._access_flags,
                                    max_rd_atomic=eff_rd_atomic,
                                )
                            _send_frame(
                                conn_sock,
                                {"v": 1, "status": "ready"},
                                deadline=deadline,
                            )
                            ready = _recv_frame(conn_sock, deadline=deadline)
                            if not _is_protocol_v1(ready):
                                raise RuntimeError(
                                    "unsupported handshake protocol version"
                                )
                            ready_status = ready.get("status")
                            if ready_status == "already_connected":
                                handle_already_connected(ready)
                            elif ready_status != "ok":
                                raise RuntimeError(
                                    ready.get(
                                        "error", "peer failed to finalize handshake"
                                    )
                                )
                            else:
                                with self.lock:
                                    self._ensure_open()
                                    cur = self._peers.get(remote_id)
                                    if (
                                        cur is not None
                                        and not cur.failed
                                        and remote_id not in self._inbound_connecting
                                    ):
                                        return 0
                                    if remote_id in self._inbound_connecting:
                                        retry_inbound = True
                                    else:
                                        self._outbound_committing.add(remote_id)
                                        committing_outbound = True
                                if not retry_inbound:
                                    _send_frame(
                                        conn_sock,
                                        {"v": 1, "status": "ack"},
                                        deadline=deadline,
                                    )
                                    done = _recv_frame(conn_sock, deadline=deadline)
                                    if not _is_protocol_v1(done):
                                        raise RuntimeError(
                                            "unsupported handshake protocol version"
                                        )
                                    done_status = done.get("status")
                                    if done_status == "already_connected":
                                        handle_already_connected(done)
                                    elif done_status != "committed":
                                        raise RuntimeError(
                                            done.get(
                                                "error",
                                                "peer failed to finalize handshake",
                                            )
                                        )
                                    else:
                                        replaced: _Peer | None = None
                                        with self.lock:
                                            self._ensure_open()
                                            self._next_peer_token += 1
                                            peer = self._make_peer(
                                                remote_id,
                                                qps,
                                                send_cq,
                                                recv_cq,
                                                qp_depth,
                                                eff_max_msg,
                                                token=self._next_peer_token,
                                            )
                                            replaced = self._peers.get(remote_id)
                                            self._peers[remote_id] = peer
                                            installed = True
                                            self._peer_cv.notify_all()
                                        _close_peer_quietly(replaced)
                except OSError as error:
                    if self._closing or self._closed:
                        raise RuntimeError("transport is closed") from error
                    raise
                finally:
                    if committing_outbound:
                        with self.lock:
                            self._outbound_committing.discard(remote_id)
                            self._peer_cv.notify_all()
                    if sock is not None:
                        track_sock(sock, False)
                        sock = None
                if not retry_busy and not retry_replace and not retry_inbound:
                    break
                _close_qp_handles(qps, send_cq, recv_cq)
                qps = []
                send_cq = recv_cq = None
                if retry_inbound:
                    with self.lock:
                        while remote_id in self._inbound_connecting:
                            self._ensure_open()
                            rem = deadline - time.monotonic()
                            if rem <= 0:
                                raise TimeoutError(
                                    "timed out waiting for peer connection"
                                )
                            self._peer_cv.wait(timeout=rem)
                    continue
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("handshake timed out")
                if retry_busy:
                    time.sleep(min(0.01, rem))
            if wait_inbound:
                with self.lock:
                    self._wait_for_peer_locked(remote_id, deadline)
        finally:
            if not installed:
                _close_qp_handles(qps, send_cq, recv_cq)
            with self.lock:
                self._connecting.discard(remote_id)
                self._peer_cv.notify_all()
        return 0

    def begin_close(self) -> None:
        self._closing = True
        with self.lock:
            self._peer_cv.notify_all()

    def drain_handshakes(self) -> None:
        with self.lock:
            self._closing = True
            self._peer_cv.notify_all()
            self._wake_accept_locked()
            accept_thread = self._accept_thread

        if (
            accept_thread is not None
            and accept_thread is not threading.current_thread()
        ):
            accept_thread.join()

        with self.lock:
            listen_sock, wake_r, wake_w = (
                self._listen_sock,
                self._wake_r,
                self._wake_w,
            )
            self._listen_sock = self._wake_r = self._wake_w = None
            self._accept_thread = None
        for handle in (listen_sock, wake_r, wake_w):
            if handle is not None:
                handle.close()

        while True:
            with self.lock:
                socks = list(self._handshake_socks)
                threads = [
                    t
                    for t in self._handshake_threads
                    if t is not threading.current_thread()
                ]
            for sock in socks:
                _shutdown_socket(sock)
            for thread in threads:
                thread.join()
            with self.lock:
                if not self._connecting and not [
                    t
                    for t in self._handshake_threads
                    if t is not threading.current_thread()
                ]:
                    break
                if self._connecting:
                    self._peer_cv.wait(timeout=0.05)

    def close_peers(self) -> Exception | None:
        first_error: Exception | None = None
        with self.lock:
            peer_items = list(self._peers.items())
        for peer_id, peer in peer_items:
            try:
                peer.close()
            except Exception as error:
                if first_error is None:
                    first_error = error
                continue
            with self.lock:
                self._peers.pop(peer_id, None)
        with self.lock:
            if not self._peers:
                self._closed = True
        return first_error

    def close(self) -> None:
        self.drain_handshakes()
        error = self.close_peers()
        if error is not None:
            raise error
