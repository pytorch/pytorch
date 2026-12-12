from __future__ import annotations

import logging
import socket
from datetime import timedelta
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from . import _local, _net, _status as S
from ._sync import NO_DELAY, pad_bytes
from ._transport import NetConfig, RailTransport
from ._vec import CUTE_DTYPES, ReduceOp, VEC_BYTES


DEFAULT_TIMEOUT: timedelta = timedelta(seconds=120)
DEFAULT_MAX_PART_BYTES: int = 64 << 20
DEFAULT_PART_BYTES: int = 32 << 20
DEFAULT_NET_CHUNK_BYTES: int = 4 << 20
DEFAULT_LL_BYTES: int = 256 << 10
DEFAULT_NET_LAG: int = 4
MAX_PARTS: int = 4
SHARD_SLOTS: int = 2
PAGE: int = 4096

logger: logging.Logger = logging.getLogger(__name__)


def _round_up(n: int, unit: int) -> int:
    return -(-n // unit) * unit


def discover(names: list[str]) -> tuple[tuple[int, ...], ...]:
    groups: dict[str, list[int]] = {}
    for r, name in enumerate(names):
        groups.setdefault(name, []).append(r)
    nodes = tuple(tuple(g) for g in sorted(groups.values(), key=lambda g: g[0]))
    if len({len(g) for g in nodes}) != 1:
        logger.warning(
            "hier_all_reduce: the nodes have different numbers of ranks %s. Each "
            "rank uses the network for all its transfers",
            [len(g) for g in nodes],
        )
        nodes = tuple((r,) for r in range(len(names)))
    return nodes


def part_bounds(
    n: int, itemsize: int, local_size: int, part_bytes: int, max_part: int
) -> list[tuple[int, int]]:
    align = local_size * VEC_BYTES // itemsize
    parts = max(1, min(MAX_PARTS, n * itemsize // part_bytes))
    parts = max(parts, -(-n * itemsize // max_part))
    per = _round_up(-(-n // parts), align)
    return [(s, min(per, n - s)) for s in range(0, n, per)]


class _LocalPart:
    def __init__(self, members: tuple[int, ...]) -> None:
        self.members = members

    def describe(self, record: S.Record, timeout: str) -> S.Finding | None:
        if record.code != S.FLAG_TIMEOUT or not 0 <= record.a < len(self.members):
            return None
        peer = self.members[record.a]
        return S.Finding(
            f"waited {timeout} for rank {peer} at the NVLink barrier {record.b}. "
            f"Rank {peer} did not arrive",
            peer,
        )


class HierAllReduce:
    def __init__(
        self,
        group: dist.ProcessGroup | None = None,
        device: torch.device | int | None = None,
        *,
        node: str | None = None,
        timeout: timedelta = DEFAULT_TIMEOUT,
        nvls: bool = False,
        nvls_inexact: bool = False,
        max_part_bytes: int = DEFAULT_MAX_PART_BYTES,
        part_bytes: int = DEFAULT_PART_BYTES,
        net_chunk_bytes: int = DEFAULT_NET_CHUNK_BYTES,
        ll_bytes: int = DEFAULT_LL_BYTES,
        net_lag: int = DEFAULT_NET_LAG,
        qps_per_nic: int | None = None,
        config: NetConfig | None = None,
    ) -> None:
        group = group or dist.group.WORLD
        if group is None:
            raise RuntimeError("hier_all_reduce: initialize torch.distributed first")
        ranks = dist.get_process_group_ranks(group)
        self.rank = group.rank()
        self.world_size = group.size()
        if device is None:
            index = torch.cuda.current_device()
        elif isinstance(device, int):
            index = device
        elif device.index is None:
            raise ValueError(f"hier_all_reduce: device {device} has no index")
        else:
            index = device.index
        self._index = index
        self.device = torch.device("cuda", index)
        self._timeout_ns = int(timeout.total_seconds() * 1e9)
        self._timeout_s = timeout.total_seconds()
        self._bounded = self._timeout_ns > 0
        self._part_bytes = part_bytes
        self._lag = net_lag
        self._ll_bytes = ll_bytes
        self._closed = False
        self._debug_delay: tuple[int, int] = NO_DELAY
        self._loaded: dict[tuple[Any, ...], Callable[..., None]] = {}
        self._ctl = dist.new_group(
            ranks, backend="gloo", use_local_synchronization=True
        )
        names: list[Any] = [None] * self.world_size
        dist.all_gather_object(names, node or socket.gethostname(), group=self._ctl)
        self.nodes = discover(names)
        self.node = next(m for m, g in enumerate(self.nodes) if self.rank in g)
        self.local_rank = self.nodes[self.node].index(self.rank)
        self.local_size = len(self.nodes[self.node])
        self.node_count = len(self.nodes)
        self._status = S.Status(self.device)
        self._parts: list[Any] = [_LocalPart(self.nodes[self.node])]
        self._max_part = _round_up(max_part_bytes, self.local_size * VEC_BYTES)
        self._shard_cap = self._max_part // self.local_size
        self._in_off = 0
        self._shard_offs = [
            self._max_part + s * self._shard_cap for s in range(SHARD_SLOTS)
        ]
        nic_off = _round_up(self._max_part + SHARD_SLOTS * self._shard_cap, PAGE)
        if self.local_size == 1:
            nic_off = 0
        self.layout: _net.Layout | None = None
        total = nic_off
        if self.node_count > 1:
            self.layout = _net.layout(
                self.node_count, net_chunk_bytes, ll_bytes, net_lag, nic_off
            )
            total += self.layout.nbytes
        total = max(total, PAGE)
        if symm_mem.get_backend(self.device) != "CUDA":
            symm_mem.set_backend("CUDA")
        if symm_mem.get_signal_pad_size() < pad_bytes(self.local_size):
            symm_mem.set_signal_pad_size(pad_bytes(self.local_size))
        self._buffer = symm_mem.empty(total, dtype=torch.uint8, device=self.device)
        self._base = int(self._buffer.data_ptr())
        self._total = total
        self._bufs = self._pads = self._mc = 0
        self._handle: Any = None
        self._node_group: dist.ProcessGroup | None = None
        if self.local_size > 1:
            members = [ranks[r] for r in self.nodes[self.node]]
            self._node_group = dist.new_group(
                members, backend="gloo", use_local_synchronization=True
            )
            self._handle = symm_mem.rendezvous(self._buffer, self._node_group)
            self._bufs = int(self._handle.buffer_ptrs_dev)
            self._pads = int(self._handle.signal_pad_ptrs_dev)
            self._mc = int(self._handle.multicast_ptr)
        if nvls and not (self._mc and self.local_size == 2):
            raise ValueError(
                "hier_all_reduce: NVLS needs a multicast address and 2 ranks on each "
                f"node, got multicast 0x{self._mc:x} and {self.local_size} ranks"
            )
        self.nvls = nvls
        self._nvls_inexact = nvls_inexact
        self.transport: RailTransport | None = None
        self._rail_group: dist.ProcessGroup | None = None
        if self.node_count > 1:
            rail = [ranks[g[self.local_rank]] for g in self.nodes]
            self._rail_group = dist.new_group(
                rail, backend="gloo", use_local_synchronization=True
            )
            self.transport = RailTransport(
                self._rail_group,
                self.node,
                self.node_count,
                index,
                self._buffer,
                self._status,
                config or NetConfig(),
                [g[self.local_rank] for g in self.nodes],
                qps_per_nic,
            )
            self._parts.append(self.transport)
        self._side = torch.cuda.Stream(device=self.device)
        dist.barrier(group=self._ctl)

    def __repr__(self) -> str:
        return (
            f"HierAllReduce(rank={self.rank}, world_size={self.world_size}, "
            f"nodes={self.node_count}, local_size={self.local_size}, nvls={self.nvls}, "
            f"device={self.device})"
        )

    def empty(self, numel: int, dtype: torch.dtype) -> torch.Tensor:
        nbytes = numel * torch.empty(0, dtype=dtype).element_size()
        if self.local_size == 1 or nbytes > self._max_part:
            raise ValueError(
                f"hier_all_reduce: the symmetric input holds at most {self._max_part} "
                f"bytes on 2 or more ranks for each node, got {nbytes} bytes"
            )
        return self._buffer[self._in_off : self._in_off + nbytes].view(dtype)

    def error(self) -> S.HierAllReduceError | None:
        return self._status.error(self.rank, self._timeout_s, self._parts)

    def check(self) -> None:
        if self._closed:
            raise RuntimeError("hier_all_reduce: the communicator is closed")
        err = self.error()
        if err is not None:
            raise err

    def abort(self) -> None:
        self._status.abort()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        torch.cuda.synchronize(self._index)
        if self.transport is not None:
            kernel = _net.flush_kernel(self._bounded, self._index)
            with torch.cuda.device(self._index):
                kernel(
                    self.transport.table_ptr,
                    self.transport.state_ptr,
                    self._status.ptr,
                    self.transport.rows,
                    self._timeout_ns,
                    torch.cuda.current_stream().cuda_stream,
                )
            torch.cuda.synchronize(self._index)
        dist.barrier(group=self._ctl)
        if self.transport is not None:
            self.transport.close()
        for g in (self._rail_group, self._node_group, self._ctl):
            if g is not None:
                dist.destroy_process_group(g)
        self._handle = None

    def all_reduce(self, tensor: torch.Tensor, op: ReduceOp = ReduceOp.SUM) -> None:
        self.check()
        if tensor.device != self.device:
            raise ValueError(
                f"hier_all_reduce: the tensor is on {tensor.device}, but the "
                f"communicator uses {self.device}"
            )
        if not tensor.is_contiguous():
            raise ValueError("hier_all_reduce: the tensor must be contiguous")
        if tensor.dtype not in CUTE_DTYPES:
            raise TypeError(
                f"hier_all_reduce: dtype {tensor.dtype} is not supported; use one of "
                f"{sorted(str(d) for d in CUTE_DTYPES)}"
            )
        op = ReduceOp(op)
        if not tensor.numel() or self.world_size == 1:
            return
        with torch.cuda.device(self._index):
            if self.local_size == 1:
                self._net_only(tensor.view(-1), op)
            else:
                self._hierarchical(tensor.view(-1), op)

    def _kernels(self, keys: list[tuple[Any, ...]]) -> list[Callable[..., None]]:
        missing = [k for k in keys if k not in self._loaded]
        if missing:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "hier_all_reduce: the first call with this size, dtype and op is "
                    "in a CUDA graph capture. Do the same call one time before the "
                    "capture"
                )
            torch.cuda.synchronize(self._index)
            for k in missing:
                self._loaded[k] = k[0](*k[1:], self._index)
        return [self._loaded[k] for k in keys]

    def _net_key(
        self, nbytes: int, dtype: torch.dtype, op: ReduceOp
    ) -> tuple[Any, ...]:
        if self.layout is None or self.transport is None:
            raise RuntimeError("hier_all_reduce: this communicator has only one node")
        itemsize = torch.empty(0, dtype=dtype).element_size()
        divisor = self.world_size if op is ReduceOp.AVG else 1
        if nbytes <= self.layout.ll_cap and nbytes % 4 == 0:
            vec = VEC_BYTES // itemsize if nbytes % VEC_BYTES == 0 else 1
            return (
                _net.ll_kernel,
                self.node_count,
                self.transport.qps_per_peer,
                divisor,
                dtype,
                vec,
                self._bounded,
                self._debug_delay != NO_DELAY,
            )
        unit = VEC_BYTES if nbytes % VEC_BYTES == 0 else itemsize
        return (
            _net.all_reduce_kernel,
            self.node_count,
            self.transport.qps_per_peer,
            divisor,
            dtype,
            unit // itemsize,
            self._lag,
            self._bounded,
        )

    def _net(
        self, kernel: Callable[..., None], key: tuple[Any, ...], ptr: int, nbytes: int
    ) -> None:
        t, layout = self.transport, self.layout
        if t is None or layout is None:
            raise RuntimeError("hier_all_reduce: this communicator has only one node")
        stream = torch.cuda.current_stream().cuda_stream
        if key[0] is _net.ll_kernel:
            kernel(
                t.table_ptr,
                t.state_ptr,
                t.counter_ptr,
                self._status.ptr,
                self._base,
                ptr,
                ptr,
                self.node,
                nbytes,
                layout.ll_cap,
                layout.ll_send,
                layout.ll_recv,
                layout.ll_dense,
                self._timeout_ns,
                *self._debug_delay,
                stream,
            )
            return
        wlen, split, sub = _net.windows(
            nbytes, self.node_count, t.qps_per_peer, layout.piece
        )
        kernel(
            t.table_ptr,
            t.state_ptr,
            self._status.ptr,
            self._base,
            ptr,
            ptr,
            self.node,
            nbytes,
            wlen,
            split,
            sub,
            layout.piece,
            layout.send,
            layout.rs,
            layout.ag_send,
            layout.ag,
            self._timeout_ns,
            stream,
        )

    def _net_only(self, flat: torch.Tensor, op: ReduceOp) -> None:
        nbytes = flat.numel() * flat.element_size()
        work = flat
        if flat.data_ptr() % VEC_BYTES:
            work = flat.clone()
        key = self._net_key(nbytes, flat.dtype, op)
        (kernel,) = self._kernels([key])
        self._net(kernel, key, work.data_ptr(), nbytes)
        if work is not flat:
            flat.copy_(work)

    def _hierarchical(self, flat: torch.Tensor, op: ReduceOp) -> None:
        itemsize = flat.element_size()
        align = self.local_size * VEC_BYTES // itemsize
        n = flat.numel()
        padded = _round_up(n, align)
        start = flat.data_ptr()
        end = start + n * itemsize
        overlaps = start < self._base + self._total and self._base < end
        bounds = part_bounds(
            padded, itemsize, self.local_size, self._part_bytes, self._max_part
        )
        symmetric = len(bounds) == 1 and start == self._base + self._in_off
        work = flat
        if padded != n or start % VEC_BYTES or (overlaps and not symmetric):
            work = torch.empty(padded, dtype=flat.dtype, device=self.device)
            work[:n].copy_(flat)
            work[n:].zero_()
        nets = self.node_count > 1
        divisor = 1 if nets or op is ReduceOp.SUM else self.world_size
        exact = flat.dtype == torch.float32 or self._nvls_inexact
        l1_nvls = self.nvls and divisor == 1 and exact
        keys: list[tuple[Any, ...]] = [
            (
                _local.reduce_scatter_kernel,
                self.local_size,
                flat.dtype,
                divisor,
                l1_nvls,
                self._bounded,
                self._debug_delay != NO_DELAY,
            ),
            (
                _local.all_gather_kernel,
                self.local_size,
                self.nvls,
                self._bounded,
                self._debug_delay != NO_DELAY,
            ),
        ]
        net_keys = []
        if nets:
            for _, count in bounds:
                net_keys.append(
                    self._net_key(count * itemsize // self.local_size, flat.dtype, op)
                )
        kernels = self._kernels(keys + list(dict.fromkeys(net_keys)))
        rs, ag = kernels[0], kernels[1]
        net_kernels = dict(zip(dict.fromkeys(net_keys), kernels[2:]))
        base = work.data_ptr()

        def local_reduce_scatter(c: int) -> None:
            s, count = bounds[c]
            src = base + s * itemsize
            n_vec = count * itemsize // VEC_BYTES // self.local_size
            rs(
                src,
                int(src != self._base + self._in_off),
                self._bufs,
                self._pads,
                self._mc,
                self._status.ptr,
                self.local_rank,
                self._in_off,
                self._base + self._shard_offs[c % SHARD_SLOTS],
                n_vec,
                self._timeout_ns,
                *self._debug_delay,
                _local.blocks(n_vec),
                torch.cuda.current_stream().cuda_stream,
            )

        def rail_all_reduce(c: int) -> None:
            nbytes = bounds[c][1] * itemsize // self.local_size
            key = net_keys[c]
            self._net(
                net_kernels[key],
                key,
                self._base + self._shard_offs[c % SHARD_SLOTS],
                nbytes,
            )

        def local_all_gather(c: int) -> None:
            s, count = bounds[c]
            dst = base + s * itemsize
            n_vec = count * itemsize // VEC_BYTES // self.local_size
            ag(
                dst,
                int(dst != self._base + self._in_off),
                self._bufs,
                self._pads,
                self._mc,
                self._status.ptr,
                self.local_rank,
                self._in_off,
                self._shard_offs[c % SHARD_SLOTS],
                n_vec,
                self._timeout_ns,
                *self._debug_delay,
                _local.blocks(n_vec),
                torch.cuda.current_stream().cuda_stream,
            )

        if len(bounds) == 1 or not nets:
            for c in range(len(bounds)):
                local_reduce_scatter(c)
                if nets:
                    rail_all_reduce(c)
                local_all_gather(c)
        else:
            self._overlap(
                len(bounds), local_reduce_scatter, rail_all_reduce, local_all_gather
            )
        if work is not flat:
            flat.copy_(work[:n])

    def _overlap(
        self,
        count: int,
        first: Callable[[int], None],
        second: Callable[[int], None],
        third: Callable[[int], None],
    ) -> None:
        main = torch.cuda.current_stream(self._index)
        side = self._side
        done: list[torch.cuda.Event] = []

        def start(c: int) -> None:
            first(c)
            ready = torch.cuda.Event()
            ready.record(main)
            side.wait_event(ready)
            with torch.cuda.stream(side):
                second(c)
            finished = torch.cuda.Event()
            finished.record(side)
            done.append(finished)

        start(0)
        for c in range(count):
            if c + 1 < count:
                start(c + 1)
            main.wait_event(done[c])
            third(c)
