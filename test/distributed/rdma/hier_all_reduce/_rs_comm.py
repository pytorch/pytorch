from __future__ import annotations

import socket
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from datetime import timedelta

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from . import _local, _net, _pack, _rs_local, _rs_net, _status as S
from ._comm import _LocalPart, _round_up, DEFAULT_TIMEOUT, discover, PAGE
from ._sync import NO_DELAY, pad_bytes
from ._transport import NetConfig, RailTransport
from ._vec import CUTE_DTYPES, ReduceOp, VEC_BYTES


# The part size: on one node only the inbox holds a part, and each part costs
# a launch and two barriers. Between nodes, the send and receive areas also
# hold parts, and the parts overlap the network.
NODE_PART_BYTES: int = 64 << 20
NET_PART_BYTES: int = 32 << 20
SEND_SLOTS: int = 2


class HierReduceScatter:
    """
    A reduce-scatter of a list of tensors as one collective, as
    ``ncclReduceScatterMulti``: ``reduce_scatter_multi(outputs, inputs)`` gives
    the result of ``reduce_scatter_tensor(outputs[i], inputs[i])`` for each i.
    The kernels see the tensors as one virtual rank-major pack, read the inputs
    and write the outputs directly, and do one transfer for all tensors.
    """

    def __init__(
        self,
        group: dist.ProcessGroup | None = None,
        device: torch.device | int | None = None,
        *,
        node: str | None = None,
        timeout: timedelta = DEFAULT_TIMEOUT,
        part_bytes: int | None = None,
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
        # The buffer: the level 1 inbox (local rank x node x part), two send
        # areas of the node partials, and two receive areas of the network.
        nodes = self.node_count
        if part_bytes is None:
            part_bytes = NET_PART_BYTES if nodes > 1 else NODE_PART_BYTES
        self._cap = max(1, part_bytes // VEC_BYTES)
        self._row = self._cap * VEC_BYTES
        inbox = self.local_size * nodes * self._row if self.local_size > 1 else 0
        net = SEND_SLOTS * nodes * self._row if nodes > 1 else 0
        self._send = _round_up(inbox, PAGE)
        self._recv = self._send + net
        total = max(self._recv + net, PAGE)
        if symm_mem.get_backend(self.device) != "CUDA":
            symm_mem.set_backend("CUDA")
        if symm_mem.get_signal_pad_size() < pad_bytes(self.local_size):
            symm_mem.set_signal_pad_size(pad_bytes(self.local_size))
        self._buffer = symm_mem.empty(total, dtype=torch.uint8, device=self.device)
        self._base = int(self._buffer.data_ptr())
        self._total = total
        self._bufs = self._pads = 0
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
        self.transport: RailTransport | None = None
        self._rail_group: dist.ProcessGroup | None = None
        self._epochs: torch.Tensor | None = None
        if nodes > 1:
            rail = [ranks[g[self.local_rank]] for g in self.nodes]
            self._rail_group = dist.new_group(
                rail, backend="gloo", use_local_synchronization=True
            )
            self.transport = RailTransport(
                self._rail_group,
                self.node,
                nodes,
                index,
                self._buffer,
                self._status,
                config or NetConfig(),
                [g[self.local_rank] for g in self.nodes],
                qps_per_nic,
            )
            self._parts.append(self.transport)
            self._epochs = torch.zeros(
                self.transport.qps_per_peer, dtype=torch.int64, device=self.device
            )
        self._side = torch.cuda.Stream(device=self.device)
        dist.barrier(group=self._ctl)

    def __repr__(self) -> str:
        return (
            f"HierReduceScatter(rank={self.rank}, world_size={self.world_size}, "
            f"nodes={self.node_count}, local_size={self.local_size}, "
            f"device={self.device})"
        )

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

    def _validate(
        self, outputs: Sequence[torch.Tensor], inputs: Sequence[torch.Tensor]
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        if len(outputs) != len(inputs):
            raise ValueError(
                f"hier_all_reduce: {len(outputs)} outputs and {len(inputs)} inputs"
            )
        pairs = []
        spans = [(self._base, self._base + self._total)]
        for i, (out, x) in enumerate(zip(outputs, inputs)):
            if x.dtype != out.dtype or out.dtype != outputs[0].dtype:
                raise TypeError("hier_all_reduce: all tensors must have one dtype")
            if out.dtype not in CUTE_DTYPES:
                raise TypeError(
                    f"hier_all_reduce: dtype {out.dtype} is not supported; use one "
                    f"of {sorted(str(d) for d in CUTE_DTYPES)}"
                )
            if out.device != self.device or x.device != self.device:
                raise ValueError(f"hier_all_reduce: tensor {i} is not on {self.device}")
            if not (out.is_contiguous() and x.is_contiguous()):
                raise ValueError(f"hier_all_reduce: tensor {i} is not contiguous")
            if x.numel() != self.world_size * out.numel():
                raise ValueError(
                    f"hier_all_reduce: input {i} has {x.numel()} elements, which is "
                    f"not {self.world_size} x {out.numel()}"
                )
            nbytes = out.numel() * out.element_size()
            if (nbytes | out.data_ptr() | x.data_ptr()) % VEC_BYTES:
                raise ValueError(
                    f"hier_all_reduce: tensor {i} must have 16-byte aligned "
                    "addresses and an output of a multiple of 16 bytes"
                )
            if nbytes:
                pairs.append((out, x))
                spans.append((x.data_ptr(), x.data_ptr() + self.world_size * nbytes))
        for i, (out, _) in enumerate(pairs):
            start = out.data_ptr()
            end = start + out.numel() * out.element_size()
            if any(start < hi and lo < end for lo, hi in spans):
                raise ValueError(
                    f"hier_all_reduce: output {i} overlaps an input or the "
                    "communicator's buffer"
                )
        return pairs

    def _kernels(self, keys: list[tuple[Any, ...]]) -> list[Callable[..., None]]:
        missing = [k for k in keys if k not in self._loaded]
        if missing:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "hier_all_reduce: the first call with this layout, dtype and op "
                    "is in a CUDA graph capture. Do the same call one time before "
                    "the capture"
                )
            torch.cuda.synchronize(self._index)
            for k in missing:
                self._loaded[k] = k[0](*k[1:], self._index)
        return [self._loaded[k] for k in keys]

    def reduce_scatter_multi(
        self,
        outputs: Sequence[torch.Tensor],
        inputs: Sequence[torch.Tensor],
        op: ReduceOp = ReduceOp.SUM,
    ) -> None:
        self.check()
        op = ReduceOp(op)
        pairs = self._validate(outputs, inputs)
        if not pairs:
            return
        if self.world_size == 1:
            for out, x in pairs:
                out.copy_(x)
            return
        outs, ins = zip(*pairs)
        rows, total = _pack.table(outs, ins)
        dtype = outs[0].dtype
        nets = self.node_count > 1
        divisor = self.world_size if op is ReduceOp.AVG else 1
        keys: list[tuple[Any, ...]] = [
            (
                _rs_local.local_kernel,
                tuple(self.nodes),
                self.local_rank,
                dtype,
                1 if nets else divisor,
                self._bounded,
                self._debug_delay != NO_DELAY,
            )
        ]
        t = self.transport
        if t is not None:
            keys.append(
                (
                    _rs_net.net_kernel,
                    self.node_count,
                    self.node,
                    t.qps_per_peer,
                    divisor,
                    dtype,
                    self._bounded,
                    self._debug_delay != NO_DELAY,
                )
            )
        with torch.cuda.device(self._index):
            kernels = self._kernels(keys)
            table = _pack.upload(rows, self.device)
            tensors = table.data_ptr()
            count = -(-total // self._cap)
            per = -(-total // count)
            bounds = [(s, min(per, total - s)) for s in range(0, total, per)]
            area = self.node_count * self._row

            def level1(c: int) -> None:
                v0, n = bounds[c]
                kernels[0](
                    tensors,
                    len(outs),
                    self._bufs,
                    self._pads,
                    self._status.ptr,
                    0,
                    self._base + self._send + (c % SEND_SLOTS) * area,
                    v0,
                    n,
                    self._cap,
                    self._timeout_ns,
                    *self._debug_delay,
                    _local.blocks(n),
                    torch.cuda.current_stream().cuda_stream,
                )

            def level2(c: int) -> None:
                if t is None or self._epochs is None:
                    raise RuntimeError(
                        "hier_all_reduce: this communicator has one node"
                    )
                v0, n = bounds[c]
                kernels[1](
                    t.table_ptr,
                    t.state_ptr,
                    self._epochs.data_ptr(),
                    self._status.ptr,
                    self._base,
                    tensors,
                    len(outs),
                    self._send + (c % SEND_SLOTS) * area,
                    self._recv,
                    v0,
                    n,
                    self._cap,
                    self._timeout_ns,
                    *self._debug_delay,
                    torch.cuda.current_stream().cuda_stream,
                )

            if not nets or len(bounds) == 1:
                for c in range(len(bounds)):
                    level1(c)
                    if nets:
                        level2(c)
            else:
                self._overlap(len(bounds), level1, level2)

    def _overlap(
        self,
        count: int,
        first: Callable[[int], None],
        second: Callable[[int], None],
    ) -> None:
        # Level 1 of part c + 1 runs while level 2 of part c is on the network.
        # Level 1 of part c + 2 writes the send area of part c, so it waits for
        # level 2 of part c. The table stays alive until the main stream has
        # waited for the last level 2.
        main = torch.cuda.current_stream(self._index)
        side = self._side
        done: list[torch.cuda.Event] = []
        for c in range(count):
            if c >= SEND_SLOTS:
                main.wait_event(done[c - SEND_SLOTS])
            first(c)
            ready = torch.cuda.Event()
            ready.record(main)
            side.wait_event(ready)
            with torch.cuda.stream(side):
                second(c)
            finished = torch.cuda.Event()
            finished.record(side)
            done.append(finished)
        main.wait_event(done[-1])
