# mypy: allow-untyped-defs

import contextlib
import copy
import itertools
import math
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import timedelta

import torch
import torch.distributed as dist
from torch._C._distributed_c10d import (
    AllreduceCoalescedOptions,
    AllreduceOptions,
    BarrierOptions,
    BroadcastOptions,
    FakeWork,
    GatherOptions,
    ReduceOptions,
    ReduceScatterOptions,
    ScatterOptions,
)
from torch.distributed._backends.fake import (
    _ALLGATHER_OPTS,
    _ALLREDUCE_COALESCED_OPTS,
    _ALLREDUCE_OPTS,
    _ALLTOALL_OPTS,
    _BARRIER_OPTS,
    _BROADCAST_OPTS,
    _check_all_to_all_single_args,
    _check_allgather_coalesced_args,
    _check_alltoall_args,
    _check_gather_args,
    _check_scatter_args,
    _flat_view,
    _GATHER_OPTS,
    _invalid_argument,
    _keep_base_overloads,
    _REDUCE_OPTS,
    _REDUCE_SCATTER_OPTS,
    _SCATTER_OPTS,
    _weighted_reduction,
)
from torch.distributed.distributed_c10d import GroupName


__all__ = ["HybridFakeProcessGroup", "init_hybrid_fake_process_group"]

_BACKEND_NAME = "hybrid_fake"
_DONOR_POLICIES = ("round_robin", "first")
# Up to _COPY_MAX_ROWS rows of at least _COPY_ROW_BYTES each are moved with one
# copy per row, which runs at memcpy bandwidth; CUDA index_select copies few
# large rows slowly. Smaller or more rows go in one batched kernel
# (index_select or _foreach_copy_), which beats one copy per row there. The
# thresholds are tuned for CUDA; on CPU either choice is fast.
_COPY_ROW_BYTES = 1 << 20
_COPY_MAX_ROWS = 16
# Units per pass of _gather_tiled, which holds three index buffers this long.
_GATHER_CHUNK = 1 << 22
# A pass of _gather_tiled into views of the output also holds its gathered
# units, at most this many bytes of them (or one unit).
_GATHER_BYTES = 64 << 20
# _copy_and_gather fills the slots of an uneven all-to-all when the index work
# it saves beats its extra host time, both in units of index work (one unit
# gathered by _gather_tiled), fitted to A100 timings.
_FILL_SLOT_UNITS = 8000  # host time of _copy_and_gather per slot
_FILL_ODD_UNITS = 1_500_000  # host time of its gather of the odd slots
_FILL_NO_GATHER_UNITS = 1_000_000  # host time it saves with no odd slots


def _retarget(opts, cls, **fields):
    # A copy of `opts` for the inner backend with some fields replaced.
    new = cls()
    new.timeout = opts.timeout
    new.asyncOp = opts.asyncOp
    for name, value in fields.items():
        setattr(new, name, value)
    return new


def _offsets(sizes):
    return [0, *itertools.accumulate(sizes)][:-1]


def _copy_rows(dsts, srcs) -> None:
    # Copy each src into its dst, by the rule above _COPY_ROW_BYTES.
    if len(dsts) <= _COPY_MAX_ROWS and all(
        s.numel() * s.element_size() >= _COPY_ROW_BYTES for s in srcs
    ):
        for dst, src in zip(dsts, srcs):
            dst.copy_(src)
    else:
        torch._foreach_copy_(dsts, srcs)


def _tile_prefixes(pending) -> None:
    # For each (dst, n) in pending, fill the 1-D dst by repeating its first n
    # elements, doubling the filled prefix in each batched round.
    while pending:
        dsts, srcs, rest = [], [], []
        for dst, have in pending:
            m = min(have, dst.numel() - have)
            dsts.append(dst.narrow(0, have, m))
            srcs.append(dst.narrow(0, 0, m))
            if have + m < dst.numel():
                rest.append((dst, have + m))
        _copy_rows(dsts, srcs)
        pending = rest


def _copy_or_tile(pairs) -> None:
    # Fill each 1-D dst from its src, tiling or truncating src to dst's size,
    # or zeroing dst when src is empty: copy all first tiles in one batch, then
    # double the filled prefixes until each dst is full.
    heads, srcs, pending, empty = [], [], [], []
    for dst, src in pairs:
        n, s = dst.numel(), src.numel()
        if n and not s:
            empty.append(dst)
        elif n:
            heads.append(dst if s >= n else dst.narrow(0, 0, s))
            srcs.append(src if s <= n else src.narrow(0, 0, n))
            if s < n:
                pending.append((dst, s))
    if heads:
        _copy_rows(heads, srcs)
    _tile_prefixes(pending)
    if empty:
        # Through byte views: CUDA has no float8 kernel for _foreach_zero_.
        torch._foreach_zero_([t.view(torch.uint8) for t in empty])


def _upload(values: list[int], dt: torch.dtype, device: torch.device) -> torch.Tensor:
    host = torch.tensor(values, dtype=dt, pin_memory=device.type == "cuda")
    return host.to(device, non_blocking=True)


def _pass_units(unit_bytes: int) -> int:
    # Units per pass of _gather_tiled into views of the output.
    return max(1, min(_GATHER_CHUNK, _GATHER_BYTES // unit_bytes))


def _gather_tiled(
    out_units: torch.Tensor,
    src_units: torch.Tensor,
    out_counts: torch.Tensor,
    src_counts: torch.Tensor,
    donor: torch.Tensor,
    any_empty: bool,
    slots: list[torch.Tensor] | None = None,
) -> None:
    # Fill unit i of slot v (out_counts[v] units) with unit i % n of the n-unit
    # segment of src_units sent by donor[v] (n is src_counts[donor[v]]), tiling
    # or truncating the segment to the slot. Slots of an empty segment are
    # zeroed; any_empty must be set if there is one. The slots cover out_units
    # in order, or are the given views of out_units. The counts are device
    # tensors of the index dtype, so nothing here waits for the device.
    dt = out_counts.dtype
    slot_end = out_counts.cumsum(0, dtype=dt)
    slot_start = slot_end - out_counts
    seg_off = src_counts.cumsum(0, dtype=dt).sub_(src_counts).index_select(0, donor)
    seg_len = src_counts.index_select(0, donor)
    dead = None
    if any_empty:
        dead = seg_len == 0
        seg_off.masked_fill_(dead, 0)
        seg_len.clamp_(min=1)
    sizes = [s.size(0) for s in slots or ()]
    if slots is None:
        total = out_units.size(0)
        c = min(_GATHER_CHUNK, total)
    else:
        total = sum(sizes)
        c = min(total, _pass_units(out_units.size(1) * out_units.element_size()))
    bufs = torch.empty(3, c, dtype=dt, device=out_units.device)
    v = done = 0
    for c0 in range(0, total, c):
        n = min(c, total - c0)
        idx, slot, tmp = bufs[:, :n]
        torch.arange(c0, c0 + n, out=idx)
        torch.searchsorted(
            slot_end, idx, right=True, out_int32=dt == torch.int32, out=slot
        )
        torch.index_select(slot_start, 0, slot, out=tmp)
        idx.sub_(tmp)
        torch.index_select(seg_len, 0, slot, out=tmp)
        idx.remainder_(tmp)
        torch.index_select(seg_off, 0, slot, out=tmp)
        idx.add_(tmp)
        if slots is None:
            got = out_units.narrow(0, c0, n)
            torch.index_select(src_units, 0, idx, out=got)
        else:
            got = src_units.index_select(0, idx)
        if dead is not None:
            mask = tmp.view(torch.bool)[:n]
            torch.index_select(dead, 0, slot, out=mask)
            # Through a byte view: masked_fill_ has no float8 kernels.
            got.view(torch.uint8).masked_fill_(mask.unsqueeze(1), 0)
        if slots is None:
            continue
        # The pass covers the rest of slot v from unit `done` on, then whole
        # slots, then maybe a head of the last one.
        dsts, lens = [], []
        while n:
            m = min(n, sizes[v] - done)
            dsts.append(slots[v] if m == sizes[v] else slots[v].narrow(0, done, m))
            lens.append(m)
            n -= m
            done += m
            if done == sizes[v]:
                v, done = v + 1, 0
        _copy_rows(dsts, got.split(lens))
        # Freed before the next pass allocates its own.
        del got


def _slot_kinds(
    out_counts: list[int], seg_counts: list[int]
) -> tuple[list[int], list[int], list[int]]:
    # The nonempty slots as long as their donor segment, those of an empty
    # segment, and the others, given each slot's donor segment length.
    same, empty, odd = [], [], []
    for v, (n, s) in enumerate(zip(out_counts, seg_counts)):
        if n:
            (same if n == s else odd if s else empty).append(v)
    return same, empty, odd


def _copy_and_gather_plan(
    out_counts: list[int], src_counts: list[int], donor: list[int], unit_bytes: int
) -> tuple[list[int], list[int], list[int]] | None:
    # The _slot_kinds for _copy_and_gather if, by the rule above, it fills the
    # slots faster than _gather_tiled over all of them; else None.
    kinds = _slot_kinds(out_counts, [src_counts[k] for k in donor])
    same, empty, odd = kinds
    saved = sum(out_counts[v] for v in same + empty)
    if 0 in src_counts:
        # _gather_tiled masks every unit, a quarter of its indexing.
        saved += sum(out_counts) // 4
    odd_units = sum(out_counts[v] for v in odd)
    # An odd unit is copied again, a byte costing 1/50 of a unit's indexing.
    cost = _FILL_SLOT_UNITS * len(out_counts) + odd_units * unit_bytes // 50
    cost += _FILL_ODD_UNITS if odd else -_FILL_NO_GATHER_UNITS
    return kinds if saved > cost else None


def _copy_and_gather(
    out_units: torch.Tensor,
    src_units: torch.Tensor,
    out_counts: list[int],
    src_counts: list[int],
    donor: list[int],
    dt: torch.dtype,
    kinds: tuple[list[int], list[int], list[int]],
) -> None:
    # The fill of _gather_tiled from host counts and the _slot_kinds of the
    # slots: slots as long as their donor segment are copied and slots of an
    # empty segment zeroed, so only the others take an index per unit.
    same, empty, odd = kinds
    dsts = out_units.split(out_counts)
    if same:
        srcs = src_units.split(src_counts)
        _copy_rows([dsts[v] for v in same], [srcs[donor[v]] for v in same])
    if empty:
        # Through byte views: CUDA has no float8 kernel for _foreach_zero_.
        torch._foreach_zero_([dsts[v].view(torch.uint8) for v in empty])
    if not odd:
        return
    k = len(odd)
    values = [out_counts[v] for v in odd] + src_counts + [donor[v] for v in odd]
    meta = _upload(values, dt, out_units.device)
    counts, segs, donors = meta.split([k, len(src_counts), k])
    slots = [dsts[v] for v in odd]
    _gather_tiled(out_units, src_units, counts, segs, donors, False, slots)


@dataclass
class _CoalescingState:
    # Inner backends that were put in coalescing mode, by device type.
    started: dict = field(default_factory=dict)
    # Works of inner backends that do not coalesce, issued eagerly.
    works: list = field(default_factory=list)
    posts: list = field(default_factory=list)
    temps: list = field(default_factory=list)
    results: list = field(default_factory=list)


class _DeferredWork(dist.Work):
    """
    Work for a collective whose output needs a local step after the inner
    collective finishes. The step runs once, at ``wait()`` on the waiting
    stream, or when the future completes on the future's stream. A later
    ``wait()`` orders its stream after the step.
    """

    def __init__(self, works, post, temps, result) -> None:
        super().__init__()
        self._works = works
        self._post = post
        self._temps = temps
        self._result = result
        self._lock = threading.Lock()
        # Recorded after a post-step that wrote CUDA outputs.
        self._done = None

    def _finish(self) -> None:
        # Callers on other threads (future callbacks, is_completed()) must
        # return only after the post-step has written the output.
        with self._lock:
            post, self._post = self._post, None
            if post is not None:
                post()
                device = next((t.device for t in self._result if t.is_cuda), None)
                if device is not None:
                    self._done = torch.cuda.Event()
                    self._done.record(torch.cuda.current_stream(device))
            elif self._done is not None:
                torch.cuda.current_stream(self._done.device).wait_event(self._done)
            # The temps were allocated on the issuing stream and are read by
            # the post-step on the waiting stream. Making the issuing stream
            # wait here would stall it behind work queued on the waiting
            # stream (e.g. the next prefetched all-gather behind compute), so
            # record instead.
            for t in self._temps:
                if t.is_cuda:
                    t.record_stream(torch.cuda.current_stream(t.device))
            self._temps = []

    def wait(self, timeout=timedelta(0)) -> bool:
        for work in self._works:
            work.wait(timeout)
        self._finish()
        return True

    def is_completed(self) -> bool:
        if not all(work.is_completed() for work in self._works):
            return False
        self._finish()
        return True

    def result(self):
        return self._result

    def get_future(self):
        futures = [work.get_future() for work in self._works]
        fut = futures[0] if len(futures) == 1 else torch.futures.collect_all(futures)

        def finish(_):
            self._finish()
            return self._result

        return fut.then(finish)


class _CoalescedWork(_DeferredWork):
    """
    Work for a coalescing window: the works of the inner backends that
    coalesced it, then those issued eagerly by the others.
    """

    def __init__(self, coalesced, eager, post, temps, result) -> None:
        super().__init__(coalesced + eager, post, temps, result)
        self._coalesced = coalesced

    def get_future(self):
        devices = list({t.device for t in self._result if t.is_cuda})
        fut = torch.futures.Future(devices=devices)
        futures = [work.get_future() for work in self._works]

        def complete(_):
            # This may run inline on the caller's thread. A side stream keeps
            # the caller's stream from waiting for the collective, as with a
            # real backend's future.
            if devices:
                side = torch.cuda.stream(torch.cuda.Stream(devices[0]))
            else:
                side = contextlib.nullcontext()
            with side:
                try:
                    # Legacy NCCL completes a coalesced work's future at once,
                    # without CUDA events; wait() orders the current stream
                    # after it. An eager work's completed future orders it,
                    # while its wait() could deadlock in the backend's
                    # callback thread.
                    for work in self._coalesced:
                        work.wait()
                    for f in futures:
                        f.wait()
                    self._finish()
                except Exception as e:
                    fut.set_exception(e)
                    return
                # The post-step may have written the outputs on this side stream.
                for t in self._result:
                    if t.is_cuda:
                        t.record_stream(torch.cuda.current_stream(t.device))
                fut.set_result(self._result)

        torch.futures.collect_all(futures).add_done_callback(complete)
        return fut


class _AnySourceWork(dist.Work):
    """An inner ``recv_anysource`` work whose source is a rank of the hybrid group."""

    def __init__(self, work, real) -> None:
        super().__init__()
        self._work = work
        self._real = real

    def wait(self, timeout=timedelta(0)) -> bool:
        return self._work.wait(timeout)

    def is_completed(self) -> bool:
        return self._work.is_completed()

    def result(self):
        return self._work.result()

    def get_future(self):
        return self._work.get_future()

    def source_rank(self) -> int:
        return self._real[self._work._source_rank()]


class HybridFakeProcessGroup(dist.BackendBase):
    """
    A fake process group in which a subset of the virtual ranks run as real
    processes and communicate for real, while the remaining ranks are
    simulated.

    NOTE [HybridFakeProcessGroup donor semantics]
    ``Options.real_ranks`` lists the global ranks that have a real process.
    Within a group, every other rank is assigned a donor among the group's
    real ranks, and is modeled as holding exactly its donor's data. Every
    collective then has a well-defined result, which the real ranks compute
    with one collective among themselves: reductions weight each real rank by
    the number of ranks it stands for, gathers fill a simulated rank's slot
    from its donor's slot, and broadcasts from a simulated root come from its
    donor. With one real rank in a group this is FakeProcessGroup's
    ``simulate_uniform_ranks``; with every rank real it is the real backend.

    Exchanges with a simulated rank that has no donor counterpart are
    no-ops: send/recv with a simulated peer, scatter from or gather/reduce to a
    simulated root. A receive buffer is left unchanged in those cases.

    The inner real backends (NCCL for CUDA tensors, Gloo for CPU tensors) span
    the group's real ranks. Communication cost is that of a collective over
    the real ranks, not over the virtual world. Bind the group to the devices
    of the backend it replaces by naming them in the backend string
    (``"cuda:hybrid_fake"`` in place of ``"nccl"``): per bound device it
    wraps the same kind of real backend the job would use, object collectives
    and barrier take the same device, and no inner backend is created for an
    unbound device. Each bound device's inner backend is created with the
    group when the group has more than one real rank, as constructing it
    (Gloo, and nccl2's communicator) rendezvouses every real rank of the
    group. Set the current CUDA device before creating a cuda-bound group.
    """

    class Options(dist.BackendBase.Options):
        """
        Options for HybridFakeProcessGroup.

        ``real_ranks``: sorted global ranks that run a real process.
        ``donor_policy``: ``"round_robin"`` (the default) spreads the
        simulated ranks of a group evenly over its real ranks; ``"first"``
        maps them all to the group's first real rank.

        A field left ``None`` is inherited from the parent group in
        ``split()``, or from the default group by a new group.
        """

        __slots__ = ("real_ranks", "donor_policy")

        def __init__(self) -> None:
            super().__init__(_BACKEND_NAME)
            self.real_ranks = None
            self.donor_policy = None

    _options: "HybridFakeProcessGroup.Options"
    # The bound device types; None if unknown.
    _device_types: tuple[str, ...] | None
    _members: list[int]
    _store: dist.Store
    _timeout: timedelta
    _group_name: str
    _group_desc: str
    _real: list[int]
    _inner_rank: dict[int, int]
    _real_process_ranks: list[int]
    _donor: list[int]
    _fakes: list[int]
    _donor_inner: list[int]
    _weight: int
    _inners: dict[str, dist.BackendBase]
    # Each index with, until its upload is seen complete, the event recorded
    # after it on _upload_streams.
    _index_cache: dict[
        tuple[str, torch.device], tuple[torch.Tensor, torch.cuda.Event | None]
    ]
    _upload_streams: dict[torch.device, torch.cuda.Stream]
    _coalescing: "_CoalescingState | None"

    def __init__(self, *args, **kwargs) -> None:
        raise TypeError(
            "HybridFakeProcessGroup cannot be constructed directly. Use "
            "init_hybrid_fake_process_group(), or init_process_group() with "
            "backend='cuda:hybrid_fake' (one entry per bound device), "
            "pg_options with real_ranks, and an explicit store that spans the "
            "real processes."
        )

    @staticmethod
    def _create_internal(
        rank: int,
        members: list[int],
        options: "HybridFakeProcessGroup.Options",
        device_types: tuple[str, ...] | None,
        store,
        timeout: timedelta,
        group_name: str,
        group_desc: str = "",
    ) -> "HybridFakeProcessGroup":
        real_ranks = options.real_ranks
        if not real_ranks:
            raise ValueError("HybridFakeProcessGroup: Options.real_ranks is empty")
        if list(real_ranks) != sorted(set(real_ranks)):
            raise ValueError(
                "HybridFakeProcessGroup: Options.real_ranks must be sorted and "
                f"unique, got {list(real_ranks)}"
            )
        policy = options.donor_policy or "round_robin"
        if policy not in _DONOR_POLICIES:
            raise ValueError(
                "HybridFakeProcessGroup: donor_policy must be one of "
                f"{_DONOR_POLICIES}, got {policy!r}"
            )
        size = len(members)
        if rank < 0 or rank >= size:
            raise RuntimeError(
                f"Cannot init process group where rank ({rank}) >= world_size ({size})"
            )
        real_set = set(real_ranks)
        if members[rank] not in real_set:
            raise ValueError(
                f"HybridFakeProcessGroup: global rank {members[rank]} runs a "
                f"process but is not in real_ranks {list(real_ranks)}"
            )

        pg = HybridFakeProcessGroup.__new__(HybridFakeProcessGroup)
        dist.BackendBase.__init__(pg, rank, size)
        pg._options = options
        pg._device_types = device_types
        pg._members = list(members)
        pg._store = store
        pg._timeout = timeout
        pg._group_name = group_name
        pg._group_desc = group_desc
        pg._real = [i for i, g in enumerate(members) if g in real_set]
        pg._inner_rank = {i: k for k, i in enumerate(pg._real)}
        pg._real_process_ranks = [real_ranks.index(members[i]) for i in pg._real]
        donor = list(range(size))
        fakes = [i for i in range(size) if i not in pg._inner_rank]
        for j, i in enumerate(fakes):
            donor[i] = (
                pg._real[j % len(pg._real)] if policy == "round_robin" else pg._real[0]
            )
        pg._donor = donor
        pg._fakes = fakes
        pg._donor_inner = [pg._inner_rank[d] for d in donor]
        pg._weight = donor.count(rank)
        pg._inners = {}
        pg._index_cache = {}
        pg._upload_streams = {}
        pg._coalescing = None
        if device_types is not None and len(pg._real) > 1:
            if "cpu" in device_types:
                pg._inners["cpu"] = pg._create_inner(torch.device("cpu"))
            if "cuda" in device_types:
                device = torch.device("cuda", torch.cuda.current_device())
                pg._inners["cuda"] = pg._create_inner(device)
                pg._cached_index("donor", pg._donor_inner, device)
                pg._cached_index("real", pg._real, device)
        return pg

    @property
    def options(self) -> "HybridFakeProcessGroup.Options":
        return self._options

    @property
    def supports_splitting(self) -> bool:
        return True

    @property
    def supports_coalescing(self) -> bool:
        return True

    def getBackendName(self) -> str:
        return _BACKEND_NAME

    def set_timeout(self, timeout) -> None:
        self._timeout = timeout
        for inner in self._inners.values():
            inner.set_timeout(timeout)

    def shutdown(self) -> None:
        for inner in self._inners.values():
            inner.shutdown()

    def abort(self) -> None:
        for inner in self._inners.values():
            inner.abort()

    def split(self, store, ranks, opts) -> "HybridFakeProcessGroup | None":
        if self.rank() not in ranks:
            return None
        if isinstance(opts, HybridFakeProcessGroup.Options):
            child_opts = _inherit_options(opts, self._options)
        elif type(opts) is dist.BackendBase.Options and opts.backend == _BACKEND_NAME:
            child_opts = copy.copy(self._options)
            child_opts._timeout = opts._timeout
            child_opts.global_ranks_in_group = opts.global_ranks_in_group
            child_opts.group_name = opts.group_name
            child_opts.group_desc = opts.group_desc
            child_opts.enable_reconfigure = opts.enable_reconfigure
        else:
            raise RuntimeError("opts not a HybridFakeProcessGroup::Options.")
        return HybridFakeProcessGroup._create_internal(
            ranks.index(self.rank()),
            [self._members[r] for r in ranks],
            child_opts,
            self._device_types,
            store,
            opts._timeout,
            opts.group_name,
            opts.group_desc,
        )

    # -- Inner real backends --

    def _inner_for(self, tensor: torch.Tensor):
        if len(self._real) == 1:
            return None
        device_type = tensor.device.type
        inner = self._inners.get(device_type)
        if inner is None:
            inner = self._create_inner(tensor.device)
            self._inners[device_type] = inner
        if (
            self._coalescing is not None
            and inner.supports_coalescing
            and device_type not in self._coalescing.started
        ):
            inner._start_coalescing()
            self._coalescing.started[device_type] = inner
        return inner

    def _create_inner(self, device: torch.device):
        device_type = device.type
        bound = self._device_types
        if bound is not None and device_type not in bound:
            raise RuntimeError(
                f"HybridFakeProcessGroup: group is bound to {list(bound)}, "
                f"not {device_type}"
            )
        store = dist.PrefixStore(f"{_BACKEND_NAME}_real/{device_type}/", self._store)
        rank = self._inner_rank[self.rank()]
        size = len(self._real)
        name = GroupName(f"{self._group_name}:{_BACKEND_NAME}")
        if device_type == "cuda":
            nccl_opts = dist.ProcessGroupNCCL.Options()
            nccl_opts.is_high_priority_stream = False
            nccl_opts._timeout = self._timeout
            nccl_opts.global_ranks_in_group = self._real_process_ranks
            nccl_opts.group_name = name
            nccl_opts.group_desc = self._group_desc
            # Wrap whichever implementation "nccl" resolves to.
            dist.Backend._ensure_backend_registered(dist.Backend.NCCL)
            plugin = dist.Backend._plugins.get("NCCL")
            c10d = dist.distributed_c10d
            if plugin and plugin.creator_fn is c10d._create_nccl_process_group:
                # Legacy NCCL creates a communicator per tensor device.
                inner = dist.ProcessGroupNCCL(store, rank, size, nccl_opts)
            else:
                # nccl2 binds one device, by default the one its global rank
                # maps to rather than the caller's.
                inner = c10d.ProcessGroupNCCL2(store, rank, size, nccl_opts, device)
        elif device_type == "cpu":
            inner = dist.ProcessGroupGloo(store, rank, size, timeout=self._timeout)
            inner.options.global_ranks_in_group = self._real_process_ranks
            inner.options.group_name = name
        else:
            raise RuntimeError(
                f"HybridFakeProcessGroup: no real backend for device type {device_type}"
            )
        # c10d labels only backends registered with a group. The description
        # labels legacy NCCL's profiler events and flight-recorder entries;
        # nccl2 takes it from its options. c10d's flight-recorder hook records
        # this group's collectives over all its ranks; legacy NCCL also records
        # them itself, over the real ranks.
        inner._set_group_desc(self._group_desc)
        return inner

    def _cached_index(self, name: str, values, device: torch.device) -> torch.Tensor:
        key = (name, device)
        cached = self._index_cache.get(key)
        if cached is None:
            host = torch.tensor(
                values, dtype=torch.long, pin_memory=device.type == "cuda"
            )
            if device.type != "cuda":
                cached = (host, None)
            else:
                # Upload on a side stream: the stream current at first use may
                # not be the one a later post-step runs on.
                side = self._upload_streams.get(device)
                if side is None:
                    side = self._upload_streams[device] = torch.cuda.Stream(device)
                with torch.cuda.stream(side):
                    index = host.to(device, non_blocking=True)
                event = torch.cuda.Event()
                event.record(side)
                cached = (index, event)
            self._index_cache[key] = cached
        index, event = cached
        if event is not None:
            if event.query():
                self._index_cache[key] = (index, None)
            else:
                torch.cuda.current_stream(device).wait_event(event)
        return index

    def _issue(self, inner, works, post=None, temps=(), result=()):
        # With no inner backend the collective is local: run it now.
        if inner is None:
            if post is not None:
                post()
            return FakeWork(list(result))
        # A backend that completed a blocking collective on the current
        # stream returns no work (NCCL with asyncOp=False).
        works = [w for w in works if w is not None]
        if self._coalescing is not None:
            if not inner.supports_coalescing:
                self._coalescing.works.extend(works)
            if post is not None:
                self._coalescing.posts.append(post)
            self._coalescing.temps.extend(temps)
            self._coalescing.results.extend(result)
            return FakeWork(list(result))
        if not works:
            if post is not None:
                post()
            return FakeWork(list(result))
        if post is None and len(works) == 1:
            return works[0]
        return _DeferredWork(works, post, list(temps), list(result))

    def start_coalescing(self) -> None:
        self._coalescing = _CoalescingState()

    def end_coalescing(self):
        state, self._coalescing = self._coalescing, None
        if state is None:
            raise RuntimeError("HybridFakeProcessGroup: end_coalescing without start")
        coalesced = [inner._end_coalescing() for inner in state.started.values()]
        coalesced = [w for w in coalesced if w is not None]
        posts = state.posts
        if not coalesced and not state.works:
            for post in posts:
                post()
            return FakeWork()

        def post_all():
            for post in posts:
                post()

        return _CoalescedWork(
            coalesced, state.works, post_all, state.temps, state.results
        )

    # -- Reductions --

    def _prescale(self, tensor: torch.Tensor, reduce_op):
        # Turn this rank's contribution into the combined contribution of the
        # ranks it stands for, and return the op that combines those across
        # the real ranks.
        op = reduce_op.op
        if len(self._real) == 1:
            _weighted_reduction(tensor, reduce_op, self.size())
            return reduce_op
        if op == dist.ReduceOp.AVG:
            if not (tensor.is_floating_point() or tensor.is_complex()):
                raise RuntimeError(
                    "HybridFakeProcessGroup: AVG requires a floating point or "
                    f"complex tensor, got {tensor.dtype}."
                )
            tensor.mul_(self._weight / self.size())
            return dist.ReduceOp.SUM
        if self._weight != 1 or op == dist.ReduceOp.PREMUL_SUM:
            _weighted_reduction(tensor, reduce_op, self._weight)
        if op in (dist.ReduceOp.SUM, dist.ReduceOp.PREMUL_SUM):
            return dist.ReduceOp.SUM
        return reduce_op

    def _prescale_all(self, tensors, reduce_op):
        inner_op = reduce_op
        with torch._C._AutoDispatchBelowADInplaceOrView():
            for t in tensors:
                inner_op = self._prescale(t, reduce_op)
        return inner_op

    def _prescaled(self, tensors, reduce_op):
        # Copies of `tensors` carrying this rank's weighted contribution, for
        # collectives that must leave their inputs untouched.
        if self._weight == 1 and reduce_op.op not in (
            dist.ReduceOp.AVG,
            dist.ReduceOp.PREMUL_SUM,
        ):
            return list(tensors), reduce_op
        inner_op = reduce_op
        out = []
        with torch._C._AutoDispatchBelowADInplaceOrView():
            for t in tensors:
                t = t.clone()
                inner_op = self._prescale(t, reduce_op)
                out.append(t)
        return out, inner_op

    def _check_root(self, op: str, root: int) -> None:
        if root < 0 or root >= self.size():
            raise _invalid_argument(self, op, f"invalid root rank: {root}")

    def _allreduce(self, method, opts_cls, tensors, opts):
        inner = self._inner_for(tensors[0])
        inner_op = self._prescale_all(tensors, opts.reduceOp)
        if inner is None:
            return self._issue(None, [], result=tensors)
        inner_opts = _retarget(opts, opts_cls, reduceOp=inner_op)
        return self._issue(inner, [getattr(inner, method)(tensors, inner_opts)])

    @_keep_base_overloads(1)
    def allreduce(self, tensors, opts=_ALLREDUCE_OPTS):
        return self._allreduce("allreduce", AllreduceOptions, tensors, opts)

    def allreduce_coalesced(self, tensors, opts=_ALLREDUCE_COALESCED_OPTS):
        return self._allreduce(
            "allreduce_coalesced", AllreduceCoalescedOptions, tensors, opts
        )

    def allreduce_sparse(self, tensors, opts=_ALLREDUCE_OPTS):
        if len(self._real) > 1:
            raise NotImplementedError(
                "HybridFakeProcessGroup: allreduce_sparse with more than one "
                "real rank in the group"
            )
        if opts.reduceOp == dist.ReduceOp.PRODUCT:
            raise RuntimeError(
                "HybridFakeProcessGroup: allreduce_sparse does not support PRODUCT."
            )
        with torch._C._AutoDispatchBelowADInplaceOrView():
            for t in tensors:
                _weighted_reduction(t, opts.reduceOp, self.size())
        return FakeWork(tensors)

    @_keep_base_overloads(1)
    def reduce(self, tensors, opts=_REDUCE_OPTS):
        root = opts.rootRank
        self._check_root("reduce", root)
        if root not in self._inner_rank:
            return FakeWork()
        if len(self._real) == 1:
            with torch._C._AutoDispatchBelowADInplaceOrView():
                for t in tensors:
                    _weighted_reduction(t, opts.reduceOp, self.size())
            return FakeWork(tensors)
        inner = self._inner_for(tensors[0])
        if self.rank() == root:
            inner_op = self._prescale_all(tensors, opts.reduceOp)
            send = list(tensors)
        else:
            send, inner_op = self._prescaled(tensors, opts.reduceOp)
        inner_opts = _retarget(
            opts,
            ReduceOptions,
            reduceOp=inner_op,
            rootRank=self._inner_rank[root],
            rootTensor=opts.rootTensor,
        )
        return self._issue(inner, [inner.reduce(send, inner_opts)], temps=send)

    @_keep_base_overloads(1)
    def broadcast(self, tensors, opts=_BROADCAST_OPTS):
        self._check_root("broadcast", opts.rootRank)
        inner = self._inner_for(tensors[0])
        if inner is None:
            return self._issue(None, [], result=tensors)
        inner_opts = _retarget(
            opts,
            BroadcastOptions,
            rootRank=self._donor_inner[opts.rootRank],
            rootTensor=opts.rootTensor,
        )
        return self._issue(inner, [inner.broadcast(tensors, inner_opts)])

    def barrier(self, opts=_BARRIER_OPTS):
        device = opts.device
        if device is None:
            bound = self._device_types
            device = torch.device("cpu" if not bound or "cpu" in bound else bound[0])
        if device.type == "cuda" and device.index is None:
            # dist.barrier passes the accelerator without an index; legacy NCCL
            # would then guess a device from the process index.
            device = torch.device("cuda", torch.cuda.current_device())
        inner = self._inner_for(torch.empty(0, device=device))
        if inner is None:
            return FakeWork()
        if not opts.device_ids and device.index is not None:
            opts = _retarget(
                opts, BarrierOptions, device=device, device_ids=[device.index]
            )
        return self._issue(inner, [inner.barrier(opts)])

    # -- Gathers --

    def _gather_slots(self, output, src) -> None:
        # Fill each of the group's equal slots in `output` from the row of
        # `src` (one row per real rank) received from that slot's donor.
        size = self.size()
        n = src.size(1)
        if output.is_contiguous():
            slots = output.view(size, n)
            # Unlike copy_, index_select rejects a src of another dtype or device.
            same = src.dtype == output.dtype and src.device == output.device
            if (
                same
                and size <= _COPY_MAX_ROWS
                and n * src.element_size() >= _COPY_ROW_BYTES
            ):
                for v, k in enumerate(self._donor_inner):
                    slots[v].copy_(src[k])
            else:
                donor = self._cached_index("donor", self._donor_inner, src.device)
                torch.index_select(src, 0, donor, out=slots)
            return
        for v, chunk in enumerate(output.chunk(size)):
            chunk.copy_(src[self._donor_inner[v]].view_as(chunk))

    def _gather_into(self, inner, output, input, opts):
        # Returns (works, post, temps) for gathering `input` into `output`.
        n = input.numel()
        if output.numel() != n * self.size():
            raise RuntimeError(
                "output tensor size must be equal to world_size times input tensor size"
            )
        input = input.contiguous()
        if inner is None:
            src = input.reshape(1, n)
            if src.untyped_storage().data_ptr() == output.untyped_storage().data_ptr():
                src = src.clone()
            works = []
        else:
            src = output.new_empty((len(self._real), n))
            works = [inner.all_gather_single(src.view(-1), input.view(-1), opts)]

        def post():
            with torch._C._AutoDispatchBelowADInplaceOrView():
                self._gather_slots(output, src)

        return works, post, [src]

    def all_gather_single(self, output, input, opts=_ALLGATHER_OPTS):
        inner = self._inner_for(input)
        works, post, temps = self._gather_into(inner, output, input, opts)
        return self._issue(inner, works, post, temps, [output])

    def all_gather_single_coalesced(self, outputs, inputs, opts=_ALLGATHER_OPTS):
        if len(outputs) != len(inputs):
            raise _invalid_argument(
                self,
                "allgather_into_tensor_coalesced",
                "requires input/output tensor lists to have the same length",
            )
        if not inputs:
            return FakeWork()
        inner = self._inner_for(inputs[0])
        if inner is None:
            for output, input in zip(outputs, inputs):
                self._gather_into(None, output, input, opts)[1]()
            return FakeWork(outputs)
        srcs = [
            o.new_empty((len(self._real), i.numel())) for o, i in zip(outputs, inputs)
        ]
        for output, input in zip(outputs, inputs):
            if output.numel() != input.numel() * self.size():
                raise RuntimeError(
                    "output tensor size must be equal to world_size times "
                    "input tensor size"
                )
        work = inner.all_gather_single_coalesced(
            [s.view(-1) for s in srcs], [i.contiguous().view(-1) for i in inputs], opts
        )

        def post():
            with torch._C._AutoDispatchBelowADInplaceOrView():
                for output, src in zip(outputs, srcs):
                    self._gather_slots(output, src)

        return self._issue(inner, [work], post, srcs, outputs)

    def _fill_fake_slots(self, slots) -> None:
        fakes = self._fakes
        _copy_rows([slots[v] for v in fakes], [slots[self._donor[v]] for v in fakes])

    @_keep_base_overloads(2, 1)
    def allgather(self, output_tensors, input_tensors, opts=_ALLGATHER_OPTS):
        outs = output_tensors[0]
        if len(outs) != self.size():
            raise _invalid_argument(
                self, "allgather", "output list size must equal the group size"
            )
        inner = self._inner_for(input_tensors[0])
        if inner is None:

            def post():
                with torch._C._AutoDispatchBelowAutograd():
                    for t in outs:
                        t.copy_(input_tensors[0])

            return self._issue(None, [], post, result=outs)
        work = inner.allgather([[outs[i] for i in self._real]], input_tensors, opts)

        def post():
            with torch._C._AutoDispatchBelowAutograd():
                self._fill_fake_slots(outs)

        return self._issue(inner, [work], post, result=outs)

    def allgather_coalesced(self, output_lists, input_list, opts=_ALLGATHER_OPTS):
        _check_allgather_coalesced_args(self, output_lists, input_list)
        result = [t for output_list in output_lists for t in output_list]
        inner = self._inner_for(input_list[0])
        if inner is None:

            def post():
                with torch._C._AutoDispatchBelowAutograd():
                    for output_list in output_lists:
                        for output, input in zip(output_list, input_list):
                            output.copy_(input)

            return self._issue(None, [], post, result=result)
        work = inner.allgather_coalesced(
            [output_lists[i] for i in self._real], input_list, opts
        )

        def post():
            fakes, d = self._fakes, self._donor
            with torch._C._AutoDispatchBelowAutograd():
                _copy_rows(
                    [t for v in fakes for t in output_lists[v]],
                    [t for v in fakes for t in output_lists[d[v]]],
                )

        return self._issue(inner, [work], post, result=result)

    @_keep_base_overloads(2, 1)
    def gather(self, output_tensors, input_tensors, opts=_GATHER_OPTS):
        root = opts.rootRank
        _check_gather_args(self, output_tensors, input_tensors, root)
        if root not in self._inner_rank:
            return FakeWork()
        inner = self._inner_for(input_tensors[0])
        if inner is None:
            outs = output_tensors[0]

            def post():
                for r, tensor in enumerate(outs):
                    guard = (
                        torch._C._AutoDispatchBelowAutograd()
                        if r == root
                        else torch._C._AutoDispatchBelowADInplaceOrView()
                    )
                    with guard:
                        tensor.copy_(input_tensors[0])

            return self._issue(None, [], post, result=outs)
        inner_opts = _retarget(opts, GatherOptions, rootRank=self._inner_rank[root])
        if self.rank() != root:
            return self._issue(inner, [inner.gather([], input_tensors, inner_opts)])
        outs = output_tensors[0]
        work = inner.gather([[outs[i] for i in self._real]], input_tensors, inner_opts)

        def post():
            with torch._C._AutoDispatchBelowADInplaceOrView():
                self._fill_fake_slots(outs)

        return self._issue(inner, [work], post, result=outs)

    @_keep_base_overloads(1, 2)
    def scatter(self, output_tensors, input_tensors, opts=_SCATTER_OPTS):
        root = opts.rootRank
        _check_scatter_args(self, output_tensors, input_tensors, root)
        if root not in self._inner_rank:
            return FakeWork()
        inner = self._inner_for(output_tensors[0])
        if inner is None:

            def post():
                with torch._C._AutoDispatchBelowAutograd():
                    output_tensors[0].copy_(input_tensors[0][self.rank()])

            return self._issue(None, [], post, result=output_tensors)
        inner_opts = _retarget(opts, ScatterOptions, rootRank=self._inner_rank[root])
        is_root = self.rank() == root
        inputs = [[input_tensors[0][i] for i in self._real]] if is_root else []
        return self._issue(inner, [inner.scatter(output_tensors, inputs, inner_opts)])

    # -- Reduce-scatters --

    def _pack_real_chunks(self, input, n):
        # The chunks of `input` addressed to the group's real ranks, one row each.
        if input.is_contiguous():
            rows = input.view(self.size(), n)
            if (
                len(self._real) <= _COPY_MAX_ROWS
                and n * input.element_size() >= _COPY_ROW_BYTES
            ):
                packed = input.new_empty((len(self._real), n))
                for k, i in enumerate(self._real):
                    packed[k].copy_(rows[i])
                return packed
            index = self._cached_index("real", self._real, input.device)
            return rows.index_select(0, index)
        chunks = input.chunk(self.size())
        return torch.stack([chunks[i].reshape(n) for i in self._real])

    def _reduce_scatter_local(self, output, input, reduce_op) -> None:
        if input.numel() != output.numel() * self.size():
            raise RuntimeError(
                "input tensor must be the same size as output size times world size"
            )
        with torch._C._AutoDispatchBelowADInplaceOrView():
            output.copy_(input.chunk(self.size())[self.rank()])
            _weighted_reduction(output, reduce_op, self.size())

    def _reduce_scatter_packed(self, output, input, reduce_op):
        n = output.numel()
        if input.numel() != n * self.size():
            raise RuntimeError(
                "input tensor must be the same size as output size times world size"
            )
        with torch._C._AutoDispatchBelowADInplaceOrView():
            packed = self._pack_real_chunks(input, n)
            inner_op = self._prescale(packed, reduce_op)
        # Gloo checks dim 0 of the input against the output's, so keep the
        # output's trailing shape.
        if output.dim() > 0:
            return packed.view(-1, *output.shape[1:]), inner_op
        return packed.view(-1), inner_op

    def reduce_scatter_single(
        self, outputTensor, inputTensor, opts=_REDUCE_SCATTER_OPTS
    ):
        inner = self._inner_for(inputTensor)
        if inner is None:
            self._reduce_scatter_local(outputTensor, inputTensor, opts.reduceOp)
            return FakeWork([outputTensor])
        packed, inner_op = self._reduce_scatter_packed(
            outputTensor, inputTensor, opts.reduceOp
        )
        inner_opts = _retarget(opts, ReduceScatterOptions, reduceOp=inner_op)
        work = inner.reduce_scatter_single(outputTensor, packed, inner_opts)
        return self._issue(inner, [work], temps=[packed])

    def reduce_scatter_single_coalesced(
        self, outputs, inputs, opts=_REDUCE_SCATTER_OPTS
    ):
        if len(outputs) != len(inputs):
            raise _invalid_argument(
                self,
                "reduce_scatter_tensor_coalesced",
                "requires input/output tensor lists to have the same length",
            )
        if not inputs:
            return FakeWork()
        inner = self._inner_for(inputs[0])
        if inner is None:
            for output, input in zip(outputs, inputs):
                self._reduce_scatter_local(output, input, opts.reduceOp)
            return FakeWork(outputs)
        packed = []
        inner_op = opts.reduceOp
        for output, input in zip(outputs, inputs):
            p, inner_op = self._reduce_scatter_packed(output, input, opts.reduceOp)
            packed.append(p)
        inner_opts = _retarget(opts, ReduceScatterOptions, reduceOp=inner_op)
        work = inner.reduce_scatter_single_coalesced(outputs, packed, inner_opts)
        return self._issue(inner, [work], temps=packed)

    @_keep_base_overloads(1, 2)
    def reduce_scatter(self, output_tensors, input_tensors, opts=_REDUCE_SCATTER_OPTS):
        op = "reduce_scatter"
        if len(output_tensors) != len(input_tensors):
            raise _invalid_argument(
                self, op, "requires input/output tensor lists to have the same length"
            )
        for inputs in input_tensors:
            if len(inputs) != self.size():
                raise _invalid_argument(
                    self, op, "invalid input tensor list size, must be world size"
                )
        inner = self._inner_for(output_tensors[0])
        if inner is None:
            with torch._C._AutoDispatchBelowADInplaceOrView():
                for output, inputs in zip(output_tensors, input_tensors):
                    output.copy_(inputs[self.rank()])
                    _weighted_reduction(output, opts.reduceOp, self.size())
            return FakeWork(output_tensors)
        packed = []
        inner_op = opts.reduceOp
        for inputs in input_tensors:
            p, inner_op = self._prescaled(
                [inputs[i] for i in self._real], opts.reduceOp
            )
            packed.append(p)
        inner_opts = _retarget(opts, ReduceScatterOptions, reduceOp=inner_op)
        work = inner.reduce_scatter(output_tensors, packed, inner_opts)
        return self._issue(inner, [work], temps=[t for p in packed for t in p])

    # -- All-to-alls --

    def _fill_from_segments(self, output, out_rows, src, src_rows):
        # Fill slot v of `output` (out_rows[v] rows) from the segment of `src`
        # received from v's donor, tiling or truncating it to the slot's size.
        # Rows of a slot whose donor segment is empty are zeroed. Nothing here
        # reads device memory on the host, so the fill never waits for the GPU.
        if output.numel() == 0:
            return
        flat_out = _flat_view(output)
        flat_src = _flat_view(src)
        out_row, src_row = output.shape[1:].numel(), src.shape[1:].numel()
        out_sizes = [r * out_row for r in out_rows]
        src_sizes = [r * src_row for r in src_rows]
        if len(set(out_sizes + src_sizes)) == 1:
            out2d = flat_out.view(self.size(), -1)
            src2d = flat_src.view(len(src_sizes), -1)
            # Unlike copy_, index_select rejects a src of another dtype or device.
            if (
                src.dtype == output.dtype
                and src.device == output.device
                and self.size() <= _COPY_MAX_ROWS
                and out_sizes[0] * src.element_size() >= _COPY_ROW_BYTES
            ):
                for v, k in enumerate(self._donor_inner):
                    out2d[v].copy_(src2d[k])
            else:
                donor = self._cached_index("donor", self._donor_inner, output.device)
                torch.index_select(src2d, 0, donor, out=out2d)
            return
        if flat_src.numel() == 0:
            flat_out.zero_()
            return
        flat_src = flat_src.to(output.device, output.dtype)
        unit = math.gcd(*out_sizes, *src_sizes)
        most = max(flat_out.numel(), flat_src.numel()) // unit
        dt = torch.int32 if most < 1 << 31 else torch.long
        out_units, src_units = flat_out.view(-1, unit), flat_src.view(-1, unit)
        out_counts = [n // unit for n in out_sizes]
        src_counts = [n // unit for n in src_sizes]
        donor = self._donor_inner
        unit_bytes = unit * output.element_size()
        kinds = _copy_and_gather_plan(out_counts, src_counts, donor, unit_bytes)
        if kinds is not None:
            _copy_and_gather(
                out_units, src_units, out_counts, src_counts, donor, dt, kinds
            )
            return
        counts = _upload(out_counts + src_counts, dt, output.device)
        out_n, src_n = counts.split([len(out_counts), len(src_counts)])
        donor = self._cached_index("donor", self._donor_inner, output.device)
        _gather_tiled(out_units, src_units, out_n, src_n, donor, not all(src_sizes))

    def all_to_all_single(
        self,
        output_tensor,
        input_tensor,
        output_split_sizes,
        input_split_sizes,
        opts=_ALLTOALL_OPTS,
    ):
        _check_all_to_all_single_args(
            self, output_tensor, input_tensor, output_split_sizes, input_split_sizes
        )
        size = self.size()
        in_rows = list(input_split_sizes) or [input_tensor.size(0) // size] * size
        out_rows = list(output_split_sizes) or [output_tensor.size(0) // size] * size
        in_offsets = _offsets(in_rows)
        inner = self._inner_for(input_tensor)
        if inner is None:
            r = self.rank()
            src = input_tensor.narrow(0, in_offsets[r], in_rows[r])
            if (
                src.untyped_storage().data_ptr()
                == output_tensor.untyped_storage().data_ptr()
            ):
                src = src.clone()
            src_rows = [in_rows[r]]
            works = []
            temps = [src]
        else:
            send_rows = [in_rows[i] for i in self._real]
            src_rows = [out_rows[i] for i in self._real]
            send = torch.cat(
                [input_tensor.narrow(0, in_offsets[i], in_rows[i]) for i in self._real]
            )
            src = output_tensor.new_empty((sum(src_rows), *output_tensor.shape[1:]))
            works = [inner.all_to_all_single(src, send, src_rows, send_rows, opts)]
            temps = [src, send]

        def post():
            with torch._C._AutoDispatchBelowADInplaceOrView():
                self._fill_from_segments(output_tensor, out_rows, src, src_rows)

        return self._issue(inner, works, post, temps, [output_tensor])

    def alltoall(self, output_tensor, input_tensor, opts=_ALLTOALL_OPTS):
        _check_alltoall_args(self, output_tensor, input_tensor)
        op = "alltoall"
        for output in output_tensor:
            if not output.is_contiguous():
                raise _invalid_argument(self, op, "output tensor must be contiguous")
        inner = self._inner_for(input_tensor[0])
        if inner is None:
            mine = input_tensor[self.rank()]
            if not mine.is_contiguous():
                raise _invalid_argument(self, op, "input tensor must be contiguous")

            def post():
                with torch._C._AutoDispatchBelowADInplaceOrView():
                    _copy_or_tile(
                        (_flat_view(o), _flat_view(mine)) for o in output_tensor
                    )

            return self._issue(None, [], post, result=output_tensor)
        work = inner.alltoall(
            [output_tensor[i] for i in self._real],
            [input_tensor[i] for i in self._real],
            opts,
        )

        def post():
            with torch._C._AutoDispatchBelowADInplaceOrView():
                d = self._donor
                _copy_or_tile(
                    (_flat_view(output_tensor[v]), _flat_view(output_tensor[d[v]]))
                    for v in self._fakes
                )

        return self._issue(inner, [work], post, result=output_tensor)

    # -- Point-to-point --

    def _peer_inner(self, tensors, peer: int):
        if peer not in self._inner_rank or peer == self.rank():
            return None
        return self._inner_for(tensors[0])

    def send(self, tensors, dstRank, tag):
        inner = self._peer_inner(tensors, dstRank)
        if inner is None:
            return FakeWork()
        work = inner.send(tensors, self._inner_rank[dstRank], tag)
        return self._issue(inner, [work])

    def recv(self, tensors, srcRank, tag):
        inner = self._peer_inner(tensors, srcRank)
        if inner is None:
            return FakeWork()
        work = inner.recv(tensors, self._inner_rank[srcRank], tag)
        return self._issue(inner, [work])

    def recv_anysource(self, tensors, tag):
        inner = self._inner_for(tensors[0])
        if inner is None:
            return FakeWork()
        work = inner.recv_anysource(tensors, tag)
        return self._issue(inner, [_AnySourceWork(work, self._real)])


def _inherit_options(opts, parent):
    # A copy of `opts` (or fresh Options) whose unset fields come from `parent`.
    opts = HybridFakeProcessGroup.Options() if opts is None else copy.copy(opts)
    if parent is not None:
        for name in HybridFakeProcessGroup.Options.__slots__:
            if getattr(opts, name) is None:
                setattr(opts, name, getattr(parent, name))
    return opts


def _create_hybrid_fake_pg(common_opts, backend_opts):
    """
    Creates a HybridFakeProcessGroup bound to the devices that c10d creates
    it for, i.e. those its backend string maps to hybrid_fake. A group
    created without options (e.g. by new_group), or with options that leave
    fields unset, inherits ``real_ranks`` and ``donor_policy`` from the
    default group.
    """
    # c10d runs the init barrier and the DETAIL wrapper after this returns.
    if (
        dist.distributed_c10d._is_barrier_after_init() == 1
        or dist.get_debug_level() == dist.DebugLevel.DETAIL
    ):
        raise ValueError(
            "TORCH_DIST_INIT_BARRIER=1 and TORCH_DISTRIBUTED_DEBUG=DETAIL are "
            "not supported: those c10d paths assume that every one of the "
            f"group's {common_opts.group_size} ranks has a process"
        )
    if backend_opts is not None and not isinstance(
        backend_opts, HybridFakeProcessGroup.Options
    ):
        raise TypeError(
            "pg_options must be HybridFakeProcessGroup.Options, got "
            f"{type(backend_opts).__name__}"
        )
    inherited = None
    if dist.is_initialized():
        default_pg = dist.distributed_c10d._get_default_group()
        for device in default_pg._device_types:
            backend = dist.get_backend_impl(default_pg, device)
            if isinstance(backend, HybridFakeProcessGroup):
                inherited = backend.options
                break
    backend_opts = _inherit_options(backend_opts, inherited)
    if backend_opts.real_ranks is None:
        raise ValueError(
            "HybridFakeProcessGroup requires HybridFakeProcessGroup.Options "
            "with real_ranks, passed as pg_options to init_process_group or new_group."
        )
    members = list(common_opts.global_ranks_in_group) or list(
        range(common_opts.group_size)
    )
    if len(members) != common_opts.group_size:
        raise RuntimeError(
            f"HybridFakeProcessGroup: {len(members)} global ranks for a group of "
            f"size {common_opts.group_size}"
        )
    return HybridFakeProcessGroup._create_internal(
        common_opts.group_rank,
        members,
        backend_opts,
        tuple(common_opts.device_types) or None,
        common_opts.store,
        common_opts.timeout,
        common_opts.group_id,
        common_opts.group_desc,
    )


def _register_hybrid_fake_backend() -> None:
    dist.Backend.register_backend(
        _BACKEND_NAME,
        _create_hybrid_fake_pg,
        extended_api=True,
        devices=["cpu", "cuda"],
    )


def _env(name: str, arg: str) -> str:
    value = os.environ.get(name)
    if value is None:
        raise ValueError(
            f"environment variable {name} is not set; set it (e.g. launch with "
            f"torchrun) or pass {arg}"
        )
    return value


def init_hybrid_fake_process_group(
    world_size: int,
    real_ranks,
    *,
    device_types: Sequence[str],
    rank: int | None = None,
    store=None,
    timeout: timedelta | None = None,
    donor_policy: str = "round_robin",
) -> None:
    """
    Initialize the default process group as a HybridFakeProcessGroup over a
    virtual world of ``world_size`` ranks, of which ``real_ranks`` run a real
    process. See NOTE [HybridFakeProcessGroup donor semantics].

    By default the process's virtual rank and the store come from the torchrun
    environment: process ``RANK`` (of ``WORLD_SIZE == len(real_ranks)``) plays
    virtual rank ``sorted(real_ranks)[RANK]``, and a TCPStore at
    ``MASTER_ADDR:MASTER_PORT`` spans the real processes. ``rank`` (a virtual
    rank in ``real_ranks``) and ``store`` override them. As with
    ``init_process_group``, the caller sets the current accelerator device
    before this call (and before creating any cuda-bound subgroup); a
    cuda-bound group runs barrier and object collectives on the current device.

    ``device_types`` are the devices of the backend this group replaces, e.g.
    ``("cuda",)`` for ``"nccl"``, ``("cpu",)`` for ``"gloo"``, ``("cpu",
    "cuda")`` for ``"cpu:gloo,cuda:nccl"``. For each bound device the group
    wraps the same kind of real backend the job would use, and it creates no
    CPU backend unless ``"cpu"`` is bound.
    """
    if donor_policy not in _DONOR_POLICIES:
        raise ValueError(
            f"donor_policy must be one of {_DONOR_POLICIES}, got {donor_policy!r}"
        )
    device_types = tuple(device_types)
    if not device_types or not set(device_types) <= {"cpu", "cuda"}:
        raise ValueError(
            f"device_types must be a non-empty subset of ('cpu', 'cuda'), got "
            f"{device_types}"
        )
    real_ranks = sorted(real_ranks)
    if len(set(real_ranks)) != len(real_ranks):
        raise ValueError(f"real_ranks has duplicates: {real_ranks}")
    if not real_ranks or real_ranks[0] < 0 or real_ranks[-1] >= world_size:
        raise ValueError(
            f"real_ranks must be non-empty and within [0, {world_size}), got "
            f"{real_ranks}"
        )
    if rank is None:
        process_rank = int(_env("RANK", "rank"))
        process_world_size = int(_env("WORLD_SIZE", "rank"))
        if process_world_size != len(real_ranks):
            raise ValueError(
                f"WORLD_SIZE ({process_world_size}) must equal the number of "
                f"real ranks ({len(real_ranks)})"
            )
        rank = real_ranks[process_rank]
    elif rank not in real_ranks:
        raise ValueError(f"rank {rank} is not in real_ranks {real_ranks}")
    else:
        process_rank = real_ranks.index(rank)
    backend = ",".join(f"{d}:{_BACKEND_NAME}" for d in device_types)
    if store is None:
        store = dist.TCPStore(
            _env("MASTER_ADDR", "store"),
            int(_env("MASTER_PORT", "store")),
            len(real_ranks),
            process_rank == 0,
            timeout=timeout or dist.distributed_c10d._get_default_timeout(backend),
        )
    options = HybridFakeProcessGroup.Options()
    options.real_ranks = real_ranks
    options.donor_policy = donor_policy
    dist.init_process_group(
        backend=backend,
        rank=rank,
        world_size=world_size,
        store=store,
        pg_options=options,
        timeout=timeout,
    )
