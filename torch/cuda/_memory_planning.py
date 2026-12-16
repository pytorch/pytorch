r"""CUDA graphs whose memory is planned offline.

A :class:`MemoryPlannedGraph` captures a function as a CUDA graph and chooses
the address of every tensor the capture allocates, instead of the caching
allocator's private pool. It sees each allocation and free of the capture at
its exact size and plans all of them into one arena (in C++, with a fixed set
of strategies), so that allocations that may be in use on the GPU at the same
time never overlap::

    g = torch.cuda.MemoryPlannedGraph()
    with g.plan_memory():  # capture 1: record (no kernel runs)
        train_step()  # reads static_input
    with g.capture():  # capture 2: place
        static_loss = train_step()
    for batch in loader:
        static_input.copy_(batch)
        g.replay()  # overwrites static_loss

Both blocks are :func:`torch.cuda.graph` captures whose tensor allocations
this module makes: the first records the allocations into reserved virtual
address space (all mapped to the same scratch memory) and, when it exits,
plans them; the second places each allocation in the arena. The recording
graph is discarded; the placed one is replayed.

Sharing rule: the planner's (torch/csrc/cuda/MemoryPlanner.cpp), over capture
frontiers read with ``cudaStreamGetCaptureInfo``: at each allocation, the
allocating stream's; at each free, the allocation's stream's and that of every
stream recorded for it with :meth:`torch.Tensor.record_stream` (a stream that is
not being captured has none: its work is not in the graph). This allows sharing
across streams along synchronization edges. As in eager mode, a tensor used on
another stream must either be recorded with ``record_stream`` or not be freed
before that stream's work has been joined.
"""

from __future__ import annotations

import bisect
import contextlib
import dataclasses
import functools
import gc
import warnings
from typing import Any, TYPE_CHECKING

import torch
from torch._vendor.packaging.version import Version

from . import _utils as _cuda_utils


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


__all__ = ["MemoryPlannedGraph"]

# cudaMalloc's alignment guarantee, so placed tensors keep every alignment property
# (e.g. what cuBLASLt picks kernels by) that code can assume of a fresh allocation
_ALIGNMENT = 256


# CUDA driver calls, through cuda.bindings (cuda-python). Addresses, handles,
# streams, graphs and graph nodes are passed as integers.


@functools.cache
def _bindings_error() -> str | None:
    version = _cuda_utils._cuda_bindings_version
    if not _cuda_utils._HAS_CUDA_BINDINGS or version is None:
        return (
            "MemoryPlannedGraph requires the cuda-bindings package (cuda-python), "
            "e.g. `pip install cuda-bindings`"
        )
    if (13, 0) <= Version(version).release[:2] < (13, 3):
        return (
            f"MemoryPlannedGraph requires cuda-bindings 12.x or >= 13.3, found "
            f"{version}: 13.0 to 13.2 return corrupt graph edge data"
        )
    return None


def _driver() -> Any:
    error = _bindings_error()
    if error is not None:
        raise RuntimeError(error)
    return _cuda_utils._cuda_bindings_driver


_check = _cuda_utils._check_cuda_bindings_driver


def _device_memory(device: int) -> Any:
    # pinned device memory on `device`, not exportable (NCCL cannot register it)
    drv = _driver()
    prop = drv.CUmemAllocationProp()
    prop.type = drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = device
    return prop


def _vmm_granularity(device: int) -> int:
    drv = _driver()
    flag = drv.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
    return int(_check(drv.cuMemGetAllocationGranularity(_device_memory(device), flag)))


def _vmm_create(nbytes: int, device: int) -> int:
    return int(_check(_driver().cuMemCreate(nbytes, _device_memory(device), 0)))


def _vmm_address_reserve(nbytes: int) -> int:
    return int(_check(_driver().cuMemAddressReserve(nbytes, 0, 0, 0)))


def _vmm_map(ptr: int, nbytes: int, handle: int) -> None:
    _check(_driver().cuMemMap(ptr, nbytes, 0, handle, 0))


def _vmm_set_access(ptr: int, nbytes: int, device: int) -> None:
    # read-write access from `device`
    drv = _driver()
    access = drv.CUmemAccessDesc()
    access.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    access.location.id = device
    access.flags = drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    _check(drv.cuMemSetAccess(ptr, nbytes, [access], 1))


# The releases warn instead of raising: they run on cleanup paths.


def _check_warn(result: Any) -> None:
    try:
        _check(result)
    except RuntimeError as e:
        warnings.warn(str(e), stacklevel=3)


def _vmm_unmap(ptr: int, nbytes: int) -> None:
    _check_warn(_driver().cuMemUnmap(ptr, nbytes))


def _vmm_address_free(ptr: int, nbytes: int) -> None:
    _check_warn(_driver().cuMemAddressFree(ptr, nbytes))


def _vmm_release(handle: int) -> None:
    _check_warn(_driver().cuMemRelease(handle))


# Only full dependencies order: a kernel that depends on another
# programmatically (PDL) may start, and finish, before it. The queries with
# edge data are the base names in cuda-bindings 13 and _v3/_v2 in 12.x.


def _full(drv: Any, edges: Any, num: int) -> list[bool]:
    default = drv.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_DEFAULT
    # (from_port 0: CU_GRAPH_KERNEL_NODE_PORT_DEFAULT)
    return [e.type == default and e.from_port == 0 for e in edges[:num]]


def _stream_capture_info(stream: int, *, ordering_only: bool = False) -> list[int]:
    """The nodes that work issued next on ``stream`` would depend on (only
    those it would fully depend on if ``ordering_only``); ``[]`` if it is not
    being captured."""
    drv = _driver()
    get: Any = getattr(drv, "cuStreamGetCaptureInfo_v3", drv.cuStreamGetCaptureInfo)
    status, _, _, deps, edges, num = _check(get(stream))
    if status != drv.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE:
        return []
    if ordering_only and edges:  # (no edge data: all full)
        return [int(d) for d, f in zip(deps[:num], _full(drv, edges, num)) if f]
    return [int(d) for d in deps[:num]]


def _graph_edges(graph: int, num: int) -> Any:
    drv = _driver()
    get: Any = getattr(drv, "cuGraphGetEdges_v2", drv.cuGraphGetEdges)
    return _check(get(graph, num))


def _graph_size(graph: int) -> tuple[int, int]:
    """The numbers of nodes and edges (of any type) of ``graph``."""
    _, num_nodes = _check(_driver().cuGraphGetNodes(graph, 0))
    *_, num_edges = _graph_edges(graph, 0)
    return int(num_nodes), int(num_edges)


def _graph_topology(
    graph: int,
) -> tuple[list[int], list[tuple[int, int]], list[tuple[int, int]]]:
    """The nodes of ``graph``, its full-dependency edges and its other
    (programmatic) edges; edges are pairs of nodes."""
    drv = _driver()
    num_nodes, num_edges = _graph_size(graph)
    nodes: list[int] = []
    edges: list[tuple[int, int]] = []
    weak_edges: list[tuple[int, int]] = []
    if num_nodes:  # (non-null arrays with a count of 0 are rejected)
        found, num_nodes = _check(drv.cuGraphGetNodes(graph, num_nodes))
        nodes = [int(n) for n in found[:num_nodes]]
    if num_edges:
        src, dst, data, num_edges = _graph_edges(graph, num_edges)
        for a, b, f in zip(
            src[:num_edges], dst[:num_edges], _full(drv, data, num_edges)
        ):
            (edges if f else weak_edges).append((int(a), int(b)))
    return nodes, edges, weak_edges


def _python_allocator(
    alloc_fn: Callable[[int, int, int], int],
    free_fn: Callable[[int, int, int, int], None],
    record_stream_fn: Callable[[int, int], None] | None = None,
) -> torch.cuda.memory._CUDAAllocator:
    return torch.cuda.memory._CUDAAllocator(
        torch._C._cuda_createPythonAllocator(alloc_fn, free_fn, record_stream_fn)
    )


@contextlib.contextmanager
def _route_capture_allocations(
    allocator: torch.cuda.memory._CUDAAllocator | torch._C._cuda_CUDAAllocator,
    pool: tuple[int, int],
) -> Iterator[None]:
    r"""Make a CUDA graph capture's tensor allocations from ``allocator`` (private).

    Open it before a capture into ``pool`` begins and end it after the capture ends::

        pool = torch.cuda.graph_pool_handle()
        with _route_capture_allocations(allocator, pool):
            with torch.cuda.graph(g, pool=pool):
                fn()

    While it is open, a router is the current allocator. Tensor allocations that the caching
    allocator would place into ``pool`` go to ``allocator`` at their exact size; everything else
    (eager code, other streams and devices, raw allocations, :func:`~torch.cuda.use_mem_pool`
    scopes inside the capture) stays with the caching allocator. ``alloc_fn(size, device, stream)``
    must return a 256-byte aligned address (``None`` raises :class:`torch.OutOfMemoryError`) and
    must not call ``cudaMalloc`` or synchronize; ``free_fn`` is called as soon as an allocation
    dies, and the graph keeps using memory freed during the capture until it is destroyed.
    :meth:`~torch.Tensor.record_stream` on its memory while routing goes to ``allocator``;
    afterwards it is ignored. Calls the router does not forward, such as
    :func:`~torch.cuda.empty_cache` and memory snapshots, do nothing or raise.
    Requires the native caching allocator; conditional nodes inside the capture are not
    supported yet and raise when it ends.
    """
    if isinstance(allocator, torch.cuda.memory._CUDAAllocator):
        allocator = allocator.allocator()
    torch._C._cuda_beginCaptureRouting(allocator, pool)
    try:
        yield
    finally:
        conditional = torch._C._cuda_endCaptureRouting()
    # (reached only without an exception in flight)
    if conditional:
        raise RuntimeError(
            "conditional nodes (nested captures) inside a capture whose allocations are "
            "routed (torch.cuda.MemoryPlannedGraph) are not supported yet"
        )


@contextlib.contextmanager
def _routed_capture(
    graph: torch.cuda.CUDAGraph,
    allocator: torch.cuda.memory._CUDAAllocator,
    capture_error_mode: str,
) -> Any:
    """A capture into ``graph`` whose tensor allocations ``allocator`` makes:
    routing opens before the capture into a pool of its own begins, and ends
    after it ends."""
    # (torch.cuda.graph's empty_cache does nothing while routing)
    torch.cuda.empty_cache()
    pool = torch.cuda.graph_pool_handle()
    with _route_capture_allocations(allocator, pool):
        with torch.cuda.graph(graph, pool=pool, capture_error_mode=capture_error_mode):
            yield


@dataclasses.dataclass
class _Allocation:
    size: int
    stream: int  # the raw stream, as recorded
    # streams are compared between captures by order of first use: a stream
    # created inside the function differs between captures
    stream_id: int
    alloc_time: int
    free_time: int | None = None  # None: live at the end of the capture
    used_streams: set[int] = dataclasses.field(default_factory=set)
    # capture frontiers, as graph node handles while recording, then as node
    # indices once the graph is known
    alloc_nodes: list[int] = dataclasses.field(default_factory=list)
    free_nodes: list[int] = dataclasses.field(default_factory=list)
    # the numbers of frontier nodes as recorded, compared by the placer
    alloc_width: int = 0
    free_width: int = 0


class _Recorder:
    """The recording allocator: hands out distinct, never-reused addresses from
    reserved virtual address space, all mapped to the same scratch memory, and
    logs every allocation and free of the capture. The reservation is released
    once no recorded allocation is in use (the allocator's ``free_fn``)."""

    # the first reservation of address space; each further one is at least
    # twice the previous (and the allocation), so the reservation stays within
    # about twice the recorded bytes
    _CHUNK = 1 << 30
    # The scratch memory: one chunk, mapped over every reservation (with one
    # granularity-sized chunk for the tail). Captured kernels do not run, so
    # nothing reads or writes it, but kernel launchers may check their pointer
    # arguments (Triton's with cuPointerGetAttribute, which fails on unmapped
    # addresses). It is not exportable, so NCCL cannot register it.
    _SCRATCH = 256 << 20

    def __init__(self) -> None:
        if torch.version.hip:
            raise RuntimeError("MemoryPlannedGraph is not supported on ROCm")
        self.allocations: list[_Allocation] = []
        self.num_nodes = 0
        self.edges: list[tuple[int, int]] = []
        self._reserved: list[tuple[int, int]] = []
        self._mapped: list[tuple[int, int]] = []
        self._scratch: dict[int, int] = {}  # chunk size -> handle
        self._granularity = 0
        self._top = self._end = 0
        self._recording = True
        self._live: dict[int, int] = {}
        self._stream_ids: dict[int, int] = {}
        self._time = 0
        self._released = False

    def alloc(self, size: int, device: int, stream: int) -> int:
        frontier = _stream_capture_info(stream, ordering_only=True)
        aligned = (size + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT
        if self._top + aligned > self._end:
            self._reserve(
                max(
                    2 * self._reserved[-1][1] if self._reserved else self._CHUNK,
                    aligned,
                ),
                device,
            )
        ptr = self._top
        self._top += aligned
        t, self._time = self._time, self._time + 1
        self._live[ptr] = len(self.allocations)
        self.allocations.append(
            _Allocation(
                size,
                stream,
                self._stream_ids.setdefault(stream, len(self._stream_ids)),
                t,
                alloc_nodes=frontier,
                alloc_width=len(frontier),
            )
        )
        return ptr

    def _reserve(self, nbytes: int, device: int) -> None:
        if not self._scratch:
            self._granularity = _vmm_granularity(device)
            for n in (self._SCRATCH, self._granularity):
                self._scratch[n] = _vmm_create(n, device)
        g = self._granularity
        nbytes = (nbytes + g - 1) // g * g
        base = _vmm_address_reserve(nbytes)
        self._reserved.append((base, nbytes))
        offset = 0
        while offset < nbytes:
            n = self._SCRATCH if nbytes - offset >= self._SCRATCH else g
            _vmm_map(base + offset, n, self._scratch[n])
            self._mapped.append((base + offset, n))
            offset += n
        _vmm_set_access(base, nbytes, device)
        self._top, self._end = base, base + nbytes

    def free(self, ptr: int, size: int, device: int, stream: int) -> None:
        try:
            index = self._live.get(ptr)
            if index is not None and self._recording:
                a = self.allocations[index]
                # (if a query raises, the free stays unrecorded: live to the end)
                frontier = [
                    h
                    for s in {a.stream} | a.used_streams
                    for h in _stream_capture_info(s)
                ]
                a.free_time, self._time = self._time, self._time + 1
                a.free_nodes, a.free_width = frontier, len(frontier)
        finally:
            self._live.pop(ptr, None)
            self._maybe_release()

    def record_stream(self, ptr: int, stream: int) -> None:
        index = self._live.get(ptr)
        if index is not None:
            self.allocations[index].used_streams.add(stream)

    def end(
        self,
        nodes: list[int],
        edges: list[tuple[int, int]],
        weak_edges: list[tuple[int, int]],
    ) -> None:
        """Ends the recording and turns the frontiers into node indices of the
        captured graph. ``edges`` are its full dependencies, ``weak_edges`` its
        others (programmatic), which do not order."""
        self._recording = False
        index = {h: i for i, h in enumerate(nodes)}
        self.num_nodes = len(nodes)
        self.edges = [(index[a], index[b]) for a, b in edges]
        # A free after the last allocation frees memory no later allocation can
        # reuse, so it is planned as live to the end, which gives the same plan:
        # the first block may then drop the step's outputs (e.g. ``with
        # g.plan_memory(): train_step()``) while the second keeps them, and the
        # second capture does not check those frees.
        last = self.allocations[-1].alloc_time if self.allocations else -1
        for a in self.allocations:
            if a.free_time is not None and a.free_time > last:
                a.free_time, a.free_nodes, a.free_width = None, [], 0
            a.alloc_nodes = [index[h] for h in a.alloc_nodes]
            a.free_nodes = [index[h] for h in a.free_nodes]
        if weak_edges:
            self._add_weak_sources([(index[a], index[b]) for a, b in weak_edges])

    def _add_weak_sources(self, weak_edges: list[tuple[int, int]]) -> None:
        # A node may finish before one it depends on programmatically, so a
        # free frontier's nodes finishing does not mean that every node before
        # the free has: add to each free frontier the source u of every weak
        # edge u -> v with v in (or an ancestor of) the frontier. The full
        # edges then order the remaining nodes before the free.
        n = self.num_nodes
        preds: list[list[tuple[int, int]]] = [[] for _ in range(n)]
        succs: list[list[int]] = [[] for _ in range(n)]
        sources: list[int] = []
        bit: dict[int, int] = {}
        for a, b in self.edges:
            preds[b].append((a, 0))
            succs[a].append(b)
        for a, b in weak_edges:
            if a not in bit:
                bit[a] = 1 << len(sources)
                sources.append(a)
            preds[b].append((a, bit[a]))
            succs[a].append(b)
        # reached[v]: (bits of) the sources of weak edges into v or its
        # ancestors, in topological order
        reached = [0] * n
        indegree = [len(p) for p in preds]
        ready = [v for v in range(n) if not indegree[v]]
        while ready:
            v = ready.pop()
            for p, b in preds[v]:
                reached[v] |= reached[p] | b
            for w in succs[v]:
                indegree[w] -= 1
                if not indegree[w]:
                    ready.append(w)
        for a in self.allocations:
            mask = 0
            for v in a.free_nodes:
                mask |= reached[v]
            if mask:
                nodes = set(a.free_nodes)
                a.free_nodes += [
                    u for k, u in enumerate(sources) if mask >> k & 1 and u not in nodes
                ]

    def release(self) -> None:
        self._released = True
        self._maybe_release()

    def _maybe_release(self) -> None:
        if self._released and not self._live:
            for ptr, nbytes in self._mapped:
                _vmm_unmap(ptr, nbytes)
            for base, nbytes in self._reserved:
                _vmm_address_free(base, nbytes)
            for handle in self._scratch.values():
                _vmm_release(handle)
            self._mapped.clear()
            self._reserved.clear()
            self._scratch.clear()


class _Placer:
    """The placing allocator: hands out ``arena + offset`` in the recording's
    allocation order and checks that the second capture repeats the recording.
    The placed graph holds the placer until :meth:`release`. The arena lives
    until then and until every allocation placed in it is freed (the
    allocator's ``free_fn``): a placed tensor may outlive the graph (e.g. a
    ``.grad`` kept by an optimizer), and its memory must not be handed out
    again meanwhile."""

    def __init__(
        self,
        allocations: list[_Allocation],
        offsets: list[int],
        arena: torch.Tensor,
    ) -> None:
        self.allocations = allocations
        self.offsets = offsets
        self._arena: torch.Tensor | None = arena  # the planned memory
        self.base = arena.data_ptr()
        self.device = torch.cuda.current_device()  # the captures' device
        self.count = 0
        self._released = False
        # the capture's streams by order of first use, and each placed
        # allocation's stream and record_stream streams
        self._stream_ids: dict[int, int] = {}
        self._streams: dict[int, set[int]] = {}
        # recorded frees, by the number of allocations made before them
        alloc_times = [a.alloc_time for a in allocations]
        self._frees = sorted(
            (bisect.bisect_left(alloc_times, a.free_time), k)
            for k, a in enumerate(allocations)
            if a.free_time is not None
        )
        self._next_free = 0
        self._freed = [False] * len(allocations)
        self._live: dict[int, int] = {}
        self._mismatch: str | None = None  # found by free(), raised later

    def _check_frees(self, before: int) -> None:
        """Every allocation that the recording freed before allocation
        ``before`` must have been freed by now."""
        while (
            self._next_free < len(self._frees)
            and self._frees[self._next_free][0] <= before
        ):
            k = self._frees[self._next_free][1]
            if not self._freed[k]:
                where = (
                    f"before allocation {before}"
                    if before < len(self.allocations)
                    else "by the end of the capture"
                )
                raise RuntimeError(
                    f"MemoryPlannedGraph: allocation {k} "
                    f"({self.allocations[k].size} bytes) was freed {where} when "
                    "recorded, but not when captured again; the captured step "
                    "must free deterministically"
                )
            self._next_free += 1

    def alloc(self, size: int, device: int, stream: int) -> int:
        width = len(_stream_capture_info(stream, ordering_only=True))
        k = self.count
        stream_id = self._stream_ids.setdefault(stream, len(self._stream_ids))
        if k >= len(self.allocations) or (
            self.allocations[k].size,
            self.allocations[k].stream_id,
        ) != (size, stream_id):
            recorded = (
                f"{self.allocations[k].size} bytes on stream "
                f"#{self.allocations[k].stream_id} were recorded"
                if k < len(self.allocations)
                else f"only {k} allocations were recorded"
            )
            raise RuntimeError(
                "MemoryPlannedGraph: the second capture made a different allocation "
                f"than the first (allocation {k}: {size} bytes on stream "
                f"#{stream_id}, but {recorded}; streams numbered by first use); "
                "the captured step must allocate deterministically"
            )
        if width != self.allocations[k].alloc_width and self._mismatch is None:
            # (raised by finish(), once the capture has ended: raising here
            # leaves side streams unjoined, which hides the error)
            self._mismatch = (
                f"allocation {k} depends on {width} nodes, but on "
                f"{self.allocations[k].alloc_width} when recorded"
            )
        self._check_frees(k)
        ptr = self.base + self.offsets[k]
        self._live[ptr] = k
        self._streams[k] = {stream}
        self.count = k + 1
        return ptr

    def free(self, ptr: int, size: int, device: int, stream: int) -> None:
        k = self._live.pop(ptr, None)
        try:
            if k is not None:
                self._freed[k] = True
                a = self.allocations[k]
                streams = self._streams.pop(k)
                if a.free_time is not None and self._mismatch is None:
                    width = sum(len(_stream_capture_info(s)) for s in streams)
                    if width != a.free_width:
                        # (an exception would be lost in the free callback)
                        self._mismatch = (
                            f"the free of allocation {k} depends on {width} "
                            f"nodes, but on {a.free_width} when recorded"
                        )
        finally:
            self._maybe_release()

    def _check_mismatch(self) -> None:
        if self._mismatch is not None:
            raise RuntimeError(
                f"MemoryPlannedGraph: the second capture's dependencies differ from "
                f"the first's ({self._mismatch}); the captured step must be "
                "deterministic, including its stream synchronization"
            )

    def record_stream(self, ptr: int, stream: int) -> None:
        # (reached during the capture only: a stream used by a placed
        # allocation joins its free's frontier check)
        k = self._live.get(ptr)
        if k is not None:
            self._streams[k].add(stream)

    def finish(self) -> None:
        """Checks, after the second capture, that it made every allocation and
        free of the recording."""
        if self.count != len(self.allocations):
            raise RuntimeError(
                "MemoryPlannedGraph: the second capture made fewer allocations "
                f"({self.count}) than the first ({len(self.allocations)}); the "
                "captured step must allocate deterministically"
            )
        self._check_frees(len(self.allocations))
        self._check_mismatch()

    def release(self) -> None:
        """The placed graph is destroyed (or its capture failed)."""
        self._released = True
        self._maybe_release()

    def _maybe_release(self) -> None:
        if self._released and not self._live:
            self._arena = None


def _check_recording_dropped(recorder: _Recorder) -> None:
    """After the placing captures: no tensor of the recording is referenced."""
    if recorder._live:  # (cyclic garbage may still hold some)
        gc.collect()
    if recorder._live:
        raise RuntimeError(
            f"MemoryPlannedGraph: {len(recorder._live)} tensors created in "
            "the plan_memory() block (scratch memory) are still referenced "
            "after the capture() block: do not keep them (e.g. in a variable, "
            "or appended to a list), and create state used across steps in "
            "the warm-up"
        )


def _plan(recorder: _Recorder) -> tuple[list[int], torch.Tensor]:
    """Plans the recorded allocations (the C++ planner): their offsets, and the
    arena they are relative to, from the caching allocator."""
    allocations = recorder.allocations
    alloc_ptr, alloc_nodes, free_ptr, free_nodes = [0], [], [0], []
    for a in allocations:
        alloc_nodes.extend(a.alloc_nodes)
        alloc_ptr.append(len(alloc_nodes))
        free_nodes.extend(a.free_nodes)
        free_ptr.append(len(free_nodes))
    problem = torch._C._cuda_PlanningProblem(
        [a.size for a in allocations],
        [a.alloc_time for a in allocations],
        [-1 if a.free_time is None else a.free_time for a in allocations],
        alloc_ptr,
        alloc_nodes,
        free_ptr,
        free_nodes,
        recorder.num_nodes,
        [v for e in recorder.edges for v in e],
    )
    _, arena_bytes, offsets = problem.plan()
    del problem  # (its conflict matrix)
    arena = torch.empty(max(arena_bytes, 1), dtype=torch.uint8, device="cuda")
    return offsets, arena


class MemoryPlannedGraph:
    r"""A CUDA graph whose memory is planned offline.

    The step to capture runs twice, once in each block (see the example
    below). Both blocks must run the same step; the first block may drop the
    step's outputs.

    :meth:`plan_memory` captures the step and records every tensor allocation
    and free (the recording graph is discarded); when it exits, a C++ planner
    gives each allocation an offset in one arena, sharing memory between
    allocations that cannot be in use at the same time, also across streams
    ordered by synchronization. :meth:`capture` captures the step again,
    placing each allocation at its offset; :meth:`replay` replays that graph.
    As with :func:`torch.cuda.graph`, the step's inputs are static tensors,
    anything else it reads is fixed at capture, and its outputs (those of the
    :meth:`capture` block) live in the arena and are overwritten by each
    :meth:`replay` (they hold no values until the first). No kernel runs in
    either block.

    Warm the step up eagerly before :meth:`plan_memory`, as for any capture.
    The step must be deterministic, including its stream synchronization: the
    second capture must repeat the first, which is checked in part
    (allocation sizes, order and streams, frees, frontier widths, and the
    graph's size). A capture's allocations must be made by one thread at a time
    (the calling thread, or autograd's while it waits).

    State. The step's Python runs in both blocks and never in :meth:`replay`:

    * GPU state updated in place (parameters, optimizer state, gradients with
      ``zero_grad(set_to_none=False)``) changes only on :meth:`replay`.
    * Python state the step changes (counters, appends, a learning-rate
      scheduler step) changes in both blocks, and never on :meth:`replay`: as
      with :func:`torch.cuda.graph`, keep it outside the blocks. State created
      on first use (optimizer state, communicators) must be created by the
      warm-up.
    * Random numbers (e.g. dropout) are drawn on each :meth:`replay`, as with
      :func:`torch.cuda.graph`.
    * Tensors created in the :meth:`plan_memory` block refer to scratch memory
      and must not be kept: state updated across calls must exist before
      :meth:`plan_memory` and be updated in place, or be dropped before it is
      created again (e.g. ``.grad`` with ``zero_grad(set_to_none=True)`` at the
      start of the step). A tensor of the first block still referenced when
      :meth:`capture` exits raises; one the second block reads and then drops
      (e.g. ``state["h"] = state["h"] * 0.5 + x``) is not detected, and the
      replay faults.
    * After a failed block, drop state the recording created (e.g. ``.grad``)
      before running eagerly again.

    Limits:

    * CUDA only (not ROCm), with the native caching allocator.
    * Conditional nodes inside a block are not supported yet: the block
      raises.
    * Memory allocated under :func:`~torch.cuda.use_mem_pool` inside a block
      stays in that pool and is not planned.
    * :meth:`~torch.Tensor.record_stream` on the outputs is ignored: use them
      on other streams only before :meth:`release`.

    Example::

        >>> # xdoctest: +SKIP("requires CUDA")
        >>> g = torch.cuda.MemoryPlannedGraph()
        >>> with g.plan_memory():
        ...     train_step()  # reads static_input
        >>> with g.capture():
        ...     static_loss = train_step()
        >>> for batch in loader:
        ...     static_input.copy_(batch)
        ...     g.replay()  # overwrites static_loss
        ...     log(static_loss.item())

    Args:
        capture_error_mode (str, optional): of both captures, as for
            :func:`torch.cuda.graph`. ``"thread_local"`` lets other threads
            keep running eager CUDA work during the blocks.
    """

    __module__ = "torch.cuda"

    def __init__(self, *, capture_error_mode: str = "global") -> None:
        self.capture_error_mode = capture_error_mode
        self._graph: torch.cuda.CUDAGraph | None = None
        self._placer: _Placer | None = None
        # between the blocks: the recording and its plan
        self._recorder: _Recorder | None = None
        self._planned: _Placer | None = None
        self._topology = (0, 0)  # numbers of nodes and edges of the recording
        self._replay_stream: torch.cuda.Stream | None = None

    @contextlib.contextmanager
    def plan_memory(self) -> Iterator[None]:
        r"""A context manager: captures the step in its block and records its
        tensor allocations and frees (on scratch memory, no kernel runs); plans
        them when the block exits. Raises if already planned or captured (call
        :meth:`release` first)."""
        if self._graph is not None or self._planned is not None:
            raise RuntimeError(
                "MemoryPlannedGraph: already "
                + ("captured" if self._graph is not None else "planned")
                + "; call release() first"
            )
        recorder = _Recorder()
        try:
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            allocator = _python_allocator(
                recorder.alloc, recorder.free, recorder.record_stream
            )
            with _routed_capture(graph, allocator, self.capture_error_mode):
                yield
            # (tensors live after the capture carry the allocator, which holds
            # the recorder; the recorder must not hold the allocator in turn)
            del allocator
            nodes, edges, weak_edges = _graph_topology(graph.raw_cuda_graph())
            del graph  # the recording graph is discarded
            recorder.end(nodes, edges, weak_edges)
            self._topology = (len(nodes), len(edges) + len(weak_edges))
            offsets, memory = _plan(recorder)
            placer = _Placer(recorder.allocations, offsets, memory)
        except BaseException:
            recorder.release()
            raise
        self._recorder, self._planned = recorder, placer

    @contextlib.contextmanager
    def capture(self) -> Iterator[None]:
        r"""A context manager: captures the step in its block again, placing
        each allocation at its planned offset (no kernel runs). When the block
        exits, checks that the capture repeats the recording and that no tensor
        of the :meth:`plan_memory` block is alive; the graph is kept only if
        every check passes. Either way the plan is used up: after a failure,
        start again with :meth:`plan_memory`."""
        placer, recorder = self._planned, self._recorder
        if placer is None or recorder is None:
            raise RuntimeError(
                "MemoryPlannedGraph: "
                + (
                    "already captured; call release() first"
                    if self._graph is not None
                    else "not planned (use plan_memory() first)"
                )
            )
        self._planned = self._recorder = None
        try:
            allocator = _python_allocator(
                placer.alloc, placer.free, placer.record_stream
            )
            try:
                graph = torch.cuda.CUDAGraph(keep_graph=True)
                with _routed_capture(graph, allocator, self.capture_error_mode):
                    yield
                del allocator
                # (counts only: fetching the placed graph's nodes and edges took
                # 0.25-0.36 s for an 8B FSDP step, 2 ms for its recording)
                size = _graph_size(graph.raw_cuda_graph())
                if size != self._topology:
                    raise RuntimeError(
                        f"MemoryPlannedGraph: the second capture has {size[0]} "
                        f"nodes and {size[1]} edges, the first {self._topology[0]} "
                        f"and {self._topology[1]}; the captured step must be "
                        "deterministic"
                    )
                placer.finish()
                _check_recording_dropped(recorder)
                graph.instantiate()
            except BaseException:
                placer.release()
                raise
            self._graph, self._placer = graph, placer
            self._replay_stream = None
        finally:
            recorder.release()  # (once no recorded tensor is alive)

    def replay(self) -> None:
        r"""Replays the graph, overwriting the outputs of the :meth:`capture`
        block."""
        graph, placer = self._graph, self._placer
        if graph is None or placer is None:
            raise RuntimeError(
                "MemoryPlannedGraph: not captured (use plan_memory() and "
                "capture() first)"
            )
        # (CUDAGraph.replay launches on the capture device's current stream)
        stream = torch.cuda.current_stream(placer.device)
        arena = placer._arena  # held by the graph
        if stream != self._replay_stream and arena is not None:
            # the arena is returned to its allocator stream-ordered after the
            # replays on every stream they used
            arena.record_stream(stream)
            self._replay_stream = stream
        graph.replay()

    def release(self) -> None:
        r"""Destroys the graph (or the plan, if not captured yet). The arena is
        freed once no tensor placed in it is alive, ordered after the graph's
        replays (on any stream); the outputs must not be used afterwards.
        :meth:`plan_memory` may then be used again."""
        self._graph = None
        placers = (self._placer, self._planned)
        recorder = self._recorder
        self._placer = self._planned = self._recorder = None
        for placer in placers:
            if placer is not None:
                placer.release()
        if recorder is not None:
            recorder.release()

    def __del__(self) -> None:
        if (
            getattr(self, "_placer", None) is not None
            or getattr(self, "_planned", None) is not None
        ):
            self.release()
