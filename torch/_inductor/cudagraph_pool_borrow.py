"""
Lets compiled regions that aren't cudagraphed borrow the dead memory of a
cudagraph tree's pool between its replays.

Replays write the pool without going through the caching allocator, so between
replays the allocator's view of the pool is stale. Before a region borrows, the
view is restored to the current node's checkpoint, and the blocks of outputs
that died since are freed. This reuses the tree's checkpointing
(apply_checkpoint_execution_state_in_allocator), without attaching deleters:
blocks of outputs still alive stay allocated with no owning storage
("phantoms") until the tree next uses the allocator, which frees them first.
While the tree warms up or records, everything goes through the allocator, so
the view is live and a region borrows without a restore.
"""

from __future__ import annotations

import dataclasses
import functools
import weakref
from typing import Any, cast, TYPE_CHECKING

import torch
import torch._inductor.graph_tree_backend as tree_backend
from torch._inductor import config, cudagraph_trees


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from typing import TypeAlias

    from torch._inductor.cudagraph_trees import (
        CUDAGraphNode,
        CUDAGraphTreeManager,
        CUDAWarmupNode,
    )

    # The tree's current node, whose path's live storages the pool holds.
    _LiveNode: TypeAlias = CUDAGraphNode | CUDAWarmupNode


log = torch._logging.getArtifactLogger(__name__, "cudagraphs")

# Whether replays are recorded: not until the first borrowing graph is compiled.
_track_replays = False


def track_replay_streams() -> None:
    """Starts recording replay streams, which borrowing requires."""
    global _track_replays
    _track_replays = True


@functools.cache
def _record_allocation_stacks() -> None:
    # Python stacks of live allocations, for _describe_escapes.
    torch.cuda.memory._record_memory_history("state", context="alloc", stacks="python")


def _pool_block_ptrs(
    device_index: int,
    pool: tuple[int, int],
    states: tuple[str, ...] = ("active_allocated",),
) -> set[int]:  # noqa: set_linter
    """Data ptrs of the pool's blocks in `states`. Slow (an allocator snapshot)."""
    ptrs: set[int] = set()  # noqa: set_linter
    snapshot = torch._C._cuda_memorySnapshot((pool[0], pool[1], False))
    for seg in snapshot["segments"]:
        if seg["device"] == device_index:
            for block in seg["blocks"]:
                if block["state"] in states:
                    ptrs.add(block["address"])
    return ptrs


# Blocks still in use: allocated, or freed while another stream may still use
# them (record_stream). The next replay would overwrite either.
_IN_USE = ("active_allocated", "active_pending_free")


def _raw_delete_many(ptrs: Iterable[int]) -> None:
    raw_delete = torch._C._cuda_cudaCachingAllocator_raw_delete
    for ptr in ptrs:
        raw_delete(ptr)


# (outputs_weakrefs, index, data_ptr, cached_tensor_outputs,
# liveness_check_state) of each output on a node's path that was live when it
# finished recording. The lists, not their items: items can be replaced. See
# torch._C._cuda_cudagraphDeadOutputs.
_CheckpointOutput = tuple[list[Any], int, int, list[Any], Any]


@dataclasses.dataclass(slots=True)
class NodeCheckpoint:
    """What borrowing needs of a node's checkpoint."""

    # Data ptrs of the pool's allocated blocks in the checkpoint.
    allocated: frozenset[int]
    # See output_entries.
    outputs: list[_CheckpointOutput] | None = None

    def output_entries(self, node: CUDAGraphNode) -> list[_CheckpointOutput]:
        """One entry per output live when `node` finished recording, built once."""
        if self.outputs is None:
            entries = []
            for depth, path_node in enumerate(node._path_from_root):
                for i, was_live in enumerate(node.recorded_liveness_after_graph[depth]):
                    if was_live:
                        meta = path_node.outputs_metadata[i]
                        if not isinstance(meta, dict):
                            raise AssertionError(
                                f"expected output metadata, got {meta}"
                            )
                        entries.append(
                            (
                                path_node.outputs_weakrefs,
                                i,
                                meta["data_ptr"],
                                path_node.cached_tensor_outputs,
                                path_node.liveness_check_state,
                            )
                        )
            self.outputs = entries
        return self.outputs


def _dead_output_ptrs(node: CUDAGraphNode) -> list[int]:
    """Data ptrs of outputs live when the node finished recording and dead now,
    checked in C++; entries it can't decide go through the Python check."""
    ckpt = node.borrow_checkpoint
    if ckpt is None:
        raise AssertionError("expected a node recorded while borrowing is set up")
    entries = ckpt.output_entries(node)
    dead, slow = torch._C._cuda_cudagraphDeadOutputs(entries)
    for k in slow:
        weakrefs, i, _, _, _ = entries[k]
        ref = weakrefs[i]
        if ref is None or ref.expired():
            dead.append(k)
    return [entries[k][2] for k in dead]


def _live_ptrs(node: _LiveNode) -> set[int]:  # noqa: set_linter
    """Data ptrs of the storages the tree tracks as live on node's path."""
    return {w.data_ptr() for w in node.path_live_weakrefs()}  # noqa: set_linter


@dataclasses.dataclass(slots=True)
class _PoolSync:
    """What PoolBorrower._sync_view last made the allocator's view of the pool."""

    node: weakref.ref[CUDAGraphNode]
    # The tree's replay_epoch when the view was restored.
    epoch: int
    # Data ptrs of the pool's allocated blocks.
    expected: set[int]  # noqa: set_linter
    # Dead outputs' ptrs freed since the restore.
    freed: set[int] = dataclasses.field(default_factory=set)  # noqa: set_linter


class PoolBorrower:
    """A tree's borrow state: one per manager, shared with its nodes."""

    def __init__(self, manager: CUDAGraphTreeManager, device_index: int) -> None:
        self.device_index = device_index
        self.pool = manager.cuda_graphs_thread_pool
        self.stream = cast(torch.cuda.Stream, manager.stream)
        # Raw stream of the latest replay, and the number of replays.
        self.replay_stream: int | None = None
        self.replay_epoch = 0
        # Raw stream of the latest scope: the tree's next call waits for it.
        self.borrow_stream: int | None = None
        # (The escaped blocks, the scope's body) after a scope whose borrowed
        # memory outlived it. The tree can't run until they're freed.
        self.escaped: (
            tuple[set[int], Callable[..., Any] | None] | None  # noqa: set_linter
        ) = None
        self.sync: _PoolSync | None = None
        self.phantoms: set[int] = set()  # noqa: set_linter
        # The active scope: the synced view, or the tree's current node if the
        # view was live.
        self._scope: _PoolSync | _LiveNode | None = None
        # Frees the phantoms if the manager dies without a reset.
        self.finalizer = weakref.finalize(manager, self.release)
        # pyrefly: ignore [missing-attribute]
        self.finalizer.atexit = False

    # Hooks called by the tree.

    def before_replay(self) -> None:
        if _track_replays:
            self.replay_stream = torch._C._cuda_getCurrentRawStream(self.device_index)
            self.replay_epoch += 1

    def on_outputs_revived(self) -> None:
        """A kernel-free node revives its outputs without a replay: a synced
        view may lend their blocks out."""
        self.replay_epoch += 1

    def on_checkpoint(self, node: CUDAGraphNode) -> None:
        if _track_replays:
            node.borrow_checkpoint = NodeCheckpoint(
                frozenset(_pool_block_ptrs(self.device_index, self.pool))
            )

    def before_tree_run(self) -> None:
        if self._scope is not None:
            # The call would write pool memory the scope's tensors occupy.
            raise RuntimeError(
                "cudagraph tree function called inside a graph borrowing its pool"
            )
        self._check_escaped()
        borrow_stream, self.borrow_stream = self.borrow_stream, None
        if borrow_stream is not None and borrow_stream != (
            torch._C._cuda_getCurrentRawStream(self.device_index)
        ):
            # The scope's kernels may still use pool memory this call writes.
            torch.cuda.current_stream(self.device_index).wait_stream(
                torch.cuda.ExternalStream(borrow_stream, device=self.device_index)
            )

    def undo_view(self) -> None:
        """Before the tree checkpoints, records, or warms up: they expect the
        pool to hold only storages they know."""
        self.sync = None
        self._free_phantoms()

    def release(self) -> None:
        """When the tree goes away (manager shutdown, or the finalizer, which
        may run on any thread during gc, so this never raises)."""
        try:
            self._free_phantoms()
        except Exception:
            log.warning("borrow_graph_pool: freeing borrow view", exc_info=True)

    def _free_phantoms(self) -> None:
        if not self.phantoms:
            return
        phantoms = set(self.phantoms)  # noqa: set_linter
        self.phantoms.clear()
        to_free = phantoms & _pool_block_ptrs(self.device_index, self.pool)
        if to_free:
            _raw_delete_many(sorted(to_free))

    # Syncing the allocator's view of the pool.

    def _sync_view(self, node: CUDAGraphNode) -> _PoolSync | None:
        """Makes the allocator's view of the pool match current liveness. Returns
        None, changing nothing, if it can't."""
        ckpt = node.borrow_checkpoint
        if ckpt is None or node.checkpointed_caching_state is None:
            log.debug(
                "borrow_graph_pool: node recorded before borrowing was set up "
                "(track_replay_streams); not borrowing"
            )
            return None
        sync = self.sync
        # A replay can revive outputs freed since the restore; if none were, the
        # view is still the node's checkpoint.
        if (
            sync is None
            or sync.node() is not node
            or (sync.epoch != self.replay_epoch and sync.freed)
        ):
            sync = self._restore(node, ckpt.allocated)
            if sync is None:
                return None
        sync.epoch = self.replay_epoch
        self._free_dead_outputs(node, sync)
        return sync

    def _restore(self, node: CUDAGraphNode, ckpt: frozenset[int]) -> _PoolSync | None:
        """Restores the view to the node's checkpoint. Everything live now was
        live when the node finished recording, so it becomes allocated."""
        device_index, pool, sync = self.device_index, self.pool, self.sync
        # The last sync, if the view is still exactly what it left.
        unchanged = (
            sync
            if sync is not None
            and torch._C._cuda_checkPoolLiveAllocations(
                device_index, pool, sync.expected, include_in_flight=True
            )
            else None
        )
        if unchanged is None and _pool_block_ptrs(
            device_index, pool, ("active_pending_free",)
        ):
            # Freed while another stream may still use it (record_stream): the
            # restore can't place it. Borrow once the allocator frees it.
            log.debug("borrow_graph_pool: pool has blocks in use on another stream")
            self.sync = None
            return None
        current = (
            unchanged.expected
            if unchanged is not None
            else _pool_block_ptrs(device_index, pool)
        )
        phantoms = self.phantoms
        if current - phantoms:
            # Storages own blocks (only after a failed recording): the restore
            # would free them under their owners.
            log.debug("borrow_graph_pool: storages own blocks of the pool")
            self.sync = None
            return None
        prev = unchanged.node() if unchanged is not None else None
        if not current <= ckpt and unchanged is not None and prev is not None:
            # Free dead outputs of the node last synced to that this node's
            # checkpoint doesn't have, e.g. one that died before it recorded.
            extra = current - ckpt
            # Aliased outputs share a ptr: free each block once.
            to_free = list(
                dict.fromkeys(ptr for ptr in _dead_output_ptrs(prev) if ptr in extra)
            )
            if to_free:
                _raw_delete_many(to_free)
                current = current - set(to_free)  # noqa: set_linter
                phantoms.difference_update(to_free)
                unchanged.expected.difference_update(to_free)
        if not current <= ckpt:
            log.debug("borrow_graph_pool: pool has blocks outside the checkpoint")
            if prev is None:
                self.sync = None
            # Else keep the sync, so a later call can free prev's outputs.
            return None
        state = node.checkpointed_caching_state
        if state is None:
            raise AssertionError("expected a checkpointed node")
        # Recorded first: if the restore raises midway, undo_view frees them.
        phantoms.clear()
        phantoms.update(ckpt)
        self.sync = None
        tree_backend.get_allocator_interface().set_checkpoint_pool_state(
            device_index, state, [], []
        )
        self.sync = _PoolSync(weakref.ref(node), self.replay_epoch, set(ckpt))  # noqa: set_linter
        return self.sync

    def _free_dead_outputs(self, node: CUDAGraphNode, sync: _PoolSync) -> None:
        to_free = []
        for ptr in _dead_output_ptrs(node):
            # Only phantoms: an owned block was freed by its storage's deleter.
            if ptr in self.phantoms and ptr not in sync.freed:
                to_free.append(ptr)
                sync.expected.discard(ptr)
                sync.freed.add(ptr)
                self.phantoms.discard(ptr)
        if to_free:
            _raw_delete_many(to_free)

    # The borrow scope.

    def begin(self, node: _LiveNode, replaying: bool) -> bool:
        """Opens a borrow scope on the pool, unless a borrow is already active
        or the view can't be synced. `node` is the tree's current node; while it
        replays the view is synced to it first. While the tree warms up or
        records, the view is live."""
        self._check_escaped()
        # No lock: a tree manager, so its borrower, belongs to one thread (and
        # the autograd threads running its backward).
        if self._scope is not None:
            return False
        view: _PoolSync | _LiveNode
        if replaying:
            sync = self._sync_view(cast(cudagraph_trees.CUDAGraphNode, node))
            if sync is None:
                return False
            view = sync
        else:
            # The tree used the allocator last, and the pool holds exactly the
            # storages it tracks (it checks that itself).
            self.sync = None
            if self.phantoms or not torch._C._cuda_checkPoolLiveAllocations(
                self.device_index, self.pool, _live_ptrs(node), include_in_flight=True
            ):
                return False
            view = node
        if not torch._C._cuda_borrowBegin(
            self.device_index, self.pool, self.stream.cuda_stream
        ):
            return False
        self._scope = view
        return True

    def end(
        self,
        completed: bool,
        fn: Callable[..., Any] | None = None,
        check: bool = True,
    ) -> None:
        """Ends the scope begin opened. With `check`, raises if borrowed memory
        outlived it, since the tree's next replay or recording would overwrite
        it."""
        if self._scope is None:
            raise AssertionError("no active borrow scope")
        view, self._scope = self._scope, None
        if isinstance(view, _PoolSync):
            expected = view.expected
        else:
            # The tree's tensors can die inside the scope; scopes while it warms
            # up or records are rare, so always check.
            expected = _live_ptrs(view)
            check = True
        try:
            clean = torch._C._cuda_borrowEnd(
                self.device_index,
                self.pool,
                self.stream.cuda_stream,
                expected if check else None,
            )
        finally:
            self.borrow_stream = torch._C._cuda_getCurrentRawStream(self.device_index)
        if not check or clean:
            return
        # The view is no longer what the sync says.
        self.sync = None
        extra = _pool_block_ptrs(self.device_index, self.pool, _IN_USE) - expected
        if not extra:
            return
        self.escaped = (extra, fn)
        if completed:
            self._check_escaped()
        # Else don't mask the exception in flight: its frames may hold the
        # borrowed tensors. The tree checks again before it next runs.

    def _check_escaped(self) -> None:
        """Raises while memory a scope borrowed outlives it."""
        if self.escaped is None:
            return
        escaped, fn = self.escaped
        extra = escaped & _pool_block_ptrs(self.device_index, self.pool, _IN_USE)
        if not extra:
            self.escaped = None
            return
        raise RuntimeError(
            f"{len(extra)} allocations borrowed from the cudagraph pool outlived "
            "the borrow scope, or are still used on another stream "
            "(record_stream); the next replay would overwrite them. Drop them "
            "(and any exception traceback holding them) before running the "
            "cudagraphs again\n"
            + _describe_escapes(self.device_index, self.pool, extra, fn)
        )


def _describe_escapes(
    device_index: int,
    pool: tuple[int, int],
    ptrs: set[int],  # noqa: set_linter
    fn: Callable[..., Any] | None,
) -> str:
    """The graph, and each escaped block's size and allocation stack (with
    config.triton.borrow_cudagraph_pool_debug)."""
    lines = [f"graph: {getattr(getattr(fn, '__code__', None), 'co_filename', fn)}"]
    snapshot = torch._C._cuda_memorySnapshot((pool[0], pool[1], False))
    for seg in snapshot["segments"]:
        for block in seg["blocks"] if seg["device"] == device_index else []:
            if block["address"] not in ptrs:
                continue
            lines.append(f"block 0x{block['address']:x}: {block['size']} bytes")
            frames = block.get("frames") or []
            if not frames:
                lines.append(
                    "  (no allocation stack: set "
                    "TORCHINDUCTOR_BORROW_CUDAGRAPH_POOL_DEBUG=1)"
                )
            lines.extend(
                f"  {f['filename']}:{f['line']} {f['name']}" for f in frames[:16]
            )
    return "\n".join(lines)


def _borrowable_manager(device_index: int) -> CUDAGraphTreeManager | None:
    """The device's tree manager, if borrowing its pool is safe now."""
    if (
        not _track_replays
        or torch._C._cuda_getDevice() != device_index
        # Captured, the region would bake in addresses later replays reuse.
        or torch._C._cuda_isCurrentStreamCapturing()
    ):
        return None
    manager = cudagraph_trees.get_manager(device_index, create_if_none_exists=False)
    if manager is None:
        return None
    stream = torch._C._cuda_getCurrentRawStream(device_index)
    # The pool's blocks were allocated on the tree's stream.
    if manager.borrow_state.stream.cuda_stream != stream:
        return None
    state = manager.path_state
    if state == cudagraph_trees.ExecutionState.EXECUTION:
        # The pool's dead memory was last used by its latest replay.
        if (
            not isinstance(manager.current_node, cudagraph_trees.CUDAGraphNode)
            or manager.borrow_state.replay_stream != stream
        ):
            return None
    elif state not in (
        cudagraph_trees.ExecutionState.WARMUP,
        cudagraph_trees.ExecutionState.RECORDING,
    ):
        return None
    return manager


def _begin_borrow(device_index: int) -> PoolBorrower | None:
    """Starts a borrow scope if borrowing is safe now; end it with
    PoolBorrower.end."""
    manager = _borrowable_manager(device_index)
    if manager is None:
        return None
    borrower = manager.borrow_state
    node = manager.current_node
    if node is None:
        return None
    replaying = manager.path_state == cudagraph_trees.ExecutionState.EXECUTION
    return borrower if borrower.begin(node, replaying) else None


# Calls of a borrowing graph checked for escapes, per input shapes.
_CHECKED_CALLS = 2


def borrowing_graph_pool(
    fn: Callable[[list[Any]], Any], device_index: int
) -> Callable[[list[Any]], Any]:
    """Wraps a compiled graph's `call` to allocate in the dead memory of the
    cudagraph tree executing on the device, between its replays.

    The graph's intermediate buffers (torch._C._cuda_borrowEmptyStrided) and
    what ops whose outputs are intermediates allocate (GRAPH_POOL_BORROW) take
    the pool's free blocks, or come from the default pool if none fits. Nothing
    allocated inside may outlive the call, and no graph of the tree may run
    inside it. That's checked on the first calls at each input shapes, or on
    every call with config.triton.borrow_cudagraph_pool_always_check.
    """
    track_replay_streams()
    if config.triton.borrow_cudagraph_pool_debug:
        _record_allocation_stacks()
    # Calls so far per input shapes, up to _CHECKED_CALLS.
    calls: dict[tuple[Any, ...], int] = {}

    @functools.wraps(fn)
    def call(args: list[Any]) -> Any:
        # Escapes come from the graph's ops at given input shapes: check the
        # first calls at each.
        key = tuple(a.shape for a in args if isinstance(a, torch.Tensor))
        borrower = _begin_borrow(device_index)
        if borrower is None:
            return fn(args)
        n = calls.get(key, 0)
        if n < _CHECKED_CALLS:
            calls[key] = n + 1
        check = n < _CHECKED_CALLS or config.triton.borrow_cudagraph_pool_always_check
        completed = False
        try:
            result = fn(args)
            completed = True
        finally:
            # A call that raised may have left borrowed tensors in its
            # traceback, whatever the shapes: always check it.
            borrower.end(completed, fn, check or not completed)
        return result

    return call


class _GraphPoolBorrow:
    """Inside an active borrow scope, makes allocations on its stream borrow,
    e.g. everything an op whose outputs are intermediates allocates. Generated
    code enters it around such op calls, so __enter__ and __exit__ are C
    functions."""

    __slots__ = ()
    # Absent from builds without CUDA; GRAPH_POOL_BORROW is None there.
    if hasattr(torch._C, "_cuda_borrowEnter"):
        __enter__ = staticmethod(torch._C._cuda_borrowEnter)
        __exit__ = staticmethod(torch._C._cuda_borrowExit)


# Entered by Inductor-generated code; see PythonWrapperCodegen.borrow_prefix.
GRAPH_POOL_BORROW = (
    _GraphPoolBorrow() if hasattr(torch._C, "_cuda_borrowEnter") else None
)
