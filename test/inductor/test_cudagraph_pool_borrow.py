# Owner(s): ["module: cuda graphs"]

"""Borrowing the cudagraph-tree pool's dead memory for the temporaries of
non-cudagraphed regions: cudagraph_trees.borrowing_graph_pool (through
_begin_borrow and _end_borrow for eager regions, which borrow with _empty as
generated code does for its intermediates) and
torch._inductor.config.borrow_cudagraph_pool.
"""

import contextlib
import random
import threading
import unittest
from collections.abc import Callable, Generator
from unittest import mock

import torch
from torch._inductor import cudagraph_trees
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


_GIB = 1 << 30


# x is [R, C] fp32 = 256 MiB. Each tree graph's [R, 8C] intermediate is 2 GiB and
# dies inside the graph, so ~2 GiB of the pool is free between replays.
_R, _C = 1 << 16, 1 << 10


_BORROW: dict[str, Callable[..., object] | bool | int | str] = {
    "borrow_cudagraph_pool": True
}


Fn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@torch.library.custom_op("borrow_test::double", mutates_args=())
def _double(x: torch.Tensor) -> torch.Tensor:
    return x * 2


@_double.register_fake
def _double_fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


# A tree function a custom op runs (for the nested-call test).
_TREE_FN: list[Callable[[torch.Tensor], torch.Tensor]] = []


@torch.library.custom_op("borrow_test::run_tree", mutates_args=())
def _run_tree(x: torch.Tensor) -> torch.Tensor:
    return _TREE_FN[0](x).clone()


@_run_tree.register_fake
def _run_tree_fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


# Stands in for a library op that caches a tensor it allocated.
_LIB_CACHE: list[torch.Tensor] = []


@torch.library.custom_op("borrow_test::caching_scale", mutates_args=())
def _caching_scale(x: torch.Tensor) -> torch.Tensor:
    scratch = x * 2
    _LIB_CACHE.append(scratch)
    return scratch + 1


@_caching_scale.register_fake
def _caching_scale_fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


def _graph_a(x: torch.Tensor, wa: torch.Tensor, wb: torch.Tensor) -> torch.Tensor:
    return torch.relu(x @ wa) @ wb


def _graph_b(z: torch.Tensor, wa: torch.Tensor, wb: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(z @ wa) @ wb


def _region(y: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    return torch.relu(y @ w_up) @ w_down  # 1 GiB [R, 4C] intermediate


def _region_aliasing_outputs(
    y: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    h = _region(y, w_up, w_down)
    return h[:, : _C // 2], torch.ops.borrow_test.double(h)


def _pool_bytes(pool: tuple[int, int]) -> tuple[int, int]:
    """(reserved, allocated) bytes of one private pool."""
    reserved = allocated = 0
    for segment in torch.cuda.memory_snapshot():
        if tuple(segment["segment_pool_id"]) == pool:
            reserved += segment["total_size"]
            allocated += segment["allocated_size"]
    return reserved, allocated


def _pool_segments(
    pool: tuple[int, int], stream: int | None = None
) -> list[tuple[int, int]]:
    """(start, end) of one private pool's segments, optionally of one stream."""
    return [
        (s["address"], s["address"] + s["total_size"])
        for s in torch.cuda.memory_snapshot()
        if tuple(s["segment_pool_id"]) == pool
        and (stream is None or s["stream"] == stream)
    ]


def _in_segments(t: torch.Tensor, segments: list[tuple[int, int]]) -> bool:
    ptr = t.untyped_storage().data_ptr()
    return any(start <= ptr < end for start, end in segments)


def _in_pool(t: torch.Tensor, pool: tuple[int, int]) -> bool:
    ptr = t.data_ptr()
    return any(
        s["address"] <= ptr < s["address"] + s["total_size"]
        for s in torch.cuda.memory_snapshot()
        if tuple(s["segment_pool_id"]) == pool
    )


Region = Callable[..., torch.Tensor | tuple[torch.Tensor, ...]]


def _empty(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """A buffer allocated as a borrowing graph allocates its intermediates."""
    stride, step = [], 1
    for n in reversed(shape):
        stride.append(step)
        step *= n
    return torch._C._cuda_borrowEmptyStrided(
        tuple(shape), tuple(reversed(stride)), dtype
    )


def _cat(ts: list[torch.Tensor]) -> torch.Tensor:
    shape = (ts[0].shape[0], sum(t.shape[1] for t in ts))
    return torch.cat(ts, dim=1, out=_empty(*shape))


def _manager() -> cudagraph_trees.CUDAGraphTreeManager:
    manager = cudagraph_trees.get_manager(0, create_if_none_exists=False)
    if manager is None:
        raise AssertionError("expected a cudagraph tree on device 0")
    return manager


def _run_on_tree_stream(test: TestCase) -> None:
    """Regions borrow only on the tree's stream: run the test on it."""
    ctx = torch.cuda.stream(cudagraph_trees.get_cudagraph_tree_stream(0))
    ctx.__enter__()
    test.addCleanup(ctx.__exit__, None, None, None)


@contextlib.contextmanager
def _borrow(device_index: int = 0) -> Generator[bool, None, None]:
    """An eager region borrowing as a borrowing graph's call does."""
    cudagraph_trees.track_replay_streams()
    state = cudagraph_trees._begin_borrow(device_index)
    if state is None:
        yield False
        return
    completed = False
    try:
        yield True
        completed = True
    finally:
        cudagraph_trees._end_borrow(state, completed)


class _Tree:
    """Graph a, then an eager or compiled region, then graph b, per step."""

    def __init__(self, region: Region) -> None:
        torch.manual_seed(0)
        self.x = torch.randn(_R, _C, device="cuda")
        self.wa = torch.randn(_C, 8 * _C, device="cuda") / 32
        self.wb = torch.randn(8 * _C, _C, device="cuda") / 90
        self.w_up = torch.randn(_C, 4 * _C, device="cuda") / 32
        self.w_down = torch.randn(4 * _C, _C, device="cuda") / 64
        self.a = torch.compile(_graph_a, mode="reduce-overhead")
        self.b = torch.compile(_graph_b, mode="reduce-overhead")
        for _ in range(3):  # warm up, record, execute
            self.run_b(self.region_out(region, self.run_a()))
        torch.cuda.synchronize()
        # Drop the eager pool's cached blocks, so a region that doesn't borrow
        # has to reserve new memory.
        torch.cuda.empty_cache()
        manager = _manager()
        self.pool: tuple[int, int] = manager.cuda_graphs_thread_pool

    def run_a(self) -> torch.Tensor:
        torch.compiler.cudagraph_mark_step_begin()
        return self.a(self.x, self.wa, self.wb)

    def run_b(self, z: torch.Tensor) -> torch.Tensor:
        return self.b(z, self.wa, self.wb)

    def region_out(self, region: Region, y: torch.Tensor) -> torch.Tensor:
        out = region(y, self.w_up, self.w_down)
        return out[-1] if isinstance(out, tuple) else out


def _copy(y: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    return y * 1.0


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TreeStreamTest(TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_stream_fetched_at_the_start_of_the_loop(self) -> None:
        # A program fetches the tree's stream before any compiled call created
        # the tree, and runs its whole loop on it: the tree warms up, records
        # and replays on that stream, and regions on it borrow.
        torch._dynamo.reset()
        cudagraph_trees.reset_cudagraph_trees()
        torch.cuda.empty_cache()
        cudagraph_trees.track_replay_streams()
        self.assertIsNone(cudagraph_trees.get_manager(0, create_if_none_exists=False))
        stream = cudagraph_trees.get_cudagraph_tree_stream(0)
        with torch.cuda.stream(stream):
            tree = _Tree(_copy)
            self.assertIs(_manager().stream, stream)
            for _ in range(2):
                y = tree.run_a()
                y_ref = y.clone()
                with _borrow(0) as borrowed:
                    z = torch.mean(_cat([y, y]).view(_R, 2, _C), dim=1)
                self.assertTrue(borrowed)
                torch.testing.assert_close(z, y_ref)
                tree.run_b(z)
        # The stream outlives a reset: a loop already on it keeps borrowing.
        cudagraph_trees.reset_cudagraph_trees()
        self.assertIs(cudagraph_trees.get_cudagraph_tree_stream(0), stream)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class AllocatorBorrowScopeTest(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self) -> None:
        torch._dynamo.reset()
        cudagraph_trees.reset_cudagraph_trees()
        torch.cuda.empty_cache()
        cudagraph_trees.track_replay_streams()
        _run_on_tree_stream(self)
        self.tree = _Tree(_copy)

    def test_temporaries_that_fit_reserve_nothing(self) -> None:
        y = self.tree.run_a()
        y_before = y.clone()
        z = torch.empty_like(y)
        reserved = torch.cuda.memory_reserved()
        pool_reserved, _ = _pool_bytes(self.tree.pool)
        with _borrow(0) as borrowed:
            wide = _cat([y, y, y, y])  # 1 GiB
            squashed = torch.tanh(wide, out=_empty(*wide.shape))  # 1 GiB
            inside = _pool_bytes(self.tree.pool)
            torch.mean(squashed.view(_R, 4, _C), dim=1, out=z)
            del wide, squashed
        # Entering the scope checkpoints the pool, so compare with the state after it.
        after = _pool_bytes(self.tree.pool)
        self.assertTrue(borrowed)
        self.assertEqual(torch.cuda.memory_reserved(), reserved)
        self.assertEqual(inside[0], pool_reserved)
        self.assertGreaterEqual(inside[1] - after[1], 2 * _GIB)
        out = self.tree.run_b(z)
        self.assertTrue(torch.equal(y, y_before))
        expected = _graph_b(torch.tanh(y_before), self.tree.wa, self.tree.wb)
        torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)

    def test_overflow_falls_back_to_eager_pool(self) -> None:
        y = self.tree.run_a()
        y_ref = y.clone()
        pool_reserved, _ = _pool_bytes(self.tree.pool)
        reserved = torch.cuda.memory_reserved()
        # 1 GiB each, 1 GiB more in total than the whole pool.
        count = pool_reserved // _GIB + 2
        with _borrow(0) as borrowed:
            temps = [_cat([y, y, y, y]) for _ in range(count)]
            pool_inside, _ = _pool_bytes(self.tree.pool)
            grown = torch.cuda.memory_reserved() - reserved
            in_pool = sum(_in_pool(t, self.tree.pool) for t in temps)
            # Misses come from the default pool.
            spilled_pools = {
                tuple(s["segment_pool_id"])
                for s in torch.cuda.memory_snapshot()
                for t in temps
                if not _in_pool(t, self.tree.pool)
                and s["address"] <= t.data_ptr() < s["address"] + s["total_size"]
            }
            del temps
        self.assertTrue(borrowed)
        self.assertEqual(spilled_pools, {(0, 0)})
        self.assertEqual(pool_inside, pool_reserved)
        self.assertGreater(in_pool, 0)
        self.assertGreaterEqual(grown, _GIB)
        self.assertLess(grown, count * _GIB)
        self.assertTrue(torch.equal(y, y_ref))
        out = self.tree.run_b(y)
        expected = _graph_b(y_ref, self.tree.wa, self.tree.wb)
        torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)
        # The tree's own recordings can still grow the pool afterwards.
        half = y[: _R // 2].clone()
        torch.testing.assert_close(
            self.tree.run_b(half),
            _graph_b(half, self.tree.wa, self.tree.wb),
            rtol=1e-3,
            atol=1e-3,
        )

    def test_escaping_allocation_raises(self) -> None:
        y = self.tree.run_a()
        kept = None
        with self.assertRaisesRegex(RuntimeError, "outlived the borrow scope"):
            with _borrow(0):
                kept = _empty(_GIB // 4)
        self.assertIsNotNone(kept)
        # Caught, the escape still blocks replays until it is dropped.
        with self.assertRaisesRegex(RuntimeError, "outlived the borrow scope"):
            self.tree.run_b(y)
        del kept
        self.tree.run_b(y)

    def test_escape_of_a_small_allocation_raises(self) -> None:
        # The check compares the pool's free bytes, so any size counts.
        y = self.tree.run_a()
        kept = None
        with self.assertRaisesRegex(RuntimeError, "outlived the borrow scope"):
            with _borrow(0):
                temp = _empty(_GIB // 4)
                kept = _empty(1 << 20)  # 4 MiB
                self.assertTrue(_in_pool(kept, self.tree.pool))
                del temp
        del kept
        self.tree.run_b(y)

    def test_storage_owned_pool_block_stops_borrowing_until_freed(self) -> None:
        y = self.tree.run_a()
        manager = _manager()
        with _borrow(0) as borrowed:  # y's block is allocated in the view now
            self.assertTrue(borrowed)
        # A storage owning a block of the pool, as after a failed recording.
        torch._C._cuda_beginAllocateCurrentThreadToPool(0, self.tree.pool)
        try:
            with torch.cuda.stream(manager.stream):
                owned = torch.empty(1 << 20, device="cuda")
        finally:
            torch._C._cuda_endAllocateToPool(0, self.tree.pool)
            torch._C._cuda_releasePool(0, self.tree.pool)
        torch.cuda.current_stream().wait_stream(manager.stream)
        self.assertTrue(_in_pool(owned, self.tree.pool))
        cudagraph_trees._pool_syncs.clear()  # force a restore
        with _borrow(0) as borrowed:
            self.assertFalse(borrowed)
        del owned
        with _borrow(0) as borrowed:
            self.assertTrue(borrowed)
        self.tree.run_b(y)

    def test_tree_warmup_drops_the_pool_view(self) -> None:
        # Even with no phantoms left: the tree's allocations change the pool.
        self.tree.run_a()  # the output dies
        with _borrow(0) as borrowed:
            self.assertTrue(borrowed)
        self.assertFalse(cudagraph_trees._pool_phantoms.get(self.tree.pool))
        self.assertIn(self.tree.pool, cudagraph_trees._pool_syncs)
        other = torch.compile(lambda t: t * 5 + 1, mode="reduce-overhead")
        other(torch.randn(_R, _C, device="cuda"))  # warms up in the pool
        self.assertNotIn(self.tree.pool, cudagraph_trees._pool_syncs)

    def test_manager_finalizer_frees_phantoms(self) -> None:
        y = self.tree.run_a()  # live: its block stays a phantom
        with _borrow(0) as borrowed:
            self.assertTrue(borrowed)
        pool = self.tree.pool
        phantoms = set(cudagraph_trees._pool_phantoms[pool])
        self.assertTrue(phantoms)
        finalizer = cudagraph_trees._pool_finalizers[pool]
        self.assertFalse(finalizer.atexit)
        del y
        finalizer()  # as when the manager dies without a reset
        self.assertFalse(phantoms & cudagraph_trees._pool_allocated_ptrs(0, pool))
        self.assertNotIn(pool, cudagraph_trees._pool_phantoms)
        self.assertNotIn(pool, cudagraph_trees._pool_finalizers)

    def test_scope_on_another_pool_does_not_block_this_tree(self) -> None:
        # Trees are per thread: another thread's scope borrows another pool.
        y = self.tree.run_a()
        cudagraph_trees._borrowing_devices[0] = (-1, -1)
        try:
            self.tree.run_b(y)
        finally:
            cudagraph_trees._borrowing_devices.pop(0, None)

    def test_borrowed_block_used_on_a_side_stream(self) -> None:
        side = torch.cuda.Stream()
        results = []
        # No host syncs until the end: the side stream is still reading t when
        # the scope ends, the next replay runs, and the second scope restores.
        for _ in range(2):
            y = self.tree.run_a()
            y_ref = y.clone()
            with _borrow(0) as borrowed:
                self.assertTrue(borrowed)
                t = _cat([y, y])
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    torch.cuda._sleep(1_000_000_000)
                    t_sum = t.sum()
                t.record_stream(side)
                del t
            out = self.tree.run_b(y)
            results.append((y_ref, t_sum, out.clone()))
        torch.cuda.synchronize()
        for y_ref, t_sum, out in results:
            torch.testing.assert_close(t_sum, 2 * y_ref.sum(), rtol=1e-3, atol=1)
            torch.testing.assert_close(
                out, _graph_b(y_ref, self.tree.wa, self.tree.wb), rtol=1e-3, atol=1e-3
            )

    def test_exception_drops_borrowed_tensors_then_replays(self) -> None:
        def body() -> None:
            _ = torch.empty(_GIB // 4, device="cuda")
            raise ValueError("boom")

        y = self.tree.run_a()
        with self.assertRaises(ValueError):
            with _borrow(0) as borrowed:
                self.assertTrue(borrowed)
                body()  # its frame, so the tensor, lives on in the traceback
        # The traceback is gone, so is the tensor: replays run.
        self.tree.run_b(y)
        self.tree.run_b(self.tree.run_a())

    def test_exception_keeping_borrowed_tensors_blocks_replay(self) -> None:
        y = self.tree.run_a()
        kept = []
        with self.assertRaises(ValueError):
            with _borrow(0):
                kept.append(_empty(_GIB // 4))
                raise ValueError("boom")
        with self.assertRaisesRegex(RuntimeError, "outlived the borrow scope"):
            self.tree.run_b(y)
        # Still blocked until the tensor is dropped.
        with self.assertRaisesRegex(RuntimeError, "outlived the borrow scope"):
            self.tree.run_b(y)
        kept.clear()
        self.tree.run_b(y)

    def test_only_borrowing_allocations_borrow(self) -> None:
        y = self.tree.run_a()
        with _borrow(0) as borrowed:
            _, before = _pool_bytes(self.tree.pool)
            kept = torch.empty(_GIB // 4, device="cuda")
            _, plain = _pool_bytes(self.tree.pool)
            temp = _cat([y, y, y, y])
            _, borrowing = _pool_bytes(self.tree.pool)
            del temp
        self.assertTrue(borrowed)
        self.assertEqual(plain, before)
        self.assertGreaterEqual(borrowing - plain, _GIB)
        # A plain allocation, so outliving the scope is fine.
        self.assertFalse(_in_pool(kept, self.tree.pool))

    def test_borrowing_allocation_on_another_stream_is_plain(self) -> None:
        self.tree.run_a()
        side = torch.cuda.Stream()
        with _borrow(0) as borrowed:
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                t = _empty(_GIB // 4)
            torch.cuda.current_stream().wait_stream(side)
        self.assertTrue(borrowed)
        self.assertFalse(_in_pool(t, self.tree.pool))

    def test_borrowed_blocks_keep_the_tree_stream(self) -> None:
        manager = _manager()
        tree_stream = manager.stream.cuda_stream
        y = self.tree.run_a()
        all_segments = _pool_segments(self.tree.pool)
        self.assertEqual(_pool_segments(self.tree.pool, tree_stream), all_segments)
        with _borrow(0) as borrowed:
            self.assertEqual(torch.cuda.current_stream().cuda_stream, tree_stream)
            temp = _cat([y, y, y, y])
            self.assertTrue(_in_segments(temp, all_segments))
            self.assertEqual(_pool_segments(self.tree.pool, tree_stream), all_segments)
            del temp
        self.assertTrue(borrowed)
        self.assertEqual(_pool_segments(self.tree.pool, tree_stream), all_segments)

    def test_borrowing_allocation_outside_a_scope_is_plain(self) -> None:
        self.tree.run_a()
        t = _empty(_GIB // 4)
        self.assertFalse(_in_pool(t, self.tree.pool))

    def test_scope_off_the_replay_stream_does_not_borrow(self) -> None:
        self.tree.run_a()
        with torch.cuda.stream(torch.cuda.Stream()):
            with _borrow(0) as borrowed:
                pass
        self.assertFalse(borrowed)

    def test_tree_can_record_after_a_borrow(self) -> None:
        y = self.tree.run_a()
        with _borrow(0) as borrowed:
            temp = _cat([y, y, y, y])
            del temp
        self.assertTrue(borrowed)
        # A new input shape makes the tree checkpoint the pool and record a new
        # graph under graph a's node.
        half = y[: _R // 2].clone()
        out = self.tree.run_b(half)
        expected = _graph_b(half, self.tree.wa, self.tree.wb)
        torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)

    def test_tree_call_on_another_stream_waits_before_copying_inputs(self) -> None:
        y = self.tree.run_a()
        h = y.clone()  # not cudagraph-managed: the tree copies it in
        with _borrow(0) as borrowed:
            temp = _cat([y, y, y, y])
            del temp
        self.assertTrue(borrowed)
        side = torch.cuda.Stream()
        scope_stream = torch.cuda.current_stream().cuda_stream
        events: list[str] = []
        wait_stream = torch.cuda.Stream.wait_stream
        foreach_copy = torch._foreach_copy_

        def record_wait(stream: torch.cuda.Stream, other: torch.cuda.Stream) -> None:
            if getattr(other, "cuda_stream", None) == scope_stream:
                events.append("wait")
            wait_stream(stream, other)

        def record_copy(*args: object, **kwargs: object) -> object:
            events.append("copy")
            return foreach_copy(*args, **kwargs)

        with mock.patch.object(torch.cuda.Stream, "wait_stream", record_wait):
            with mock.patch.object(torch, "_foreach_copy_", record_copy):
                with torch.cuda.stream(side):
                    out = self.tree.run_b(h)
        torch.cuda.synchronize()
        self.assertTrue(events and events[0] == "wait", events)
        torch.testing.assert_close(
            out, _graph_b(h, self.tree.wa, self.tree.wb), rtol=1e-3, atol=1e-3
        )

    def test_output_revived_by_a_replay_is_protected(self) -> None:
        # Borrow 1 frees graph a's dead output. Replaying a brings an output
        # back at the same address while a stays the current node, so borrow 2
        # must not lend it.
        y = self.tree.run_a()
        y_ptr = y.untyped_storage().data_ptr()
        del y
        with _borrow(0) as borrowed:
            pass
        self.assertTrue(borrowed)
        y2 = self.tree.run_a()
        self.assertEqual(y2.untyped_storage().data_ptr(), y_ptr)
        y2_ref = y2.clone()
        live = _storage_range(y2)
        pool_reserved, _ = _pool_bytes(self.tree.pool)
        with _borrow(0) as borrowed:
            temps = [
                _empty(_GIB // 16).fill_(7.0)
                for _ in range(pool_reserved // (_GIB // 4) + 2)
            ]
            for t in temps:
                self.assertFalse(_overlaps(_storage_range(t), live))
            del temps, t
        self.assertTrue(borrowed)
        self.assertTrue(torch.equal(y2, y2_ref))

    def test_second_thread_does_not_borrow(self) -> None:
        self.tree.run_a()
        results: list[bool] = []

        def other_thread() -> None:
            with _borrow(0) as borrowed:
                results.append(borrowed)

        with _borrow(0) as borrowed:
            thread = threading.Thread(target=other_thread)
            thread.start()
            thread.join()
        self.assertTrue(borrowed)
        self.assertEqual(results, [False])


class ExpandableSegmentsBorrowScopeTest(AllocatorBorrowScopeTest):
    """The same cases with the graph pool built from expandable segments."""

    def setUp(self) -> None:
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")
        self.addCleanup(
            torch.cuda.memory._set_allocator_settings, "expandable_segments:False"
        )
        super().setUp()
        segments = torch.cuda.memory_snapshot()
        self.assertTrue(
            all(
                s["is_expandable"]
                for s in segments
                if tuple(s["segment_pool_id"]) == self.tree.pool
            )
        )


_VIEW_OFFSET = 3 << 18  # elements: a view starting 3 MiB into its storage


def _base_view_and_other(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    h = torch.relu(x * 2 + 1)
    return h, h[_VIEW_OFFSET:], x * 3


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class LiveOutputViewTest(TestCase):
    """An output kept alive only through a view at an offset into its storage,
    with its base output and a neighbouring output dead, survives a borrow that
    takes every free block of the pool."""

    hw_classification = HardwareClassification.CUDA

    def setUp(self) -> None:
        torch._dynamo.reset()
        cudagraph_trees.reset_cudagraph_trees()
        torch.cuda.empty_cache()
        cudagraph_trees.track_replay_streams()
        _run_on_tree_stream(self)
        self.x = torch.randn(1 << 24, device="cuda")  # 64 MiB
        self.graph = torch.compile(_base_view_and_other, mode="reduce-overhead")
        for _ in range(3):  # warm up, record, execute
            self.step()
        manager = _manager()
        self.pool: tuple[int, int] = manager.cuda_graphs_thread_pool

    def step(self) -> tuple[torch.Tensor, ...]:
        torch.compiler.cudagraph_mark_step_begin()
        return self.graph(self.x)

    def test_offset_view_of_dead_base_survives_a_full_borrow(self) -> None:
        h, view, other = self.step()
        self.assertGreater(view.storage_offset(), 0)
        self.assertEqual(
            view.untyped_storage().data_ptr(), h.untyped_storage().data_ptr()
        )
        expected = view.clone()
        storage = view.untyped_storage()
        live = (storage.data_ptr(), storage.data_ptr() + storage.nbytes())
        del h, other
        segments = _pool_segments(self.pool)

        borrowed: list[torch.Tensor] = []
        with _borrow(0) as borrowing:
            self.assertTrue(borrowing)
            # Take every free block: shrinking chunks until each size falls
            # back to the default pool.
            for numel in (1 << 24, 1 << 21, 1 << 18, 1 << 15):
                while len(borrowed) < 4096:
                    t = _empty(numel)
                    if not _in_segments(t, segments):
                        break
                    t.fill_(float("nan"))
                    borrowed.append(t)
            for t in borrowed:
                start = t.untyped_storage().data_ptr()
                end = start + t.untyped_storage().nbytes()
                self.assertTrue(end <= live[0] or start >= live[1])
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(view, expected))
            # The dead neighbour's memory (at least) was lent.
            self.assertGreater(len(borrowed), 0)
            del t
            borrowed.clear()
        self.assertTrue(torch.equal(view, expected))


class ExpandableSegmentsLiveOutputViewTest(LiveOutputViewTest):
    """The same with the graph pool built from expandable segments."""

    def setUp(self) -> None:
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")
        self.addCleanup(
            torch.cuda.memory._set_allocator_settings, "expandable_segments:False"
        )
        super().setUp()


_MIB = 1 << 20


def _storage_range(t: torch.Tensor) -> tuple[int, int]:
    storage = t.untyped_storage()
    return storage.data_ptr(), storage.data_ptr() + storage.nbytes()


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class AllocatorBorrowFuzzTest(TestCase):
    """Random allocate/free/escape sequences inside borrow scopes.

    Checks, per scope: borrowed memory never overlaps a live tree output or
    another live temporary, plain allocations stay out of the pool and
    side-stream ones out of its existing memory, an escape raises, and the
    replays after the scope still compute the right thing.
    """

    hw_classification = HardwareClassification.CUDA

    _SEEDS = 25

    def setUp(self) -> None:
        torch._dynamo.reset()
        cudagraph_trees.reset_cudagraph_trees()
        torch.cuda.empty_cache()
        cudagraph_trees.track_replay_streams()
        _run_on_tree_stream(self)
        self.tree = _Tree(_copy)

    def _one_scope(self, seed: int, side: torch.cuda.Stream) -> None:
        rng = random.Random(seed)
        tree = self.tree
        y = tree.run_a()
        y_ref = y.clone()
        live_outputs = [_storage_range(y)]
        # Memory the graphs use: segments tagged with the tree's stream. Side
        # streams' segments, made by earlier scopes, are fair game.
        manager = _manager()
        segments_before = _pool_segments(tree.pool, manager.stream.cuda_stream)
        temps: dict[int, tuple[torch.Tensor, float]] = {}
        kept: list[tuple[torch.Tensor, float]] = []
        side_allocs: list[torch.Tensor] = []
        escape = rng.random() < 0.15
        leaked: torch.Tensor | None = None
        raised = False
        next_value = 1.0
        try:
            with _borrow(0) as borrowed:
                self.assertTrue(borrowed, f"seed {seed}")
                for _ in range(rng.randint(5, 40)):
                    if temps and rng.random() < 0.4:
                        key = rng.choice(list(temps))
                        t, value = temps.pop(key)
                        self.assertTrue(bool(t.eq(value).all()), f"seed {seed}")
                        del t
                        continue
                    nbytes = rng.choice(
                        [_MIB, 3 * _MIB, 17 * _MIB, 64 * _MIB, 256 * _MIB, 700 * _MIB]
                    ) + rng.randrange(0, _MIB, 512)
                    value = next_value
                    next_value += 1.0
                    kind = rng.random()
                    if kind < 0.1:
                        kept.append(
                            (torch.full((nbytes // 4,), value, device="cuda"), value)
                        )
                    elif kind < 0.15:
                        side.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(side):
                            side_allocs.append(torch.empty(nbytes // 4, device="cuda"))
                        torch.cuda.current_stream().wait_stream(side)
                    else:
                        t = _empty(nbytes // 4).fill_(value)
                        for live in live_outputs:
                            self.assertFalse(
                                _overlaps(_storage_range(t), live),
                                f"seed {seed}: borrowed a live graph output",
                            )
                        temps[id(t)] = (t, value)
                for t, value in temps.values():
                    self.assertTrue(bool(t.eq(value).all()), f"seed {seed}")
                # Side-stream allocations don't borrow.
                for t in side_allocs:
                    self.assertFalse(_in_segments(t, segments_before), f"seed {seed}")
                torch.cuda.current_stream().wait_stream(side)
                side_allocs.clear()
                # Don't keep the last temporary alive past the scope.
                t = None
                self.assertTrue(torch.equal(y, y_ref), f"seed {seed}")
                if escape:
                    # Only a temporary in the graph pool was borrowed; the rest
                    # fell back to the eager pool.
                    leaked = next(
                        (t for t, _ in temps.values() if _in_pool(t, tree.pool)),
                        None,
                    )
                    escape = leaked is not None
                temps.clear()
        except RuntimeError as e:
            if not (escape and "outlived the borrow scope" in str(e)):
                raise
            raised = True
        self.assertEqual(raised, escape, f"seed {seed}")
        # Free an escaped block before a replay can overwrite it.
        del leaked
        side_allocs.clear()
        for t, value in kept:
            self.assertFalse(_in_pool(t, tree.pool), f"seed {seed}")
        if rng.random() < 0.3:
            # The replay on another stream must wait for the scope's work.
            with torch.cuda.stream(side):
                out = tree.run_b(y)
            torch.cuda.current_stream().wait_stream(side)
        else:
            out = tree.run_b(y)
        for t, value in kept:
            self.assertTrue(bool(t.eq(value).all()), f"seed {seed}")
        self.assertTrue(torch.equal(y, y_ref), f"seed {seed}")
        expected = _graph_b(y_ref, tree.wa, tree.wb)
        torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)

    def test_fuzz_scopes(self) -> None:
        side = torch.cuda.Stream()
        for seed in range(self._SEEDS):
            self._one_scope(seed, side)
        torch.cuda.synchronize()


class ExpandableSegmentsBorrowFuzzTest(AllocatorBorrowFuzzTest):
    _SEEDS = 10

    def setUp(self) -> None:
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")
        self.addCleanup(
            torch.cuda.memory._set_allocator_settings, "expandable_segments:False"
        )
        super().setUp()


_PARITY_OUTPUTS = 48


def _parity_outputs(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return tuple(x * (i + 1) for i in range(_PARITY_OUTPUTS))


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class BatchedLivenessTest(TestCase):
    """_cuda_cudagraphDeadOutputs agrees with the Python liveness check."""

    hw_classification = HardwareClassification.CUDA

    def _check(self, requires_grad: bool) -> None:
        torch._dynamo.reset()
        cudagraph_trees.reset_cudagraph_trees()
        torch.cuda.empty_cache()
        cudagraph_trees.track_replay_streams()
        x = torch.randn(1 << 16, device="cuda", requires_grad=requires_grad)
        graph = torch.compile(_parity_outputs, mode="reduce-overhead")
        rng = random.Random(0)
        compared = slow_total = dead_total = 0
        for step in range(24):
            torch.compiler.cudagraph_mark_step_begin()
            outs = list(graph(x))
            if step < 3:
                continue
            manager = _manager()
            node = manager.current_node
            if not isinstance(node, cudagraph_trees.CUDAGraphNode):
                raise AssertionError(f"expected a recorded node, got {node}")
            # Drop a random subset; keep some as views, which hold the storage.
            kept = []
            for t in outs:
                r = rng.random()
                if r < 0.3:
                    kept.append(t)
                elif r < 0.45:
                    kept.append(t[1:])
            del outs, t
            entries = cudagraph_trees._checkpoint_outputs(node)
            # The C++ check may detach stale grad_fns (as check_refcount does);
            # the Python check below then sees the same state.
            dead, slow = torch._C._cuda_cudagraphDeadOutputs(entries)
            dead_set, slow_set = set(dead), set(slow)
            for k, (weakrefs, i, _, _, _) in enumerate(entries):
                if k in slow_set:
                    continue
                python_dead = not cudagraph_trees.is_live(weakrefs[i])
                self.assertEqual(k in dead_set, python_dead, f"step {step} entry {k}")
                compared += 1
            slow_total += len(slow)
            dead_total += len(dead)
            del kept
        print(
            f"batched liveness parity (requires_grad={requires_grad}): "
            f"{compared} entries compared, {dead_total} dead, {slow_total} deferred"
        )
        self.assertGreater(dead_total, 0)
        self.assertEqual(slow_total, 0)

    def test_matches_python_without_grad(self) -> None:
        self._check(False)

    def test_matches_python_with_grad(self) -> None:
        self._check(True)


if __name__ == "__main__":
    run_tests()
