# Owner(s): ["module: cuda graphs"]

"""Borrowing the cudagraph-tree pool's dead memory for the temporaries of
non-cudagraphed regions: cudagraph_pool_borrow.borrowing_graph_pool (through
_begin_borrow and PoolBorrower.end for eager regions, which borrow with _empty as
generated code does for its intermediates) and
torch._inductor.config.triton.borrow_cudagraph_pool.
"""

import contextlib
import os
import random
import subprocess
import sys
import threading
import unittest
from collections.abc import Callable, Generator
from unittest import mock

import torch
from torch._inductor import cudagraph_pool_borrow, cudagraph_trees
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    serialTest,
    TestCase,
)


_GIB = 1 << 30


# x is [R, C] fp32 = 256 MiB. Each tree graph's [R, 8C] intermediate is 2 GiB and
# dies inside the graph, so ~2 GiB of the pool is free between replays.
_R, _C = 1 << 16, 1 << 10


_CUBLAS_CACHE_SCRIPT = """
import torch
from torch._inductor import cudagraph_pool_borrow, cudagraph_trees

def f(x, w):
    return torch.relu(x @ w) @ w.t()  # 128 MiB intermediate, dead after the graph

cudagraph_pool_borrow.track_replay_streams()
with torch.cuda.stream(cudagraph_trees.get_cudagraph_tree_stream(0)):
    x = torch.randn(4096, 1024, device="cuda")
    w = torch.randn(1024, 8192, device="cuda") / 32
    g = torch.compile(f, mode="reduce-overhead")
    for _ in range(4):  # warm up, record, execute
        torch.compiler.cudagraph_mark_step_begin()
        y = g(x, w)
    borrower = cudagraph_pool_borrow._begin_borrow(0)
    assert borrower is not None, "did not borrow"
    completed = False
    try:
        with cudagraph_pool_borrow.GRAPH_POOL_BORROW:
            z = torch.mm(y, y.t())
        del z
        completed = True
    finally:
        borrower.end(completed)
print("borrowed ok")
"""


def _graph_a(x: torch.Tensor, wa: torch.Tensor, wb: torch.Tensor) -> torch.Tensor:
    return torch.relu(x @ wa) @ wb


def _graph_b(z: torch.Tensor, wa: torch.Tensor, wb: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(z @ wa) @ wb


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
    cudagraph_pool_borrow.track_replay_streams()
    state = cudagraph_pool_borrow._begin_borrow(device_index)
    if state is None:
        yield False
        return
    completed = False
    try:
        yield True
        completed = True
    finally:
        state.end(completed)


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
        cudagraph_pool_borrow.track_replay_streams()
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

    def test_cublas_workspace_cache_not_borrowed(self) -> None:
        # With TORCH_CUBLAS_WORKSPACE_CACHE, cuBLAS caches a workspace per
        # (handle, stream) on first use, and the tree clears them when it
        # records; a borrowed op must not be the one that creates it.
        result = subprocess.run(
            [sys.executable, "-c", _CUBLAS_CACHE_SCRIPT],
            env={**os.environ, "TORCH_CUBLAS_WORKSPACE_CACHE": "1"},
            capture_output=True,
            text=True,
            timeout=900,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-4000:])
        self.assertIn("borrowed ok", result.stdout)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class AllocatorBorrowScopeTest(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self) -> None:
        torch._dynamo.reset()
        cudagraph_trees.reset_cudagraph_trees()
        torch.cuda.empty_cache()
        cudagraph_pool_borrow.track_replay_streams()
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
        # The tree can still record (and grow the pool) after a borrow.
        half = y[: _R // 2].clone()
        torch.testing.assert_close(
            self.tree.run_b(half),
            _graph_b(half, self.tree.wa, self.tree.wb),
            rtol=1e-3,
            atol=1e-3,
        )

    def test_escape_raises_and_blocks_replays_until_dropped(self) -> None:
        # The check compares the pool's free bytes, so a small escape counts.
        y = self.tree.run_a()
        kept = None
        with self.assertRaisesRegex(RuntimeError, "outlived the borrow scope"):
            with _borrow(0):
                temp = _empty(_GIB // 4)
                kept = _empty(1 << 20)  # 4 MiB
                self.assertTrue(_in_pool(kept, self.tree.pool))
                del temp
        with self.assertRaisesRegex(RuntimeError, "outlived the borrow scope"):
            self.tree.run_b(y)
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
        manager.borrow_state.sync = None  # force a restore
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
        state = _manager().borrow_state
        self.assertFalse(state.phantoms)
        self.assertIsNotNone(state.sync)
        other = torch.compile(lambda t: t * 5 + 1, mode="reduce-overhead")
        other(torch.randn(_R, _C, device="cuda"))  # warms up in the pool
        self.assertIsNone(state.sync)

    def test_manager_finalizer_frees_phantoms(self) -> None:
        y = self.tree.run_a()  # live: its block stays a phantom
        with _borrow(0) as borrowed:
            self.assertTrue(borrowed)
        pool = self.tree.pool
        state = _manager().borrow_state
        phantoms = set(state.phantoms)
        self.assertTrue(phantoms)
        finalizer = state.finalizer
        self.assertFalse(finalizer.atexit)
        del y
        finalizer()  # as when the manager dies without a reset
        self.assertFalse(phantoms & cudagraph_pool_borrow._pool_block_ptrs(0, pool))
        self.assertFalse(state.phantoms)

    # Graph b's 2 GiB intermediate needs more than CI's per-process memory cap.
    @serialTest()
    def test_borrowed_block_still_used_on_a_side_stream_raises(self) -> None:
        # Freed while another stream still reads it (record_stream), the block
        # could be overwritten by the next replay.
        side = torch.cuda.Stream()
        y = self.tree.run_a()
        y_ref = y.clone()
        with self.assertRaisesRegex(RuntimeError, "record_stream"):
            with _borrow(0) as borrowed:
                self.assertTrue(borrowed)
                t = _cat([y, y])
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    torch.cuda._sleep(2_000_000_000)  # still running at scope end
                    t.sum()
                t.record_stream(side)
                del t
        torch.cuda.synchronize()
        torch.empty(1, device="cuda")  # lets the allocator free the block
        out = self.tree.run_b(y)
        torch.testing.assert_close(
            out, _graph_b(y_ref, self.tree.wa, self.tree.wb), rtol=1e-3, atol=1e-3
        )

    def test_side_stream_use_finished_before_scope_end_is_clean(self) -> None:
        # Freed after record_stream, but the side stream's work already finished:
        # the block is free again, not an escape.
        side = torch.cuda.Stream()
        y = self.tree.run_a()
        y_ref = y.clone()
        with _borrow(0) as borrowed:
            self.assertTrue(borrowed)
            t = _cat([y, y])
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                t.sum()
            t.record_stream(side)
            del t
            side.synchronize()
        out = self.tree.run_b(y)
        torch.testing.assert_close(
            out, _graph_b(y_ref, self.tree.wa, self.tree.wb), rtol=1e-3, atol=1e-3
        )

    def test_escape_check_on_the_first_calls_per_input_shapes(self) -> None:
        def body(args: list[torch.Tensor]) -> torch.Tensor:
            (y,) = args
            n, c = y.shape
            return torch.mean(_cat([y, y]).view(n, 2, c), dim=1)

        call = cudagraph_pool_borrow.borrowing_graph_pool(body, 0)
        checked = []
        real_end = torch._C._cuda_borrowEnd

        def end(*args: object) -> bool:
            checked.append(args[3] is not None)
            return real_end(*args)

        with mock.patch.object(torch._C, "_cuda_borrowEnd", end):
            for half in (False, False, False, True):
                y = self.tree.run_a()
                self.tree.run_b(call([y[: _R // 2] if half else y]).repeat(2, 1)[:_R])
            with torch._inductor.config.patch(
                {"triton.borrow_cudagraph_pool_always_check": True}
            ):
                y = self.tree.run_a()
                self.tree.run_b(call([y]))
        # Checked twice per input shapes, then only with the config.
        self.assertEqual(checked, [True, True, False, True, True])

    def test_exception_in_a_scope(self) -> None:
        def body() -> None:
            _ = _empty(_GIB // 4)
            raise ValueError("boom")

        y = self.tree.run_a()
        # The borrowed tensor lives only in the traceback, which is dropped.
        with self.assertRaises(ValueError):
            with _borrow(0):
                body()
        self.tree.run_b(y)
        # A kept tensor: the check is deferred, then blocks replays until it
        # is dropped.
        y = self.tree.run_a()
        kept = []
        with self.assertRaises(ValueError):
            with _borrow(0):
                kept.append(_empty(_GIB // 4))
                raise ValueError("boom")
        with self.assertRaisesRegex(RuntimeError, "outlived the borrow scope"):
            self.tree.run_b(y)
        kept.clear()
        self.tree.run_b(y)

    def test_only_borrowing_allocations_on_the_tree_stream_borrow(self) -> None:
        y = self.tree.run_a()
        self.assertFalse(_in_pool(_empty(_GIB // 4), self.tree.pool))  # no scope
        side = torch.cuda.Stream()
        with _borrow(0) as borrowed:
            plain = torch.empty(_GIB // 4, device="cuda")
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                on_side = _empty(_GIB // 4)
            torch.cuda.current_stream().wait_stream(side)
            temp = _cat([y, y, y, y])
            self.assertTrue(_in_pool(temp, self.tree.pool))
            del temp
        self.assertTrue(borrowed)
        # Plain and side-stream allocations may outlive the scope.
        self.assertFalse(_in_pool(plain, self.tree.pool))
        self.assertFalse(_in_pool(on_side, self.tree.pool))

    def test_scope_off_the_replay_stream_does_not_borrow(self) -> None:
        self.tree.run_a()
        with torch.cuda.stream(torch.cuda.Stream()):
            with _borrow(0) as borrowed:
                pass
        self.assertFalse(borrowed)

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

    def test_output_revived_by_a_kernel_free_node_is_protected(self) -> None:
        # As above, but the node is kernel-free: it reconstructs its output at
        # the same address without a replay.
        g = torch.compile(lambda x: torch.empty_like(x), mode="reduce-overhead")

        def run() -> torch.Tensor:
            torch.compiler.cudagraph_mark_step_begin()
            return g(self.tree.x)

        for _ in range(3):  # warm up, record, execute
            y = run()
        self.assertTrue(_manager().current_node.wrapped_function.kernel_free_cudagraph)
        y_ptr = y.untyped_storage().data_ptr()
        with _borrow(0) as borrowed:
            pass
        del y
        with _borrow(0) as borrowed:
            pass
        self.assertTrue(borrowed)
        y2 = run().fill_(3.0)
        self.assertEqual(y2.untyped_storage().data_ptr(), y_ptr)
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
        self.assertTrue(torch.all(y2 == 3.0))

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
        cudagraph_pool_borrow.track_replay_streams()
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


def _storage_range(t: torch.Tensor) -> tuple[int, int]:
    storage = t.untyped_storage()
    return storage.data_ptr(), storage.data_ptr() + storage.nbytes()


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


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
        cudagraph_pool_borrow.track_replay_streams()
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
            entries = node.borrow_checkpoint.output_entries(node)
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
        self.assertGreater(compared, 0)
        self.assertGreater(dead_total, 0)
        self.assertEqual(slow_total, 0)

    def test_matches_python(self) -> None:
        self._check(False)
        self._check(True)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class WarmupRecordingBorrowTest(TestCase):
    """While the tree warms up or records, the allocator's view is live: regions
    borrow without a restore, and escapes are checked against the storages the
    tree tracks."""

    hw_classification = HardwareClassification.CUDA

    def setUp(self) -> None:
        torch._dynamo.reset()
        cudagraph_trees.reset_cudagraph_trees()
        torch.cuda.empty_cache()
        cudagraph_pool_borrow.track_replay_streams()
        _run_on_tree_stream(self)
        torch.manual_seed(0)
        self.x = torch.randn(_R, _C, device="cuda")
        self.wa = torch.randn(_C, 8 * _C, device="cuda") / 32
        self.wb = torch.randn(8 * _C, _C, device="cuda") / 90
        self.a = torch.compile(_graph_a, mode="reduce-overhead", dynamic=False)
        self.b = torch.compile(_graph_b, mode="reduce-overhead", dynamic=False)

    def _state(self) -> cudagraph_trees.ExecutionState:
        return _manager().path_state

    def test_borrows_while_warming_up_and_recording(self) -> None:
        states = []
        for _ in range(3):  # warm up, record, execute
            torch.compiler.cudagraph_mark_step_begin()
            y = self.a(self.x, self.wa, self.wb)
            states.append(self._state())
            y_ref = y.clone()
            with _borrow(0) as borrowed:
                z = torch.mean(_cat([y, y]).view(_R, 2, _C), dim=1)
            self.assertTrue(borrowed, states[-1])
            torch.testing.assert_close(z, y_ref)
            self.b(z, self.wa, self.wb)
        self.assertEqual(
            states,
            [
                cudagraph_trees.ExecutionState.WARMUP,
                cudagraph_trees.ExecutionState.RECORDING,
                cudagraph_trees.ExecutionState.EXECUTION,
            ],
        )

    def test_rerecord_after_the_pool_is_full_does_not_grow_the_eager_pool(
        self,
    ) -> None:
        for _ in range(4):
            torch.compiler.cudagraph_mark_step_begin()
            y = self.a(self.x, self.wa, self.wb)
            with _borrow(0):
                z = torch.mean(_cat([y, y, y, y]).view(_R, 4, _C), dim=1)
            self.b(z, self.wa, self.wb)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        pool = _manager().cuda_graphs_thread_pool
        # A new shape: both graphs warm up, then record, under the full pool.
        x2 = self.x[: _R // 2].clone()
        for step in range(2):
            torch.compiler.cudagraph_mark_step_begin()
            y = self.a(x2, self.wa, self.wb)
            state = self._state()
            z = torch.empty_like(y)  # the region's output: normal memory
            reserved = torch.cuda.memory_reserved()
            pool_reserved, _ = _pool_bytes(pool)
            with _borrow(0) as borrowed:
                wide = _cat([y, y, y, y])  # 512 MiB
                self.assertTrue(_in_pool(wide, pool))
                torch.mean(wide.view(_R // 2, 4, _C), dim=1, out=z)
                del wide
            self.assertTrue(borrowed, (step, state))
            self.assertIn(
                state,
                (
                    cudagraph_trees.ExecutionState.WARMUP,
                    cudagraph_trees.ExecutionState.RECORDING,
                ),
            )
            # The region reserved nothing: the eager pool didn't grow.
            self.assertEqual(
                torch.cuda.memory_reserved() - reserved,
                _pool_bytes(pool)[0] - pool_reserved,
            )
            self.b(z, self.wa, self.wb)

    def test_new_child_after_replays_keeps_live_outputs(self) -> None:
        c = torch.compile(lambda t: torch.tanh(t) * 3, mode="reduce-overhead")
        for _ in range(3):
            torch.compiler.cudagraph_mark_step_begin()
            y = self.a(self.x, self.wa, self.wb)
            self.b(y, self.wa, self.wb)
        torch.compiler.cudagraph_mark_step_begin()
        y = self.a(self.x, self.wa, self.wb)  # replays
        self.assertEqual(self._state(), cudagraph_trees.ExecutionState.EXECUTION)
        y_ref = y.clone()
        w = c(y)  # a new child of a: the tree checkpoints at a and warms up
        self.assertEqual(self._state(), cudagraph_trees.ExecutionState.WARMUP)
        w_ref = w.clone()
        pool = _manager().cuda_graphs_thread_pool
        pool_reserved, _ = _pool_bytes(pool)
        with _borrow(0) as borrowed:
            # Fill the pool's free memory and write it.
            temps = []
            for _ in range(pool_reserved // (_R * _C * 4) + 1):
                temps.append(_empty(_R, _C))
                temps[-1].fill_(7.0)
            del temps
        self.assertTrue(borrowed)
        self.assertTrue(torch.equal(y, y_ref))
        self.assertTrue(torch.equal(w, w_ref))

    def test_escape_masked_by_a_dying_tree_output_raises(self) -> None:
        torch.compiler.cudagraph_mark_step_begin()
        y = self.a(self.x, self.wa, self.wb)  # warms up: y owns a pool block
        self.assertEqual(self._state(), cudagraph_trees.ExecutionState.WARMUP)
        pool = _manager().cuda_graphs_thread_pool
        kept: list[torch.Tensor] = []
        with self.assertRaisesRegex(RuntimeError, "outlived the borrow scope"):
            with _borrow(0) as borrowed:
                self.assertTrue(borrowed)
                del y  # frees its block: the pool's free bytes go up
                kept.append(_empty(_R, _C))  # takes them back, and escapes
        self.assertTrue(_in_pool(kept[0], pool))
        with self.assertRaisesRegex(RuntimeError, "outlived the borrow scope"):
            self.b(self.x, self.wa, self.wb)
        kept.clear()
        out = self.b(self.x, self.wa, self.wb)
        torch.testing.assert_close(
            out, _graph_b(self.x, self.wa, self.wb), rtol=1e-3, atol=1e-3
        )

    def test_record_stream_block_while_recording_raises(self) -> None:
        torch.compiler.cudagraph_mark_step_begin()
        y = self.a(self.x, self.wa, self.wb)  # warms up
        self.b(y, self.wa, self.wb)
        torch.compiler.cudagraph_mark_step_begin()
        y = self.a(self.x, self.wa, self.wb)  # records
        self.assertEqual(self._state(), cudagraph_trees.ExecutionState.RECORDING)
        y_ref = y.clone()
        side = torch.cuda.Stream()
        with self.assertRaisesRegex(RuntimeError, "record_stream"):
            with _borrow(0) as borrowed:
                self.assertTrue(borrowed)
                t = _cat([y, y])
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    torch.cuda._sleep(2_000_000_000)  # still running at scope end
                    t.mul_(2)
                t.record_stream(side)
                del t  # pending free until side catches up
        torch.cuda.synchronize()
        torch.empty(1, device="cuda")  # lets the allocator free the block
        out = self.b(y, self.wa, self.wb)
        torch.testing.assert_close(
            out, _graph_b(y_ref, self.wa, self.wb), rtol=1e-3, atol=1e-3
        )


if __name__ == "__main__":
    run_tests()
