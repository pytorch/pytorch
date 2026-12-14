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
import re
import subprocess
import sys
import threading
import unittest
from collections.abc import Callable, Generator
from unittest import mock

import torch
from torch._inductor import cudagraph_pool_borrow, cudagraph_trees
from torch._inductor.utils import run_and_get_code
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


_BORROW: dict[str, Callable[..., object] | bool | int | str] = {
    "triton.borrow_cudagraph_pool": True
}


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


Fn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@torch.library.custom_op("borrow_test::double", mutates_args=())
def _double(x: torch.Tensor) -> torch.Tensor:
    return x * 2


@_double.register_fake
def _double_fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("borrow_test::add_into", mutates_args=("x",))
def _add_into(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x.add_(y)
    return y * 2


@_add_into.register_fake
def _add_into_fake(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(y)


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
class InductorBorrowTest(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self) -> None:
        torch._dynamo.reset()
        cudagraph_trees.reset_cudagraph_trees()
        torch.cuda.empty_cache()
        _run_on_tree_stream(self)

    def test_no_op_without_an_executing_tree(self) -> None:
        with _borrow(0) as borrowed:
            self.assertFalse(borrowed)

    def test_codegen_borrows_call_and_unborrows_outputs(self) -> None:
        y = torch.randn(_R, _C, device="cuda")
        w_up = torch.randn(_C, 4 * _C, device="cuda")
        w_down = torch.randn(4 * _C, _C, device="cuda")
        compiled = torch.compile(_region_aliasing_outputs, options=_BORROW)
        _, codes = run_and_get_code(compiled, y, w_up, w_down)
        code = "\n".join(codes)
        self.assertIn("call = borrowing_graph_pool(call, 0)", code)
        # The first mm's output borrows; the second's, which the view output
        # and the custom op read, doesn't.
        self.assertEqual(len(re.findall(r"= borrow_empty_strided_cuda\(", code)), 1)
        self.assertGreaterEqual(len(re.findall(r"= empty_strided_cuda\(", code)), 1)

    def test_intermediates_borrow_and_outputs_survive_replays(self) -> None:
        compiled = torch.compile(_region_aliasing_outputs, options=_BORROW)
        tree = _Tree(compiled)
        y = tree.run_a()
        reserved = torch.cuda.memory_reserved()
        view, doubled = compiled(y, tree.w_up, tree.w_down)
        grown = torch.cuda.memory_reserved() - reserved
        snapshot = (view.clone(), doubled.clone())
        out = tree.run_b(doubled)
        # Only the 256 MiB mm output and the 256 MiB doubled output are new.
        self.assertLess(grown, _GIB)
        self.assertFalse(_in_pool(view, tree.pool) or _in_pool(doubled, tree.pool))
        self.assertTrue(torch.equal(view, snapshot[0]))
        self.assertTrue(torch.equal(doubled, snapshot[1]))
        expected = _region(y, tree.w_up, tree.w_down)
        torch.testing.assert_close(doubled, 2 * expected, rtol=1e-3, atol=1e-3)
        self.assertEqual(out.shape, (_R, _C))

    def test_custom_op_on_intermediates_borrows(self) -> None:
        def region(
            y: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor
        ) -> torch.Tensor:
            return torch.ops.borrow_test.double(y @ w_up).sum(-1, keepdim=True)

        compiled = torch.compile(region, options=_BORROW)
        # Compile before the tree exists, so the call below only runs.
        _, codes = run_and_get_code(
            compiled,
            torch.randn(_R, _C, device="cuda"),
            torch.randn(_C, 4 * _C, device="cuda"),
            torch.randn(4 * _C, _C, device="cuda"),
        )
        self.assertRegex(
            "\n".join(codes),
            r"with GRAPH_POOL_BORROW: buf\d+ = torch\.ops\.borrow_test\.double",
        )
        tree = _Tree(_copy)
        y = tree.run_a()
        reserved = torch.cuda.memory_reserved()
        out = compiled(y, tree.w_up, tree.w_down)
        grown = torch.cuda.memory_reserved() - reserved
        # The 1 GiB matmul output and the op's 1 GiB output both borrow.
        self.assertLess(grown, _GIB // 2)
        torch.testing.assert_close(
            out, region(y, tree.w_up, tree.w_down), rtol=1e-3, atol=1e-1
        )
        tree.run_b(tree.run_a())

    def test_op_mutating_an_input_does_not_borrow(self) -> None:
        # The op's output is a temporary, but it mutates a graph input, which
        # escapes, so its allocations don't borrow.
        def region(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return torch.ops.borrow_test.add_into(x, y @ w).sum(-1, keepdim=True)

        compiled = torch.compile(region, options=_BORROW)
        x = torch.zeros(1024, 1024, device="cuda")
        y = torch.randn(1024, 1024, device="cuda")
        w = torch.randn(1024, 1024, device="cuda")
        out, codes = run_and_get_code(compiled, x, y, w)
        code = "\n".join(codes)
        self.assertIn("call = borrowing_graph_pool(call, 0)", code)
        self.assertIn("borrow_test.add_into", code)
        self.assertNotRegex(code, r"with GRAPH_POOL_BORROW: .*add_into")
        torch.testing.assert_close(x, y @ w, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(
            out, (2 * (y @ w)).sum(-1, keepdim=True), rtol=1e-3, atol=1e-1
        )

    def test_escape_error_names_the_graph_and_allocation_site(self) -> None:
        def region(
            y: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor
        ) -> torch.Tensor:
            # The op's output is an intermediate, so the op borrows, and the
            # tensor it caches escapes.
            return torch.ops.borrow_test.caching_scale(y * 3).sum(-1, keepdim=True)

        compiled = torch.compile(region, options=_BORROW)
        # Compile before the tree exists, so the call below only runs.
        compiled(
            torch.randn(_R, _C, device="cuda"),
            torch.randn(_C, 4 * _C, device="cuda"),
            torch.randn(4 * _C, _C, device="cuda"),
        )
        _LIB_CACHE.clear()
        tree = _Tree(_copy)
        torch.cuda.memory._record_memory_history(
            "state", context="alloc", stacks="python"
        )
        try:
            y = tree.run_a()
            with self.assertRaisesRegex(
                RuntimeError, "outlived the borrow scope"
            ) as ctx:
                compiled(y, tree.w_up, tree.w_down)
        finally:
            torch.cuda.memory._record_memory_history(None)
            _LIB_CACHE.clear()
        msg = str(ctx.exception)
        self.assertIn("graph: ", msg)
        self.assertIn("_caching_scale", msg)

    def test_misaligned_input_saved_for_backward_does_not_borrow(self) -> None:
        def region(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return torch.relu(x * w).sum(-1)  # saves x for backward

        compiled = torch.compile(region, options=_BORROW)
        w = torch.randn(_C, device="cuda", requires_grad=True)
        # Compile with an aligned x before the tree exists, so Inductor
        # assumes alignment and copies a misaligned x at run time.
        _, codes = run_and_get_code(compiled, torch.randn(_R, _C, device="cuda"), w)
        self.assertIn("copy_if_misaligned(", codes[0])
        tree = _Tree(_copy)
        x = torch.randn(_R * _C + 1, device="cuda")[1:].view(_R, _C)
        self.assertNotEqual(x.data_ptr() % 16, 0)
        borrowed: list[object] = []
        begin = cudagraph_pool_borrow._begin_borrow

        def record_begin(device: int, *args: object) -> object:
            state = begin(device, *args)
            borrowed.append(state)
            return state

        tree.run_a()
        with mock.patch.object(cudagraph_pool_borrow, "_begin_borrow", record_begin):
            out = compiled(x, w)
        self.assertTrue(borrowed and borrowed[0] is not None)
        out.sum().backward()
        w_ref = w.detach().clone().requires_grad_()
        region(x, w_ref).sum().backward()
        torch.testing.assert_close(w.grad, w_ref.grad, rtol=1e-4, atol=1e-2)

    def test_training_nested_region_borrows_and_matches_eager(self) -> None:
        @torch.compiler.nested_compile_region
        def block(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return torch.relu(h * w)  # saves its input h for backward

        def region(x: torch.Tensor, wx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            # A root intermediate only block saves: x and wx need no grad, so
            # the root saves nothing for it, and a matmul isn't recomputed.
            h = x @ wx
            # Called twice, so it stays a subgraph.
            return block(block(h, w), w).sum(-1)

        compiled = torch.compile(region, options=_BORROW)
        wx = torch.randn(_C, _C, device="cuda") / 32
        w = torch.randn(_C, device="cuda", requires_grad=True)
        # Compile before the tree exists. (Training inlines the region here; if
        # it stays a subgraph, its operands are treated as escaping.)
        compiled(torch.randn(_R, _C, device="cuda"), wx, w)
        tree = _Tree(_copy)
        x = torch.randn(_R, _C, device="cuda")
        borrowed: list[object] = []
        begin = cudagraph_pool_borrow._begin_borrow

        def record_begin(device: int, *args: object) -> object:
            state = begin(device, *args)
            borrowed.append(state)
            return state

        tree.run_a()
        with mock.patch.object(cudagraph_pool_borrow, "_begin_borrow", record_begin):
            out = compiled(x, wx, w)
        self.assertTrue(borrowed and borrowed[0] is not None)
        w.grad = None
        out.sum().backward()
        w_ref = w.detach().clone().requires_grad_()
        region(x, wx, w_ref).sum().backward()
        torch.testing.assert_close(w.grad, w_ref.grad, rtol=1e-3, atol=1e-1)

    def test_while_loop_graph_does_not_borrow(self) -> None:
        from torch._higher_order_ops.while_loop import while_loop

        def region(n: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            def cond(i: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
                return i < n

            def body(i: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
                return i + 1, x * 2

            return while_loop(cond, body, (torch.zeros_like(n), x * 1.0))[1]

        compiled = torch.compile(region, options=_BORROW, fullgraph=True)
        n = torch.tensor(0, device="cuda")
        x = torch.randn(1024, device="cuda")
        _, codes = run_and_get_code(compiled, n, x)
        code = "\n".join(codes)
        self.assertNotIn("call = borrowing_graph_pool(", code)
        tree = _Tree(_copy)
        tree.run_a()
        # The loop doesn't run, so its output is a clone made in the graph.
        torch.testing.assert_close(compiled(n, x), x)
        tree.run_b(tree.run_a())

    def test_side_stream_graph_does_not_borrow(self) -> None:
        def region(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            s = torch.cuda.Stream()
            z = x + y
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                w = z * 2
            torch.cuda.current_stream().wait_stream(s)
            return w + 1

        compiled = torch.compile(region, options=_BORROW)
        x = torch.randn(1024, device="cuda")
        y = torch.randn(1024, device="cuda")
        out, codes = run_and_get_code(compiled, x, y)
        code = "\n".join(codes)
        self.assertIn("_get_stream_by_index", code)
        self.assertNotIn("call = borrowing_graph_pool(", code)
        torch.testing.assert_close(out, (x + y) * 2 + 1)

    def test_memory_planning_graph_does_not_borrow(self) -> None:
        compiled = torch.compile(
            _region_aliasing_outputs, options={**_BORROW, "memory_planning": True}
        )
        y = torch.randn(_R, _C, device="cuda")
        _, codes = run_and_get_code(
            compiled,
            y,
            torch.randn(_C, 4 * _C, device="cuda"),
            torch.randn(4 * _C, _C, device="cuda"),
        )
        self.assertNotIn("borrowing_graph_pool", "\n".join(codes))

    def test_subgraph_outputs_do_not_borrow(self) -> None:
        @torch.compiler.nested_compile_region
        def block(
            y: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor
        ) -> torch.Tensor:
            return _region(y, w_up, w_down)

        def two_blocks(
            y: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor
        ) -> torch.Tensor:
            return block(block(y, w_up, w_down), w_up, w_down)

        compiled = torch.compile(two_blocks, options=_BORROW)
        tree = _Tree(compiled)
        y = tree.run_a()
        # Raises if a subgraph output (the root's output) was borrowed.
        out = compiled(y, tree.w_up, tree.w_down)
        self.assertFalse(_in_pool(out, tree.pool))
        snapshot = out.clone()
        tree.run_b(out)
        self.assertTrue(torch.equal(out, snapshot))
        expected = _region(_region(y, tree.w_up, tree.w_down), tree.w_up, tree.w_down)
        torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)

    def test_without_borrow_intermediates_reserve_memory(self) -> None:
        compiled = torch.compile(_region_aliasing_outputs)
        tree = _Tree(compiled)
        y = tree.run_a()
        reserved = torch.cuda.memory_reserved()
        compiled(y, tree.w_up, tree.w_down)
        self.assertGreaterEqual(torch.cuda.memory_reserved() - reserved, _GIB)

    def test_compiled_backward_borrows_and_matches_eager(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(_R, _C, device="cuda")
        w1 = (torch.randn(_C, 8 * _C, device="cuda") / 32).requires_grad_()
        w2 = (torch.randn(8 * _C, _C, device="cuda") / 90).requires_grad_()
        w_up = (torch.randn(_C, 4 * _C, device="cuda") / 32).requires_grad_()
        w_down = (torch.randn(4 * _C, _C, device="cuda") / 64).requires_grad_()
        params = (w1, w2, w_up, w_down)

        def pre(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
            return torch.relu(x @ w1) @ w2

        def post(h: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
            return torch.tanh(h @ w1) @ w2

        def step(f_pre: Fn, f_mid: Fn, f_post: Fn) -> list[torch.Tensor]:
            for w in params:
                w.grad = None
            h = f_mid(f_pre(x, w1, w2), w_up, w_down)
            f_post(h, w1, w2).square().mean().backward()
            return [w.grad.clone() for w in params if w.grad is not None]

        expected = step(pre, _region, post)
        c_pre = torch.compile(pre, mode="reduce-overhead")
        c_post = torch.compile(post, mode="reduce-overhead")
        c_mid = torch.compile(_region, options=_BORROW)
        borrow_threads: list[int] = []
        begin = cudagraph_pool_borrow._begin_borrow

        def record_begin(device: int, *args: object) -> object:
            state = begin(device, *args)
            if state is not None:
                borrow_threads.append(threading.get_ident())
            return state

        pool_reserved: list[int] = []
        with mock.patch.object(cudagraph_pool_borrow, "_begin_borrow", record_begin):
            for i in range(6):
                torch.compiler.cudagraph_mark_step_begin()
                got = step(c_pre, c_mid, c_post)
                manager = _manager()
                pool_reserved.append(_pool_bytes(manager.cuda_graphs_thread_pool)[0])
                self.assertEqual(len(got), len(params))
                for g, e in zip(got, expected):
                    torch.testing.assert_close(
                        g, e, rtol=2e-3, atol=2e-3, msg=f"step {i}"
                    )
        # The forward borrows on this thread; the backward on autograd's.
        self.assertIn(threading.get_ident(), borrow_threads)
        self.assertTrue(any(t != threading.get_ident() for t in borrow_threads))
        self.assertEqual(len(set(pool_reserved[-3:])), 1, pool_reserved)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class ChainedNodesBorrowTest(TestCase):
    """f (graph) -> h (borrows) -> g (graph) -> k (borrows), with f's output
    dying after h: both regions borrow, on different nodes, every step."""

    hw_classification = HardwareClassification.CUDA

    def setUp(self) -> None:
        _run_on_tree_stream(self)

    def test_both_regions_borrow(self) -> None:
        torch._dynamo.reset()
        cudagraph_trees.reset_cudagraph_trees()
        torch.cuda.empty_cache()
        cudagraph_pool_borrow.track_replay_streams()
        x = torch.randn(_R // 4, _C, device="cuda")

        def f(x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x * 2)

        def g(y: torch.Tensor) -> torch.Tensor:
            # Twice f's output, so it can't take f's output's freed block.
            return torch.sigmoid(torch.cat([y, y + 1], -1))

        def h(o: torch.Tensor) -> torch.Tensor:
            return (torch.tanh(o) * o).sum(-1, keepdim=True) + o

        def k(o: torch.Tensor) -> torch.Tensor:
            return (torch.exp(o) * o).mean(-1, keepdim=True) - o

        def step(cf: Fn, cg: Fn, ch: Fn, ck: Fn) -> torch.Tensor:
            o1 = cf(x)
            a = ch(o1)
            del o1
            o2 = cg(a)
            return ck(o2)

        expected = step(f, g, h, k)
        cf = torch.compile(f, mode="reduce-overhead")
        cg = torch.compile(g, mode="reduce-overhead")
        ch = torch.compile(h, options=_BORROW)
        ck = torch.compile(k, options=_BORROW)
        begin = cudagraph_pool_borrow._begin_borrow
        results: list[bool] = []

        def record_begin(device: int, *args: object) -> object:
            state = begin(device, *args)
            results.append(state is not None)
            return state

        with mock.patch.object(cudagraph_pool_borrow, "_begin_borrow", record_begin):
            for i in range(6):
                torch.compiler.cudagraph_mark_step_begin()
                results.clear()
                got = step(cf, cg, ch, ck)
                torch.testing.assert_close(got, expected, msg=f"step {i}")
        # The last step: both h and k borrowed.
        self.assertEqual(results, [True, True])


@torch.library.custom_op(
    "borrow_test::flip_unsafe", mutates_args=(), tags=(torch._C.Tag.cudagraph_unsafe,)
)
def _flip_unsafe(x: torch.Tensor) -> torch.Tensor:
    return torch.flip(x, [0]) + 1


@_flip_unsafe.register_fake
def _flip_unsafe_fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class PartitionedGraphBorrowTest(TestCase):
    """A graph with cudagraphed partitions replays tree graphs in the middle of
    its call, so it must not borrow; and a tree call inside a scope raises."""

    hw_classification = HardwareClassification.CUDA

    def setUp(self) -> None:
        torch._dynamo.reset()
        cudagraph_trees.reset_cudagraph_trees()
        torch.cuda.empty_cache()
        cudagraph_pool_borrow.track_replay_streams()
        _run_on_tree_stream(self)

    def test_cudagraphed_partitions_do_not_borrow(self) -> None:
        x = torch.randn(_R // 4, _C, device="cuda")
        w = torch.randn(_C, _C, device="cuda") / _C**0.5

        def fn(x: torch.Tensor) -> torch.Tensor:
            a = torch.relu(x @ w) * 3
            # Reads a's rows in reverse: wrong if its output overlaps a.
            b = torch.ops.borrow_test.flip_unsafe(a)
            return torch.sigmoid(b @ w) + 1

        expected = fn(x)
        compiled = torch.compile(
            fn,
            options={
                "triton.cudagraphs": True,
                "graph_partition": True,
                "triton.borrow_cudagraph_pool": True,
            },
        )
        begin = cudagraph_pool_borrow._begin_borrow
        results: list[bool] = []

        def record_begin(device: int, *args: object) -> object:
            state = begin(device, *args)
            results.append(state is not None)
            return state

        with mock.patch.object(cudagraph_pool_borrow, "_begin_borrow", record_begin):
            for i in range(6):
                torch.compiler.cudagraph_mark_step_begin()
                got = compiled(x)
                torch.testing.assert_close(got, expected, msg=f"step {i}")
        self.assertNotIn(True, results)

    def test_tree_checkpoints_at_another_node_after_a_borrow(self) -> None:
        def f(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            t = x * 2
            return t + 1, t * 3

        cf = torch.compile(f, mode="reduce-overhead")
        cg = torch.compile(lambda y: y * 5, mode="reduce-overhead")
        ch = torch.compile(lambda z: z - 1, mode="reduce-overhead")
        x = torch.randn(_R // 4, _C, device="cuda")

        def step() -> tuple[torch.Tensor, bool]:
            torch.compiler.cudagraph_mark_step_begin()
            y, e = cf(x)
            # e is live in the borrow, so the restore re-allocates its block;
            # it dies before g, so g's checkpoint doesn't have it.
            with _borrow(0) as borrowed:
                tmp = _cat([y, y])
                del tmp
            del e
            return cg(y), borrowed

        for _ in range(3):  # warm up, record, execute
            out, borrowed = step()
        self.assertTrue(borrowed)
        manager = _manager()
        # Warming up a new child of g checkpoints the tree at g.
        z = ch(out)
        torch.testing.assert_close(z, (x * 2 + 1) * 5 - 1)
        self.assertFalse(manager.borrow_state.phantoms)

    def test_output_live_across_two_scopes_in_a_generation(self) -> None:
        # y is live at both scopes, at different nodes, in one generation.
        cf = torch.compile(lambda x: x * 2, mode="reduce-overhead")
        cg = torch.compile(lambda z: z + 1, mode="reduce-overhead")
        x = torch.randn(_R // 4, _C, device="cuda")

        def step() -> tuple[torch.Tensor, torch.Tensor, bool]:
            torch.compiler.cudagraph_mark_step_begin()
            y = cf(x)
            with _borrow(0) as first:
                tmp = _cat([y, y])
                del tmp
            z = cg(y * 1.0)
            with _borrow(0) as second:
                tmp = _cat([y, y])
                del tmp
            return y, z, first and second

        for i in range(4):  # warm up, record, execute twice
            y, z, both = step()
            if i < 3:
                # A previous step's live output outside a node's checkpoint
                # keeps that node from borrowing.
                del y, z
        self.assertTrue(both)
        torch.testing.assert_close(y, x * 2)
        torch.testing.assert_close(z, x * 2 + 1)

    def test_aliased_outputs_dying_between_borrows(self) -> None:
        # a's two outputs share a block; they're live in the borrow at a and
        # dead by the borrow at b, whose checkpoint doesn't have the block.
        def f(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            t = x * 2
            return t, t[0]

        cf = torch.compile(f, mode="reduce-overhead")
        # Small, so its recording doesn't take a's freed block.
        cg = torch.compile(lambda k: k.sum(-1), mode="reduce-overhead")
        x = torch.randn(_R // 4, _C, device="cuda")

        def step() -> tuple[torch.Tensor, bool]:
            torch.compiler.cudagraph_mark_step_begin()
            a, a_row = cf(x)
            keep = a + 0
            with _borrow(0):
                tmp = _cat([keep, keep])
                del tmp
            del a, a_row
            b = cg(keep)
            with _borrow(0) as borrowed:
                tmp = _cat([keep, keep])
                del tmp
            return b, borrowed

        for _ in range(4):  # warm up, record, execute twice
            b, borrowed = step()
        self.assertTrue(borrowed)
        torch.testing.assert_close(b, (x * 2).sum(-1), rtol=1e-4, atol=1e-2)

    def test_tree_call_from_a_borrowing_graph_raises(self) -> None:
        x = torch.randn(_R // 4, _C, device="cuda")
        graph = torch.compile(lambda t: torch.relu(t) * 2, mode="reduce-overhead")
        _TREE_FN[:] = [graph]
        region = torch.compile(
            lambda t: torch.ops.borrow_test.run_tree(t * 3) + 1, options=_BORROW
        )
        region(x)  # compile before the tree exists
        for _ in range(3):
            torch.compiler.cudagraph_mark_step_begin()
            graph(x)
        with self.assertRaisesRegex(RuntimeError, "inside a graph borrowing"):
            region(x)
        _TREE_FN.clear()
        # The tree still runs afterwards.
        torch.compiler.cudagraph_mark_step_begin()
        torch.testing.assert_close(graph(x), torch.relu(x) * 2)

    def test_tree_call_inside_scope_raises(self) -> None:
        x = torch.randn(_R // 4, _C, device="cuda")
        graph = torch.compile(lambda t: torch.relu(t) * 2, mode="reduce-overhead")
        for _ in range(3):
            torch.compiler.cudagraph_mark_step_begin()
            out = graph(x)
        with _borrow(0) as borrowed:
            self.assertTrue(borrowed)
            with self.assertRaisesRegex(RuntimeError, "inside a graph borrowing"):
                graph(x)
        torch.testing.assert_close(out, torch.relu(x) * 2)


@torch.library.custom_op("borrow_test::pair", mutates_args=())
def _pair(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return x * 2, x + 1


@_pair.register_fake
def _pair_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(x)


@torch.compiler.nested_compile_region
def _block(t: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    return torch.relu(t @ w_up) @ w_down + t


def _index_put(t: torch.Tensor) -> torch.Tensor:
    idx = torch.arange(0, t.shape[0], 7, device=t.device)
    return t.index_put((idx,), t[idx] * -1.0, accumulate=True)


# Each maps [R, C] fp32 tensors to [R, C] fp32 tensors (pair: two of them).
_FUZZ_OPS: dict[str, Callable[..., torch.Tensor | tuple[torch.Tensor, ...]]] = {
    "pointwise": lambda t, w_up, w_down: torch.relu(t) * 0.5 + 0.25,
    "mlp": lambda t, w_up, w_down: torch.relu(t @ w_up) @ w_down,
    # Concat: the inputs are computed straight into the output (NonOwningLayout).
    "cat": lambda t, w_up, w_down: torch.cat(
        [t[:, : _C // 2] * 2, t[:, _C // 2 :] + 1], dim=1
    ),
    "double": lambda t, w_up, w_down: torch.ops.borrow_test.double(t),
    # A fallback returning a tuple (MultiOutput).
    "pair": lambda t, w_up, w_down: torch.ops.borrow_test.pair(t),
    "sort": lambda t, w_up, w_down: torch.sort(t, dim=1).values,
    "index_put": lambda t, w_up, w_down: _index_put(t),
    "transpose": lambda t, w_up, w_down: (t.t() * 0.5).t(),
    # A nested_compile_region subgraph.
    "block": _block,
}


_FUZZ_VIEWS: list[Callable[[torch.Tensor], torch.Tensor]] = [
    lambda t: t,
    lambda t: t[:, : _C // 2],
    lambda t: t.t(),
    lambda t: t.reshape(-1),
    lambda t: t[::2],
    lambda t: t.unsqueeze(0),
    lambda t: t.view(torch.int32),
]


Program = tuple[list[tuple[str, int]], list[tuple[int, int]]]


def _random_program(rng: random.Random) -> Program:
    """Ops on the input and earlier results, then views of some results."""
    n_values = 1
    ops = []
    for _ in range(rng.randint(2, 6)):
        op = rng.choice(list(_FUZZ_OPS))
        ops.append((op, rng.randrange(n_values)))
        n_values += 2 if op == "pair" else 1
    outputs = [
        (rng.randrange(1, n_values), rng.randrange(len(_FUZZ_VIEWS)))
        for _ in range(rng.randint(1, 3))
    ]
    return ops, outputs


def _program_fn(
    program: Program,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, ...]]:
    ops, outputs = program

    def fn(
        y: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        values = [y]
        for op, src in ops:
            result = _FUZZ_OPS[op](values[src], w_up, w_down)
            values.extend(result if isinstance(result, tuple) else (result,))
        return tuple(_FUZZ_VIEWS[view](values[i]) for i, view in outputs)

    return fn


def _as_float(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.float32) if t.dtype == torch.int32 else t


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class InductorBorrowFuzzTest(TestCase):
    """Random graphs whose outputs view or alias intermediates in many ways.

    If the escape analysis misses an alias, the scope raises "outlived the borrow
    scope"; if an output sits in borrowed memory anyway, the replay after it
    changes the output. Both fail the test.
    """

    hw_classification = HardwareClassification.CUDA

    _PROGRAMS = 16
    _STEPS = 3

    def setUp(self) -> None:
        _run_on_tree_stream(self)

    def test_fuzz_programs(self) -> None:
        begin = cudagraph_pool_borrow._begin_borrow
        for seed in range(self._PROGRAMS):
            rng = random.Random(1000 + seed)
            program = _random_program(rng)
            options = dict(_BORROW)
            options["graph_partition"] = rng.random() < 0.5
            msg = f"seed {seed}: {program} {options}"
            torch._dynamo.reset()
            cudagraph_trees.reset_cudagraph_trees()
            torch.cuda.empty_cache()
            # Before the tree records, as when the borrowing graph compiles
            # first; see CUDAGraphNode.borrow_checkpoint.
            cudagraph_pool_borrow.track_replay_streams()
            tree = _Tree(_copy)
            fn = _program_fn(program)
            compiled = torch.compile(fn, options=options, fullgraph=True)
            begins = 0

            def counting_begin(device: int, *args: object) -> object:
                nonlocal begins
                state = begin(device, *args)
                begins += state is not None
                return state

            with mock.patch.object(
                cudagraph_pool_borrow, "_begin_borrow", counting_begin
            ):
                for _ in range(self._STEPS):
                    y = tree.run_a()
                    outs = compiled(y, tree.w_up, tree.w_down)
                    snapshots = [o.clone() for o in outs]
                    for o in outs:
                        self.assertFalse(_in_pool(o, tree.pool), msg)
                    tree.run_b(y)
                    torch.cuda.synchronize()
                    for o, snap in zip(outs, snapshots):
                        self.assertTrue(torch.equal(o, snap), msg)
                    expected = fn(y.clone(), tree.w_up, tree.w_down)
                    for o, e in zip(outs, expected):
                        torch.testing.assert_close(
                            _as_float(o),
                            _as_float(e),
                            rtol=1e-2,
                            atol=1e-2,
                            equal_nan=True,
                            msg=msg,
                        )
            # The first call compiles inside the tree's step, and a new compile
            # ends the tree's execution, so that step doesn't borrow; every
            # later step must.
            self.assertGreaterEqual(begins, self._STEPS - 1, msg)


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
