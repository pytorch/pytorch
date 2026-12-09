# Owner(s): ["oncall: distributed"]
#
# Tests specific to the in-tree xccl2 backend.

import gc
import os
import subprocess
import sys
import threading
import time
import unittest
from datetime import timedelta

import torch
import torch.distributed as dist
from torch._C._distributed_c10d import WorkResult
from torch.testing._internal.common_distributed import (
    MultiProcContinuousTest,
    MultiProcessTestCase,
    requires_xccl,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    IS_FBCODE,
    IS_SANDCASTLE,
    run_tests,
    TEST_XPU,
    TestCase,
)


class ProcessGroupXCCL2Test(MultiProcContinuousTest):
    hw_classification = HardwareClassification.XPU

    device_type = "xpu"

    @classmethod
    def backend_str(cls, device=None) -> str:
        return "xccl2"

    @property
    def device(self) -> torch.device:
        return torch.device("xpu", self.rank)

    def setUp(self) -> None:
        super().setUp()
        torch.xpu.set_device(self.rank)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_watchdog_does_not_release_python_backed_tensor(self) -> None:
        class TensorSubclass(torch.Tensor):
            pass

        tensor = torch.ones(4, device=self.device).as_subclass(TensorSubclass)
        outputs = [torch.empty(4, device=self.device) for _ in range(self.world_size)]
        work = dist.all_gather(outputs, tensor, async_op=True)
        del tensor
        del work

        torch.xpu.synchronize()
        time.sleep(2)
        dist.barrier()

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_broadcast(self) -> None:
        t = torch.full((10,), float(self.rank + 1), device=self.device)
        dist.broadcast(t, src=0)
        self.assertEqual(t, torch.full((10,), 1.0, device=self.device))

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_allreduce(self) -> None:
        t = torch.full((10,), float(self.rank + 1), device=self.device)
        dist.all_reduce(t)
        expected = float(sum(range(1, self.world_size + 1)))
        self.assertEqual(t, torch.full((10,), expected, device=self.device))

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_get_future_result(self) -> None:
        t = torch.ones(10, device=self.device)
        work = dist.all_reduce(t, async_op=True)
        # Taken right away, so the watchdog is what completes it.
        result = work.get_future_result()
        self.assertEqual(WorkResult(result.wait()), WorkResult.SUCCESS)
        # Each call wraps the same C++ future in a new Python object.
        again = work.get_future_result()
        self.assertTrue(again.done())
        self.assertEqual(WorkResult(again.value()), WorkResult.SUCCESS)
        work.wait()
        self.assertEqual(t.cpu(), torch.full((10,), float(self.world_size)))

    def _bool_reduce(
        self, collective: str, t: torch.Tensor, op: dist.ReduceOp
    ) -> torch.Tensor:
        out = torch.empty_like(t)
        if collective == "all_reduce":
            dist.all_reduce(t, op=op)
            return t
        if collective == "reduce":
            dist.reduce(t, dst=0, op=op)
            return t
        if collective == "reduce_scatter":
            dist.reduce_scatter(out, [t] * self.world_size, op=op)
            return out
        dist.reduce_scatter_tensor(out, t.repeat(self.world_size), op=op)
        return out

    _BOOL_COLLECTIVES = (
        "all_reduce",
        "reduce",
        "reduce_scatter",
        "reduce_scatter_tensor",
    )

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_bool_sum_is_logical_or(self) -> None:
        # oneCCL sees bool as uint8, so a plain SUM leaves per-rank counts in the
        # bytes. Compare raw bytes: bool comparisons treat any nonzero as True.
        expected = torch.tensor([1, 1, 0, 1], dtype=torch.uint8, device=self.device)
        for collective in self._BOOL_COLLECTIVES:
            # True on all ranks, rank 0 only, no rank, ranks 0 and 1.
            bits = [True, self.rank == 0, False, self.rank < 2]
            t = torch.tensor(bits, device=self.device)
            out = self._bool_reduce(collective, t, dist.ReduceOp.SUM)
            if collective != "reduce" or self.rank == 0:
                self.assertEqual(out.view(torch.uint8), expected, msg=collective)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_bool_avg_raises_before_collective(self) -> None:
        msg = "Cannot use ReduceOp.AVG with boolean inputs"
        for collective in self._BOOL_COLLECTIVES:
            t = torch.tensor([True, self.rank == 0], device=self.device)
            before = t.view(torch.uint8).clone()
            with self.assertRaisesRegex(TypeError, msg):
                self._bool_reduce(collective, t, dist.ReduceOp.AVG)
            # Rejected before the collective ran, so no summed bytes landed in t.
            self.assertEqual(t.view(torch.uint8), before, msg=collective)
        t = torch.ones(4, device=self.device)
        dist.all_reduce(t)
        self.assertEqual(t, torch.full_like(t, self.world_size))

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_all_gather(self) -> None:
        t = torch.full((4,), float(self.rank), device=self.device)
        out = [torch.empty((4,), device=self.device) for _ in range(self.world_size)]
        dist.all_gather(out, t)
        for r in range(self.world_size):
            self.assertEqual(out[r], torch.full((4,), float(r), device=self.device))

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_all_gather_into_tensor(self) -> None:
        t = torch.full((4,), float(self.rank), device=self.device)
        out = torch.empty((4 * self.world_size,), device=self.device)
        dist.all_gather_into_tensor(out, t)
        expected = torch.cat(
            [
                torch.full((4,), float(r), device=self.device)
                for r in range(self.world_size)
            ]
        )
        self.assertEqual(out, expected)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_reduce_scatter_tensor(self) -> None:
        inp = torch.arange(4 * self.world_size, dtype=torch.float32, device=self.device)
        out = torch.empty((4,), device=self.device)
        dist.reduce_scatter_tensor(out, inp)
        base = torch.arange(
            4 * self.world_size, dtype=torch.float32, device=self.device
        )
        chunk = base[self.rank * 4 : (self.rank + 1) * 4]
        self.assertEqual(out, chunk * self.world_size)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_all_to_all_single(self) -> None:
        inp = torch.full((self.world_size,), float(self.rank), device=self.device)
        out = torch.empty((self.world_size,), device=self.device)
        dist.all_to_all_single(out, inp)
        # Rank r receives, at position s, the value sent by rank s -> float(s).
        self.assertEqual(
            out,
            torch.arange(self.world_size, dtype=torch.float32, device=self.device),
        )

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_all_to_all_single_uneven_splits(self) -> None:
        # Rows rank src sends to rank dst; zero for some pairs, including
        # some self exchanges, so empty splits and the self path are covered.
        def rows(src: int, dst: int) -> int:
            return (src + 2 * dst) % 3

        def value(src: int, dst: int) -> float:
            return float(src * self.world_size + dst)

        r, n, dev = self.rank, self.world_size, self.device
        in_splits = [rows(r, d) for d in range(n)]
        out_splits = [rows(s, r) for s in range(n)]
        inp = torch.cat(
            [torch.full((rows(r, d), 3), value(r, d), device=dev) for d in range(n)]
        )
        out = torch.empty((sum(out_splits), 3), device=dev)
        dist.all_to_all_single(out, inp, out_splits, in_splits)
        expected = torch.cat(
            [torch.full((rows(s, r), 3), value(s, r), device=dev) for s in range(n)]
        )
        self.assertEqual(out, expected)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_all_to_all_zero_sized(self) -> None:
        # All zero-sized inputs and outputs
        inputs = [torch.empty(0, device=self.device) for _ in range(self.world_size)]
        outputs = [torch.empty(0, device=self.device) for _ in range(self.world_size)]
        dist.all_to_all(outputs, inputs)
        for out in outputs:
            self.assertEqual(out.numel(), 0)

        # Mixed: the rank pair (src, dst) exchanges an empty tensor when
        # src + dst is even (including the self copy), otherwise 2 elements.
        def size(src: int, dst: int) -> int:
            return 0 if (src + dst) % 2 == 0 else 2

        def value(src: int, dst: int) -> float:
            return float(src * self.world_size + dst)

        r, n, dev = self.rank, self.world_size, self.device
        inputs = [torch.full((size(r, d),), value(r, d), device=dev) for d in range(n)]
        outputs = [torch.empty(size(s, r), device=dev) for s in range(n)]
        dist.all_to_all(outputs, inputs)
        for s, out in enumerate(outputs):
            self.assertEqual(out, torch.full((size(s, r),), value(s, r), device=dev))

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_all_to_all_send_empty_recv_nonempty(self) -> None:
        # Even ranks send only empty tensors but still receive non-empty
        # tensors from odd ranks, so a peer's send and recv sizes differ.
        def size(src: int, dst: int) -> int:
            return 0 if src % 2 == 0 else 2

        def value(src: int, dst: int) -> float:
            return float(src * self.world_size + dst)

        r, n, dev = self.rank, self.world_size, self.device
        inputs = [torch.full((size(r, d),), value(r, d), device=dev) for d in range(n)]
        outputs = [torch.empty(size(s, r), device=dev) for s in range(n)]
        dist.all_to_all(outputs, inputs)
        for s, out in enumerate(outputs):
            self.assertEqual(out, torch.full((size(s, r),), value(s, r), device=dev))

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_scatter(self) -> None:
        # Every rank takes a turn as root, so each one runs the root's local
        # copy of its own chunk as well as the receive path.
        r, n, dev = self.rank, self.world_size, self.device
        for root in range(n):
            chunks = [torch.full((2, 3), float(root * n + i)) for i in range(n)]
            inputs = [c.to(dev) for c in chunks] if r == root else None
            out = torch.empty((2, 3), device=dev)
            dist.scatter(out, inputs, src=root)
            self.assertEqual(out.cpu(), chunks[r])

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_gather(self) -> None:
        # Every rank takes a turn as root; see test_scatter.
        r, n, dev = self.rank, self.world_size, self.device
        for root in range(n):
            chunks = [torch.full((2, 3), float(root * n + i)) for i in range(n)]
            outputs = None
            if r == root:
                outputs = [torch.empty((2, 3), device=dev) for _ in range(n)]
            dist.gather(chunks[r].to(dev), outputs, dst=root)
            if r == root:
                self.assertEqual([o.cpu() for o in outputs], chunks)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_barrier(self) -> None:
        # Bind this rank's device first (barrier has no tensor to infer it from).
        torch.xpu.set_device(self.rank)
        dist.barrier()  # should not hang or raise

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_send_recv(self) -> None:
        # Ring: rank r sends to r+1, receives from r-1. With an odd world size two
        # neighbours both send first, and this hangs on xccl2, whose blocking
        # send/recv all share one oneCCL communicator; the legacy xccl backend,
        # which uses a 2-rank communicator per peer pair, completes it.
        if self.world_size % 2 != 0:
            self.skipTest("xccl2 blocking send/recv hangs on an odd-sized ring")
        send_t = torch.full((8,), float(self.rank), device=self.device)
        recv_t = torch.empty((8,), device=self.device)
        nxt = (self.rank + 1) % self.world_size
        prev = (self.rank - 1) % self.world_size
        if self.rank % 2 == 0:
            dist.send(send_t, nxt)
            dist.recv(recv_t, prev)
        else:
            dist.recv(recv_t, prev)
            dist.send(send_t, nxt)
        self.assertEqual(recv_t, torch.full((8,), float(prev), device=self.device))

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_send_recv_first_op_on_new_group(self) -> None:
        # Only ranks 0 and 1 use the group, so its communicator must already
        # exist: a lazy init on the first send would wait for the idle ranks.
        pg = dist.new_group(backend="xccl2", timeout=timedelta(seconds=60))
        t = torch.full((4,), float(self.rank), device=self.device)
        if self.rank == 0:
            dist.send(t, 1, group=pg)
        elif self.rank == 1:
            dist.recv(t, 0, group=pg)
            self.assertEqual(t, torch.zeros_like(t))
        dist.destroy_process_group(pg)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_batch_isend_irecv(self) -> None:
        # Mixed batch on a single PG (the PP 1F1B pattern that needs coalescing).
        send_t = torch.full((1,), float(self.rank), device=self.device)
        recv_t = torch.empty((1,), device=self.device)
        nxt = (self.rank + 1) % self.world_size
        prev = (self.rank - 1) % self.world_size
        ops = [
            dist.P2POp(dist.isend, send_t, nxt),
            dist.P2POp(dist.irecv, recv_t, prev),
        ]
        for w in dist.batch_isend_irecv(ops):
            w.wait()
        self.assertEqual(recv_t, torch.full((1,), float(prev), device=self.device))

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_options_not_shared_with_legacy_backend(self) -> None:
        # nccl2 reuses core's ProcessGroupNCCL.Options, but the legacy XCCL
        # backend lives in torch-xpu-ops and carries an unrelated Options, so
        # xccl2 binds its own. Guard against the two being conflated.
        self.assertIsNot(dist.ProcessGroupXCCL2.Options, dist.ProcessGroupXCCL.Options)
        opts = dist.ProcessGroupXCCL2.Options()
        self.assertFalse(opts.is_high_priority_stream)
        self.assertEqual(opts.hints, {})
        opts.is_high_priority_stream = True
        opts.hints = {"key": "value"}
        self.assertTrue(opts.is_high_priority_stream)
        self.assertEqual(opts.hints, {"key": "value"})

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_backend_identity(self) -> None:
        backend = dist.get_backend_impl(device=self.device)
        self.assertIsInstance(backend, dist.ProcessGroupXCCL2)
        self.assertEqual(dist.get_backend(), "xccl2")

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_backend_version_reported_after_bootstrap(self) -> None:
        # backend_version_ is filled in by initXcclResources, so force the lazy
        # bootstrap before reading it.
        dist.all_reduce(torch.ones(1, device=self.device))
        backend = dist.get_backend_impl(device=self.device)
        self.assertTrue(backend.backend_version.isdigit())

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_work_carries_group_sequence_number(self) -> None:
        pg = dist.distributed_c10d._get_default_group()
        t = torch.ones(4, device=self.device)
        seqs = []
        for _ in range(2):
            work = dist.all_reduce(t, async_op=True)
            seqs.append(work._get_sequence_number())
            self.assertEqual(seqs[-1], pg._get_sequence_number_for_group())
            work.wait()
        self.assertEqual(seqs[1], seqs[0] + 1)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_coalescing_window_single_coalesced_op(self) -> None:
        pg = dist.distributed_c10d._get_default_group()
        tensors = [torch.ones(4, device=self.device) for _ in range(2)]
        pg._start_coalescing(self.device)
        dist.all_reduce_coalesced(tensors, async_op=True)
        work = pg._end_coalescing(self.device)
        # The window returns the op's coalesced work, not a combined one.
        self.assertEqual(work.result(), tensors)
        work.wait()

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_coalescing_window_plain_ops(self) -> None:
        # Plain collectives in a window (as FSDP issues them through
        # _coalescing_manager) are covered by the work the window returns.
        pg = dist.distributed_c10d._get_default_group()
        tensors = [torch.ones(4, device=self.device) for _ in range(2)]
        pg._start_coalescing(self.device)
        for t in tensors:
            dist.all_reduce(t, async_op=True)
        work = pg._end_coalescing(self.device)
        result = work.get_future_result().wait()
        self.assertEqual(WorkResult(result), WorkResult.SUCCESS)
        work.wait()
        for t in tensors:
            self.assertEqual(t.cpu(), torch.full((4,), float(self.world_size)))

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_coalescing_window_coalesced_op_and_p2p(self) -> None:
        pg = dist.distributed_c10d._get_default_group()
        tensors = [torch.ones(4, device=self.device) for _ in range(2)]
        send_t = torch.full((1,), float(self.rank), device=self.device)
        recv_t = torch.empty((1,), device=self.device)
        nxt = (self.rank + 1) % self.world_size
        prev = (self.rank - 1) % self.world_size
        pg._start_coalescing(self.device)
        dist.all_reduce_coalesced(tensors, async_op=True)
        dist.isend(send_t, nxt)
        dist.irecv(recv_t, prev)
        pg._end_coalescing(self.device).wait()
        for t in tensors:
            self.assertEqual(t.cpu(), torch.full((4,), float(self.world_size)))
        self.assertEqual(recv_t.cpu(), torch.full((1,), float(prev)))

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_batch_isend_irecv_self_peer_raises(self) -> None:
        # oneCCL hangs on a self send/recv, so the batch rejects it up front.
        t = torch.ones(1, device=self.device)
        ops = [dist.P2POp(dist.isend, t, self.rank)]
        with self.assertRaisesRegex(ValueError, "peer rank equal to current rank"):
            dist.batch_isend_irecv(ops)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_barrier_async(self) -> None:
        torch.xpu.set_device(self.rank)
        dist.barrier(async_op=True).wait()

    def _mem_pool(self) -> torch.xpu.MemPool:
        backend = dist.get_backend_impl(device=self.device)
        return torch.xpu.MemPool(backend.mem_allocator)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_mem_allocator_pool_tensors_in_collectives(self) -> None:
        # onecclMemAlloc'd segments of a private pool are registered with the
        # comm by the caching-allocator hook.
        pool = self._mem_pool()
        with torch.xpu.use_mem_pool(pool):
            t = torch.ones(1 << 20, device=self.device)
            out = torch.empty(self.world_size << 20, device=self.device)
        self.assertGreater(len(pool.snapshot()), 0)
        dist.all_reduce(t)
        dist.all_gather_into_tensor(out, t)
        n = float(self.world_size)
        self.assertEqual(t.cpu(), torch.full((1 << 20,), n))
        self.assertEqual(out.cpu(), torch.full((self.world_size << 20,), n))
        del t, out

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_mem_allocator_free_then_new_pool(self) -> None:
        # Freeing the segments deregisters them from the comm; a fresh pool's
        # segments must then register and work again.
        for _ in range(2):
            pool = self._mem_pool()
            with torch.xpu.use_mem_pool(pool):
                t = torch.ones(1 << 20, device=self.device)
            dist.all_reduce(t)
            self.assertEqual(t.cpu(), torch.full((1 << 20,), float(self.world_size)))
            del t, pool
            torch.xpu.synchronize()
            torch.xpu.empty_cache()

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_mem_allocator_segments_predate_group(self) -> None:
        # A comm created after the segments exist gets them replayed into it,
        # and destroying its group deregisters them again.
        pool = self._mem_pool()
        with torch.xpu.use_mem_pool(pool):
            t = torch.ones(1 << 20, device=self.device)
        pg = dist.new_group(device_id=self.device)
        dist.all_reduce(t, group=pg)
        self.assertEqual(t.cpu(), torch.full((1 << 20,), float(self.world_size)))
        dist.destroy_process_group(pg)
        dist.all_reduce(t)
        self.assertEqual(t.cpu(), torch.full((1 << 20,), float(self.world_size**2)))
        del t

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_mem_allocator_from_another_thread(self) -> None:
        # oneCCL tracks the device per calling thread, so the allocator selects
        # it on every call; a thread that never set it must still allocate.
        pool = self._mem_pool()
        tensors = []

        def allocate() -> None:
            with torch.xpu.use_mem_pool(pool):
                tensors.append(torch.ones(1 << 20, device=self.device))

        thread = threading.Thread(target=allocate)
        thread.start()
        thread.join()
        self.assertEqual(len(tensors), 1)
        dist.all_reduce(tensors[0])
        expected = torch.full((1 << 20,), float(self.world_size))
        self.assertEqual(tensors[0].cpu(), expected)
        tensors.clear()

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_unsupported_low_precision_dtypes(self) -> None:
        # Float8 and Float4 are moved as raw bytes, but oneCCL cannot reduce
        # them, so reductions are rejected like in the legacy xccl backend.
        for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            tensor = torch.ones(4, device=self.device).to(dtype)
            with self.assertRaisesRegex(
                RuntimeError, "Unsupported Float8 type for XCCL reduction"
            ):
                dist.all_reduce(tensor)

        tensor = torch.empty(4, dtype=torch.float4_e2m1fn_x2, device=self.device)
        with self.assertRaisesRegex(
            RuntimeError, "Unsupported Float4 type for XCCL reduction"
        ):
            dist.all_reduce(tensor)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_all_gather_zero_sized(self) -> None:
        # All zero-sized outputs
        input_empty = torch.empty(0, device=self.device)
        outputs_empty = [
            torch.empty(0, device=self.device) for _ in range(self.world_size)
        ]
        dist.all_gather(outputs_empty, input_empty)
        for out in outputs_empty:
            self.assertEqual(out.numel(), 0)

        # Uneven gather where the first rank(s) have zero-sized tensors.
        # Zero-sized outputs all have a null data_ptr and must not be
        # misclassified as aliased.
        sizes = [0, 4] if self.world_size == 2 else [0, 0] + [4] * (self.world_size - 2)
        input_tensor = (
            torch.empty(0, device=self.device)
            if sizes[self.rank] == 0
            else torch.full((sizes[self.rank],), float(self.rank), device=self.device)
        )
        outputs = [torch.empty(s, device=self.device) for s in sizes]
        dist.all_gather(outputs, input_tensor)
        for r, s in enumerate(sizes):
            if s == 0:
                self.assertEqual(outputs[r].numel(), 0)
            else:
                self.assertEqual(
                    outputs[r], torch.full((s,), float(r), device=self.device)
                )

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_reduce_scatter_uneven_zero_sized(self) -> None:
        # Uneven sizes take the grouped-reduce path; its empty entries are
        # issued to oneCCL with a zero count, as nccl2 does.
        sizes = [0, 4] if self.world_size == 2 else [0, 0] + [4] * (self.world_size - 2)
        inputs = [torch.ones(s, device=self.device) for s in sizes]
        output = torch.empty(sizes[self.rank], device=self.device)
        dist.reduce_scatter(output, inputs)
        expected = torch.full((sizes[self.rank],), float(self.world_size))
        self.assertEqual(output.cpu(), expected)


class _ProcessGroupXCCL2P2PBase(MultiProcessTestCase):
    # Fresh processes per test, so a send/recv regression times out in one test
    # instead of wedging the shared workers of the other test classes.
    hw_classification = HardwareClassification.XPU

    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    def tearDown(self) -> None:
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    def _init(self) -> torch.device:
        device = torch.device("xpu", self.rank)
        torch.xpu.set_device(device)
        dist.init_process_group(
            "xccl2",
            world_size=self.world_size,
            rank=self.rank,
            store=dist.FileStore(self.file_name, self.world_size),
            device_id=device,
        )
        return device

    def _full(self, value: int, device: torch.device) -> torch.Tensor:
        return torch.full((1024,), float(value), device=device)


class ProcessGroupXCCL2TwoRankP2PTest(_ProcessGroupXCCL2P2PBase):
    hw_classification = HardwareClassification.XPU

    @property
    def world_size(self) -> int:
        return 2

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_exchange_in_one_batch(self) -> None:
        # Two ranks that both send first deadlock on oneCCL even with each
        # send/recv grouped; issuing both ops in one batch avoids it.
        device = self._init()
        peer = 1 - self.rank
        for numel in (1024, 16 << 20):
            send_t = torch.full((numel,), float(self.rank), device=device)
            recv_t = torch.empty(numel, device=device)
            ops = [
                dist.P2POp(dist.isend, send_t, peer),
                dist.P2POp(dist.irecv, recv_t, peer),
            ]
            for w in dist.batch_isend_irecv(ops):
                w.wait()
            self.assertEqual(recv_t.cpu(), torch.full((numel,), float(peer)))
        dist.destroy_process_group()


class ProcessGroupXCCL2P2PTest(_ProcessGroupXCCL2P2PBase):
    # Send/recv patterns that hung on 4 XPUs before send/recv were grouped like
    # nccl2's.
    hw_classification = HardwareClassification.XPU

    @property
    def world_size(self) -> int:
        return 4

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_pair_while_others_enter_collective(self) -> None:
        device = self._init()
        t = self._full(self.rank, device)
        if self.rank == 0:
            dist.send(t, 1)
        elif self.rank == 1:
            dist.recv(t, 0)
        # Ranks 2 and 3 reach this collective while 0 and 1 are still in p2p.
        dist.barrier()
        if self.rank == 1:
            self.assertEqual(t.cpu(), torch.zeros(1024))
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_exchange_both_send_first(self) -> None:
        device = self._init()
        peer = self.rank ^ 1
        recv_t = torch.empty(1024, device=device)
        dist.send(self._full(self.rank, device), peer)
        dist.recv(recv_t, peer)
        self.assertEqual(recv_t.cpu(), torch.full((1024,), float(peer)))
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_ring_all_send_first(self) -> None:
        device = self._init()
        nxt = (self.rank + 1) % self.world_size
        prev = (self.rank - 1) % self.world_size
        recv_t = torch.empty(1024, device=device)
        dist.send(self._full(self.rank, device), nxt)
        dist.recv(recv_t, prev)
        self.assertEqual(recv_t.cpu(), torch.full((1024,), float(prev)))
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_ring_isend_irecv(self) -> None:
        device = self._init()
        nxt = (self.rank + 1) % self.world_size
        prev = (self.rank - 1) % self.world_size
        recv_t = torch.empty(1024, device=device)
        works = [
            dist.isend(self._full(self.rank, device), nxt),
            dist.irecv(recv_t, prev),
        ]
        for w in works:
            w.wait()
        self.assertEqual(recv_t.cpu(), torch.full((1024,), float(prev)))
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_large_recv_read_right_after_wait(self) -> None:
        # The race nccl2's grouping fixed: the end event must not complete
        # before the transfer has, or wait() returns with stale data.
        device = self._init()
        for i in range(20):
            if self.rank == 0:
                dist.send(torch.full((16 << 20,), float(i), device=device), 1)
            elif self.rank == 1:
                t = torch.zeros(16 << 20, device=device)
                dist.irecv(t, 0).wait()
                self.assertEqual(t.cpu(), torch.full((16 << 20,), float(i)))
        dist.barrier()
        dist.destroy_process_group()


class ProcessGroupXCCL2WorkLifetimeTest(MultiProcessTestCase):
    hw_classification = HardwareClassification.XPU

    @property
    def world_size(self) -> int:
        return 2

    @property
    def destroy_pg_upon_exit(self) -> bool:
        return False

    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    def tearDown(self) -> None:
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_work_outlives_process_group(self) -> None:
        device = torch.device("xpu", self.rank)
        torch.xpu.set_device(device)
        dist.init_process_group(
            "xccl2",
            world_size=self.world_size,
            rank=self.rank,
            store=dist.FileStore(self.file_name, self.world_size),
            device_id=device,
        )
        work = dist.all_reduce(torch.ones(4, device=device), async_op=True)
        work.wait()

        dist.destroy_process_group()
        del work
        gc.collect()


class _ProcessGroupXCCL2OptionsTest(MultiProcContinuousTest):
    """Base for groups initialized with backend specific options."""

    device_type = "xpu"

    @classmethod
    def backend_str(cls, device=None) -> str:
        return "xccl2"

    @property
    def device(self) -> torch.device:
        return torch.device("xpu", self.rank)

    def setUp(self) -> None:
        super().setUp()
        torch.xpu.set_device(self.rank)

    def _check_all_reduce(self) -> None:
        t = torch.full((4,), float(self.rank), device=self.device)
        dist.all_reduce(t)
        expected = float(sum(range(self.world_size)))
        self.assertEqual(t, torch.full((4,), expected, device=self.device))


class ProcessGroupXCCL2HintsTest(_ProcessGroupXCCL2OptionsTest):
    hw_classification = HardwareClassification.XPU

    @classmethod
    def opts(cls, high_priority_stream=False):
        opts = dist.ProcessGroupXCCL2.Options()
        opts.is_high_priority_stream = True
        opts.hints = {"is_high_priority_stream": "1"}
        return opts

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_collective_with_options(self) -> None:
        backend = dist.get_backend_impl(device=self.device)
        self.assertTrue(backend.options.is_high_priority_stream)
        self.assertEqual(backend.options.hints, {"is_high_priority_stream": "1"})
        self._check_all_reduce()


class ProcessGroupXCCL2EagerNewGroupTest(_ProcessGroupXCCL2OptionsTest):
    hw_classification = HardwareClassification.XPU

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file) -> None:
        if rdvz_file is None:
            raise AssertionError("Expected rdvz_file to not be None")
        os.environ["LOCAL_RANK"] = str(rank)
        store = dist.FileStore(rdvz_file, world_size)
        dist.init_process_group(
            backend=cls.backend_str(),
            world_size=world_size,
            rank=rank,
            store=store,
            pg_options=cls.opts(),
            timeout=cls.timeout,
            device_id=torch.device("xpu", rank),
        )
        cls.pg = dist.distributed_c10d._get_default_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_new_group_with_nonmembers(self) -> None:
        ranks = [0]
        group = dist.new_group(ranks=ranks)
        if self.rank in ranks:
            tensor = torch.tensor([self.rank + 1], device=self.device)
            dist.all_reduce(tensor, group=group)
            self.assertEqual(tensor, torch.ones_like(tensor))
            dist.destroy_process_group(group)
        else:
            self.assertEqual(group, dist.GroupMember.NON_GROUP_MEMBER)

        store = dist.distributed_c10d._get_default_store()
        store.set(f"eager_new_group/{self.rank}", b"1")
        store.wait([f"eager_new_group/{rank}" for rank in range(self.world_size)])
        self._check_all_reduce()


class ProcessGroupXCCL2DestroyTest(_ProcessGroupXCCL2OptionsTest):
    hw_classification = HardwareClassification.XPU

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_destroy_process_group_returns(self) -> None:
        # Tear down a throwaway subgroup so the class-wide default group
        # survives to prove the process is still healthy.
        pg = dist.new_group(
            backend="xccl2",
            use_local_synchronization=True,
            timeout=timedelta(seconds=60),
        )
        t = torch.ones(4, device=self.device)
        dist.all_reduce(t, group=pg)
        self.assertEqual(t, torch.full_like(t, self.world_size))

        dist.destroy_process_group(pg)
        self._check_all_reduce()

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_group_desc_reaches_backend(self) -> None:
        pg = dist.new_group(
            backend="xccl2",
            use_local_synchronization=True,
            group_desc="xccl2_desc",
        )
        backend = pg._get_backend(self.device)
        self.assertEqual(backend.options.group_desc, "xccl2_desc")
        dist.destroy_process_group(pg)


class ProcessGroupXCCL2SplitTest(_ProcessGroupXCCL2OptionsTest):
    hw_classification = HardwareClassification.XPU

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_split_group_child_global_ranks(self) -> None:
        pg = dist.distributed_c10d._get_default_group()
        # Bring the parent communicator up before splitting it.
        dist.all_reduce(torch.ones(4, device=self.device))
        half = self.world_size // 2
        halves = (
            list(range(half))
            if self.rank < half
            else list(range(half, self.world_size))
        )
        child = pg.split_group(halves, group_name=f"halves{halves}")
        child_options = child._get_backend(self.device).options
        self.assertEqual(child_options.global_ranks_in_group, halves)

        # Splitting the child again must map its ranks through the parent's map
        # rather than treating them as world ranks.
        mine = [halves.index(self.rank)]
        grandchild = child.split_group(mine, group_name=f"single{self.rank}")
        self.assertEqual(
            grandchild._get_backend(self.device).options.global_ranks_in_group,
            [self.rank],
        )

        t = torch.full((4,), float(self.rank), device=self.device)
        dist.all_reduce(t, group=child)
        expected = float(sum(halves))
        self.assertEqual(t, torch.full_like(t, expected))

        # ProcessGroup.split_group does not register into _world, so
        # destroy_process_group cannot reach these groups.
        grandchild.shutdown()
        child.shutdown()


_UNINITIALIZED_XPU_SCRIPT = """\
import torch
import torch.distributed as dist

# Nothing above this point may touch torch.xpu: the caching allocator is
# brought up lazily by the Python torch.xpu layer.
dist.init_process_group(
    "cpu:gloo,xpu:xccl2",
    rank=0,
    world_size=1,
    store=dist.HashStore(),
    device_id={device_id},
)
assert not torch.xpu.is_initialized(), "creating a process group initialized XPU"
{extra}
dist.destroy_process_group()
"""


class ProcessGroupXCCL2UninitializedXpuTest(TestCase):
    """Constructing a process group must not need the XPU caching allocator up.

    Eager init allocates the barrier buffer before a process necessarily makes
    a torch.xpu call. Runs in a subprocess because the harness calls
    torch.xpu.set_device in setUp, which hides uninitialized-allocator bugs.
    """

    hw_classification = HardwareClassification.XPU

    def _run_child(
        self, extra: str = "", device_id: str = 'torch.device("xpu:0")'
    ) -> None:
        try:
            subprocess.check_output(
                [
                    sys.executable,
                    "-c",
                    _UNINITIALIZED_XPU_SCRIPT.format(device_id=device_id, extra=extra),
                ],
                stderr=subprocess.STDOUT,
                cwd=os.path.dirname(os.path.realpath(__file__)),
                timeout=300,
            )
        except subprocess.TimeoutExpired:
            self.fail("child process timed out")
        except subprocess.CalledProcessError as e:
            self.fail(f"child process failed with:\n{e.output.decode()}")

    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "subprocess test fails in fbcode")
    @requires_xccl()
    @skip_if_lt_x_gpu(1)
    def test_eager_init(self) -> None:
        self._run_child()

    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "subprocess test fails in fbcode")
    @requires_xccl()
    @skip_if_lt_x_gpu(1)
    def test_eager_init_without_device_id(self) -> None:
        self._run_child(device_id="None")

    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "subprocess test fails in fbcode")
    @requires_xccl()
    @skip_if_lt_x_gpu(1)
    def test_creator_without_process_group(self) -> None:
        self._run_child(
            """
opts = torch._C._distributed_c10d._DistributedBackendOptions()
opts.store = dist.HashStore()
opts.group_rank = 0
opts.group_size = 1
opts.timeout = dist.constants.default_pg_timeout
opts.group_id = "standalone"
opts.global_ranks_in_group = [0]
backend = dist.distributed_c10d._create_xccl2_process_group(opts, None)
backend.shutdown()
"""
        )

    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "subprocess test fails in fbcode")
    @requires_xccl()
    @skip_if_lt_x_gpu(1)
    def test_barrier_after_init(self) -> None:
        # The allocation is merely deferred, so barrier() is the second entrance
        # into the same allocator.
        self._run_child("dist.barrier()")


if __name__ == "__main__":
    if TEST_XPU:
        run_tests()
