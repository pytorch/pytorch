# Owner(s): ["oncall: distributed"]
#
# Backend-agnostic tests for the c10d one-sided window API
# (Backend.new_window / Window.put / signal / wait_signal /
# map_remote_tensor). Modeled on torchcomms' WindowRmaTest; parameterized over
# backends like test_c10d_fault_tolerance.py so additional backends can be
# enabled by extending WINDOW_BACKENDS.

import sys
import unittest
from datetime import timedelta

import torch
import torch.distributed as dist


if not dist.is_available():
    print("distributed package not available, skipping tests", file=sys.stderr)
    sys.exit(0)

from torch._C._distributed_c10d import HookOpName
from torch.distributed.distributed_c10d import (
    PutOptions,
    SignalOptions,
    WaitSignalOptions,
    WindowAccessType,
)
from torch.testing._internal.common_distributed import MultiProcContinuousTest
from torch.testing._internal.common_utils import run_tests, TEST_CUDA


WINDOW_BACKENDS = [
    ("nccl2", "cuda"),
    ("nccl-lazy", "cuda"),
]


class AbstractWindowTest:
    world_size = 2
    timeout = timedelta(seconds=60)

    @property
    def device(self):
        return torch.device(f"{self.device_type}:{self.rank}")

    @classmethod
    def backend_str(cls, device):
        return cls.backend_name

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file):
        if cls.device_type.fget(cls) == "cuda":
            torch.cuda.set_device(rank)
        super()._init_pg(rank, world_size, rdvz_file)

    def _init_backend(self):
        self.backend = dist.get_backend_impl(device=self.device)
        if not dist._supports_window() or not self.backend.supports_window:
            self.skipTest(f"{self.backend_name} does not support windows")

    def _make_pool(self):
        return torch.cuda.MemPool(self.backend.mem_allocator)

    def _probe_window_support(self, pool):
        # Symmetric-window registration needs a transport that can expose
        # VMM-backed memory across ranks (NVLink intra-node or IB inter-node).
        # The probe is collective, so every rank succeeds or skips together.
        with torch.cuda.use_mem_pool(pool):
            probe_buf = torch.empty(1, dtype=torch.float, device=self.device)
        try:
            probe_win = dist._new_window()
            probe_win.tensor_register(probe_buf)
            probe_win.tensor_deregister()
        except RuntimeError as e:
            self.skipTest(f"symmetric window registration unsupported: {e}")

    def _window_ring_put(self, count, dtype, async_op, use_tensor_in_new_window):
        # Ring put: each rank puts its payload into the next rank's window and
        # signals it; each rank waits for the previous rank's signal and
        # verifies the received slice. Port of torchcomms' _window_put_test.
        pool = self._make_pool()
        self._probe_window_support(pool)
        with torch.cuda.use_mem_pool(pool):
            input_tensor = torch.full(
                [count], self.rank, dtype=dtype, device=self.device
            )
            win_buf = torch.ones(
                [count * self.world_size], dtype=dtype, device=self.device
            )
        dist.barrier()

        if use_tensor_in_new_window:
            win = dist._new_window(win_buf)
        else:
            win = dist._new_window()
            win.tensor_register(win_buf)
        dist.barrier()

        dst_rank = (self.rank + 1) % self.world_size
        src_rank = (self.rank - 1 + self.world_size) % self.world_size

        for iteration in range(4):
            input_tensor.fill_(self.rank + iteration * self.world_size)
            work = win.put(input_tensor, dst_rank, dst_rank * count, async_op)
            if async_op:
                work.wait()

            wait_work = win.wait_signal(src_rank, async_op)
            if async_op:
                wait_work.wait()

            local_tensor = win.map_remote_tensor(self.rank)
            torch.cuda.synchronize()
            received = local_tensor[self.rank * count : (self.rank + 1) * count]
            expected = torch.full(
                [count],
                src_rank + iteration * self.world_size,
                dtype=dtype,
                device=self.device,
            )
            self.assertEqual(received, expected, msg=f"iteration {iteration}")
            dist.barrier()

        torch.cuda.synchronize()
        win.tensor_deregister()
        del win
        del pool
        torch.cuda.synchronize()

    def test_put_signal_wait_sync(self):
        self._init_backend()
        self._window_ring_put(1024, torch.float, False, False)

    def test_put_signal_wait_async(self):
        self._init_backend()
        self._window_ring_put(1024, torch.float, True, False)

    def test_signal_wait(self):
        self._init_backend()
        pool = self._make_pool()
        self._probe_window_support(pool)
        with torch.cuda.use_mem_pool(pool):
            win_buf = torch.zeros(1, device=self.device)
        win = dist._new_window(win_buf)
        next_rank = (self.rank + 1) % self.world_size
        prev_rank = (self.rank - 1) % self.world_size
        opts = SignalOptions()
        opts.timeout = timedelta(seconds=60)
        opts.hints = {"unused": "1"}
        win.signal(next_rank, False, opts=opts)
        wait_opts = WaitSignalOptions()
        wait_opts.timeout = timedelta(seconds=60)
        win.wait_signal(prev_rank, False, opts=wait_opts)
        torch.cuda.synchronize()
        win.tensor_deregister()

    def test_signal_shared_across_windows(self):
        # Signal counts are per process group, so a put on one window
        # satisfies a wait on another.
        self._init_backend()
        pool = self._make_pool()
        self._probe_window_support(pool)
        with torch.cuda.use_mem_pool(pool):
            buf_a = torch.zeros(self.world_size, device=self.device)
            buf_b = torch.zeros(1, device=self.device)
        win_a = dist._new_window(buf_a)
        win_b = dist._new_window(buf_b)
        next_rank = (self.rank + 1) % self.world_size
        prev_rank = (self.rank - 1) % self.world_size
        src = buf_a[self.rank : self.rank + 1]
        src.fill_(float(self.rank))
        win_a.put(src, next_rank, self.rank, False)
        win_b.wait_signal(prev_rank, False)
        torch.cuda.synchronize()
        self.assertEqual(buf_a[prev_rank].item(), prev_rank)
        win_b.tensor_deregister()
        win_a.tensor_deregister()

    def test_symmetric_mem_pool_teardown(self):
        # register_mem_pool(symm=True) gives the pool's existing and new
        # segments symmetric windows; deregister_mem_pool tears them down.
        self._init_backend()
        # Probe before register_mem_pool: allocating from a symm=True pool
        # raises, rather than skips, without a symmetric-memory transport.
        # The probe's segment belongs to pool, so deregister_mem_pool(pool)
        # also tears it down.
        pool = self._make_pool()
        self._probe_window_support(pool)
        # A window outside the symm pool, to check put's source validation
        # after deregister_mem_pool.
        other_pool = self._make_pool()
        self.backend.register_mem_pool(other_pool)
        with torch.cuda.use_mem_pool(other_pool):
            other_buf = torch.zeros(1, device=self.device)
        other_win = dist._new_window(other_buf)
        next_rank = (self.rank + 1) % self.world_size
        prev_rank = (self.rank - 1) % self.world_size
        # Allocations of at least 10 MiB get their own segments. This one
        # exists before symm=True, so registration upgrades it.
        with torch.cuda.use_mem_pool(pool):
            old_seg = torch.full((3 << 20,), float(self.rank), device=self.device)
        self.backend.register_mem_pool(pool, symm=True)
        # Reuses the probe's segment.
        with torch.cuda.use_mem_pool(pool):
            win_buf = torch.zeros(2 * self.world_size, device=self.device)
        win = dist._new_window(win_buf)
        # A new segment, which symm=True registers as it is allocated.
        with torch.cuda.use_mem_pool(pool):
            new_seg = torch.full((3 << 20,), float(self.rank), device=self.device)
        opts = PutOptions()
        opts.timeout = timedelta(seconds=60)
        win.put(old_seg[:1], next_rank, self.rank, False, opts=opts)
        win.put(new_seg[:1], next_rank, self.world_size + self.rank, False)
        win.wait_signal(prev_rank, False)
        win.wait_signal(prev_rank, False)
        torch.cuda.synchronize()
        self.assertEqual(win_buf[prev_rank].item(), prev_rank)
        self.assertEqual(win_buf[self.world_size + prev_rank].item(), prev_rank)
        win.tensor_deregister()
        del win, win_buf
        self.backend.deregister_mem_pool(pool)
        # put validates its source locally, so this raises on every rank
        # without communicating.
        unregistered = "not in a registered symmetric window"
        with self.assertRaisesRegex(RuntimeError, unregistered):
            other_win.put(new_seg[:1], next_rank, 0, False)
        other_win.tensor_deregister()
        self.backend.deregister_mem_pool(other_pool)
        del old_seg, new_seg, pool, other_win, other_buf, other_pool
        torch.cuda.synchronize()

    def test_put_dtypes_and_sizes(self):
        self._init_backend()
        for count, dtype in [
            (4, torch.float),
            (1024, torch.int),
            (1024 * 64, torch.int8),
        ]:
            self._window_ring_put(count, dtype, False, False)

    def test_new_window_with_tensor(self):
        self._init_backend()
        self._window_ring_put(1024, torch.float, False, True)

    def test_new_window_fires_hooks(self):
        self._init_backend()
        pg = dist.group.WORLD
        pre = []
        post = []
        pg.register_pre_hook(
            0,
            lambda args: pre.append(
                (
                    args.name,
                    args.op_id,
                    len(args.input_tensors) + len(args.output_tensors),
                    args.root,
                    args.async_op,
                )
            ),
        )
        pg.register_post_hook(0, post.append)
        try:
            window = dist._new_window()
        finally:
            pg.unregister_pre_hook(0)
            pg.unregister_post_hook(0)

        self.assertEqual(len(pre), 1)
        name, op_id, num_tensors, root, async_op = pre[0]
        self.assertEqual(name, HookOpName.NEW_WINDOW)
        self.assertEqual((num_tensors, root, async_op), (0, -1, False))
        self.assertEqual(len(post), 1)
        args = post[0]
        self.assertEqual((args.name, args.op_id), (HookOpName.NEW_WINDOW, op_id))
        self.assertIsNone(args.work)
        self.assertIsNone(args.group)
        self.assertIs(args.window, window)

    def test_map_remote_tensor_local(self):
        self._init_backend()
        pool = self._make_pool()
        self._probe_window_support(pool)
        count = 1024
        with torch.cuda.use_mem_pool(pool):
            win_buf = torch.arange(count, dtype=torch.float, device=self.device)
        win = dist._new_window()
        win.tensor_register(win_buf)
        dist.barrier()

        local_tensor = win.map_remote_tensor(self.rank)
        self.assertEqual(local_tensor.dtype, win_buf.dtype)
        self.assertEqual(local_tensor.shape, win_buf.shape)
        self.assertEqual(local_tensor, win_buf)

        win.tensor_deregister()

    def test_window_attr(self):
        self._init_backend()
        pool = self._make_pool()
        self._probe_window_support(pool)
        with torch.cuda.use_mem_pool(pool):
            win_buf = torch.ones(16, dtype=torch.float, device=self.device)
        win = dist._new_window(win_buf)
        dist.barrier()
        attr = win.get_attr((self.rank + 1) % self.world_size)
        self.assertEqual(attr.access_type, WindowAccessType.SEPARATE)
        win.tensor_deregister()

    def test_register_errors(self):
        self._init_backend()
        pool = self._make_pool()
        win = dist._new_window()
        # These rejections are rank-local and return before any transport work,
        # so they must be asserted before _probe_window_support, which skips the
        # test on hosts without a symmetric-memory-capable transport.
        # Registering a tensor outside the backend mempool must fail.
        plain = torch.ones(16, dtype=torch.float, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "mempool|MemPool"):
            win.tensor_register(plain)
        # A private pool using the default allocator must also fail.
        unrelated_pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(unrelated_pool):
            unrelated = torch.ones(16, dtype=torch.float, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "mempool|MemPool"):
            win.tensor_register(unrelated)
        # Ops before registration must fail.
        with self.assertRaisesRegex(RuntimeError, "not registered"):
            win.put(plain, 0, 0, False)
        with self.assertRaisesRegex(RuntimeError, "not registered"):
            win.signal(0, False)
        # The remaining check needs a live symmetric window.
        self._probe_window_support(pool)
        # Double registration must fail.
        with torch.cuda.use_mem_pool(pool):
            win_buf = torch.ones(16, dtype=torch.float, device=self.device)
        win.tensor_register(win_buf)
        dist.barrier()
        with self.assertRaisesRegex(
            RuntimeError, "double registration|Double registration"
        ):
            win.tensor_register(win_buf)
        # Register and deregister are rejected inside a coalescing window.
        pg = dist.distributed_c10d._get_default_group()
        other_win = dist._new_window()
        pg._start_coalescing(self.device)
        try:
            with self.assertRaisesRegex(
                RuntimeError, "cannot register inside a coalescing window"
            ):
                other_win.tensor_register(win_buf)
            with self.assertRaisesRegex(
                RuntimeError, "cannot deregister inside a coalescing window"
            ):
                win.tensor_deregister()
        finally:
            pg._cancel_coalescing(self.device)
        win.tensor_deregister()

    def test_put_signal_coalesced(self):
        self._init_backend()
        pool = self._make_pool()
        self._probe_window_support(pool)
        with torch.cuda.use_mem_pool(pool):
            win_buf = torch.zeros(16, dtype=torch.float, device=self.device)
            src = torch.full(
                (16,), float(self.rank + 1), dtype=torch.float, device=self.device
            )
        win = dist._new_window(win_buf)
        src_win = dist._new_window(src)
        dist.barrier()
        peer = (self.rank + 1) % self.world_size
        src_peer = (self.rank - 1) % self.world_size
        pg = dist.distributed_c10d._get_default_group()
        pg._start_coalescing(self.device)
        try:
            win.put(src, peer, 0, True)
            win.wait_signal(src_peer, True)
        except BaseException:
            pg._cancel_coalescing(self.device)
            raise
        pg._end_coalescing(self.device).wait()
        torch.cuda.synchronize(self.device)
        self.assertEqual(win_buf, torch.full_like(win_buf, float(src_peer + 1)))

        # Capture and replay coalesced put + wait_signal multiple times with
        # updated payloads on each replay.
        torch.cuda.set_device(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            pg._start_coalescing(self.device)
            win.put(src, peer, 0, True)
            win.wait_signal(src_peer, True)
            pg._end_coalescing(self.device).wait()
        for step in range(2, 5):
            src.fill_(float(self.rank + step * 10))
            win_buf.zero_()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize(self.device)
            self.assertEqual(
                win_buf, torch.full_like(win_buf, float(src_peer + step * 10))
            )

        src_win.tensor_deregister()
        win.tensor_deregister()

    def test_put_out_of_bounds(self):
        self._init_backend()
        pool = self._make_pool()
        self._probe_window_support(pool)
        with torch.cuda.use_mem_pool(pool):
            win_buf = torch.ones(16, dtype=torch.float, device=self.device)
            src = torch.ones(16, dtype=torch.float, device=self.device)
        win = dist._new_window(win_buf)
        dist.barrier()
        with self.assertRaisesRegex(RuntimeError, "exceeds the window size"):
            win.put(src, (self.rank + 1) % self.world_size, 8, False)
        win.tensor_deregister()

    def test_put_argument_validation_is_rank_local(self):
        self._init_backend()
        pool = self._make_pool()
        self._probe_window_support(pool)
        with torch.cuda.use_mem_pool(pool):
            win_buf = torch.ones(16, dtype=torch.float, device=self.device)
        win = dist._new_window(win_buf)
        dst_rank = (self.rank + 1) % self.world_size

        with self.assertRaisesRegex(RuntimeError, "nonnegative"):
            win.put(win_buf[:1], dst_rank, -1, False)
        with self.assertRaisesRegex(RuntimeError, "exceeds|overflows"):
            win.put(win_buf[:1], dst_rank, sys.maxsize, False)
        with torch.cuda.use_mem_pool(pool):
            wrong_dtype = torch.ones(1, dtype=torch.int, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            win.put(wrong_dtype, dst_rank, 0, False)

        # Only one rank calls put. A missing source must fail locally rather than
        # entering collective window registration and mismatching the barrier.
        if self.rank == 0:
            unregistered = torch.ones(1, device=self.device)
            with self.assertRaisesRegex(RuntimeError, "not in a registered"):
                win.put(unregistered, dst_rank, 0, False)
        dist.barrier()
        win.tensor_deregister()

    def test_put_uses_destination_window_metadata(self):
        self._init_backend()
        pool = self._make_pool()
        self._probe_window_support(pool)
        with torch.cuda.use_mem_pool(pool):
            # Keep rank-dependent padding alive so the logical tensor starts at
            # a different offset in each rank's registered allocator segment.
            padding = torch.empty(1 + self.rank * 4096, device=self.device)
            win_buf = torch.zeros(16 + self.rank, device=self.device)
        win_buf[0] = self.rank + 10
        win = dist._new_window(win_buf)
        dst_rank = (self.rank + 1) % self.world_size
        src_rank = (self.rank - 1 + self.world_size) % self.world_size
        dst_size = 16 + dst_rank

        win.put(win_buf[:1], dst_rank, dst_size - 1, False)
        win.wait_signal(src_rank, False)
        torch.cuda.synchronize()
        self.assertEqual(win_buf[-1], src_rank + 10)

        win.tensor_deregister()
        del padding


def _make_window_test_class(backend_name, device_type):
    class WindowTest(AbstractWindowTest, MultiProcContinuousTest):
        @property
        def device_type(self) -> str:
            return device_type

    WindowTest.backend_name = backend_name
    class_name = backend_name.replace("-", " ").title().replace(" ", "")
    WindowTest.__name__ = f"{class_name}WindowTest"
    WindowTest.__qualname__ = WindowTest.__name__
    cls = unittest.skipIf(
        not dist.is_backend_available(backend_name),
        f"{backend_name} backend is not available",
    )(WindowTest)
    if device_type == "cuda":
        cls = unittest.skipIf(
            not TEST_CUDA or torch.cuda.device_count() < 2,
            "window CUDA tests require at least 2 GPUs",
        )(cls)
    return cls


for backend_name, device_type in WINDOW_BACKENDS:
    test_class = _make_window_test_class(backend_name, device_type)
    globals()[test_class.__name__] = test_class
# Unbound so the last class isn't collected a second time as `test_class`.
del test_class


if __name__ == "__main__":
    run_tests()
