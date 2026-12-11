# Owner(s): ["oncall: distributed"]

import json
import os
import sys
import tempfile
import unittest

import torch
import torch.distributed as dist
from test_hybrid_fake_pg import _TIMEOUT, a2a_rows, a2a_send_rows, donors, tiled, value
from torch.distributed._backends.hybrid_fake import init_hybrid_fake_process_group
from torch.profiler import ProfilerActivity
from torch.testing._internal.common_cuda import TEST_MULTIGPU
from torch.testing._internal.common_distributed import (
    MultiProcContinuousTest,
    requires_nccl,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import HardwareClassification, run_tests


if not dist.is_available():
    print("Distributed not available, skipping tests", file=sys.stderr)
    sys.exit(0)


class _HybridNCCLSetup:
    world_size = 2
    real_ranks = [0, 2]
    virtual_world = 4
    device_types: tuple[str, ...] = ()

    @classmethod
    def device_type(cls) -> str:
        return "cuda"

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file, device_index=None):
        torch.cuda.set_device(rank if device_index is None else device_index)
        init_hybrid_fake_process_group(
            cls.virtual_world,
            cls.real_ranks,
            device_types=cls.device_types,
            rank=cls.real_ranks[rank],
            store=dist.FileStore(rdvz_file, world_size),
            timeout=_TIMEOUT,
        )

    @property
    def donor(self):
        return donors(list(range(self.virtual_world)), self.real_ranks)


@unittest.skipIf(not TEST_MULTIGPU, "NCCL test requires 2+ GPUs")
class TestHybridFakeNCCL(_HybridNCCLSetup, MultiProcContinuousTest):
    """Bound to cuda only, like a group with backend "nccl"."""

    hw_classification = HardwareClassification.CUDA

    device_types = ("cuda",)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_async_all_gather_waited_on_another_stream(self):
        me = dist.get_rank()
        out = torch.zeros(4 * self.virtual_world, dtype=torch.float64, device="cuda")
        side = torch.cuda.Stream()
        with torch.cuda.stream(side):
            work = dist.all_gather_into_tensor(
                out, value(me, device="cuda"), async_op=True
            )
        work.wait()
        self.assertEqual(out, torch.cat([value(d, device="cuda") for d in self.donor]))

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_all_to_all_fill_without_host_sync(self):
        me, d, w = dist.get_rank(), self.donor, self.virtual_world
        in_splits = [a2a_send_rows(me, j) for j in range(w)]
        out_splits = [
            a2a_send_rows(v, me) if d[v] == v else (3 * v + me) % 5 for v in range(w)
        ]
        cases = [
            ([2] * w, [2] * w, lambda v: 2),
            (in_splits, out_splits, lambda v: a2a_send_rows(v, me)),
        ]
        # Earlier tests may have cached the donor index; building it must not
        # sync either.
        dist.get_backend_impl(None, torch.device("cuda"))._index_cache.clear()
        for in_rows, out_rows, sent in cases:
            inp = torch.cat(
                [a2a_rows(me, j, n, device="cuda") for j, n in enumerate(in_rows)]
            )
            out = torch.zeros(sum(out_rows), 2, 3, device="cuda")
            torch.cuda.set_sync_debug_mode("error")
            try:
                dist.all_to_all_single(out, inp, out_rows, in_rows)
            finally:
                torch.cuda.set_sync_debug_mode("default")
            expected = [
                tiled(a2a_rows(d[v], me, sent(d[v]), device="cuda"), n)
                for v, n in enumerate(out_rows)
            ]
            self.assertEqual(out, torch.cat(expected))

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_coalesced_future_orders_consumer(self):
        # The sleep holds the NCCL kernel back until the host has enqueued the
        # consumer, which must still see the simulated slots filled. The first
        # pass creates the communicator and loads the kernels, either of which
        # would outlast the sleep.
        me = dist.get_rank()
        expected = torch.cat([value(d, device="cuda") for d in self.donor])
        cuda = torch.device("cuda")
        side = torch.cuda.Stream()
        for cycles in (0, 1 << 29):
            out = torch.zeros_like(expected)
            torch.cuda._sleep(cycles)
            with dist._coalescing_manager(device=cuda, async_ops=True) as cm:
                dist.all_gather_into_tensor(out, value(me, device="cuda"))
            fut = cm.works[0].get_future()
            with torch.cuda.stream(side):
                fut.wait()
                got = out.clone()
            torch.cuda.synchronize()
            self.assertEqual(got, expected)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_object_collectives_and_barrier_use_nccl(self):
        me = dist.get_rank()
        objs = [None] * self.virtual_world
        dist.all_gather_object(objs, {"rank": me})
        self.assertEqual(objs, [{"rank": d} for d in self.donor])
        for root in self.real_ranks:
            obj = [{"rank": me}]
            dist.broadcast_object_list(obj, src=root)
            self.assertEqual(obj, [{"rank": root}])
        dist.barrier()
        self.assertEqual(dist.group.WORLD._device_types, [torch.device("cuda")])
        backend = dist.get_backend_impl(None, torch.device("cuda"))
        self.assertEqual(list(backend._inners), ["cuda"])

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_batch_isend_irecv_coalesces_on_inner_nccl(self):
        # NCCL supports coalescing, so the hybrid group coalesces the batch on
        # the inner NCCL backend instead of issuing each op eagerly.
        me = dist.get_rank()
        peer = next(r for r in self.real_ranks if r != me)
        recv = torch.zeros(4, dtype=torch.float64, device="cuda")
        ops = [
            dist.P2POp(dist.isend, value(me, device="cuda"), peer),
            dist.P2POp(dist.irecv, recv, peer),
        ]
        for work in dist.batch_isend_irecv(ops):
            work.wait()
        self.assertEqual(recv, value(peer, device="cuda"))

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_inner_nccl_carries_group_desc(self):
        desc = "hybrid_nccl_desc_check"
        group = dist.new_group(list(range(self.virtual_world)), group_desc=desc)
        t = value(dist.get_rank(), device="cuda")
        dist.all_reduce(t, group=group)

        activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities) as prof:
            dist.all_reduce(t, group=group)
            torch.cuda.synchronize()
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            trace_path = f.name
        try:
            prof.export_chrome_trace(trace_path)
            with open(trace_path) as f:
                events = json.load(f)["traceEvents"]
        finally:
            os.unlink(trace_path)
        descs = {
            ev["args"].get("Process Group Description")
            for ev in events
            if ev.get("name") == "record_param_comms"
        }
        self.assertEqual(descs, {desc})


@unittest.skipIf(not TEST_MULTIGPU, "NCCL test requires 2+ GPUs")
class TestHybridFakeMixedDevices(_HybridNCCLSetup, MultiProcContinuousTest):
    """Bound to cpu and cuda, like a group with backend "cpu:gloo,cuda:nccl"."""

    hw_classification = HardwareClassification.CUDA

    device_types = ("cpu", "cuda")

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_cpu_over_gloo_and_cuda_over_nccl(self):
        me = dist.get_rank()
        backend = dist.get_backend_impl(None, torch.device("cpu"))
        self.assertIs(backend, dist.get_backend_impl(None, torch.device("cuda")))
        self.assertIsInstance(backend._inners["cpu"], dist.ProcessGroupGloo)
        self.assertNotIn("cuda", backend._inners)

        t = value(me)
        dist.all_reduce(t)
        self.assertEqual(t, sum(value(d) for d in self.donor))
        t = value(me, device="cuda")
        dist.all_reduce(t)
        self.assertEqual(t, sum(value(d, device="cuda") for d in self.donor))
        self.assertIsInstance(backend._inners["cuda"], dist.ProcessGroupNCCL)

        self.assertEqual(dist.distributed_c10d._get_object_coll_device(), "cpu")
        for root in self.real_ranks:
            obj = [{"rank": me}]
            dist.broadcast_object_list(obj, src=root)
            self.assertEqual(obj, [{"rank": root}])

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_coalesced_future_with_gloo_work(self):
        # A window with NCCL and Gloo works: the future must still order its
        # consumer after the NCCL kernel and the post-step. A new group leaves
        # the default group without the inner NCCL, as
        # test_cpu_over_gloo_and_cuda_over_nccl expects. The first pass is a
        # warm-up, as in test_coalesced_future_orders_consumer.
        me = dist.get_rank()
        group = dist.new_group(list(range(self.virtual_world)))
        backend = dist.get_backend_impl(group, torch.device("cuda"))
        expected = torch.cat([value(d, device="cuda") for d in self.donor])
        side = torch.cuda.Stream()
        for cycles in (0, 1 << 29):
            out = torch.zeros_like(expected)
            t = value(me)
            torch.cuda._sleep(cycles)
            backend.start_coalescing()
            backend.all_gather_single(out, value(me, device="cuda"))
            backend.allreduce([t])
            fut = backend.end_coalescing().get_future()
            with torch.cuda.stream(side):
                fut.wait()
                got = out.clone()
            torch.cuda.synchronize()
            self.assertEqual(got, expected)
            self.assertEqual(t, sum(value(d) for d in self.donor))


@unittest.skipIf(not TEST_MULTIGPU, "NCCL test requires 2+ GPUs")
class TestHybridFakeCallerDevice(_HybridNCCLSetup, MultiProcContinuousTest):
    """The caller's current device differs from LOCAL_RANK; init must keep it."""

    hw_classification = HardwareClassification.CUDA

    device_types = ("cuda",)

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file):
        os.environ["LOCAL_RANK"] = str(rank)
        super()._init_pg(rank, world_size, rdvz_file, device_index=1 - rank)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_barrier_as_first_op_uses_caller_device(self):
        # dist.barrier passes "cuda" without an index, from which legacy NCCL
        # would guess the LOCAL_RANK device.
        group = dist.new_group(list(range(self.virtual_world)))
        dist.barrier(group=group)
        self.assertFalse(torch._C._cuda_hasPrimaryContext(self.rank))
        device = torch.device("cuda", 1 - self.rank)
        t = value(dist.get_rank(), device=device)
        dist.all_reduce(t, group=group)
        self.assertEqual(t, sum(value(d, device=device) for d in self.donor))

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_init_keeps_caller_device(self):
        device = torch.device("cuda", 1 - self.rank)
        self.assertEqual(torch.cuda.current_device(), device.index)
        me = dist.get_rank()
        t = value(me, device=device)
        dist.all_reduce(t)
        self.assertEqual(t, sum(value(d, device=device) for d in self.donor))
        dist.barrier()
        obj = [{"rank": me}]
        dist.broadcast_object_list(obj, src=self.real_ranks[1])
        self.assertEqual(obj, [{"rank": self.real_ranks[1]}])


if __name__ == "__main__":
    run_tests()
