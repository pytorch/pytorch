# Owner(s): ["oncall: distributed"]

import json
import os
import sys
import tempfile
import unittest
import unittest.mock
from datetime import timedelta

from test_hybrid_fake_pg import (
    _TIMEOUT,
    a2a_rows,
    a2a_send_rows,
    copy_and_gather_always,
    donors,
    tiled,
    value,
)

import torch
import torch.distributed as dist
from torch.distributed._backends import hybrid_fake as hybrid_fake_module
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


def _nccl_class() -> type:
    """The process group class that "nccl" currently creates."""
    dist.Backend._ensure_backend_registered(dist.Backend.NCCL)
    c10d = dist.distributed_c10d
    plugin = dist.Backend._plugins.get("NCCL")
    if plugin and plugin.creator_fn is c10d._create_nccl_process_group:
        return dist.ProcessGroupNCCL
    return c10d.ProcessGroupNCCL2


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
    def test_index_upload_ordered_for_any_stream(self):
        # The group uploads its indices when created. A lazy upload made while
        # waiting on a busy stream must be visible to a post-step on another.
        group = dist.new_group(list(range(self.virtual_world)))
        backend = dist.get_backend_impl(group, torch.device("cuda"))
        cuda = torch.device("cuda", torch.cuda.current_device())
        self.assertIn(("donor", cuda), backend._index_cache)
        self.assertIn(("real", cuda), backend._index_cache)
        backend._index_cache.clear()
        me = dist.get_rank()
        expected = torch.cat([value(d, device="cuda") for d in self.donor])
        busy_out, idle_out = torch.zeros_like(expected), torch.zeros_like(expected)
        busy, idle = torch.cuda.Stream(), torch.cuda.Stream()
        work = dist.all_gather_into_tensor(
            busy_out, value(me, device="cuda"), group=group, async_op=True
        )
        torch.cuda.set_sync_debug_mode("error")
        try:
            with torch.cuda.stream(busy):
                torch.cuda._sleep(1 << 29)
                work.wait()
            with torch.cuda.stream(idle):
                dist.all_gather_into_tensor(
                    idle_out, value(me, device="cuda"), group=group
                )
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()
        self.assertEqual(busy_out, expected)
        self.assertEqual(idle_out, expected)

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

    @unittest.skipIf(not hasattr(torch, "float8_e4m3fn"), "needs float8_e4m3fn")
    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_float8_all_to_all_fills(self):
        # CUDA has no float8 kernels for masked_fill_ or _foreach_zero_, which
        # the fills of slots with an empty donor segment must avoid. Rank 0
        # gets an empty segment from its donor, rank 2 a truncated one.
        me, d, w = dist.get_rank(), self.donor, self.virtual_world
        f8 = torch.float8_e4m3fn

        def as_f8(t):
            # Bytes below 0x7f, which are not NaN in float8_e4m3fn.
            return (t % 127).to(torch.uint8).view(f8)

        def rows(v, j, n):
            return as_f8(a2a_rows(v, j, n, device="cuda"))

        def unset(*shape):
            return torch.full(shape, 0x55, dtype=torch.uint8, device="cuda").view(f8)

        in_splits = [a2a_send_rows(me, j) for j in range(w)]
        out_splits = [
            a2a_send_rows(v, me) if d[v] == v else (3 * v + me) % 5 for v in range(w)
        ]
        inp = torch.cat([rows(me, j, n) for j, n in enumerate(in_splits)])
        out = unset(sum(out_splits), 2, 3)
        dist.all_to_all_single(out, inp, out_splits, in_splits)
        expected = [
            tiled(rows(d[v], me, a2a_send_rows(d[v], me)).view(torch.uint8), n)
            for v, n in enumerate(out_splits)
        ]
        self.assertEqual(out.view(torch.uint8), torch.cat(expected))

        def sent(k, j, c):
            return as_f8(10.0 * k + j + torch.arange(float(c), device="cuda"))

        for c in (2, 0):
            sizes = [c if d[v] == v else 1 + 6 * ((v + me) % 2) for v in range(w)]
            outs = [unset(n) for n in sizes]
            dist.all_to_all(outs, [sent(me, j, c) for j in range(w)])
            expected = [
                tiled(sent(d[v], me, c).view(torch.uint8), n)
                for v, n in enumerate(sizes)
            ]
            self.assertEqual([o.view(torch.uint8) for o in outs], expected)

    @unittest.skipIf(not hasattr(torch, "float8_e4m3fn"), "needs float8_e4m3fn")
    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_hybrid_all_to_all_fills(self):
        # Each uneven fill, whichever the selection rule picks.
        for plan in (copy_and_gather_always, lambda *a: None):
            with unittest.mock.patch.object(
                hybrid_fake_module, "_copy_and_gather_plan", plan
            ):
                self.test_all_to_all_fill_without_host_sync()
                self.test_float8_all_to_all_fills()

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
    def test_coalesced_future_does_not_block_caller(self):
        # The collective waits on a sleep on `delay`. Taking the future must
        # not make the current stream wait for the collective: the current
        # stream gets past it while the sleep still runs. The first pass is a
        # warm-up, as in test_coalesced_future_orders_consumer.
        me = dist.get_rank()
        expected = torch.cat([value(d, device="cuda") for d in self.donor])
        cuda = torch.device("cuda")
        delay, side = torch.cuda.Stream(), torch.cuda.Stream()
        for cycles in (0, 1 << 29):
            with torch.cuda.stream(delay):
                out = torch.zeros_like(expected)
                inp = value(me, device="cuda")
                torch.cuda._sleep(cycles)
                slept = torch.cuda.Event()
                slept.record()
                with dist._coalescing_manager(device=cuda, async_ops=True) as cm:
                    dist.all_gather_into_tensor(out, inp)
            fut = cm.works[0].get_future()
            passed = torch.cuda.Event()
            passed.record()
            passed.synchronize()
            if cycles:
                self.assertFalse(slept.query())
            with torch.cuda.stream(side):
                fut.wait()
                got = out.clone()
            torch.cuda.synchronize()
            self.assertEqual(got, expected)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_wait_after_future_orders_caller(self):
        # Taking the future runs the post-step on another stream; a later
        # wait() must order the current stream after it, with no fut.wait().
        me = dist.get_rank()
        expected = torch.cat([value(d, device="cuda") for d in self.donor])
        cuda = torch.device("cuda")
        delay = torch.cuda.Stream()
        for coalesced in (True, False):
            for cycles in (0, 1 << 29):
                with torch.cuda.stream(delay):
                    out = torch.zeros_like(expected)
                    inp = value(me, device="cuda")
                    torch.cuda._sleep(cycles)
                    if coalesced:
                        with dist._coalescing_manager(
                            device=cuda, async_ops=True
                        ) as cm:
                            dist.all_gather_into_tensor(out, inp)
                        work = cm.works[0]
                    else:
                        work = dist.all_gather_into_tensor(out, inp, async_op=True)
                work.get_future()
                work.wait()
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
    def test_new_group_creates_inner_nccl(self):
        # nccl2 rendezvouses every real rank when constructed, so it is built
        # with the group: a real rank whose p2p peers are all simulated never
        # creates it on use, and the other real ranks would wait for it.
        group = dist.new_group(list(range(self.virtual_world)))
        backend = dist.get_backend_impl(group, torch.device("cuda"))
        self.assertIsInstance(backend._inners["cuda"], _nccl_class())
        me = dist.get_rank()
        peer = next(r for r in self.real_ranks if r != me)
        sent = value(me, device="cuda")
        recv = torch.zeros_like(sent)
        dist.send(sent, me + 1, group=group)
        if me < peer:
            dist.send(sent, peer, group=group)
            dist.recv(recv, peer, group=group)
        else:
            dist.recv(recv, peer, group=group)
            dist.send(sent, peer, group=group)
        self.assertEqual(recv, value(peer, device="cuda"))

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_inner_nccl_follows_nccl_registration(self):
        c10d = dist.distributed_c10d
        cases = [(c10d._create_nccl2_process_group, c10d.ProcessGroupNCCL2)]
        if c10d._NCCL_LEGACY_AVAILABLE:
            cases.append((c10d._create_nccl_process_group, dist.ProcessGroupNCCL))
        for creator, cls in cases:
            plugin = dist.Backend._BackendPlugin(creator, True)
            with unittest.mock.patch.dict(dist.Backend._plugins, {"NCCL": plugin}):
                group = dist.new_group(list(range(self.virtual_world)))
            inner = dist.get_backend_impl(group, torch.device("cuda"))._inners["cuda"]
            self.assertIs(type(inner), cls)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_inner_nccl_carries_group_desc(self):
        desc = "hybrid_nccl_desc_check"
        group = dist.new_group(list(range(self.virtual_world)), group_desc=desc)
        inner = dist.get_backend_impl(group, torch.device("cuda"))._inners["cuda"]
        self.assertEqual(inner.options.group_desc, desc)
        t = value(dist.get_rank(), device="cuda")
        dist.all_reduce(t, group=group)
        # nccl2's profiler events carry no group description.
        if type(inner) is dist.distributed_c10d.ProcessGroupNCCL2:
            return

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

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_inner_nccl_default_timeout(self):
        # The setup passes a timeout to the world group, so check subgroups.
        ranks = list(range(self.virtual_world))
        for timeout, expected in (
            (None, dist.constants.default_pg_nccl_timeout),
            (timedelta(minutes=30), timedelta(minutes=30)),
        ):
            group = dist.new_group(ranks, timeout=timeout)
            inner = dist.get_backend_impl(group, torch.device("cuda"))._inners["cuda"]
            self.assertEqual(inner.options._timeout, expected)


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
        self.assertIsInstance(backend._inners["cuda"], _nccl_class())

        t = value(me)
        dist.all_reduce(t)
        self.assertEqual(t, sum(value(d) for d in self.donor))
        t = value(me, device="cuda")
        dist.all_reduce(t)
        self.assertEqual(t, sum(value(d, device="cuda") for d in self.donor))

        self.assertEqual(dist.distributed_c10d._get_object_coll_device(), "cpu")
        for root in self.real_ranks:
            obj = [{"rank": me}]
            dist.broadcast_object_list(obj, src=root)
            self.assertEqual(obj, [{"rank": root}])

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_coalesced_future_with_gloo_work(self):
        # A window with NCCL and Gloo works: the future must still order its
        # consumer after the NCCL kernel and the post-step. The first pass is a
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

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_inner_nccl_default_timeout(self):
        # Like "cpu:gloo,cuda:nccl", a mixed group gets the general default.
        group = dist.new_group(list(range(self.virtual_world)))
        inner = dist.get_backend_impl(group, torch.device("cuda"))._inners["cuda"]
        self.assertEqual(inner.options._timeout, dist.constants.default_pg_timeout)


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
