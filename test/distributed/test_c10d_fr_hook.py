# Owner(s): ["oncall: distributed"]
#
# Backend-agnostic tests for the FlightRecorder hook
# (torch._C._distributed_c10d.FlightRecorderHook): FlightRecorder recording
# driven by the ProcessGroup pre/post collective hooks rather than native
# backend integration, so it works for any backend routed through c10d ops.
# Modeled on torchcomms' hooks/fr FlightRecorderTest; parameterized over
# backends like test_c10d_fault_tolerance.py.

import json
import multiprocessing
import os
import pickle
import signal
import stat
import sys
import tempfile
import threading
import time
import unittest
from datetime import timedelta
from unittest import mock

import torch
import torch.distributed as dist


if not dist.is_available():
    print("distributed package not available, skipping tests", file=sys.stderr)
    sys.exit(0)

from torch._C._distributed_c10d import BarrierOptions, FlightRecorderHook, WorkResult
from torch.distributed.distributed_c10d import _world
from torch.testing._internal.common_distributed import MultiProcessTestCase
from torch.testing._internal.common_utils import run_tests, TEST_CUDA, TestCase
from torch.testing._internal.distributed.fake_pg import FakeStore


FR_HOOK_BACKENDS = [
    ("fake", "cpu"),
    ("gloo", "cpu"),
    ("nccl2", "cuda"),
]


class AbstractFlightRecorderHookTest:
    @property
    def world_size(self):
        return 2

    @property
    def device(self):
        if self.device_type == "cuda":
            return torch.device(f"cuda:{self.rank}")
        return torch.device(self.device_type)

    def setUp(self):
        super().setUp()
        # The recorder reads the size once per process, at construction.
        small = self._testMethodName == "test_buffer_wraparound"
        os.environ["TORCH_FR_BUFFER_SIZE"] = "10" if small else "2000"
        # Spawned children do not re-run setUp, so they pick the dump prefix
        # out of the inherited environment rather than off self.
        self.tempdir = tempfile.TemporaryDirectory()
        os.environ["TORCH_FR_DUMP_TEMP_FILE"] = os.path.join(
            self.tempdir.name, "trace_"
        )
        self._spawn_processes()

    def tearDown(self):
        if dist.is_initialized():
            dist.destroy_process_group()
        os.environ.pop("TORCH_FR_DUMP_TEMP_FILE", None)
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    def _dump_file_name(self):
        return os.environ["TORCH_FR_DUMP_TEMP_FILE"] + str(self.rank)

    def _init_pg(self, enable_reconfigure=False):
        os.environ["LOCAL_RANK"] = str(self.rank)
        if self.device_type == "cuda":
            torch.cuda.set_device(self.rank)
        if self._communicates:
            self.store = dist.FileStore(self.file_name, self.world_size)
        else:
            self.store = FakeStore()
        dist.init_process_group(
            self.backend_name,
            world_size=self.world_size,
            rank=self.rank,
            store=self.store,
            timeout=timedelta(seconds=60),
            enable_reconfigure=enable_reconfigure,
        )
        return dist.group.WORLD

    def _all_entries(self, backend=None):
        trace = json.loads(
            torch._C._distributed_c10d._dump_fr_trace_json(
                backend=backend if backend is not None else self.backend_name
            )
        )
        return trace.get("entries", [])

    def _name(self, op):
        # The hook writes the backend's own name as the comm_lib field, so
        # profiling names are backend-specific.
        return f"{self.backend_name}:{op}"

    def _hook_entries(self):
        # Every backend under test here is hooked, and each hooked backend
        # records into a recorder instance of its own, so nothing else writes
        # to the one being read.
        return self._all_entries()

    @property
    def _auto_attached(self):
        # _maybe_attach_flight_recorder skips a group whose every device is
        # served by a backend that either records itself or never
        # communicates, so "fake" has to be attached by hand.
        return self.backend_name != "fake"

    @property
    def _communicates(self):
        return self.backend_name != "fake"

    def _await_retired(self, count=0, timeout=60.0):
        # Completion arrives when the backend establishes it: at issue for
        # fake; for gloo when its worker thread finishes the op (p2p only in
        # wait()); for nccl2 on its watchdog, which ticks about once a second,
        # or on the next collective through the same group. Nothing polls at dump
        # time any more, so a dump taken the instant after cuda.synchronize()
        # can be one tick early.
        deadline = time.time() + timeout
        while True:
            entries = self._hook_entries()
            done = len(entries) >= count and all(e["retired"] for e in entries)
            if done or time.time() >= deadline:
                return entries
            time.sleep(0.05)

    def _fr_hook(self, pg):
        # Groups whose backends have no native recording already got a hook at
        # creation time; reuse it rather than attaching a second one, which
        # would record every collective twice. A hand-attached hook is given
        # the same global rank mapping _maybe_attach_flight_recorder passes,
        # which is the only source of one for a backend that does not fill in
        # Options::global_ranks_in_group.
        hook = _world.pg_flight_recorder_hooks.get(pg)
        if hook is not None:
            return hook
        return FlightRecorderHook.attach(pg, dist.get_process_group_ranks(pg))

    def _issue_after_callback(self, issue, key):
        # A callback added to an already completed future runs at once, maybe
        # while the hook's still runs on the thread that completed it. Rank 1
        # issues only after rank 0 added its callback, so on rank 0 it runs
        # after the hook's. Needs an initialized comm, or rank 0's issue blocks.
        # "fake" completes at issue, on this thread, so needs no gate.
        store = dist.distributed_c10d._get_default_store()
        gate = self._communicates
        if gate and self.rank != 0:
            store.wait([key], timedelta(seconds=60))
        work = issue()
        done = work.get_future_result().then(lambda fut: fut.value())
        if gate and self.rank == 0:
            store.set(key, "1")
        return work, done

    def test_records_and_retires_collectives(self):
        pg = self._init_pg()
        hook = self._fr_hook(pg)
        before = len(self._hook_entries())

        t = torch.ones(8, device=self.device)
        dist.all_reduce(t)
        dist.broadcast(t, src=0)
        dist.barrier()
        if self.device_type == "cuda":
            torch.cuda.synchronize()

        entries = self._await_retired(before + 3)[before:]
        names = [e["profiling_name"] for e in entries]
        self.assertIn(self._name("all_reduce"), names)
        self.assertIn(self._name("broadcast"), names)
        self.assertIn(self._name("barrier"), names)
        for e in entries:
            self.assertTrue(e["retired"], msg=str(e))
            self.assertEqual(e["state"], "completed", msg=str(e))
            # FakeProcessGroup ignores the init timeout.
            if self.backend_name != "fake":
                self.assertEqual(e["timeout_ms"], 60000, msg=str(e))
        # Frames and pg_status as the pickle dump (torchfrtrace's input)
        # reports them.
        trace = pickle.loads(
            torch._C._distributed_c10d._dump_fr_trace(backend=self.backend_name)
        )
        last = trace["entries"][-1]
        self.assertIn("test_c10d_fr_hook.py", str(last["frames"]))
        status = trace["pg_status"][str(last["pg_id"])]
        self.assertEqual(status["last_enqueued_collective"], last["op_id"])
        self.assertEqual(status["last_completed_collective"], last["op_id"])
        hook.remove()

    def test_entry_state_from_result_future(self):
        # Tier one: the backend completes the Work's result future once it
        # establishes completion, so "completed" is reachable without the hook
        # polling anything. See
        # FlightRecorderHookNoResultFutureTest for the other tier.
        self._init_pg()
        sub_pg = dist.new_group(list(range(self.world_size)))
        hook = self._fr_hook(sub_pg)
        before = len(self._hook_entries())

        t = torch.ones(8, device=self.device)
        for _ in range(3):
            dist.all_reduce(t, group=sub_pg)
        if self.device_type == "cuda":
            torch.cuda.synchronize()

        entries = self._await_retired(before + 3)[before:]
        self.assertEqual(len(entries), 3)
        # Discovery is when the backend told the hook, so it is always set for a
        # completed entry.
        for e in entries:
            self.assertEqual(e["state"], "completed", msg=str(e))
            self.assertGreater(e["time_discovered_completed_ns"], 0, msg=str(e))
            self.assertGreater(e["time_discovered_started_ns"], 0, msg=str(e))
        hook.remove()

    def test_duration_ms_absent_without_backend_timing(self):
        # duration_ms comes from the backend, which reports none unless it was
        # asked to time collectives. There is deliberately no host clock stand-in:
        # the result is published on a watchdog tick, so a wall clock would
        # measure how late it was published, not the collective.
        pg = self._init_pg()
        hook = self._fr_hook(pg)
        before = len(self._hook_entries())

        t = torch.ones(8, device=self.device)
        for _ in range(3):
            dist.all_reduce(t)
        if self.device_type == "cuda":
            torch.cuda.synchronize()

        entries = self._await_retired(before + 3)[before:]
        self.assertEqual(len(entries), 3)
        for e in entries:
            self.assertEqual(e["state"], "completed", msg=str(e))
            self.assertNotIn("duration_ms", e, msg=str(e))
        hook.remove()

    def test_duration_ms_from_backend_timing(self):
        # With timing on, duration_ms is the backend's own device measurement
        # of the collective, not a host-side upper bound.
        pg = self._init_pg()
        if self.backend_name != "nccl2":
            self.skipTest("backend cannot time collectives")
        # Before the first collective: works created earlier carry untimed
        # events, so their completion can report no duration.
        pg._enable_collectives_timing()
        hook = self._fr_hook(pg)
        before = len(self._hook_entries())

        t = torch.ones(1024, device=self.device)
        for _ in range(3):
            dist.all_reduce(t)
        torch.cuda.synchronize()

        entries = self._await_retired(before + 3)[before:]
        self.assertEqual(len(entries), 3)
        for e in entries:
            self.assertIn("duration_ms", e, msg=str(e))
            self.assertGreater(e["duration_ms"], 0.0, msg=str(e))
            self.assertLess(e["duration_ms"], 60000.0, msg=str(e))
        hook.remove()

    def test_timed_work_released_after_result(self):
        # With timing on, the hook holds a Work until its result is published,
        # to read its duration. It must not keep the outputs alive after that.
        pg = self._init_pg()
        if self.backend_name != "nccl2":
            self.skipTest("backend cannot time collectives")
        pg._enable_collectives_timing()
        hook = self._fr_hook(pg)
        try:
            t = torch.ones(1024, device=self.device)
            dist.all_reduce(t)
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated(self.device)

            big = torch.ones(4 * 1024 * 1024, device=self.device)
            nbytes = big.numel() * big.element_size()
            before = len(self._hook_entries())
            work, done = self._issue_after_callback(
                lambda b=big: dist.all_reduce(b, async_op=True), "timed_work"
            )
            for _ in range(3):
                dist.all_reduce(t)
            done.wait()
            # The hook did hold the Work: it read the duration.
            e = self._hook_entries()[before]
            # wait() drops the backend's own stash of the input.
            work.wait()
            del work, big, done
            # The next collective releases what the hook held.
            dist.all_reduce(t)
            torch.cuda.synchronize()
            if self.rank == 0:
                self.assertIn("duration_ms", e, msg=str(e))
                self.assertLess(torch.cuda.memory_allocated(self.device), base + nbytes)
        finally:
            hook.remove()

    def test_hung_collective_reads_not_completed(self):
        # The property the whole design exists for: a dump taken while a
        # collective is stuck must show that collective as not completed, and
        # must still show the ones before it as completed. Rank 1 joins late,
        # so rank 0's second all_reduce is genuinely in flight while it dumps.
        if not self._communicates or self.device_type != "cuda":
            self.skipTest("needs a backend whose collectives really block")
        pg = self._init_pg()
        hook = self._fr_hook(pg)
        t = torch.ones(8, device=self.device)
        dist.all_reduce(t)
        torch.cuda.synchronize()
        before = len(self._await_retired(1))
        store = dist.distributed_c10d._get_default_store()

        if self.rank == 0:
            # Returns as soon as it is issued: a c10d wait() on CUDA only
            # orders the caller's stream after the collective.
            dist.all_reduce(t)
            # Long enough for several watchdog ticks, so this is the backend
            # having found nothing to report rather than not having looked.
            time.sleep(5)
            entries = self._hook_entries()
            hung = entries[before:]
            self.assertEqual(len(hung), 1, msg=str(hung))
            self.assertNotEqual(hung[0]["state"], "completed", msg=str(hung[0]))
            self.assertFalse(hung[0]["retired"], msg=str(hung[0]))
            self.assertEqual(hung[0]["time_discovered_completed_ns"], 0)
            # ... and the healthy ones before it are unaffected.
            self.assertEqual(entries[before - 1]["state"], "completed")
            store.set("hung_collective_checked", "1")
        else:
            store.wait(["hung_collective_checked"], timedelta(seconds=60))
            dist.all_reduce(t)

        torch.cuda.synchronize()
        # Once it finishes, its result future reports that too.
        self.assertEqual(self._await_retired()[-1]["state"], "completed")
        hook.remove()

    def test_op_names_distinguish_collective_variants(self):
        # The op name is what the analyzer keys its per-collective size rules
        # off, so every dispatcher op has to keep its own spelling. Folding
        # _allgather_base into "all_gather" made the list-form numel rule apply
        # to a flattened buffer, and folding alltoall_base into "all_to_all"
        # meant a rank doing one could match a peer doing the other.
        pg = self._init_pg()
        hook = self._fr_hook(pg)
        before = len(self._hook_entries())

        n = self.world_size
        shard = torch.ones(8, device=self.device)
        flat = torch.ones(8 * n, device=self.device)
        dist.all_reduce(shard)
        dist.all_gather([torch.empty_like(shard) for _ in range(n)], shard)
        dist.all_gather_into_tensor(torch.empty_like(flat), shard)
        dist.reduce_scatter(
            torch.empty_like(shard), [torch.ones_like(shard) for _ in range(n)]
        )
        dist.reduce_scatter_tensor(torch.empty_like(shard), flat)
        dist.all_to_all(list(torch.empty_like(flat).chunk(n)), list(flat.chunk(n)))
        dist.all_to_all_single(torch.empty_like(shard), shard)
        with dist._coalescing_manager():
            for _ in range(2):
                dist.all_reduce(torch.ones(4, device=self.device))
        with dist._coalescing_manager():
            for _ in range(2):
                dist.all_gather_into_tensor(torch.empty_like(flat), shard)
        with dist._coalescing_manager():
            for _ in range(2):
                dist.reduce_scatter_tensor(torch.empty_like(shard), flat)
        if self.device_type == "cuda":
            torch.cuda.synchronize()

        entries = self._hook_entries()[before:]
        self.assertEqual(
            [e["profiling_name"] for e in entries],
            [
                self._name(op)
                for op in (
                    "all_reduce",
                    "all_gather",
                    "_all_gather_base",
                    "reduce_scatter",
                    "_reduce_scatter_base",
                    "all_to_all",
                    "all_to_all_single",
                    "allreduce_coalesced",
                    "all_gather_into_tensor_coalesced",
                    "reduce_scatter_tensor_coalesced",
                )
            ],
        )
        # Every one of them has to be a name the analyzer accepts, or the
        # entry is dropped from the timeline entirely.
        from torch.distributed.flight_recorder.components.types import Op

        for e in entries:
            pg_name = e["process_group"][0]
            Op(e, {pg_name: set(range(n))}, pg_name)
        # allreduce_coalesced has no output tensors of its own either, so it
        # needs the same input mirroring as all_reduce.
        coalesced = entries[-3]
        self.assertEqual(coalesced["input_sizes"], coalesced["output_sizes"])
        hook.remove()

    def test_recv_any_source_records_unknown_peer(self):
        # recv_any_source has no peer until a message arrives. Writing -1 made
        # the analyzer index the group's rank list from the end and pin the
        # recv on the highest-ranked member.
        from torch.distributed.flight_recorder.components.types import Op

        if self.backend_name == "nccl2":
            self.skipTest("backend does not support recv_any_source")
        pg = self._init_pg()
        hook = self._fr_hook(pg)
        before = len(self._hook_entries())

        t = torch.empty(4, device=self.device)
        if self._communicates and self.rank == 0:
            pg.send([t], 1, 0).wait()
            hook.remove()
            return
        # Not dist.recv(t, src=None): it asks the returned Work who the sender
        # was, which the fake backend cannot answer.
        pg.recv_anysource([t], 0).wait()

        entries = self._hook_entries()[before:]
        self.assertEqual(len(entries), 1, msg=str(entries))
        e = entries[0]
        self.assertEqual(e["profiling_name"], self._name(f"recv {self.rank}<-?"))
        pg_name = e["process_group"][0]
        op = Op(e, {pg_name: set(range(self.world_size))}, pg_name)
        self.assertIsNone(op.src)
        self.assertIsNone(op._src_g)
        self.assertEqual(op.dst, self.rank)
        hook.remove()

    def test_subgroup_publishes_real_global_ranks(self):
        # A subgroup's membership and this rank's dump file name both come from
        # the global rank mapping. Falling back to 0..size-1 when the backend
        # has none made every member of a subgroup claim a global rank that
        # belongs to someone else: the analyzer then saw a membership that
        # never existed, and -- since the file is <prefix><rank> and the loader
        # parses the rank back out of the name -- several ranks wrote the same
        # file and all but one post-mortem was lost.
        import ast

        import requests

        from torch._C._distributed_c10d import _WorkerServer

        last = self.world_size - 1
        if last == 0:
            self.skipTest("needs a subgroup that excludes rank 0")
        pg = self._init_pg()
        self._fr_hook(pg)
        sub = dist.new_group([last])
        if self.rank != last:
            return
        hook = self._fr_hook(sub)

        dist.all_reduce(torch.ones(4, device=self.device), group=sub)
        if self.device_type == "cuda":
            torch.cuda.synchronize()

        trace = json.loads(
            torch._C._distributed_c10d._dump_fr_trace_json(backend=self.backend_name)
        )
        ranks = ast.literal_eval(trace["pg_config"][sub.group_name]["ranks"])
        self.assertEqual(ranks, [last])

        # The handler names the file from the rank the recorder was told, so
        # this is what catches setRank being overwritten with a group-local one.
        server = _WorkerServer("", 0)
        self.addCleanup(server.shutdown)
        res = requests.post(
            f"http://localhost:{server.port}/handler/fr_dump_file"
            f"?backend={self.backend_name}",
            timeout=60,
        )
        self.assertEqual(res.status_code, 200)
        path = self._dump_file_name()
        deadline = time.time() + 60
        while not os.path.exists(path) and time.time() < deadline:
            time.sleep(0.1)
        self.assertTrue(os.path.exists(path), msg=f"no dump written to {path}")
        self.assertFalse(os.path.exists(os.environ["TORCH_FR_DUMP_TEMP_FILE"] + "0"))
        hook.remove()

    def test_attach_without_rank_mapping_publishes_nothing(self):
        # Nothing is invented when neither the caller nor the backend can say
        # what this group's global ranks are: the collectives are still
        # recorded, but no membership is published for the group.
        if self.backend_name != "fake":
            # Backends that fill in Options::global_ranks_in_group cannot
            # reach this path.
            self.skipTest("backend supplies its own global rank mapping")
        last = self.world_size - 1
        pg = self._init_pg()
        self._fr_hook(pg)
        sub = dist.new_group([last])
        if self.rank != last:
            return
        hook = FlightRecorderHook.attach(sub)

        before = len(self._hook_entries())
        dist.all_reduce(torch.ones(4, device=self.device), group=sub)

        trace = json.loads(
            torch._C._distributed_c10d._dump_fr_trace_json(backend=self.backend_name)
        )
        self.assertEqual(len(trace["entries"]) - before, 1)
        self.assertNotIn(sub.group_name, trace["pg_config"])
        hook.remove()

    def test_records_tensor_metadata(self):
        pg = self._init_pg()
        hook = self._fr_hook(pg)
        before = len(self._hook_entries())

        t = torch.ones(4, 8, device=self.device)
        dist.all_reduce(t)

        entries = self._hook_entries()[before:]
        allreduce = [
            e for e in entries if e["profiling_name"] == self._name("all_reduce")
        ]
        self.assertEqual(len(allreduce), 1)
        self.assertEqual(allreduce[0]["input_sizes"], [[4, 8]])
        self.assertEqual(allreduce[0]["input_dtypes"], ["Float"])
        hook.remove()

    def test_coalesced_p2p_retires_from_batch_result(self):
        # nccl2 returns a sentinel for each op in a coalesced p2p window. Its
        # result future and duration are the batch's, so those entries read
        # "completed" with the batch's duration_ms.
        if self.backend_name != "nccl2":
            self.skipTest("nccl2 coalesced p2p sentinel")
        pg = self._init_pg()
        pg._enable_collectives_timing()
        hook = self._fr_hook(pg)
        before = len(self._hook_entries())

        peer = 1 - self.rank
        send_t = torch.ones(4, device=self.device)
        recv_t = torch.empty(4, device=self.device)
        pg._start_coalescing(self.device)
        try:
            works = [dist.isend(send_t, peer), dist.irecv(recv_t, peer)]
            # The batch can't complete inside the window, so these run after
            # the hook's callbacks, added at issue.
            done = [w.get_future_result().then(lambda f: f.value()) for w in works]
        finally:
            pg._end_coalescing(self.device)
        for fut in done:
            fut.wait()

        entries = self._hook_entries()[before:]
        p2p = [e for e in entries if e["is_p2p"]]
        self.assertEqual(len(p2p), 2, msg=str(entries))
        for e in p2p:
            self.assertEqual(e["state"], "completed", msg=str(e))
            self.assertGreater(e["time_discovered_completed_ns"], 0, msg=str(e))
            self.assertIn("duration_ms", e, msg=str(e))
            self.assertGreater(e["duration_ms"], 0.0, msg=str(e))
        self.assertEqual(p2p[0]["duration_ms"], p2p[1]["duration_ms"])
        hook.remove()

    def test_p2p_and_collective_seq_ids(self):
        pg = self._init_pg()
        hook = self._fr_hook(pg)
        before = len(self._hook_entries())

        t = torch.ones(4, device=self.device)
        dist.all_reduce(t)
        send_t = torch.ones(4, device=self.device)
        recv_t = torch.empty(4, device=self.device)
        peer = 1 - self.rank
        if self.rank == 0:
            dist.send(send_t, peer)
            dist.recv(recv_t, peer)
        else:
            dist.recv(recv_t, peer)
            dist.send(send_t, peer)
        if self.device_type == "cuda":
            torch.cuda.synchronize()

        entries = self._hook_entries()[before:]
        p2p = [e for e in entries if e["is_p2p"]]
        coll = [e for e in entries if e["profiling_name"] == self._name("all_reduce")]
        self.assertEqual(len(p2p), 2)
        self.assertEqual(len(coll), 1)
        # P2P ops advance p2p_seq_id only; collectives advance
        # collective_seq_id only.
        self.assertEqual(sorted(e["p2p_seq_id"] for e in p2p), [1, 2])
        self.assertEqual(coll[0]["collective_seq_id"], 1)
        # The peer goes into the name the way the analyzer parses it, with
        # group-local ranks.
        self.assertEqual(
            sorted(e["profiling_name"] for e in p2p),
            sorted(
                [
                    self._name(f"send {self.rank}->{peer}"),
                    self._name(f"recv {self.rank}<-{peer}"),
                ]
            ),
        )
        hook.remove()

    def test_split_group_not_recorded(self):
        pg = self._init_pg()
        if not pg._get_backend(self.device).supports_splitting:
            self.skipTest(f"{self.backend_name} does not support split_group")
        hook = self._fr_hook(pg)
        dist.all_reduce(torch.ones(4, device=self.device))
        entries = self._hook_entries()
        self.assertEqual(entries[-1]["profiling_name"], self._name("all_reduce"))

        child = dist.split_group(split_ranks=[list(range(self.world_size))])
        self.assertEqual(self._hook_entries()[len(entries) :], [])
        # Gloo's connecting side returns from split_group before its peer has
        # finished the handshake; closing the child then fails the peer's connect.
        dist.barrier()
        dist.destroy_process_group(child)
        hook.remove()

    def test_reconfigure_restarts_seq_ids(self):
        pg = self._init_pg(enable_reconfigure=True)
        if not pg.supports_reconfigure:
            self.skipTest(f"{self.backend_name} does not support reconfigure")
        hook = self._fr_hook(pg)
        t = torch.ones(4, device=self.device)
        peer = 1 - self.rank

        def ops():
            dist.all_reduce(t)
            if self.rank == 0:
                dist.send(t, peer)
            else:
                dist.recv(t, peer)

        def reconfigure(uuid):
            self.store.set(
                f"fr_handle_{uuid}_{self.rank}", dist._get_reconfigure_handle()
            )
            handles = [
                self.store.get(f"fr_handle_{uuid}_{rank}").decode()
                for rank in range(self.world_size)
            ]
            dist._reconfigure(uuid, handles, timeout=timedelta(seconds=60)).wait()

        # A reconfigurable group runs no ops until its first reconfigure.
        reconfigure(1)
        ops()
        # Reconfigure may revoke in-flight work.
        if self.device_type == "cuda":
            torch.cuda.synchronize()
        before = len(self._hook_entries())
        reconfigure(2)
        ops()
        if self.device_type == "cuda":
            torch.cuda.synchronize()

        # The reconfigure itself is not recorded, and the reconfigured group
        # counts both sequences from one again.
        entries = self._hook_entries()[before:]
        self.assertEqual(len(entries), 2, msg=str(entries))
        self.assertEqual(entries[0]["profiling_name"], self._name("all_reduce"))
        self.assertEqual(entries[0]["collective_seq_id"], 1)
        self.assertTrue(entries[1]["is_p2p"], msg=str(entries[1]))
        self.assertEqual(entries[1]["p2p_seq_id"], 1)
        hook.remove()

    def test_entries_parse_with_trace_analyzer(self):
        # The dumped entries must be readable by torchfrtrace; parsing them
        # with its Op class is what catches a profiling_name that the analyzer
        # rejects (unknown backend prefix, unknown op name, missing p2p peer).
        from torch.distributed.flight_recorder.components.types import Op

        pg = self._init_pg()
        hook = self._fr_hook(pg)
        before = len(self._hook_entries())

        t = torch.ones(4, device=self.device)
        dist.all_reduce(t)
        dist.broadcast(t, src=0)
        dist.all_gather([torch.empty_like(t) for _ in range(self.world_size)], t)
        peer = 1 - self.rank
        if self.rank == 0:
            dist.send(t, peer)
        else:
            dist.recv(t, peer)
        if self.device_type == "cuda":
            torch.cuda.synchronize()

        entries = self._hook_entries()[before:]
        self.assertGreaterEqual(len(entries), 4)
        for e in entries:
            pg_name = e["process_group"][0]
            memberships = {pg_name: set(range(self.world_size))}
            op = Op(e, memberships, pg_name)
            if op.type in ("send", "recv"):
                self.assertEqual(op.src if op.type == "send" else op.dst, self.rank)
        hook.remove()

    def test_hook_trace_analyzes_without_mismatch(self):
        # The property the recording exists for: every rank's entries, fed to
        # torchfrtrace's own analysis, must produce no mismatch. The hook
        # records what the dispatcher hands it, which for these is not the
        # shape a native backend records -- all_reduce, reduce and broadcast
        # have no output tensor of their own, and the list forms have one
        # shard-shaped buffer per rank instead of one flattened buffer. Each
        # used to be reported as a cross-rank size mismatch, which then poisons
        # the process group so no later collective can match either.
        from torch.distributed.flight_recorder.components.builder import build_db
        from torch.distributed.flight_recorder.components.config_manager import (
            JobConfig,
        )

        pg = self._init_pg()
        hook = self._fr_hook(pg)
        before = len(self._hook_entries())

        t = torch.ones(8, device=self.device)
        dist.all_reduce(t)
        dist.reduce(t, dst=0)
        dist.broadcast(t, src=0)
        dist.all_gather([torch.empty_like(t) for _ in range(self.world_size)], t)
        dist.reduce_scatter(
            torch.empty_like(t), [torch.ones_like(t) for _ in range(self.world_size)]
        )
        if self.device_type == "cuda":
            torch.cuda.synchronize()

        # Before the cross-rank comparison: an entry the backend has not reported
        # yet reads "scheduled" on one rank and "completed" on another, which the
        # analyzer is right to call a state mismatch.
        entries = self._await_retired(before + 5)[before:]
        trace = json.loads(
            torch._C._distributed_c10d._dump_fr_trace_json(backend=self.backend_name)
        )
        collectives = (
            "all_reduce",
            "reduce",
            "broadcast",
            "all_gather",
            "reduce_scatter",
        )
        self.assertEqual(
            [e["profiling_name"] for e in entries],
            [self._name(c) for c in collectives],
        )
        shard = [8]
        self.assertEqual(
            [(e["input_sizes"], e["output_sizes"]) for e in entries],
            [
                ([shard], [shard]),
                ([shard], [shard]),
                ([shard], [shard]),
                ([shard], [shard] * self.world_size),
                ([shard] * self.world_size, [shard]),
            ],
        )

        for e in entries:
            self.assertEqual(e["state"], "completed", msg=str(e))
        local = {
            "entries": entries,
            "pg_config": trace["pg_config"],
            "version": trace["version"],
        }
        if self._communicates:
            gathered = [None] * self.world_size
            dist.all_gather_object(gathered, local)
        else:
            # The backend moves no data, so a gather would return nothing
            # usable; every rank issued the same collectives, which is what the
            # cross-rank comparison below needs.
            gathered = [local] * self.world_size
        details = {
            f"trace_{r}": {"host_name": f"host_rank{r}", "rank": r, **g}
            for r, g in enumerate(gathered)
        }
        db = build_db(details, JobConfig().parse_args([]), trace["version"])
        self.assertEqual(len(db.collectives), len(collectives))
        for c in db.collectives:
            self.assertTrue(
                c.pass_check, msg=f"{c.collective_name}: {c.type_of_mismatch}"
            )
        hook.remove()

    def test_dump_to_file(self):
        pg = self._init_pg()
        hook = self._fr_hook(pg)

        t = torch.ones(4, device=self.device)
        dist.all_reduce(t)
        if self.device_type == "cuda":
            torch.cuda.synchronize()

        torch._C._distributed_c10d._dump_fr_trace_file(
            self.rank, backend=self.backend_name
        )
        with open(self._dump_file_name(), "rb") as f:
            dump = pickle.load(f)
        self.assertIn("version", dump)
        self.assertIn("entries", dump)
        self.assertIn("pg_config", dump)
        names = [e["profiling_name"] for e in dump["entries"]]
        self.assertIn(self._name("all_reduce"), names)
        hook.remove()

    def test_set_timeout_updates_recorded_timeout_ms(self):
        if not self._communicates:
            self.skipTest("fake backend does not implement setTimeout")
        pg = self._init_pg()
        hook = self._fr_hook(pg)
        dist.set_timeout(timedelta(seconds=42), pg)
        t = torch.ones(4, device=self.device)
        dist.all_reduce(t, group=pg)
        if self.device_type == "cuda":
            torch.cuda.synchronize()
        raw = torch._C._distributed_c10d._dump_fr_trace(backend=self.backend_name)
        entries = pickle.loads(raw)["entries"]
        self.assertTrue(any(e["timeout_ms"] == 42000 for e in entries), entries)
        hook.remove()

    def test_control_plane_dump_file(self):
        # Over the real control plane rather than _get_handler, because the
        # backend to dump arrives as a query parameter and Python cannot
        # implement Request::params().
        import requests

        from torch._C._distributed_c10d import _WorkerServer

        pg = self._init_pg()
        # attach() is what tells the recorder which rank it is running on,
        # which is how the handler names the file.
        hook = self._fr_hook(pg)

        t = torch.ones(4, device=self.device)
        dist.all_reduce(t)
        if self.device_type == "cuda":
            torch.cuda.synchronize()

        server = _WorkerServer("", 0)
        self.addCleanup(server.shutdown)
        res = requests.post(
            f"http://localhost:{server.port}/handler/fr_dump_file"
            f"?backend={self.backend_name}",
            timeout=60,
        )
        self.assertEqual(res.status_code, 200)

        # The handler dumps on a worker thread, so poll until the file is
        # there and complete -- it appears empty before the write lands.
        path = self._dump_file_name()
        dump = None
        deadline = time.time() + 60
        while dump is None and time.time() < deadline:
            try:
                with open(path, "rb") as f:
                    dump = pickle.load(f)
            except (OSError, EOFError, pickle.UnpicklingError):
                time.sleep(0.1)
        self.assertIsNotNone(dump, msg=f"no dump written to {path}")
        self.assertIn("version", dump)
        self.assertIn("entries", dump)
        self.assertIn("pg_config", dump)
        names = [e["profiling_name"] for e in dump["entries"]]
        self.assertIn(self._name("all_reduce"), names)
        hook.remove()

    def test_remove_stops_recording(self):
        pg = self._init_pg()
        hook = self._fr_hook(pg)
        t = torch.ones(4, device=self.device)
        dist.all_reduce(t)
        count_attached = len(self._hook_entries())
        self.assertGreater(count_attached, 0)

        hook.remove()
        dist.all_reduce(t)
        self.assertEqual(len(self._hook_entries()), count_attached)

    def test_multiple_collectives_entry_order(self):
        pg = self._init_pg()
        hook = self._fr_hook(pg)
        before = len(self._hook_entries())

        t = torch.ones(4, device=self.device)
        for _ in range(5):
            dist.all_reduce(t)

        entries = self._hook_entries()[before:]
        seqs = [
            e["collective_seq_id"]
            for e in entries
            if e["profiling_name"] == self._name("all_reduce")
        ]
        self.assertEqual(seqs, sorted(seqs))
        self.assertEqual(len(seqs), 5)
        hook.remove()

    def test_auto_attach_records_without_explicit_attach(self):
        # TORCH_FR_BUFFER_SIZE is set in setUp, so creating the group is all it
        # takes for a backend that needs the hook (gloo, nccl2) to be traced.
        pg = self._init_pg()
        self.assertEqual(pg in _world.pg_flight_recorder_hooks, self._auto_attached)

        before = len(self._hook_entries())
        t = torch.ones(8, device=self.device)
        dist.all_reduce(t)
        dist.broadcast(t, src=0)
        if self.device_type == "cuda":
            torch.cuda.synchronize()

        names = [e["profiling_name"] for e in self._hook_entries()[before:]]
        if self._auto_attached:
            self.assertEqual(names, [self._name("all_reduce"), self._name("broadcast")])
        else:
            self.assertEqual(names, [])

    def test_records_only_into_its_own_instance(self):
        # A collective produces exactly one entry, and it lands in the hooked
        # backend's own recorder instance. Only gloo's is the default instance,
        # the one the dump APIs return when no backend is named.
        pg = self._init_pg()
        hook = self._fr_hook(pg)
        before = len(self._all_entries())
        before_default = len(self._all_entries(backend=""))

        t = torch.ones(8, device=self.device)
        dist.all_reduce(t)
        if self.device_type == "cuda":
            torch.cuda.synchronize()

        names = [e["profiling_name"] for e in self._all_entries()[before:]]
        self.assertEqual(names, [self._name("all_reduce")])
        self.assertEqual(
            len(self._all_entries(backend="")) - before_default,
            int(self.backend_name == "gloo"),
        )
        hook.remove()

    def test_reset_fr_trace(self):
        pg = self._init_pg()
        hook = self._fr_hook(pg)

        t = torch.ones(4, device=self.device)
        for _ in range(3):
            dist.all_reduce(t)
        if self.device_type == "cuda":
            torch.cuda.synchronize()
        self.assertGreaterEqual(len(self._all_entries()), 3)

        torch._C._distributed_c10d._reset_fr_trace(backend=self.backend_name)
        # Soft delete: the ring buffer keeps the entries but bumps the reset
        # epoch, so a dump filters out everything recorded before the reset.
        self.assertEqual(self._all_entries(), [])

        for _ in range(2):
            dist.all_reduce(t)
        if self.device_type == "cuda":
            torch.cuda.synchronize()
        entries = self._all_entries()
        self.assertEqual(len(entries), 2)
        # Record ids restart at 0 for the new epoch.
        self.assertEqual([e["record_id"] for e in entries], [0, 1])
        hook.remove()

    def test_attach_without_abort_hook_support(self):
        # Abort hooks are what trigger the dump on a collective failure, but
        # they are optional: most backends have none, and Backend's default
        # registerAbortHook throws rather than no-opping. attach() must ask
        # first and keep working -- only the dump-on-failure trigger is lost,
        # recording is unaffected.
        pg = self._init_pg()
        backend = pg._get_backend(self.device)
        supported = self.backend_name == "nccl2"
        self.assertEqual(pg.supports_abort_hooks, supported)
        self.assertEqual(backend.supports_abort_hooks, supported)
        if not supported:
            with self.assertRaisesRegex(
                RuntimeError, "does not support registerAbortHook"
            ):
                backend.register_abort_hook(0, lambda: None)

        before = len(self._hook_entries())
        hook = self._fr_hook(pg)
        t = torch.ones(4, device=self.device)
        dist.all_reduce(t)
        if self.device_type == "cuda":
            torch.cuda.synchronize()
        self.assertEqual(len(self._hook_entries()), before + 1)
        # remove() must not throw either: unregisterAbortHook throws on a
        # backend that has none, so it may only be called if attach()
        # registered one.
        hook.remove()

    def test_profiling_name_carries_backend_name(self):
        # The comm_lib field must be the backend's own name, not a placeholder
        # and not ProcessGroup::getBackendName(), which answers "custom" for
        # anything outside the built-in BackendType enum (nccl2 included).
        pg = self._init_pg()
        hook = self._fr_hook(pg)
        before = len(self._hook_entries())

        t = torch.ones(4, device=self.device)
        dist.all_reduce(t)
        if self.device_type == "cuda":
            torch.cuda.synchronize()

        entries = self._hook_entries()[before:]
        self.assertEqual(len(entries), 1)
        name = entries[0]["profiling_name"]
        self.assertEqual(name, f"{self.backend_name}:all_reduce")
        # The analyzer splits on ":" and expects exactly two fields.
        self.assertEqual(name.count(":"), 1)
        hook.remove()

    def test_inflight_op_is_not_reported_completed(self):
        # Regression test: the hook used to publish an end event that is only
        # recorded when the entry is retired, and query() answers true for an
        # event that was never recorded, so an op still in flight read as
        # "completed" -- and a dump with TORCH_INCLUDE_ONLY_ACTIVE then skipped
        # it, losing exactly the collective a post-mortem is for.
        #
        # An op whose post-hook never runs is what makes that permanent, and a
        # backend that rejects its arguments produces one deterministically:
        # Ops.cpp fires the pre-hook, the backend throws, and firePostHook is
        # never reached (there is no try/catch around it).
        if not self._communicates:
            self.skipTest("needs a backend that validates its arguments")
        pg = self._init_pg()
        hook = self._fr_hook(pg)
        t = torch.ones(4, device=self.device)
        # Warm up so lazy communicator setup does not add entries of its own.
        dist.all_reduce(t)
        if self.device_type == "cuda":
            torch.cuda.synchronize()
        before = len(self._all_entries())

        with self.assertRaises(RuntimeError):
            # One output tensor for a world of two.
            dist.all_gather([torch.empty_like(t)], t)

        # The backend throws before returning a Work, so the only new entry is
        # the pre-hook's.
        entries = self._all_entries()[before:]
        self.assertEqual(len(entries), 1, msg=str(entries))
        e = entries[0]
        self.assertEqual(e["profiling_name"], self._name("all_gather"))
        self.assertFalse(e["retired"], msg=str(e))
        self.assertNotEqual(e["state"], "completed", msg=str(e))
        self.assertEqual(e["time_discovered_completed_ns"], 0, msg=str(e))
        hook.remove()

    def test_completion_before_post_hook_still_retires(self):
        # A Work and its op_id are only ever seen together in the post-hook, so
        # that is where the callback is added, and a fast collective can finish
        # before it runs. Its future is then already complete and the callback
        # must run at once; otherwise the collective reads "scheduled" for ever
        # -- the false hang this feature exists to rule out.
        #
        # Constructed, not raced. Post-hooks fire in hook_id order and the
        # flight recorder hook's ids start far above any hand-picked one, so
        # the hook below runs first and holds the window open. It waits on a
        # sentinel collective issued behind the target on the same stream, so
        # once the sentinel's entry is retired the target has finished on the
        # device too, and is_completed() publishes its result -- before a
        # post-hook that has not run yet, because it is waiting on this one.
        if self.backend_name != "nccl2":
            self.skipTest("needs a device stream and collective timing")
        pg = self._init_pg()
        pg._enable_collectives_timing()
        hook = self._fr_hook(pg)
        t = torch.ones(1024, device=self.device)
        dist.all_reduce(t)
        torch.cuda.synchronize()
        before = len(self._await_retired())
        observed = {}

        def hold_post_hook_open(args):
            if args.work is None or observed.get("running"):
                return
            observed["running"] = True
            try:
                dist.all_reduce(torch.ones(8, device=self.device))
                deadline = time.time() + 60
                while time.time() < deadline:
                    entries = self._hook_entries()
                    if len(entries) > before + 1 and entries[before + 1]["retired"]:
                        break
                    time.sleep(0.05)
                observed["target_done"] = args.work.is_completed()
                entries = self._hook_entries()
                observed["target"] = entries[before]
                observed["sentinel"] = entries[before + 1]
            finally:
                observed["running"] = False

        pg.register_post_hook(1, hold_post_hook_open)
        try:
            dist.all_reduce(t)
            torch.cuda.synchronize()
        finally:
            pg.unregister_post_hook(1)

        # The target really did finish before the hook saw its Work: had the
        # callback been added first, the same completion would have retired the
        # entry before this snapshot was taken.
        sentinel = observed["sentinel"]
        self.assertTrue(sentinel["retired"], msg=str(sentinel))
        self.assertTrue(observed["target_done"])
        target = observed["target"]
        self.assertFalse(target["retired"], msg=str(target))
        self.assertNotEqual(target["state"], "completed", msg=str(target))
        # ... and the post-hook then retires it, rather than leaving a finished
        # collective looking hung for the rest of the job.
        entries = self._await_retired(before + 2)[before:]
        self.assertEqual(len(entries), 2, msg=str(entries))
        e = entries[0]
        self.assertTrue(e["retired"], msg=str(e))
        self.assertEqual(e["state"], "completed", msg=str(e))
        self.assertGreater(e["time_discovered_completed_ns"], 0, msg=str(e))
        # The backend's own measurement is kept, not recomputed or dropped.
        self.assertIn("duration_ms", e, msg=str(e))
        self.assertGreater(e["duration_ms"], 0.0, msg=str(e))
        # Retired out of order, the sentinel stays the last completed op.
        trace = json.loads(
            torch._C._distributed_c10d._dump_fr_trace_json(backend=self.backend_name)
        )
        sentinel = entries[1]
        status = trace["pg_status"][str(sentinel["pg_id"])]
        self.assertEqual(
            int(status["last_completed_collective"]), sentinel["op_id"], msg=str(status)
        )
        hook.remove()

    def test_no_recording_during_cuda_graph_capture(self):
        # A collective issued under capture does not run here, it runs at
        # replay, and its Work cannot be polled: querying a CUDA event recorded
        # on a capturing stream invalidates the capture rather than merely
        # failing, and the failure then surfaces from cudaStreamEndCapture. An
        # entry the hook could never observe would read as a collective that
        # never finished, so nothing is recorded at all -- which is also what
        # stock ProcessGroupNCCL does under capture.
        if self.device_type != "cuda":
            self.skipTest("capture test is CUDA only")
        pg = self._init_pg()
        hook = self._fr_hook(pg)

        t = torch.ones(4, device=self.device)
        # Warm up so comm initialization does not happen inside the capture.
        dist.all_reduce(t)
        torch.cuda.synchronize()
        before = len(self._hook_entries())

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dist.all_reduce(t)
        graph.replay()
        torch.cuda.synchronize()

        self.assertEqual(self._hook_entries()[before:], [])
        # Recording resumes once the capture is over.
        dist.all_reduce(t)
        torch.cuda.synchronize()
        entries = self._await_retired(before + 1)[before:]
        self.assertEqual(len(entries), 1, msg=str(entries))
        self.assertEqual(entries[0]["profiling_name"], self._name("all_reduce"))
        self.assertEqual(entries[0]["state"], "completed", msg=str(entries[0]))
        hook.remove()

    def test_no_recording_of_tensorless_op_during_capture(self):
        # barrier() reaches the hook with no tensors, only the device type it
        # was dispatched for, so the capture guard has to ask that type's
        # current stream. Recording the barrier under capture made the
        # post-hook ask its Work whether it had already completed -- a
        # cudaEventQuery on a capturing stream, which invalidates the capture
        # and surfaces from cudaStreamEndCapture as an unrelated
        # cudaErrorStreamCaptureInvalidated.
        if self.device_type != "cuda":
            self.skipTest("capture test is CUDA only")
        pg = self._init_pg()
        hook = self._fr_hook(pg)

        t = torch.ones(4, device=self.device)
        # Warm up so comm initialization does not happen inside the capture.
        dist.all_reduce(t)
        dist.barrier(device_ids=[self.rank])
        torch.cuda.synchronize()
        before = len(self._hook_entries())

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dist.barrier(device_ids=[self.rank])
        graph.replay()
        torch.cuda.synchronize()

        self.assertEqual(self._hook_entries()[before:], [])
        # ... and outside a capture it is still recorded.
        dist.barrier(device_ids=[self.rank])
        torch.cuda.synchronize()
        entries = self._await_retired(before + 1)[before:]
        self.assertEqual(len(entries), 1, msg=str(entries))
        self.assertEqual(entries[0]["profiling_name"], self._name("barrier"))
        hook.remove()

    def test_buffer_wraparound(self):
        # TORCH_FR_BUFFER_SIZE is 10 here (see setUp).
        pg = self._init_pg()
        hook = self._fr_hook(pg)
        t = torch.ones(3, 4, device=self.device)
        for _ in range(11):
            dist.all_reduce(t)
        # A distinct shape, so a ring that dropped new entries would show.
        last_t = torch.ones(5, 4, device=self.device)
        _, done = self._issue_after_callback(
            lambda: dist.all_reduce(last_t, async_op=True), "buffer_wraparound"
        )
        done.wait()

        entries = self._hook_entries()
        self.assertEqual(len(entries), 10)
        self.assertEqual(
            entries[-1]["collective_seq_id"] - entries[0]["collective_seq_id"], 9
        )
        self.assertEqual(entries[0]["input_sizes"], [[3, 4]])
        last = entries[-1]
        self.assertEqual(last["profiling_name"], self._name("all_reduce"))
        self.assertEqual(last["input_sizes"], [[5, 4]])
        if self.rank == 0:
            self.assertTrue(last["retired"], msg=str(last))
            self.assertEqual(last["state"], "completed", msg=str(last))
        hook.remove()

    def test_buffer_size_zero_attaches_nothing(self):
        # The gate is read when the group is created, so flip it before init.
        saved = os.environ["TORCH_FR_BUFFER_SIZE"]
        os.environ["TORCH_FR_BUFFER_SIZE"] = "0"
        try:
            pg = self._init_pg()
            sub_pg = dist.new_group(list(range(self.world_size)))
        finally:
            os.environ["TORCH_FR_BUFFER_SIZE"] = saved
        self.assertNotIn(pg, _world.pg_flight_recorder_hooks)
        self.assertNotIn(sub_pg, _world.pg_flight_recorder_hooks)

        before = len(self._hook_entries())
        t = torch.ones(8, device=self.device)
        dist.all_reduce(t)
        dist.all_reduce(t, group=sub_pg)
        if self.device_type == "cuda":
            torch.cuda.synchronize()
        self.assertEqual(self._hook_entries()[before:], [])


def _make_fr_hook_test_class(backend_name, device_type):
    class FlightRecorderHookTest(AbstractFlightRecorderHookTest, MultiProcessTestCase):
        @property
        def device_type(self) -> str:
            return device_type

    FlightRecorderHookTest.backend_name = backend_name
    FlightRecorderHookTest.__name__ = (
        f"{backend_name.capitalize()}FlightRecorderHookTest"
    )
    FlightRecorderHookTest.__qualname__ = FlightRecorderHookTest.__name__
    cls = unittest.skipIf(
        not dist.is_backend_available(backend_name),
        f"{backend_name} backend is not available",
    )(FlightRecorderHookTest)
    if device_type == "cuda":
        cls = unittest.skipIf(
            not TEST_CUDA or torch.cuda.device_count() < 2,
            "FR hook CUDA tests require at least 2 GPUs",
        )(cls)
    return cls


for backend_name, device_type in FR_HOOK_BACKENDS:
    globals()[f"{backend_name.capitalize()}FlightRecorderHookTest"] = (
        _make_fr_hook_test_class(backend_name, device_type)
    )


class DebugInfoWriterFileTest(MultiProcessTestCase):
    @property
    def world_size(self):
        return 1

    def setUp(self):
        super().setUp()
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        env_patch = mock.patch.dict(
            os.environ,
            {
                "TORCH_FR_BUFFER_SIZE": "2000",
                "TORCH_FR_DUMP_TEMP_FILE": os.path.join(self.tempdir.name, "trace_"),
            },
        )
        env_patch.start()
        self.addCleanup(env_patch.stop)
        os.environ.pop("TORCH_FR_DUMP_DYNAMIC_FILE_NAME", None)
        self._spawn_processes()

    def tearDown(self):
        if dist.is_initialized():
            dist.destroy_process_group()
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    def _init_fake_hook(self):
        dist.init_process_group("fake", world_size=1, rank=0, store=FakeStore())
        hook = FlightRecorderHook.attach(dist.group.WORLD, [0])
        self.addCleanup(hook.remove)
        return hook

    def test_atomic_replace(self):
        self._init_fake_hook()
        t = torch.ones(4)
        dist.all_reduce(t)
        dump = torch._C._distributed_c10d._dump_fr_trace_file
        path = os.environ["TORCH_FR_DUMP_TEMP_FILE"] + "0"
        dirname, basename = os.path.split(path)

        dump(0, backend="fake")
        ino_before = os.stat(path).st_ino
        if os.name == "posix":
            os.chmod(path, 0o600)
        dist.broadcast(t, src=0)
        dump(0, backend="fake")
        if os.name == "posix":
            st = os.stat(path)
            self.assertNotEqual(st.st_ino, ino_before)
            self.assertEqual(stat.S_IMODE(st.st_mode), 0o600)
        with open(path, "rb") as f:
            names = [e["profiling_name"] for e in pickle.load(f)["entries"]]
        self.assertIn("fake:broadcast", names)
        self.assertEqual(
            [n for n in os.listdir(dirname) if n.startswith(f".{basename}.")], []
        )

        # Non-regular targets (e.g. symlink) take the direct-write path and stay intact.
        if os.name == "posix":
            real_target = os.path.join(dirname, "real_trace_0")
            os.remove(path)
            open(real_target, "wb").close()
            os.symlink(real_target, path)
            dist.all_reduce(t)
            dump(0, backend="fake")
            self.assertTrue(os.path.islink(path))
            with open(real_target, "rb") as f:
                self.assertIn(
                    "fake:all_reduce",
                    [e["profiling_name"] for e in pickle.load(f)["entries"]],
                )


_DUMP_SIGNAL_KEY = "fr_hook_dump_signal"


class _SignalStore(dist.Store):
    # Keep Python Store wrappers alive while detached C++ poller/async threads
    # may still hold a Store reference across test teardown.
    _instances = []

    def __init__(self, store):
        super().__init__()
        _SignalStore._instances.append(self)
        self._store, self._cv = store, threading.Condition()
        self._polls, self._fail = 0, False

    def set_fail(self, value):
        with self._cv:
            self._fail = value

    @property
    def polls(self):
        with self._cv:
            return self._polls

    def set(self, key, value):
        self._store.set(key, value)

    def get(self, key):
        return self._store.get(key)

    def _intercept(self):
        with self._cv:
            if self._fail:
                raise RuntimeError("injected store failure")

    def check(self, keys):
        if keys != [_DUMP_SIGNAL_KEY]:
            return self._store.check(keys)
        try:
            self._intercept()
            return self._store.check(keys)
        finally:
            with self._cv:
                self._polls += 1
                self._cv.notify_all()

    def add(self, key, value):
        if key == _DUMP_SIGNAL_KEY:
            self._intercept()
        return self._store.add(key, value)

    def wait_polls(self, count, timeout=60.0):
        with self._cv:
            if not self._cv.wait_for(lambda: self._polls >= count, timeout):
                raise AssertionError(f"poller made {self._polls} < {count} polls")

    def settle(self):
        # +3 polls: any in-flight poll + the poll observing the signal/dump +
        # one subsequent poll proving that dump has completed.
        self.wait_polls(self.polls + 3)


class _AbortableBackend(dist.BackendBase):
    def __init__(self, rank, size, name="fr_signal", abortable=True):
        super().__init__(rank, size)
        self._name, self._abortable, self.abort_hooks = name, abortable, {}
        self._options = dist.BackendBase.Options(name, timeout=timedelta(seconds=60))

    @property
    def supports_abort_hooks(self):
        return self._abortable

    @property
    def options(self):
        return self._options

    def getBackendName(self):
        return self._name

    def allreduce(self, tensors, opts):
        return _NoResultWork()

    def register_abort_hook(self, hook_id, hook):
        self.abort_hooks[hook_id] = hook

    def unregister_abort_hook(self, hook_id):
        del self.abort_hooks[hook_id]

    def fire_abort_hooks(self):
        for hook in list(self.abort_hooks.values()):
            hook()


class _DumpSignalTestMixin:
    def setUp(self):
        super().setUp()
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        env = mock.patch.dict(
            os.environ,
            {
                "TORCH_FR_BUFFER_SIZE": "2000",
                "TORCH_FR_COORD_CHECK_MILSEC": "10",
                "TORCH_FR_DUMP_TEMP_FILE": os.path.join(self.tempdir.name, "trace_"),
            },
        )
        env.start()
        self.addCleanup(env.stop)
        self._spawn_processes()

    def tearDown(self):
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    def _dump_file_name(self):
        return os.environ["TORCH_FR_DUMP_TEMP_FILE"] + str(self.rank)

    def _dumped(self):
        return os.path.exists(self._dump_file_name())

    def _attach_pg(self, store, name="signal", pg_size=None, backend=None):
        size = self.world_size if pg_size is None else pg_size
        backend = backend or _AbortableBackend(self.rank, size)
        pg = dist.ProcessGroup(store, self.rank, size)
        custom = dist.ProcessGroup.BackendType.CUSTOM
        pg._register_backend(torch.device("cpu"), custom, backend)
        pg._set_default_backend(custom)
        pg._set_group_name(name)
        pg._set_group_desc(name)
        hook = FlightRecorderHook.attach(pg, list(range(size)))
        self.addCleanup(hook.remove)
        return pg, backend, hook

    def _attach(self, store, name="signal", pg_size=None):
        return self._attach_pg(store, name=name, pg_size=pg_size)[1:]

    @staticmethod
    def _signals(store):
        s = store._store
        return int(s.get(_DUMP_SIGNAL_KEY)) if s.check([_DUMP_SIGNAL_KEY]) else 0


class FlightRecorderHookDumpSignalSingleProcessTest(
    _DumpSignalTestMixin, MultiProcessTestCase
):
    @property
    def world_size(self):
        return 1

    def _attach(self, store, name="signal", pg_size=2):
        return super()._attach(store, name=name, pg_size=pg_size)

    def test_abort_broadcasts_signal_and_retries_on_failure(self):
        store = _SignalStore(dist.HashStore())
        backend, _ = self._attach(dist.PrefixStore("pg/", store))
        self.assertGreater(store.polls, 0)
        store.set_fail(True)
        backend.fire_abort_hooks()
        self.assertTrue(self._dumped())
        self.assertEqual(self._signals(store), 0)
        store.set_fail(False)
        backend.fire_abort_hooks()
        self.assertEqual(self._signals(store), 1)
        self.assertTrue(store.check([_DUMP_SIGNAL_KEY + "/1"]))
        self.assertFalse(store.check(["exception_dump"]))
        backend.fire_abort_hooks()
        self.assertEqual(self._signals(store), 1)

        # Persistent store failures cap retries per arming.
        FlightRecorderHook._rearm(backend)
        store.set_fail(True)
        for _ in range(4):
            backend.fire_abort_hooks()
        store.set_fail(False)
        backend.fire_abort_hooks()
        self.assertEqual(self._signals(store), 1)

    def test_peer_signal_baseline_and_store_errors(self):
        store = _SignalStore(dist.HashStore())
        store.add(_DUMP_SIGNAL_KEY, 3)
        backend, _ = self._attach(store)
        store.settle()
        self.assertFalse(self._dumped())
        store.set_fail(True)
        store.wait_polls(store.polls + 2)
        store._store.add(_DUMP_SIGNAL_KEY, 1)
        store.set_fail(False)
        store.settle()
        self.assertTrue(self._dumped())
        backend.fire_abort_hooks()
        self.assertEqual(self._signals(store), 4)

    def test_poller_prefers_abortable_backend_across_groups(self) -> None:
        store = _SignalStore(dist.HashStore())
        pg_abort, _, _ = self._attach_pg(store, "fr_signal", pg_size=2)
        noabort = _AbortableBackend(self.rank, 2, name="noabort_last", abortable=False)
        pg_noabort, _, _ = self._attach_pg(store, "noabort_last", 2, noabort)
        pg_abort.allreduce(torch.ones(8))
        pg_noabort.allreduce(torch.ones(8))
        store.add(_DUMP_SIGNAL_KEY, 1)
        store.settle()
        self.assertTrue(self._dumped())
        with open(self._dump_file_name(), "rb") as f:
            names = [e["profiling_name"] for e in pickle.load(f)["entries"]]
        self.assertIn("fr_signal:all_reduce", names)
        self.assertNotIn("noabort_last:all_reduce", names)

    def test_rearm(self):
        store = _SignalStore(dist.HashStore())
        failed, _ = self._attach(store, "failed")
        other, _ = self._attach(store, "other")

        def take_dump():
            self.assertTrue(self._dumped())
            os.remove(self._dump_file_name())

        store.add(_DUMP_SIGNAL_KEY, 1)
        store.settle()
        take_dump()
        store.add(_DUMP_SIGNAL_KEY, 1)
        store.settle()
        self.assertFalse(self._dumped())

        FlightRecorderHook._rearm(failed)
        store.settle()
        self.assertFalse(self._dumped())
        store.add(_DUMP_SIGNAL_KEY, 1)
        store.settle()
        take_dump()

        FlightRecorderHook._rearm(failed)
        signals = self._signals(store)
        failed.fire_abort_hooks()
        take_dump()
        self.assertEqual(self._signals(store), signals + 1)

        # Rearming another backend keeps the failed one suppressed.
        FlightRecorderHook._rearm(other)
        failed.fire_abort_hooks()
        self.assertFalse(self._dumped())
        self.assertEqual(self._signals(store), signals + 1)
        other.fire_abort_hooks()
        take_dump()
        self.assertEqual(self._signals(store), signals + 2)

        FlightRecorderHook._rearm(failed)
        failed.fire_abort_hooks()
        take_dump()
        self.assertEqual(self._signals(store), signals + 3)

    def test_env_validation_and_bounded_store_wait(self):
        with mock.patch.dict(os.environ, {"TORCH_FR_COORD_CHECK_MILSEC": "x"}):
            with self.assertRaisesRegex(RuntimeError, "TORCH_FR_COORD_CHECK_MILSEC"):
                self._attach(_SignalStore(dist.HashStore()))

        store = _SignalStore(dist.HashStore())
        _, hook1 = self._attach(store, pg_size=1)
        self.assertEqual(store.polls, 0)
        hook1.remove()

        block, active = threading.Event(), [0]
        hang_store = _SignalStore(dist.HashStore())

        def intercept():
            if block.is_set():
                with hang_store._cv:
                    active[0] += 1
                    hang_store._cv.wait_for(lambda: not block.is_set(), timeout=10.0)
                    active[0] -= 1
                    hang_store._cv.notify_all()
            _SignalStore._intercept(hang_store)

        hang_store._intercept = intercept
        with mock.patch.dict(os.environ, {"TORCH_FR_WAIT_TIMEOUT_DUMP_MILSEC": "100"}):
            backend, hook = self._attach(hang_store)
        block.set()
        try:
            t0 = time.monotonic()
            FlightRecorderHook._rearm(backend)
            backend.fire_abort_hooks()
            FlightRecorderHook._rearm(backend)
            self.assertLess(time.monotonic() - t0, 3.0)
        finally:
            hook.remove()
            block.clear()
            with hang_store._cv:
                hang_store._cv.notify_all()
                hang_store._cv.wait_for(lambda: active[0] == 0, timeout=5.0)

    def test_dump_on_timeout_off(self):
        os.environ["TORCH_FR_DUMP_ON_TIMEOUT"] = "0"
        os.environ["TORCH_NCCL_COORD_CHECK_MILSEC"] = "malformed"
        store = _SignalStore(dist.HashStore())
        backend, _ = self._attach(store)
        self.assertEqual(store.polls, 0)
        backend.fire_abort_hooks()
        self.assertFalse(self._dumped())
        self.assertFalse(store.check([_DUMP_SIGNAL_KEY]))

    def test_control_plane_keeps_hook_dump_until_rearm(self):
        import requests

        from torch._C._distributed_c10d import _WorkerServer

        server = _WorkerServer("", 0)
        self.addCleanup(server.shutdown)
        url = f"http://localhost:{server.port}/handler/fr_dump_file?backend=fr_signal"

        dump_dir = os.path.dirname(self._dump_file_name())
        store = _SignalStore(dist.HashStore())
        # A failed write (missing directory) must not mark the dump as kept.
        missing_prefix = os.path.join(dump_dir, "missing_dir", "trace_")
        with mock.patch.dict(os.environ, {"TORCH_FR_DUMP_TEMP_FILE": missing_prefix}):
            pg, backend, hook = self._attach_pg(store, pg_size=2)
            pg.allreduce(torch.ones(4))
            backend.fire_abort_hooks()
            res = requests.post(url, timeout=60)
            self.assertEqual(res.status_code, 200)
            self.assertNotIn("kept", res.text)
            hook.remove()

        # Once a valid hook dump succeeds, fr_dump_file keeps it until rearm.
        os.makedirs(os.path.dirname(missing_prefix), exist_ok=True)
        path = missing_prefix + "0"
        with mock.patch.dict(os.environ, {"TORCH_FR_DUMP_TEMP_FILE": missing_prefix}):
            FlightRecorderHook._rearm(backend)
            pg2, backend2, hook2 = self._attach_pg(store, pg_size=2)
            pg2.allreduce(torch.ones(4))
            backend2.fire_abort_hooks()
            self.assertTrue(os.path.exists(path))
            with open(path, "rb") as f:
                frames_before = [e.get("frames") for e in pickle.load(f)["entries"]]
            self.assertTrue(any(frames_before))

            res = requests.post(url, timeout=60)
            self.assertEqual(res.status_code, 200)
            self.assertIn("kept", res.text)
            with open(path, "rb") as f:
                self.assertEqual(
                    [e.get("frames") for e in pickle.load(f)["entries"]], frames_before
                )

            FlightRecorderHook._rearm(backend2)
            res = requests.post(url, timeout=60)
            self.assertEqual(res.status_code, 200)
            self.assertNotIn("kept", res.text)
            # Wait for the post-rearm control-plane dump (no stack traces) to land.
            deadline = time.monotonic() + 30
            overwritten = False
            while time.monotonic() < deadline:
                try:
                    with open(path, "rb") as f:
                        if not any(e.get("frames") for e in pickle.load(f)["entries"]):
                            overwritten = True
                            break
                except (OSError, EOFError, pickle.UnpicklingError):
                    pass
                time.sleep(0.05)
            self.assertTrue(overwritten, "post-rearm fr_dump_file did not land")
            hook2.remove()

    def test_restart_attempt_store_sync(self):
        class _FlakyCheckStore(dist.Store):
            def __init__(self, inner):
                super().__init__()
                _SignalStore._instances.append(self)
                self._inner = inner
                self.fail_job_check = False
                self.faults = 0
                self.compare_sets = 0

            def set(self, key, value):
                self._inner.set(key, value)

            def get(self, key):
                return self._inner.get(key)

            def add(self, key, value):
                return self._inner.add(key, value)

            def check(self, keys):
                if self.fail_job_check and any(
                    k.startswith("fr_hook_job_attempt/") for k in keys
                ):
                    self.faults += 1
                    raise RuntimeError("transient check error")
                return self._inner.check(keys)

            def compare_set(self, key, expected, desired):
                self.compare_sets += 1
                return self._inner.compare_set(key, expected, desired)

        dump_dir = os.path.dirname(self._dump_file_name())
        inner = dist.HashStore()
        store = _FlakyCheckStore(inner)
        run_id = "run_sync_test"
        dump = torch._C._distributed_c10d._dump_fr_trace_file

        # Transient store failure after add() on attempt 0 must not re-run add().
        # Use pg_size=1 so no background poller races on store.faults.
        store.fail_job_check = True
        with mock.patch.dict(
            os.environ,
            {"TORCHELASTIC_RUN_ID": run_id, "TORCHELASTIC_RESTART_COUNT": "0"},
        ):
            _, h0 = self._attach(store, "g0", pg_size=1)
            self.assertEqual(store.faults, 1)
            store.fail_job_check = False
            _, h1 = self._attach(store, "g1", pg_size=1)
            self.assertEqual(inner.get(f"fr_hook_rank_attempt/{run_id}/0"), b"1")
            dump(0, backend="fr_signal")
            self.assertTrue(os.path.exists(self._dump_file_name()))
            h1.remove()
            h0.remove()

        # Late peer restart publication: if a peer bumps job_attempt after g2
        # attached, a later attach picks up restart1.<prefix>0 without re-running
        # add() on rank_attempt.
        run_id_2 = "run_sync_restart"
        with mock.patch.dict(
            os.environ,
            {"TORCHELASTIC_RUN_ID": run_id_2, "TORCHELASTIC_RESTART_COUNT": "0"},
        ):
            _, h2 = self._attach(store, "g2", pg_size=1)
            inner.set(f"fr_hook_job_attempt/{run_id_2}", "1")
            _, h3 = self._attach(store, "g3", pg_size=1)
            self.assertEqual(inner.get(f"fr_hook_rank_attempt/{run_id_2}/0"), b"1")
            dump(0, backend="fr_signal")
            expected = os.path.join(dump_dir, "restart1.trace_0")
            self.assertTrue(os.path.exists(expected))
            h3.remove()
            h2.remove()

        # Single-PG late peer publication: the background poller picks up the
        # job attempt before a peer-signaled dump without a second attach.
        run_id_3 = "run_sync_poller"
        with mock.patch.dict(
            os.environ,
            {"TORCHELASTIC_RUN_ID": run_id_3, "TORCHELASTIC_RESTART_COUNT": "0"},
        ):
            _, h4 = self._attach(store, "g4", pg_size=2)
            inner.set(f"fr_hook_job_attempt/{run_id_3}", "2")
            inner.add(_DUMP_SIGNAL_KEY, 1)
            expected_poller = os.path.join(dump_dir, "restart2.trace_0")
            deadline = time.monotonic() + 20
            while not os.path.exists(expected_poller) and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(os.path.exists(expected_poller))
            h4.remove()

        # Publishing path: a restarted rank updates fr_hook_job_attempt via compare_set.
        run_id_4 = "run_sync_publish"
        with mock.patch.dict(
            os.environ,
            {"TORCHELASTIC_RUN_ID": run_id_4, "TORCHELASTIC_RESTART_COUNT": "3"},
        ):
            _, h5 = self._attach(store, "g5", pg_size=1)
            self.assertGreaterEqual(store.compare_sets, 1)
            self.assertEqual(inner.get(f"fr_hook_job_attempt/{run_id_4}"), b"3")
            dump(0, backend="fr_signal")
            self.assertTrue(os.path.exists(os.path.join(dump_dir, "restart3.trace_0")))
            h5.remove()


class FlightRecorderHookDumpSignalTest(_DumpSignalTestMixin, MultiProcessTestCase):
    @property
    def world_size(self):
        return 2

    def test_tcp_store_waits_for_the_signal(self):
        fs = dist.FileStore(self.file_name, self.world_size)
        if self.rank == 0:
            self._server = dist.TCPStore(
                "127.0.0.1", 0, self.world_size, True, wait_for_workers=False
            )
            fs.set("port", str(self._server.port))
        store = dist.TCPStore(
            "127.0.0.1",
            int(fs.get("port")),
            self.world_size,
            False,
            timedelta(seconds=30),
        )
        with mock.patch.dict(os.environ, {"TORCH_FR_COORD_CHECK_MILSEC": "60000"}):
            backend, _ = self._attach(store)
        fs.set(f"attached{self.rank}", b"1")
        fs.wait([f"attached{r}" for r in range(self.world_size)])
        store.set(f"usable_{self.rank}", "ok")
        self.assertEqual(store.get(f"usable_{self.rank}"), b"ok")
        if self.rank == 0:
            backend.fire_abort_hooks()
            self.assertTrue(self._dumped())
            self.assertTrue(store.check([_DUMP_SIGNAL_KEY + "/1"]))
            fs.wait(["peer_dumped"], timedelta(seconds=60))
            fs.set("done", b"1")
        else:
            deadline = time.monotonic() + 20
            while not self._dumped():
                self.assertLess(time.monotonic(), deadline, "signal not seen")
                time.sleep(0.01)
            fs.set("peer_dumped", b"1")
            fs.wait(["done"], timedelta(seconds=60))


def _sigterm_worker(mode, dump_prefix, ready_q, done_ev):
    os.environ["TORCH_FR_BUFFER_SIZE"] = "2000"
    os.environ["TORCH_FR_DUMP_TEMP_FILE"] = dump_prefix
    if mode == "off":
        os.environ.pop("TORCH_FR_DUMP_ON_SIGTERM", None)
    else:
        os.environ["TORCH_FR_DUMP_ON_SIGTERM"] = "1"

    handled = threading.Event()
    if mode == "custom_handler":
        signal.signal(signal.SIGTERM, lambda *_: handled.set())
    elif mode == "sig_ign":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    else:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)

    dist.init_process_group("fake", world_size=1, rank=0, store=FakeStore())
    hook = FlightRecorderHook.attach(dist.group.WORLD, [0])
    dist.all_reduce(torch.ones(4))
    ready_q.put("ready")

    if mode == "custom_handler":
        if not handled.wait(timeout=15):
            os._exit(2)
        hook.remove()
        sys.exit(0)
    if mode == "sig_ign":
        if not done_ev.wait(timeout=15):
            os._exit(2)
        hook.remove()
        sys.exit(0)
    time.sleep(30)


@unittest.skipIf(sys.platform == "win32", "SIGTERM dump is POSIX-only")
class FlightRecorderHookSigtermTest(TestCase):
    def _run_worker(self, mode):
        ctx = multiprocessing.get_context("spawn")
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        prefix = os.path.join(tempdir.name, "trace_")
        ready_q = ctx.Queue()
        done_ev = ctx.Event()
        proc = ctx.Process(
            target=_sigterm_worker, args=(mode, prefix, ready_q, done_ev)
        )
        proc.start()
        try:
            self.assertEqual(ready_q.get(timeout=120), "ready")
            os.kill(proc.pid, signal.SIGTERM)
            done_ev.set()
            proc.join(timeout=60)
            self.assertIsNotNone(proc.exitcode, "worker did not exit")
            return proc.exitcode, prefix + "0"
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join()

    def test_sigterm_dumps_and_exits_with_sigterm(self):
        rc, path = self._run_worker("default")
        self.assertEqual(rc, -signal.SIGTERM)
        self.assertTrue(os.path.exists(path))
        with open(path, "rb") as f:
            entries = pickle.load(f)["entries"]
        self.assertTrue(any(e["profiling_name"] == "fake:all_reduce" for e in entries))
        self.assertTrue(any(e.get("frames") for e in entries))

    def test_sigterm_leaves_custom_handler_and_sig_ign_untouched(self):
        for mode in ("custom_handler", "sig_ign"):
            with self.subTest(mode=mode):
                rc, path = self._run_worker(mode)
                self.assertEqual(rc, 0)
                self.assertFalse(os.path.exists(path))

    def test_sigterm_off_by_default(self):
        rc, path = self._run_worker("off")
        self.assertEqual(rc, -signal.SIGTERM)
        self.assertFalse(os.path.exists(path))


class _NoResultWork(dist.Work):
    def wait(self, timeout=timedelta(0)):
        return True


class _NoResultBackend(dist.BackendBase):
    def __init__(self, new_work=_NoResultWork, name="noresult"):
        super().__init__(0, 1)
        self._new_work = new_work
        self._name = name

    def getBackendName(self):
        return self._name

    def allreduce(self, tensors, opts):
        return self._new_work()


class FlightRecorderHookNoResultFutureTest(TestCase):
    def test_retires_at_issue_without_result_future(self):
        # Tier two: a Work with no result future. The post-hook has to retire
        # the entry itself, at issue, because nothing else ever will and an
        # entry nothing retires is indistinguishable from a hang. What it must
        # not do is claim a completion nobody observed, so the entry reads
        # "scheduled" and carries no duration. Other exceptions retire the same
        # way.
        calls = []

        class RaisingWork(_NoResultWork):
            def get_future_result(self):
                calls.append(1)
                raise RuntimeError("broken")

        kinds = [_NoResultWork] * 3 + [RaisingWork]
        pg = dist.ProcessGroup(FakeStore(), 0, 1)
        pg._register_backend(
            torch.device("cpu"),
            dist.ProcessGroup.BackendType.CUSTOM,
            _NoResultBackend(lambda: kinds.pop(0)()),
        )
        pg._set_default_backend(dist.ProcessGroup.BackendType.CUSTOM)
        pg._set_group_name("noresult")
        hook = FlightRecorderHook.attach(pg, [0])

        def entries():
            trace = torch._C._distributed_c10d._dump_fr_trace_json(backend="noresult")
            return json.loads(trace).get("entries", [])

        before = len(entries())
        t = torch.ones(8)
        for _ in range(2):
            pg.allreduce(t)
        # Its Work reports no result future.
        work = pg.allreduce(t)
        with self.assertRaisesRegex(
            NotImplementedError, "getFutureResult not implemented"
        ):
            work.get_future_result()
        pg.allreduce(t).wait()

        self.assertEqual(len(calls), 1)

        new = entries()[before:]
        self.assertEqual(len(new), 4, msg=str(new))
        for e in new:
            self.assertTrue(e["retired"], msg=str(e))
            self.assertEqual(e["state"], "scheduled", msg=str(e))
            self.assertEqual(e["time_discovered_completed_ns"], 0, msg=str(e))
            self.assertNotIn("duration_ms", e, msg=str(e))
        hook.remove()


class FlightRecorderHookPythonWorkTest(TestCase):
    def test_python_work_retires_from_result(self):
        # A get_future_result override's future is used as is: the op retires
        # once it completes.
        futs = []

        class ResultWork(_NoResultWork):
            def get_future_result(self):
                futs.append(torch.futures.Future())
                return futs[-1]

        pg = dist.ProcessGroup(FakeStore(), 0, 1)
        pg._register_backend(
            torch.device("cpu"),
            dist.ProcessGroup.BackendType.CUSTOM,
            _NoResultBackend(ResultWork, name="pyresult"),
        )
        pg._set_default_backend(dist.ProcessGroup.BackendType.CUSTOM)
        pg._set_group_name("pyresult")
        hook = FlightRecorderHook.attach(pg, [0])

        def entries():
            trace = torch._C._distributed_c10d._dump_fr_trace_json(backend="pyresult")
            return json.loads(trace).get("entries", [])

        before = len(entries())
        pg.allreduce(torch.ones(8))
        pg.allreduce(torch.ones(8))
        new = entries()[before:]
        self.assertEqual([e["retired"] for e in new], [False, False], msg=str(new))
        futs[0].set_result(int(WorkResult.SUCCESS))

        new = entries()[before:]
        self.assertEqual([e["retired"] for e in new], [True, False], msg=str(new))
        self.assertEqual(new[0]["state"], "completed", msg=str(new))

        # A failed op stays un-retired.
        futs[1].set_exception(RuntimeError("failed"))
        with self.assertRaisesRegex(RuntimeError, "failed"):
            futs[1].wait()
        new = entries()[before:]
        self.assertEqual([e["retired"] for e in new], [True, False], msg=str(new))
        self.assertEqual(new[1]["state"], "scheduled", msg=str(new))
        hook.remove()


@unittest.skipIf(
    not TEST_CUDA or torch.cuda.device_count() < 2,
    "mixed backend tests require at least 2 GPUs",
)
@unittest.skipIf(
    not dist.is_backend_available("nccl2"), "nccl2 backend is not available"
)
class FlightRecorderHookMixedBackendTest(MultiProcessTestCase):
    """A group served by two hooked backends."""

    @property
    def world_size(self):
        return 2

    def setUp(self):
        super().setUp()
        os.environ["TORCH_FR_BUFFER_SIZE"] = "2000"
        self._spawn_processes()

    def tearDown(self):
        if dist.is_initialized():
            dist.destroy_process_group()
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    @staticmethod
    def _entries(**kwargs):
        trace = json.loads(torch._C._distributed_c10d._dump_fr_trace_json(**kwargs))
        return trace.get("entries", [])

    def test_mixed_group_records_each_half_in_its_own_instance(self):
        torch.cuda.set_device(self.rank)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "cpu:gloo,cuda:nccl2",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            timeout=timedelta(seconds=60),
        )
        pg = dist.group.WORLD
        self.assertIn(pg, _world.pg_flight_recorder_hooks)

        before_gloo = len(self._entries())
        before_nccl2 = len(self._entries(backend="nccl2"))
        dist.all_reduce(torch.ones(8))
        dist.all_reduce(torch.ones(16, device=f"cuda:{self.rank}"))
        torch.cuda.synchronize()

        # Each collective is recorded once, in its backend's instance.
        gloo_entries = self._entries()[before_gloo:]
        self.assertEqual(
            [(e["profiling_name"], e["input_sizes"]) for e in gloo_entries],
            [("gloo:all_reduce", [[8]])],
        )
        nccl2_entries = self._entries(backend="nccl2")[before_nccl2:]
        self.assertEqual(
            [(e["profiling_name"], e["input_sizes"]) for e in nccl2_entries],
            [("nccl2:all_reduce", [[16]])],
        )

    def test_mixed_group_barrier_recorded_by_dispatched_backend(self):
        # barrier() reaches the hook with no tensors, so the device it was
        # dispatched for, not the group's default backend, picks the instance.
        torch.cuda.set_device(self.rank)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "cpu:gloo,cuda:nccl2",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            timeout=timedelta(seconds=60),
        )

        before_gloo = len(self._entries())
        before_nccl2 = len(self._entries(backend="nccl2"))
        # The group is bound to this rank's GPU, so a plain barrier runs on
        # nccl2.
        dist.barrier()
        torch.cuda.synchronize()
        nccl2_entries = self._entries(backend="nccl2")[before_nccl2:]
        self.assertEqual(
            [e["profiling_name"] for e in nccl2_entries], ["nccl2:barrier"]
        )
        self.assertEqual(len(self._entries()), before_gloo)

        opts = BarrierOptions()
        opts.device = torch.device("cpu")
        dist.group.WORLD.barrier(opts).wait()
        gloo_entries = self._entries()[before_gloo:]
        self.assertEqual([e["profiling_name"] for e in gloo_entries], ["gloo:barrier"])
        self.assertEqual(len(self._entries(backend="nccl2")), before_nccl2 + 1)

    def test_two_hooked_backends_do_not_share_a_buffer(self):
        torch.cuda.set_device(self.rank)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "nccl2",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            timeout=timedelta(seconds=60),
        )
        fake_pg = dist.new_group(backend="fake")
        fake_hook = FlightRecorderHook.attach(
            fake_pg, dist.get_process_group_ranks(fake_pg)
        )

        before_nccl2 = len(self._entries(backend="nccl2"))
        before_fake = len(self._entries(backend="fake"))
        dist.all_reduce(torch.ones(16, device=f"cuda:{self.rank}"))
        torch.cuda.synchronize()
        dist.all_reduce(torch.ones(8), group=fake_pg)

        self.assertEqual(
            [
                e["profiling_name"]
                for e in self._entries(backend="nccl2")[before_nccl2:]
            ],
            ["nccl2:all_reduce"],
        )
        self.assertEqual(
            [e["profiling_name"] for e in self._entries(backend="fake")[before_fake:]],
            ["fake:all_reduce"],
        )
        # pg_ids come from one process-wide counter, so two hooked groups never
        # collide even if they did share an instance.
        pg_ids = {
            self._entries(backend="nccl2")[-1]["pg_id"],
            self._entries(backend="fake")[-1]["pg_id"],
        }
        self.assertEqual(len(pg_ids), 2)
        fake_hook.remove()


@unittest.skipIf(
    not TEST_CUDA or torch.cuda.device_count() < 2,
    "nccl-lazy tests require at least 2 GPUs",
)
@unittest.skipIf(
    not dist.is_backend_available("nccl-lazy"), "nccl-lazy backend is not available"
)
class FlightRecorderHookLazyTest(MultiProcessTestCase):
    """nccl-lazy wraps nccl2; the hook asks the wrapper whether ops are timed."""

    @property
    def world_size(self):
        return 2

    def setUp(self):
        super().setUp()
        os.environ["TORCH_FR_BUFFER_SIZE"] = "2000"
        os.environ["TORCH_NCCL_ENABLE_TIMING"] = "1"
        self._spawn_processes()

    def tearDown(self):
        os.environ.pop("TORCH_NCCL_ENABLE_TIMING", None)
        if dist.is_initialized():
            dist.destroy_process_group()
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    def test_duration_ms_from_primary_timing(self):
        device = torch.device("cuda", self.rank)
        torch.cuda.set_device(device)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "nccl-lazy",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            timeout=timedelta(seconds=60),
        )
        backend = dist.group.WORLD._get_backend(device)

        # Initializes the comm, so rank 0's gated issue below doesn't block.
        dist.all_reduce(torch.ones(1024, device=device))
        # Rank 0 adds its callback before rank 1 issues, so it runs after the
        # hook's.
        if self.rank != 0:
            store.wait(["primary_timing"], timedelta(seconds=60))
        work = dist.all_reduce(torch.ones(1024, device=device), async_op=True)
        done = work.get_future_result().then(lambda fut: fut.value())
        if self.rank == 0:
            store.set("primary_timing", "1")
        done.wait()
        if self.rank != 0:
            return
        trace = json.loads(
            torch._C._distributed_c10d._dump_fr_trace_json(backend=backend.name())
        )
        e = trace["entries"][-1]
        self.assertEqual(e["profiling_name"], "nccl-lazy:all_reduce", msg=str(e))
        self.assertGreater(e.get("duration_ms", 0.0), 0.0, msg=str(e))


@unittest.skipIf(
    not TEST_CUDA or torch.cuda.device_count() < 2,
    "default nccl backend tests require at least 2 GPUs",
)
@unittest.skipIf(not dist.is_backend_available("nccl"), "nccl backend is not available")
class FlightRecorderHookDefaultNcclTest(MultiProcessTestCase):
    """With TORCH_DIST_USE_NCCL2=1 the "nccl" name builds nccl2, which does not
    feed a FlightRecorder by itself. The auto-attach has to follow the resolved
    backend, or the default group has no flight recorder at all.
    """

    @property
    def world_size(self):
        return 2

    def setUp(self):
        super().setUp()
        os.environ["TORCH_FR_BUFFER_SIZE"] = "2000"
        self._spawn_processes()

    def tearDown(self):
        if dist.is_initialized():
            dist.destroy_process_group()
        os.environ.pop("TORCH_DIST_USE_NCCL2", None)
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    @staticmethod
    def _entries(backend):
        trace = json.loads(
            torch._C._distributed_c10d._dump_fr_trace_json(backend=backend)
        )
        return trace.get("entries", [])

    def _init_nccl(self):
        # Read once, where the backend is registered, which is the first time a
        # group asks for "nccl" -- so it has to be set before init.
        os.environ["TORCH_DIST_USE_NCCL2"] = "1"
        torch.cuda.set_device(self.rank)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "nccl",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            timeout=timedelta(seconds=60),
        )
        pg = dist.group.WORLD
        # The backend's own name, which is what decides whether it records
        # itself. Asserting on it rather than on the env var is the point: the
        # default this variable implies has changed before.
        backend = pg._get_backend(torch.device("cuda", self.rank))
        return pg, backend.name()

    def test_nccl_name_built_on_nccl2_is_hooked(self):
        pg, name = self._init_nccl()
        self.assertEqual(name, "nccl2")
        self.assertIn(pg, _world.pg_flight_recorder_hooks)

        before = len(self._entries("nccl2"))
        dist.all_reduce(torch.ones(8, device=f"cuda:{self.rank}"))
        torch.cuda.synchronize()
        self.assertEqual(
            [e["profiling_name"] for e in self._entries("nccl2")[before:]],
            ["nccl2:all_reduce"],
        )


if __name__ == "__main__":
    run_tests()
