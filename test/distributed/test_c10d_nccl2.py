# Owner(s): ["oncall: distributed"]
#
# Tests specific to the in-tree torchcomms NCCL backends.

import contextlib
import ctypes
import gc
import glob
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import weakref
from collections.abc import Iterator
from datetime import timedelta
from unittest import mock

import torch
import torch.cuda._gpu_trace as gpu_trace
import torch.distributed as dist
from torch._C._distributed_c10d import (
    AllgatherOptions,
    AllreduceCoalescedOptions,
    ErrorType,
    ReconfigureOptions,
    ReduceScatterOptions,
    WorkResult,
)
from torch.testing._internal.common_cuda import TEST_MULTIGPU
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import (
    MultiProcContinuousTest,
    MultiProcessTestCase,
    requires_gloo,
    requires_nccl,
    requires_nccl_version,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import (
    get_cycles_per_ms,
    instantiate_parametrized_tests,
    IS_FBCODE,
    IS_SANDCASTLE,
    parametrize,
    run_tests,
    subtest,
    TEST_CUDA,
    TEST_CUDA_GRAPH_CONDITIONAL_NODES,
    TEST_WITH_ROCM,
    TestCase,
)


try:
    from nccl.core import NCCLCollConfig

    HAS_NCCL_COLL_CONFIG = True
except ImportError:
    HAS_NCCL_COLL_CONFIG = False

TEST_NCCL4PY = HAS_NCCL_COLL_CONFIG and not torch.version.hip
requires_nccl4py = unittest.skipUnless(TEST_NCCL4PY, "requires nccl4py 0.5+ and CUDA")
requires_nccl4py_on_cuda = unittest.skipUnless(
    HAS_NCCL_COLL_CONFIG or torch.version.hip, "requires nccl4py 0.5+ on CUDA"
)


def coll_config(**kwargs):
    """NCCLCollConfig on CUDA; the equivalent dict on ROCm, which has no nccl4py."""
    return NCCLCollConfig(**kwargs) if TEST_NCCL4PY else kwargs


@instantiate_parametrized_tests
@unittest.skipIf(
    not TEST_CUDA_GRAPH_CONDITIONAL_NODES,
    "CUDA 12.4 or greater is required for CUDA Graphs with conditional nodes",
)
@unittest.skipIf(not TEST_MULTIGPU, "NCCL test requires 2+ GPUs")
class ProcessGroupNCCL2ConditionalGraphTest(MultiProcessTestCase):
    @property
    def world_size(self):
        return 2

    def setUp(self):
        super().setUp()
        # NCCL caches this setting. Each test needs fresh workers that inherit it
        # before NCCL initializes, rather than MultiProcContinuousTest workers.
        with mock.patch.dict(os.environ, {"NCCL_GRAPH_MIXING_SUPPORT": "0"}):
            self._spawn_processes()

    def _init_process_group(self, *, store=None, high_priority_stream=False):
        self.assertEqual(os.environ["NCCL_GRAPH_MIXING_SUPPORT"], "0")
        torch.cuda.set_device(self.rank)
        opts = dist.ProcessGroupNCCL.Options()
        opts.is_high_priority_stream = high_priority_stream
        if store is None:
            store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "nccl2",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
            timeout=timedelta(seconds=60),
            pg_options=opts,
        )
        return dist.distributed_c10d._get_default_group().group_name

    @requires_nccl()
    def test_nccl_cudagraph_nested_capture(self):
        """Replay NCCL in a parent capture and a conditional-node body."""
        from torch._higher_order_ops.cudagraph_conditional_nodes import (
            CUDAGraphCaptureControlFlowOpDispatchMode,
        )

        group_name = self._init_process_group()

        def all_reduce(tensor):
            result = torch.ops._c10d_functional.all_reduce(tensor, "sum", group_name)
            return torch.ops._c10d_functional.wait_tensor(result)

        def true_branch(tensor):
            return all_reduce(tensor + 1) / self.world_size

        def false_branch(tensor):
            return tensor - 1

        tensor = torch.full((4,), self.rank + 1, dtype=torch.float32, device=self.rank)
        predicate = torch.tensor(True, device=self.rank)
        capture_stream = torch.cuda.Stream(device=self.rank)
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            all_reduce(tensor)
            true_branch(tensor)
            false_branch(tensor)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        try:
            with (
                torch.cuda.graph(graph, stream=capture_stream),
                CUDAGraphCaptureControlFlowOpDispatchMode(),
            ):
                output = all_reduce(tensor)
                output = torch.cond(predicate, true_branch, false_branch, (output,))

            graph.instantiate()
            for offset, pred in ((0, True), (2, False), (4, True)):
                tensor.fill_(self.rank + 1 + offset)
                predicate.fill_(pred)
                graph.replay()
                torch.cuda.synchronize()
                expected = self.world_size * (self.world_size + 1) // 2
                expected += self.world_size * offset
                expected += 1 if pred else -1
                self.assertEqual(output, torch.full_like(output, expected))
        finally:
            # Release NCCL graph resources before destroying the process group.
            graph.reset()
            dist.destroy_process_group()

    @requires_nccl()
    def test_nccl_cudagraph_nested_conditionals(self):
        """Replay NCCL with more than 32 simultaneously active child captures."""
        from torch._higher_order_ops.cudagraph_conditional_nodes import (
            CUDAGraphCaptureControlFlowOpDispatchMode,
        )

        group_name = self._init_process_group()
        world_size = self.world_size
        num_cond_nodes = 40
        levels = torch.arange(num_cond_nodes, device=self.rank)
        predicates = torch.ones(num_cond_nodes, dtype=torch.bool, device=self.rank)

        def all_reduce(tensor):
            result = torch.ops._c10d_functional.all_reduce(tensor, "sum", group_name)
            return torch.ops._c10d_functional.wait_tensor(result)

        def leaf(tensor):
            return all_reduce(tensor + 1) / world_size

        def false_branch(tensor):
            return all_reduce(tensor - 1) / world_size

        def make_branch(next_branch, level):
            def branch(tensor):
                tensor = all_reduce(tensor + 1) / world_size
                # Use torch.cond's HOP directly to avoid recursive
                # Dynamo tracing, which is very slow when we nest 40
                # torch.cond() nodes
                tensor = torch.ops.higher_order.cond(
                    predicates[level], next_branch, false_branch, (tensor,)
                )
                return all_reduce(tensor + 1) / world_size

            return branch

        nested = leaf
        for level in reversed(range(num_cond_nodes)):
            nested = make_branch(nested, level)

        def forward(tensor):
            tensor = all_reduce(tensor)
            tensor = nested(tensor)
            return all_reduce(tensor) / world_size

        tensor = torch.full((4,), self.rank + 1, dtype=torch.float32, device=self.rank)
        depths = (40, 0, 1, 20, 39, 40)
        capture_stream = torch.cuda.Stream(device=self.rank)
        capture_stream.wait_stream(torch.cuda.current_stream())
        graphs = []
        python_recursion_limit = sys.getrecursionlimit()
        try:
            # Capturing 40 nested HOPs needs a deeper Python dispatch stack.
            sys.setrecursionlimit(10000)
            with torch.cuda.stream(capture_stream):
                leaf(tensor)
                false_branch(tensor)
            torch.cuda.synchronize()
            outputs = []
            # Reuse ended capture streams while the first graph is still alive.
            for _ in range(2):
                graph = torch.cuda.CUDAGraph(keep_graph=True)
                graphs.append(graph)
                with (
                    torch.cuda.graph(graph, stream=capture_stream),
                    CUDAGraphCaptureControlFlowOpDispatchMode(),
                ):
                    outputs.append(forward(tensor))
                graph.instantiate()

            for graph, output in zip(graphs, outputs):
                for offset, depth in enumerate(depths):
                    tensor.fill_(self.rank + 1 + offset)
                    predicates.copy_(levels < depth)
                    graph.replay()
                    torch.cuda.synchronize()
                    expected = world_size * (world_size + 1) // 2 + world_size * offset
                    expected += 2 * depth + 1
                    self.assertEqual(output, torch.full_like(output, expected))
        finally:
            for graph in graphs:
                graph.reset()
            sys.setrecursionlimit(python_recursion_limit)
            dist.destroy_process_group()

    @requires_nccl()
    @parametrize("high_priority_stream", [False, True])
    def test_cudagraph_stream_outlives_process_group(self, high_priority_stream):
        # Identify the dedicated NCCL stream through its dependency-event wait.
        waited_streams = set()
        torch._C._activate_gpu_trace()
        gpu_trace.register_callback_for_event_wait(
            lambda event, stream: waited_streams.add(stream)
        )
        store = dist.FileStore(self.file_name, self.world_size)
        for generation in range(2):
            self._init_process_group(
                store=dist.PrefixStore(str(generation), store),
                high_priority_stream=high_priority_stream,
            )
            send = torch.full((4,), self.rank + 1.0, device=self.rank)
            recv = torch.empty_like(send)
            parent_input = torch.ones_like(send)
            pred = torch.tensor(True, device=self.rank)

            def exchange(send, recv):
                ops = [
                    dist.P2POp(dist.isend, send, 1 - self.rank),
                    dist.P2POp(dist.irecv, recv, 1 - self.rank),
                ]
                for work in dist.batch_isend_irecv(ops):
                    work.wait()

            dist.all_reduce(parent_input, async_op=True).wait()
            exchange(send, recv)
            torch.cuda.synchronize()
            stream = torch.cuda.Stream(device=self.rank)
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            try:
                with torch.cuda.graph(graph, stream=stream):
                    dist.all_reduce(parent_input, async_op=True).wait()
                    graph.begin_capture_to_if_node(pred)
                    try:
                        child_stream = torch.cuda.current_stream().cuda_stream
                        waited_streams.clear()
                        exchange(send, recv)
                        nccl_streams = waited_streams - {child_stream}
                        self.assertEqual(len(nccl_streams), 1)
                        pooled_stream = torch.cuda.ExternalStream(
                            nccl_streams.pop(), device=self.rank
                        )
                    finally:
                        graph.end_capture_to_conditional_node()
                graph.instantiate()
                for offset in (0, 2, 4):
                    send.fill_(self.rank + 1 + offset)
                    graph.replay()
                    torch.cuda.synchronize()
                    expected = torch.full_like(recv, 2 - self.rank + offset)
                    self.assertEqual(recv, expected)
                # NCCL2's same-device P2P path does not call record_stream.
                # Explicitly leave an allocator reference to the pool stream.
                send.record_stream(pooled_stream)
            finally:
                graph.reset()
                dist.destroy_process_group()
            # Check the raw stream remains valid before allocator deallocation
            # attempts to record its own event on that same stream.
            event = torch.cuda.Event()
            event.record(pooled_stream)
            event.synchronize()
            del send, recv
            torch.cuda.synchronize()


class ProcessGroupNCCL2GraphCleanupTest(MultiProcessTestCase):
    @property
    def world_size(self) -> int:
        return 2

    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    @parametrize("cache_enabled,num_collectives", [(True, 512), (False, 1)])
    def test_graph_cleanup(self, device, cache_enabled, num_collectives) -> None:
        device = torch.device(torch.device(device).type, self.rank)
        torch.cuda.set_device(device)
        env = {
            "TORCH_NCCL_CUDA_EVENT_CACHE": str(int(cache_enabled)),
            "TORCH_NCCL_ENABLE_TIMING": "1",
            "TORCH_NCCL_BLOCKING_WAIT": "0",
            "TORCH_NCCL_ASYNC_ERROR_HANDLING": "3",
        }
        with mock.patch.dict(os.environ, env):
            dist.init_process_group(
                "nccl2",
                init_method=f"file://{self.file_name}",
                rank=self.rank,
                world_size=self.world_size,
            )
            try:
                stream = torch.cuda.Stream(device=device)
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        warmup = torch.ones(4, device=device)
                        dist.all_reduce(warmup)
                torch.cuda.synchronize(device)

                recorded_events = set()
                deleted_events = set()
                torch._C._activate_gpu_trace()
                gpu_trace.register_callback_for_event_record(
                    lambda event, stream: recorded_events.add(event)
                )
                gpu_trace.register_callback_for_event_deletion(deleted_events.add)

                for explicit_reset in (True, False):
                    tensor = torch.ones(num_collectives, 4, device=device)
                    inputs = list(tensor.unbind())
                    stream.wait_stream(torch.cuda.current_stream(device))
                    recorded_events.clear()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        for input_tensor in inputs:
                            dist.all_reduce(input_tensor)
                    captured_events = recorded_events.copy()
                    graph.replay()
                    torch.cuda.synchronize(device)
                    self.assertEqual(tensor, torch.full_like(tensor, self.world_size))

                    deleted_events.clear()
                    if explicit_reset:
                        graph.reset()
                    del graph

                    # Each work has two events; the default cache holds 1000.
                    min_deleted = 2 * num_collectives - 1000 if cache_enabled else 2
                    deadline = time.monotonic() + 30
                    while len(captured_events & deleted_events) < min_deleted:
                        if time.monotonic() >= deadline:
                            self.fail("Captured CUDA events were not destroyed")
                        time.sleep(0.05)

                tensor = torch.ones(4, device=device)
                dist.all_reduce(tensor)
                self.assertEqual(tensor, torch.full_like(tensor, self.world_size))
            finally:
                dist.destroy_process_group()


instantiate_device_type_tests(
    ProcessGroupNCCL2GraphCleanupTest, globals(), only_for="cuda"
)


def _wait_done(fut: torch.futures.Future, timeout: float = 60.0):
    # Future.wait() is unbounded; a done callback doesn't poll the work.
    done = threading.Event()
    fut.add_done_callback(lambda _: done.set())
    if not done.wait(timeout):
        raise TimeoutError("future not completed")
    return fut.value()


class ProcessGroupNCCL2Test(MultiProcContinuousTest):
    @classmethod
    def backend_str(cls, device) -> str:
        return "nccl2"

    @property
    def device_type(self) -> str:
        return "cuda"

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    def setUp(self) -> None:
        super().setUp()
        torch.cuda.set_device(self.rank)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_watchdog_does_not_release_python_backed_tensor(self) -> None:
        class TensorSubclass(torch.Tensor):
            pass

        tensor = torch.ones(4, device=self.device).as_subclass(TensorSubclass)
        outputs = [torch.empty(4, device=self.device) for _ in range(self.world_size)]
        work = dist.all_gather(outputs, tensor, async_op=True)
        del tensor
        del work

        torch.cuda.synchronize()
        time.sleep(2)
        dist.barrier()

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_wait_tensor_releases_work_tensors(self) -> None:
        output = torch.ops._c10d_functional.all_reduce(
            torch.ones(4, device=self.device), "sum", dist.group.WORLD
        )
        output_ref = weakref.ref(output)

        torch.ops._c10d_functional.wait_tensor(output)
        del output

        self.assertIsNone(output_ref())

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_wait_tensors_releases_coalesced_work_tensors(self) -> None:
        outputs = torch.ops._c10d_functional.all_reduce_coalesced(
            [torch.ones(4, device=self.device) for _ in range(2)],
            "sum",
            dist.group.WORLD,
        )
        output_refs = [weakref.ref(output) for output in outputs]

        torch.ops._c10d_functional.wait_tensors(outputs)
        del outputs

        self.assertEqual([ref() for ref in output_refs], [None, None])

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_coalescing_window_retains_inputs_under_capture(self) -> None:
        torch.cuda.set_device(self.device)
        pg = dist.distributed_c10d._get_default_group()
        # Warm up so the communicator exists before capture.
        dist.all_reduce(torch.ones(1, device=self.device))
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            tensors = [torch.ones(4, device=self.device) for _ in range(2)]
            refs = [weakref.ref(tensor) for tensor in tensors]
            pg._start_coalescing(self.device)
            for tensor in tensors:
                dist.all_reduce(tensor, async_op=True)
            window = pg._end_coalescing(self.device)
            del tensors, tensor
            # Capture drops the ops' works, so only the window holds the inputs.
            self.assertTrue(all(ref() is not None for ref in refs))
            window.wait()
            self.assertEqual([ref() for ref in refs], [None, None])

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_coalescing_window_single_coalesced_op(self) -> None:
        pg = dist.distributed_c10d._get_default_group()
        tensors = [torch.ones(4, device=self.device) for _ in range(2)]
        pg._start_coalescing(self.device)
        try:
            future = dist.all_reduce_coalesced(tensors, async_op=True)
            # The op is queued, so its future is pending until the window closes.
            self.assertFalse(future.done())
        finally:
            work = pg._end_coalescing(self.device)
        # The window returns the op's coalesced work, not a combined one.
        self.assertEqual(work.result(), tensors)
        expected = [torch.full_like(t, self.world_size) for t in tensors]
        self.assertEqual(future.wait(), expected)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_result_callback_issues_collective(self) -> None:
        # Results are published with no queue lock held, so a result callback
        # may issue an op on the same group.
        store = dist.distributed_c10d._get_default_store()
        issued = []
        threads = []

        def issue(fut: torch.futures.Future) -> None:
            threads.append(threading.get_ident())
            t = torch.ones(4, device=self.device)
            issued.append(dist.all_reduce(t, async_op=True))

        # Connect the ring first: the first collective blocks until peers join.
        dist.all_reduce(torch.ones(1, device=self.device))
        t = torch.ones(4, device=self.device)
        if self.rank != 0:
            store.wait(["result_callback_go"], timedelta(seconds=60))
        # The work itself is not waited on: its wait() would publish the result
        # on this thread rather than the watchdog's.
        fut = dist.all_reduce(t, async_op=True).get_future_result().then(issue)
        if self.rank == 0:
            # Rank 0's op can't complete before the callback is attached.
            store.set("result_callback_go", "1")
        _wait_done(fut)
        self.assertEqual(issued[0].wait(timedelta(seconds=60)), True)
        if self.rank == 0:
            self.assertNotEqual(threads[0], threading.get_ident())

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_coalescing_window_future_result(self) -> None:
        pg = dist.distributed_c10d._get_default_group()
        tensors = [torch.ones(4, device=self.device) for _ in range(2)]
        pg._start_coalescing(self.device)
        for tensor in tensors:
            dist.all_reduce(tensor, async_op=True)
        work = pg._end_coalescing(self.device)
        # Without wait() or is_completed(), only the watchdog completes this.
        result = WorkResult(work.get_future_result().wait())
        self.assertEqual(result, WorkResult.SUCCESS)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_coalescing_window_p2p_future_result(self) -> None:
        pg = dist.distributed_c10d._get_default_group()
        send_t = torch.full((4,), float(self.rank + 1), device=self.device)
        recv_t = torch.full((4,), -1.0, device=self.device)
        # The group is shared with later tests, so the window must not leak.
        pg._start_coalescing(self.device)
        try:
            works = [
                dist.isend(send_t, (self.rank + 1) % self.world_size),
                dist.irecv(recv_t, (self.rank - 1) % self.world_size),
            ]
            # Held until the window closes.
            pending = [not work.get_future_result().done() for work in works]
        finally:
            window = pg._end_coalescing(self.device)
        # Taken once: Work.get_future_result() polls the work.
        window_result = window.get_future_result()
        self.assertEqual(pending, [True, True])
        for work in works:
            result = WorkResult(work.get_future_result().wait())
            self.assertEqual(result, WorkResult.SUCCESS)
        window.wait()
        self.assertEqual(WorkResult(window_result.wait()), WorkResult.SUCCESS)
        peer = (self.rank - 1) % self.world_size
        self.assertEqual(recv_t, torch.full_like(recv_t, float(peer + 1)))

        pg._start_coalescing(self.device)
        empty = pg._end_coalescing(self.device)
        self.assertEqual(
            WorkResult(empty.get_future_result().wait()), WorkResult.SUCCESS
        )

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_coalescing_window_p2p_issue_error(self) -> None:
        pg = dist.distributed_c10d._get_default_group()
        peer = (self.rank - 1) % self.world_size
        send_t = torch.full((4,), float(self.rank + 1), device=self.device)
        recv_t = torch.full((4,), -1.0, device=self.device)
        pg._start_coalescing(self.device)
        try:
            dist.isend(send_t, (self.rank + 1) % self.world_size)
            dist.irecv(recv_t, peer)
            with self.assertRaisesRegex(ValueError, "Tensors must be contiguous"):
                dist.isend(torch.ones(4, 2, device=self.device).t(), peer)
        finally:
            window = pg._end_coalescing(self.device)
        # The rejected op never entered the group: the ones before it launch.
        window.wait()
        self.assertEqual(recv_t, torch.full_like(recv_t, float(peer + 1)))

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_batch_isend_irecv_invalid_op(self) -> None:
        peer = (self.rank + 1) % self.world_size
        t = torch.ones(4, device=self.device)
        invalid = [
            (ValueError, "Tensors must be contiguous", t.expand(2, 4).t()),
            (RuntimeError, "Unsupported tensor data type", t.short()),
        ]
        for error, message, tensor in invalid:
            ops = [
                dist.P2POp(dist.isend, t, peer),
                dist.P2POp(dist.irecv, tensor, peer),
            ]
            with self.assertRaisesRegex(error, message):
                dist.batch_isend_irecv(ops)
        # Nothing was issued, so the group is still usable.
        dist.all_reduce(t)
        self.assertEqual(t, torch.full_like(t, self.world_size))

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_shared_options_type(self) -> None:
        self.assertIs(dist.ProcessGroupNCCL2.Options, dist.ProcessGroupNCCL.Options)
        opts = dist.ProcessGroupNCCL2.Options()
        opts.config.cga_cluster_size = 2
        opts.config.max_ctas = 4
        self.assertEqual(opts.config.cga_cluster_size, 2)
        self.assertEqual(opts.config.max_ctas, 4)

    @requires_nccl()
    @requires_nccl_version((2, 22), "Need NCCL 2.22+ for collective time estimation")
    @skip_if_lt_x_gpu(2)
    def test_time_estimate(self) -> None:
        torch.cuda.set_device(self.device)
        process_group = dist.distributed_c10d._get_default_group()
        tensor = torch.full((1024,), self.rank, device=self.device)
        with dist._time_estimator(group=process_group, device=self.device) as context:
            dist.all_reduce(tensor)
        if context.estimated_time is None:
            self.fail("NCCL time estimator did not produce a result")
        self.assertGreater(context.estimated_time, 0)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_allocate_tensor(self) -> None:
        backend = dist.get_backend_impl(device=self.device)
        if not backend.supports_tensor_alloc(self.device):
            self.skipTest("multicast support is not available")
        tensor = backend.allocate_tensor(1024, dtype=torch.float32, device=self.device)
        tensor.fill_(self.rank)
        dist.all_reduce(tensor)
        self.assertEqual(
            tensor,
            torch.full_like(tensor, float(sum(range(self.world_size)))),
        )

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_reduction_semantics(self) -> None:
        tensor = torch.ones(4, dtype=torch.bool, device=self.device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        self.assertEqual(
            tensor.view(torch.uint8),
            torch.ones(4, dtype=torch.uint8, device=self.device),
        )

        with self.assertRaisesRegex(TypeError, "ReduceOp.AVG"):
            dist.all_reduce(tensor, op=dist.ReduceOp.AVG)

        for dtype in (torch.float8_e4m3fnuz, torch.float8_e5m2fnuz):
            tensor = torch.ones(4, device=self.device).to(dtype)
            with self.assertRaisesRegex(RuntimeError, "Unsupported Float8"):
                dist.all_reduce(tensor)

        tensor = torch.empty(4, dtype=torch.float4_e2m1fn_x2, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "Unsupported Float4"):
            dist.all_reduce(tensor)

    @requires_nccl()
    @requires_nccl_version((2, 24), "Need NCCL 2.24+ for Float8")
    @skip_if_lt_x_gpu(2)
    def test_float8_reduction(self) -> None:
        if torch.cuda.get_device_capability(self.device) < (9, 0):
            self.skipTest("Float8 reductions require sm90 or newer")
        for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            tensor = torch.ones(4, device=self.device).to(dtype)
            dist.all_reduce(tensor)
            self.assertEqual(tensor, torch.full_like(tensor, self.world_size))

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_float4_transport(self) -> None:
        tensor = torch.full(
            (4,), self.rank + 1, dtype=torch.uint8, device=self.device
        ).view(torch.float4_e2m1fn_x2)
        dist.broadcast(tensor, src=0)
        self.assertEqual(
            tensor.view(torch.uint8),
            torch.ones(4, dtype=torch.uint8, device=self.device),
        )

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_ephemeral_timeout(self) -> None:
        self.addCleanup(dist.set_timeout, self.timeout)
        dist.set_timeout(timedelta(seconds=3))

        existing_work = dist.all_reduce(
            torch.ones(4, device=self.device), async_op=True
        )
        dist.distributed_c10d._add_ephemeral_timeout_for_all_pgs(timedelta(seconds=10))
        self.assertEqual(existing_work.timeout, timedelta(seconds=3))

        tensor = torch.ones(4, device=self.device)
        work = dist.all_reduce(tensor, async_op=True)
        self.assertEqual(work.timeout, timedelta(seconds=13))
        existing_work.wait()
        work.wait()
        torch.cuda.synchronize(self.device)

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            work = dist.all_reduce(tensor, async_op=True)
            if work.timeout == timedelta(seconds=3):
                work.wait()
                return
            work.wait()
            time.sleep(0.1)
        self.fail("ephemeral timeout was not reset after collective completion")

    @requires_nccl()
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
        # Catches #199579 where zero-sized outputs both had null data_ptr and were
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

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_barrier_async_block_current_stream(self) -> None:
        # Catches #202500 where barrier ignored async_op and defaulted to host-blocking,
        # deadlocking when block_current_stream was called.
        store = dist.distributed_c10d._get_default_store()
        # Connect the ring first: the first collective blocks until peers join.
        dist.barrier(device_ids=[self.rank])
        for i in range(5):
            # Holding the peer back keeps rank 0's barrier pending, so a host sync
            # in block_current_stream() can't return.
            if self.rank != 0:
                store.wait([f"barrier_block_go_{i}"], timedelta(seconds=60))
            work = dist.barrier(async_op=True, device_ids=[self.rank])
            work.block_current_stream()
            if self.rank == 0:
                store.set(f"barrier_block_go_{i}", "1")
            torch.cuda.synchronize(self.device)
            self.assertTrue(work.is_completed())

    @requires_nccl()
    @requires_gloo()
    @skip_if_lt_x_gpu(2)
    def test_cpu_only_subgroup(self) -> None:
        self.assertIsNotNone(dist.group.WORLD.bound_device_id)
        pg = dist.new_group(backend="cpu:gloo")
        self.assertIsNone(pg.bound_device_id)
        t = torch.ones(4)
        dist.all_reduce(t, group=pg)
        dist.barrier(group=pg)
        self.assertEqual(t, torch.full((4,), float(self.world_size)))
        dist.destroy_process_group(pg)

    @requires_nccl()
    @requires_gloo()
    @skip_if_lt_x_gpu(2)
    def test_cpu_only_subgroup_explicit_device_id(self) -> None:
        with self.assertRaisesRegex(
            RuntimeError, "No backend type associated with device type cuda"
        ):
            dist.new_group(backend="cpu:gloo", device_id=self.device)


class ProcessGroupNCCL2CoalescingTest(MultiProcContinuousTest):
    COLLECTIVES = ["all_reduce", "all_gather", "reduce_scatter", "all_to_all"]

    @classmethod
    def backend_str(cls, device) -> str:
        return "nccl2"

    def setUp(self) -> None:
        super().setUp()
        torch.cuda.set_device(self.rank)

    def _collectives(self, device, collective):
        # Eight tensors per collective. Rank r contributes r + i + 1 to the i-th.
        ranks = self.world_size
        size = 32 * ranks if collective in ("reduce_scatter", "all_to_all") else 32
        inputs = [torch.empty(size, device=device) for _ in range(8)]
        outputs = inputs
        if collective != "all_reduce":
            size = 32 if collective == "reduce_scatter" else 32 * ranks
            outputs = [torch.empty(size, device=device) for _ in range(8)]
        if collective in ("all_reduce", "reduce_scatter"):
            base = torch.full((32,), ranks * (ranks + 1) / 2, device=device)
            expected = [base + ranks * i for i in range(8)]
        else:
            base = torch.arange(1.0, ranks + 1, device=device).repeat_interleave(32)
            expected = [base + i for i in range(8)]

        def refill():
            # The sentinel makes a replay that launches nothing fail.
            for i, (source, output) in enumerate(zip(inputs, outputs)):
                output.fill_(-1)
                source.fill_(self.rank + i + 1.0)

        def issue():
            for source, output in zip(inputs, outputs):
                if collective == "all_reduce":
                    dist.all_reduce(source)
                elif collective == "all_gather":
                    dist.all_gather_into_tensor(output, source)
                elif collective == "reduce_scatter":
                    dist.reduce_scatter_tensor(output, source)
                else:
                    dist.all_to_all_single(output, source, async_op=True)

        return outputs, expected, refill, issue

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    @parametrize(
        "collective,device_window,async_ops,capture",
        [
            ("all_reduce", False, False, False),
            ("all_gather", False, True, True),
            ("reduce_scatter", True, False, False),
            ("all_to_all", True, True, True),
        ],
    )
    def test_coalesced_collectives(
        self, device, collective, device_window, async_ops, capture
    ) -> None:
        device = torch.device(torch.device(device).type, self.rank)
        outputs, expected, refill, issue = self._collectives(device, collective)
        window = device if device_window else None

        def run():
            with dist._coalescing_manager(device=window, async_ops=async_ops) as cm:
                issue()
            if async_ops:
                cm.wait()

        # Issue on a side stream to exercise the waits.
        stream = torch.cuda.Stream(device=device)
        refill()
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            run()
        torch.cuda.current_stream(device).wait_stream(stream)
        self.assertEqual(outputs, expected)
        if capture:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                run()
            for _ in range(2):
                refill()
                graph.replay()
                self.assertEqual(outputs, expected)
            graph.reset()

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(TEST_WITH_ROCM, "Checks NCCL CUDA kernel aggregation")
    @parametrize("collective", COLLECTIVES)
    def test_coalescing_reduces_launches(self, device, collective) -> None:
        device = torch.device(torch.device(device).type, self.rank)
        activities = [
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
        if activities[1] not in torch.profiler.supported_activities():
            self.skipTest("CUDA profiling is unavailable")
        _, _, refill, issue = self._collectives(device, collective)
        refill()
        issue()
        torch.cuda.synchronize(device)
        launches = []
        for grouped in (False, True):
            with torch.profiler.profile(activities=activities) as prof:
                if grouped:
                    with dist._coalescing_manager(device=device):
                        issue()
                else:
                    issue()
                torch.cuda.synchronize(device)
            launches.append(
                sum(
                    event.device_type == torch.autograd.DeviceType.CUDA
                    and not event.is_user_annotation
                    and "nccl" in event.name.lower()
                    for event in prof.events()
                )
            )
        self.assertGreater(launches[1], 0)
        self.assertLess(launches[1], launches[0])

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_work_queued_until_group_end(self, device) -> None:
        device = torch.device(torch.device(device).type, self.rank)
        pg = dist.distributed_c10d._get_default_group()
        tensors = [torch.full((32,), self.rank + 1.0, device=device) for _ in range(2)]
        refs = [weakref.ref(tensor) for tensor in tensors]
        pg._start_coalescing(device)
        try:
            works = [dist.all_reduce(tensor, async_op=True) for tensor in tensors]
            self.assertFalse(works[0].is_completed())
            self.assertFalse(works[1].get_future_result().done())
            future = works[0].get_future()
            self.assertFalse(future.done())
            # Nothing has launched, so a wait can't pretend it finished.
            with self.assertRaisesRegex(RuntimeError, "hasn't closed"):
                works[0].wait()
            self.assertEqual(tensors[0], torch.full_like(tensors[0], self.rank + 1.0))
            del tensors
            self.assertTrue(all(ref() is not None for ref in refs))
        finally:
            window = pg._end_coalescing(device)
        for work in (window, *works):
            work.wait()
        value = self.world_size * (self.world_size + 1) / 2
        expected = torch.full((32,), value, device=device)
        self.assertEqual(works[0].result()[0], expected)
        self.assertEqual(future.wait(), [expected])
        self.assertEqual(works[1].get_future().wait(), [expected])

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_sync_ops_rejected_in_device_window(self, device) -> None:
        device = torch.device(torch.device(device).type, self.rank)
        ranks = self.world_size
        sent = torch.full((4,), self.rank + 1.0, device=device)
        received = torch.empty_like(sent)
        source = sent.repeat(ranks)
        source_ref = weakref.ref(source)
        exchanged = torch.empty_like(source)
        reduced = torch.ones_like(sent)
        blocked = sent.repeat(ranks)
        blocked_ref = weakref.ref(blocked)
        swapped = torch.empty_like(blocked)
        src = (self.rank - 1) % ranks
        with dist._coalescing_manager(device=device):
            # Synchronous work can't align host side effects in a window.
            with self.assertRaisesRegex(RuntimeError, "Synchronous operations"):
                dist.all_to_all_single(exchanged, source)
            dist.isend(sent, dst=(self.rank + 1) % ranks)
            dist.irecv(received, src=src)
            dist.all_to_all_single(exchanged, source, async_op=True)
            # The launch is deferred, so the window has to keep the input alive.
            del source
            self.assertIsNotNone(source_ref())
            work = dist.all_to_all_single(swapped, blocked, async_op=True)
            with self.assertRaisesRegex(RuntimeError, "hasn't closed"):
                work.block_current_stream()
            del blocked
            self.assertIsNotNone(blocked_ref())
            self.pg.allreduce_coalesced([reduced])
        self.assertEqual(received, torch.full_like(received, src + 1))
        expected = torch.arange(1.0, ranks + 1, device=device).repeat_interleave(4)
        self.assertEqual(exchanged, expected)
        self.assertEqual(reduced, torch.full_like(reduced, ranks))
        work.wait()
        self.assertEqual(swapped, expected)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_barrier_in_device_window_blocks_host(self, device) -> None:
        device = torch.device(torch.device(device).type, self.rank)
        tensor = torch.ones(4, device=device)
        dist.all_reduce(tensor)
        with dist._coalescing_manager(device=device):
            dist.all_reduce(tensor, async_op=True)
            # A synchronous barrier can't align the ranks before host work
            # that follows it, because it hasn't launched.
            with self.assertRaisesRegex(RuntimeError, "Synchronous operations"):
                dist.barrier()
            dist.barrier(async_op=True)
        self.assertEqual(
            tensor, torch.full_like(tensor, self.world_size * self.world_size)
        )

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_other_group_in_device_window(self, device) -> None:
        device = torch.device(torch.device(device).type, self.rank)
        other = dist.new_group(device_id=device)
        self.addCleanup(dist.destroy_process_group, other)
        tensors = [torch.ones(4, device=device) for _ in range(2)]
        expected = torch.full_like(tensors[0], self.world_size)
        with dist._coalescing_manager(device=device):
            self.pg.allreduce([tensors[0]])
            # Nothing of the window is in NCCL while its body runs, so another
            # group's operation launches at once.
            dist.all_reduce(tensors[1], group=other)
            self.assertEqual(tensors[1], expected)
            self.assertEqual(tensors[0], torch.ones_like(expected))
        self.assertEqual(tensors[0], expected)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_coalesced_copy_error_preserves_sibling(self, device) -> None:
        device = torch.device(torch.device(device).type, self.rank)
        pg = dist.distributed_c10d._get_default_group()
        source = torch.ones(4, device=device)
        output = torch.zeros(1, device=device).expand_as(source)
        reduced = torch.ones_like(source)
        pg._start_coalescing(device)
        self.addCleanup(pg._cancel_coalescing, device)
        pg.allgather([[output] * self.world_size], [source])
        good = pg.allreduce([reduced])
        with self.assertRaisesRegex(RuntimeError, "single memory location"):
            pg._end_coalescing(device)
        good.wait()
        self.assertEqual(reduced, torch.full_like(reduced, self.world_size))
        reduced.fill_(1)
        dist.all_reduce(reduced)
        self.assertEqual(reduced, torch.full_like(reduced, self.world_size))

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_window_keeps_premul_sum_factor(self, device) -> None:
        device = torch.device(torch.device(device).type, self.rank)
        pg = dist.distributed_c10d._get_default_group()
        tensor = torch.ones(4, device=device)
        pg._start_coalescing(device)
        self.addCleanup(pg._cancel_coalescing, device)
        factor = torch.full((1,), 0.5, device=device)
        ref = weakref.ref(factor)
        dist.all_reduce(tensor, op=dist._make_nccl_premul_sum(factor), async_op=True)
        del factor
        # NCCL reads the factor when the kernel runs, so the window keeps it.
        self.assertIsNotNone(ref())
        pg._end_coalescing(device).wait()
        self.assertEqual(tensor, torch.full_like(tensor, 0.5 * self.world_size))

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_window_fails_on_rejected_call(self, device) -> None:
        device = torch.device(torch.device(device).type, self.rank)
        pg = dist.new_group(device_id=device)
        self.addCleanup(dist.destroy_process_group, pg)
        tensor = torch.ones(4, device=device)
        pg._start_coalescing(device)
        work = pg.allreduce([tensor])
        # No such peer. This raises at issue, so nothing asks NCCL whether a
        # group with a rejected call launches the prefix before it.
        with self.assertRaisesRegex(ValueError, "invalid destination rank"):
            pg.send([tensor], self.world_size, 0)
        pg._cancel_coalescing(device)
        result = WorkResult(work.get_future_result().wait())
        self.assertEqual(result, WorkResult.COMM_ERROR)
        dist.all_reduce(tensor, group=pg)
        self.assertEqual(tensor, torch.full_like(tensor, self.world_size))

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_future_wait_inside_window_raises(self, device) -> None:
        device = torch.device(torch.device(device).type, self.rank)
        pg = dist.distributed_c10d._get_default_group()
        tensor = torch.ones(4, device=device)
        pg._start_coalescing(device)
        self.addCleanup(pg._cancel_coalescing, device)
        future = dist.all_reduce_coalesced([tensor], async_op=True)
        result = pg.allreduce([torch.ones(4, device=device)]).get_future_result()
        # This thread has to close the window before anything in it runs.
        with self.assertRaisesRegex(RuntimeError, "still has open"):
            future.wait()
        with self.assertRaisesRegex(RuntimeError, "still has open"):
            result.wait()
        with self.assertRaisesRegex(RuntimeError, "still has open"):
            future.then(lambda f: f.value()).wait()
        with self.assertRaisesRegex(RuntimeError, "still has open"):
            torch.futures.wait_all([future])
        pg._end_coalescing(device).wait()
        self.assertEqual(future.wait(), [torch.full_like(tensor, self.world_size)])

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    @requires_nccl_version((2, 22), "Need NCCL 2.22+ for collective time estimation")
    def test_window_inside_time_estimate(self, device) -> None:
        device = torch.device(torch.device(device).type, self.rank)
        pg = dist.distributed_c10d._get_default_group()
        peer = (self.rank + 1) % self.world_size
        sent = torch.ones(1024, device=device)
        received = torch.full((1024,), -1.0, device=device)
        tensors = [torch.ones(1024, device=device) for _ in range(4)]
        # The window's group nests inside the estimate's, so Inductor can
        # estimate a batch point-to-point node the way it issues one.
        with dist._time_estimator(group=pg, device=device) as context:
            dist.batch_isend_irecv(
                [
                    dist.P2POp(dist.isend, sent, peer),
                    dist.P2POp(dist.irecv, received, (self.rank - 1) % self.world_size),
                ]
            )
            pg.allreduce_coalesced(tensors)
        self.assertIsNotNone(context.estimated_time)
        self.assertGreater(context.estimated_time, 0)
        torch.cuda.synchronize(device)
        self.assertEqual(received, torch.full_like(received, -1))
        # Nothing launched, so the group is still usable and in step.
        dist.all_reduce(tensors[0])
        self.assertEqual(tensors[0], torch.full_like(tensors[0], self.world_size))

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_window_handles_keep_their_operations(self, device) -> None:
        device = torch.device(torch.device(device).type, self.rank)
        pg = dist.distributed_c10d._get_default_group()
        tensors = [
            torch.full((4,), self.rank + i + 1.0, device=device) for i in range(3)
        ]
        pg._start_coalescing(device)
        self.addCleanup(pg._cancel_coalescing, device)
        works = [pg.allreduce([tensor]) for tensor in tensors]
        futures = [work.get_future() for work in works]
        window = pg._end_coalescing(device)
        window.wait()
        # One batch completes the window, but each handle still answers for
        # its own operation.
        self.assertEqual(len({work._get_sequence_number() for work in works}), 3)
        for i, (work, future, tensor) in enumerate(zip(works, futures, tensors)):
            expected = torch.full_like(
                tensor,
                self.world_size * (self.world_size + 1) / 2 + self.world_size * i,
            )
            self.assertIs(work.result()[0], tensor)
            self.assertEqual(future.wait(), [expected])
            self.assertTrue(work.is_completed())

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_cancelled_work_blocking_wait(self, device) -> None:
        device = torch.device(torch.device(device).type, self.rank)
        with mock.patch.dict(os.environ, {"TORCH_NCCL_BLOCKING_WAIT": "1"}):
            pg = dist.new_group(backend="nccl2", device_id=device)
        self.addCleanup(dist.destroy_process_group, pg)
        tensor = torch.ones(4, device=device)
        pg._start_coalescing(device)
        work = pg.allreduce([tensor])
        pg._cancel_coalescing(device)
        with self.assertRaisesRegex(RuntimeError, "closed without launching"):
            work.wait()
        # The wait does not abort the communicator, so this launches.
        dist.all_reduce(tensor, group=pg)
        self.assertEqual(tensor, torch.full_like(tensor, self.world_size))

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    @parametrize("backend", ["nccl2", "nccl-lazy"])
    def test_coalescing_error_cancels_window(self, device, backend) -> None:
        device = torch.device(torch.device(device).type, self.rank)
        pg = dist.new_group(backend=backend, device_id=device)
        self.addCleanup(dist.destroy_process_group, pg)
        tensor = torch.ones(32, device=device)
        invalid = torch.ones(4, 2, device=device).t()
        with self.assertRaisesRegex(RuntimeError, "Unsupported tensor data type"):
            with dist._coalescing_manager(group=pg, device=device):
                dist.all_reduce(tensor, group=pg)
                # Queued in the backend, and discarded with the window.
                work = pg.allreduce([tensor])
                dist.broadcast(tensor.short(), src=0, group=pg, async_op=True)
        self.assertNotIn(pg, dist.distributed_c10d._world.pg_coalesce_state)
        with self.assertRaisesRegex(RuntimeError, "closed without launching"):
            work.get_future().wait()
        # The window is cancelled, so this launches.
        dist.all_reduce(tensor, group=pg)
        self.assertEqual(tensor, torch.full_like(tensor, self.world_size))
        tensor.fill_(1)
        # Collectives that cannot be coalesced cancel the window as well.
        with self.assertRaisesRegex(RuntimeError, "same config"):
            with dist._coalescing_manager(group=pg, device=device):
                pg.allreduce([tensor])
                dist.all_reduce(tensor, group=pg)
                dist.all_reduce(tensor, group=pg, config={"max_ctas": 2})
        opts = AllreduceCoalescedOptions()
        opts.reduceOp = dist.ReduceOp.BAND
        with self.assertRaisesRegex(ValueError, "BAND"):
            pg.allreduce_coalesced([tensor], opts)
        torch.cuda.synchronize(device)
        self.assertEqual(tensor, torch.ones_like(tensor))
        # As without a group, the tensors before the invalid one are reduced.
        with self.assertRaisesRegex(ValueError, "Tensors must be contiguous"):
            pg.allreduce_coalesced([tensor, invalid], AllreduceCoalescedOptions())
        dist.all_reduce(tensor, group=pg)
        self.assertEqual(tensor, torch.full_like(tensor, self.world_size**2))


instantiate_device_type_tests(
    ProcessGroupNCCL2CoalescingTest, globals(), only_for="cuda"
)


@instantiate_parametrized_tests
class ProcessGroupNCCL2WorkLifetimeTest(MultiProcessTestCase):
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

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    @parametrize("nonblocking", [False, True])
    def test_failed_window_launches_nothing(self, nonblocking) -> None:
        device = torch.device("cuda", self.rank)
        torch.cuda.set_device(device)
        options = dist.ProcessGroupNCCL2.Options()
        options.config.blocking = int(not nonblocking)
        dist.init_process_group(
            "nccl2",
            pg_options=options,
            rank=self.rank,
            world_size=self.world_size,
            store=dist.FileStore(self.file_name, self.world_size),
            device_id=device,
        )
        pg = dist.distributed_c10d._get_default_group()
        tensor = torch.ones(4, device=device)
        with self.assertRaisesRegex(ValueError, "BAND"):
            with dist._coalescing_manager(device=device):
                work = pg.allreduce([tensor])
                peer = (self.rank + 1) % self.world_size
                sent = pg.send([tensor], peer, 0)
                future = work.get_future()
                dist.reduce(tensor, 0, op=dist.ReduceOp.BAND)
        torch.cuda.synchronize(device)
        self.assertEqual(tensor, torch.ones_like(tensor))
        for queued in (work, sent):
            result = WorkResult(queued.get_future_result().wait())
            self.assertEqual(result, WorkResult.COMM_ERROR)
        with self.assertRaisesRegex(RuntimeError, "closed without launching"):
            future.wait()
        # Nothing of the window reached NCCL, so the communicator is unharmed.
        self.assertEqual(pg._get_backend(device).get_error(), ErrorType.SUCCESS)
        dist.all_reduce(tensor)
        self.assertEqual(tensor, torch.full_like(tensor, self.world_size))

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_work_outlives_process_group(self) -> None:
        device = torch.device("cuda", self.rank)
        torch.cuda.set_device(device)
        dist.init_process_group(
            "nccl2",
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

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_watchdog_aborts_open_coalescing_window(self) -> None:
        device = torch.device("cuda", self.rank)
        torch.cuda.set_device(device)
        store = dist.FileStore(self.file_name, self.world_size)
        with mock.patch.dict(os.environ, {"TORCH_NCCL_ASYNC_ERROR_HANDLING": "2"}):
            dist.init_process_group(
                "nccl2",
                world_size=self.world_size,
                rank=self.rank,
                store=store,
                device_id=device,
            )
        pg = dist.distributed_c10d._get_default_group()
        tensor = torch.ones(32, device=device)
        dist.all_reduce(tensor)
        if self.rank == 0:
            # Rank one skips the next collective. Its timeout must abort the
            # communicator even while the issuer has a window open.
            dist.set_timeout(timedelta(seconds=5), group=pg)
            issued = dist.all_reduce(tensor, async_op=True).get_future_result()
            pg._start_coalescing(device)
            pending = pg.allreduce([tensor]).get_future_result()
            self.assertEqual(WorkResult(_wait_done(issued)), WorkResult.TIMEOUT)
            torch.cuda.synchronize(device)
            with self.assertRaisesRegex(dist.DistBackendError, "was not launched"):
                pg._end_coalescing(device)
            self.assertTrue(pending.done())
            self.assertEqual(WorkResult(pending.wait()), WorkResult.TIMEOUT)
            store.set("watchdog_done", "1")
        else:
            store.wait(["watchdog_done"], timedelta(seconds=60))
        dist.distributed_c10d._abort_process_group()

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    @parametrize("nonblocking", [False, True])
    @parametrize("reconfigurable", [False, True])
    def test_abort_preserves_coalescing_scope(
        self, nonblocking, reconfigurable
    ) -> None:
        device = torch.device("cuda", self.rank)
        torch.cuda.set_device(device)
        if reconfigurable and (
            torch.cuda.nccl.version() < (2, 28)
            or (TEST_WITH_ROCM and torch.cuda.nccl.version() < (2, 30, 7))
        ):
            self.skipTest("NCCL communicator reconfiguration is unavailable")
        options = dist.ProcessGroupNCCL2.Options()
        options.config.blocking = int(not nonblocking)
        options.enable_reconfigure = reconfigurable
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "nccl2",
            pg_options=options,
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            device_id=device,
        )
        pg = dist.distributed_c10d._get_default_group()
        backend = pg._get_backend(device)
        other = None
        if reconfigurable:
            if not backend.supports_reconfigure:
                dist.destroy_process_group()
                self.skipTest("NCCL communicator reconfiguration is unavailable")
            backend.reconfigure(
                self._reconfigure_options(store, 1, timedelta(seconds=30))
            ).wait()
        else:
            other = dist.new_group(device_id=device)
        tensor = torch.ones(4, device=device)
        dist.all_reduce(tensor)
        pg._start_coalescing(device)
        work = pg.allreduce([tensor])
        queued_send = pg.send([tensor], (self.rank + 1) % self.world_size, 0)
        results = [w.get_future_result() for w in (work, queued_send)]
        pg.abort()
        with self.assertRaisesRegex(dist.DistBackendError, "was not launched"):
            pg._end_coalescing(device)
        torch.cuda.synchronize(device)
        for result in results:
            self.assertTrue(result.done())
            self.assertEqual(WorkResult(result.wait()), WorkResult.COMM_ERROR)
        # The cancelled window is closed, so an empty one opens and ends.
        pg._start_coalescing(device)
        pg._end_coalescing(device).wait()
        # The abort left nothing in NCCL, so this thread launches again.
        if reconfigurable:
            backend.reconfigure(
                self._reconfigure_options(store, 2, timedelta(seconds=30))
            ).wait()
        tensor.fill_(1)
        dist.all_reduce(tensor, group=other)
        self.assertEqual(tensor, torch.full_like(tensor, self.world_size))
        dist.distributed_c10d._abort_process_group()
        self.assertFalse(dist.is_initialized())

    def _reconfigure_options(
        self, store: dist.Store, uuid: int, timeout: timedelta
    ) -> ReconfigureOptions:
        key = f"nccl2_reconfigure/{uuid}"
        store.set(f"{key}/{self.rank}", dist.group.WORLD.get_reconfigure_handle())
        opts = ReconfigureOptions()
        opts.uuid = uuid
        opts.handles = [
            store.get(f"{key}/{rank}").decode() for rank in range(self.world_size)
        ]
        opts.timeout = timeout
        return opts

    @requires_nccl()
    @requires_nccl_version((2, 28), "Need NCCL 2.28+ for reconfigure")
    @unittest.skipIf(
        TEST_WITH_ROCM
        and dist.is_nccl_available()
        and torch.cuda.nccl.version() < (2, 30, 7),
        "nccl2 reconfigure requires RCCL 2.30.7 or later",
    )
    @skip_if_lt_x_gpu(2)
    @parametrize("blocking_wait", [False, True])
    def test_reconfigure_old_work(self, blocking_wait: bool) -> None:
        device = torch.device("cuda", self.rank)
        torch.cuda.set_device(device)
        timeout = timedelta(seconds=30)
        store = dist.FileStore(self.file_name, self.world_size)
        store.set_timeout(timeout)
        env = {"TORCH_NCCL_BLOCKING_WAIT": str(int(blocking_wait))}
        with mock.patch.dict(os.environ, env):
            dist.init_process_group(
                "nccl2",
                world_size=self.world_size,
                rank=self.rank,
                store=store,
                timeout=timeout,
                enable_reconfigure=True,
                device_id=device,
            )
        try:
            group = dist.group.WORLD
            group.reconfigure(self._reconfigure_options(store, 1, timeout)).wait()
            next_options = self._reconfigure_options(store, 2, timeout)

            # Finished before reconfigure(), so it still succeeds. Async ops run on
            # an internal stream, so sync the device.
            completed = torch.tensor([self.rank + 1], device=device)
            completed_work = dist.all_reduce(completed, async_op=True)
            torch.cuda.synchronize(device)

            # No other rank issues this collective, so it cannot complete.
            waited: list[RuntimeError] = []
            aborted: list[int] = []
            if self.rank == 0:
                group.register_abort_hook(0, lambda: aborted.append(1))
                old_work = dist.all_reduce(torch.ones(4, device=device), async_op=True)

                def on_cancel(_: torch.futures.Future) -> None:
                    try:
                        old_work.wait()
                    except RuntimeError as e:
                        waited.append(e)

                # Runs inside reconfigure(), once old_work is cancelled.
                old_work.get_future_result().then(on_cancel)
            store.set(f"reconfigure_ready/{self.rank}", "1")
            for rank in range(self.world_size):
                store.get(f"reconfigure_ready/{rank}")

            group.reconfigure(next_options).wait()
            # Before rank 0's assertions, so a failure cannot hang the peer.
            health = torch.tensor([self.rank + 1], device=device)
            dist.all_reduce(health)
            self.assertEqual(int(health.item()), sum(range(1, self.world_size + 1)))
            if self.rank == 0:
                # on_cancel ran inside reconfigure(), not in the wait() below.
                self.assertEqual(len(waited), 1)
                self.assertIsInstance(waited[0], dist.DistBackendError)
                self.assertIn("cancelled by reconfigure", str(waited[0]))
                with self.assertRaisesRegex(
                    dist.DistBackendError, "cancelled by reconfigure"
                ):
                    old_work.wait()
                # A cancelled work is not a failure of the new communicator.
                self.assertEqual(aborted, [])
                old_result = old_work.get_future_result()
                self.assertTrue(old_result.done())
                self.assertEqual(WorkResult(old_result.wait()), WorkResult.COMM_ERROR)
            completed_result = completed_work.get_future_result()
            self.assertTrue(completed_result.done())
            self.assertEqual(WorkResult(completed_result.wait()), WorkResult.SUCCESS)
            completed_work.wait()
            expected = sum(range(1, self.world_size + 1))
            self.assertEqual(completed, torch.full_like(completed, expected))
        finally:
            dist.destroy_process_group()


_TEST_PSK = "0123456789abcdef0123456789abcdef"


def _psk_options(psk: str | None) -> "dist.ProcessGroupNCCL.Options":
    opts = dist.ProcessGroupNCCL.Options()
    opts.encryption_psk = psk
    return opts


def _skip_if_key_refused(e: RuntimeError) -> None:
    # NCCLX, which fbcode builds link, refuses keys: it authenticates peers with
    # job certificates instead.
    if "refuses a pre-shared key" in str(e):
        raise unittest.SkipTest("NCCL refuses ncclSetEncryption keys") from e


@contextlib.contextmanager
def _key_accepted() -> Iterator[None]:
    try:
        yield
    except RuntimeError as e:
        _skip_if_key_refused(e)
        raise


@unittest.skipIf(TEST_WITH_ROCM, "ncclSetEncryption is not supported on ROCm")
@requires_nccl_version((2, 32, 3), "Need NCCL 2.32.3+ for ncclSetEncryption")
class ProcessGroupNCCL2EncryptionTest(MultiProcessTestCase):
    """The key is process-global, so each test needs fresh workers."""

    @property
    def world_size(self) -> int:
        return 2

    def setUp(self) -> None:
        super().setUp()
        # Route data over the socket transport, which NCCL encrypts.
        env = {
            "NCCL_P2P_DISABLE": "1",
            "NCCL_SHM_DISABLE": "1",
            "NCCL_NVLS_ENABLE": "0",
            "NCCL_NET": "Socket",
            # Nonblocking init overwrites the "built without TLS" error.
            "TORCH_NCCL_USE_COMM_NONBLOCKING": "0",
            "TORCH_NCCL_ENCRYPTION_PSK": "",
        }
        with mock.patch.dict(os.environ, env):
            self._spawn_processes()

    def tearDown(self) -> None:
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    def _new_pg(self, psk: str | None) -> "dist.ProcessGroupNCCL2":
        opts = _psk_options(psk)
        # The key is applied at construction; skip creating communicators.
        opts.lazy_init = True
        store = dist.FileStore(self.file_name, self.world_size)
        return dist.ProcessGroupNCCL2(store, self.rank, self.world_size, opts)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_encryption_psk_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "NUL"):
            self._new_pg(_TEST_PSK + "\0")
        with self.assertRaisesRegex(RuntimeError, "ncclSetEncryption failed"):
            self._new_pg("x" * 31)
        # Failed keys are not applied, so this is still the first group.
        with _key_accepted():
            self._new_pg(_TEST_PSK)
        self._new_pg(_TEST_PSK)
        self._new_pg(None)
        with self.assertRaisesRegex(RuntimeError, "differs"):
            self._new_pg(_TEST_PSK[::-1])

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_encryption_psk_requires_first_group(self) -> None:
        self._new_pg(None)
        with self.assertRaisesRegex(RuntimeError, "first nccl2 group"):
            self._new_pg(_TEST_PSK)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_encryption_psk_env(self) -> None:
        bad_psk = "y" * 31
        with mock.patch.dict(os.environ, {"TORCH_NCCL_ENCRYPTION_PSK": bad_psk}):
            with self.assertRaisesRegex(RuntimeError, "ncclSetEncryption failed") as cm:
                self._new_pg(None)
        self.assertNotIn(bad_psk, str(cm.exception))
        with mock.patch.dict(os.environ, {"TORCH_NCCL_ENCRYPTION_PSK": _TEST_PSK}):
            with _key_accepted():
                self._new_pg(None)
            with self.assertRaisesRegex(RuntimeError, "differs"):
                self._new_pg(_TEST_PSK[::-1])
        self._new_pg(_TEST_PSK)
        # The env key is only read until a key is applied.
        with mock.patch.dict(os.environ, {"TORCH_NCCL_ENCRYPTION_PSK": "z" * 32}):
            self._new_pg(None)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_encryption_psk_split(self) -> None:
        device = torch.device("cuda", self.rank)
        dist.init_process_group(
            "nccl2",
            world_size=self.world_size,
            rank=self.rank,
            store=dist.FileStore(self.file_name, self.world_size),
            device_id=device,
        )
        ranks = list(range(self.world_size))
        with self.assertRaisesRegex(RuntimeError, "first nccl2 group"):
            dist.split_group(split_ranks=[ranks], pg_options=_psk_options(_TEST_PSK))
        dist.barrier()
        dist.destroy_process_group()

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_encryption_psk_shrink(self) -> None:
        device = torch.device("cuda", self.rank)
        dist.init_process_group(
            "nccl2",
            world_size=self.world_size,
            rank=self.rank,
            store=dist.FileStore(self.file_name, self.world_size),
            device_id=device,
        )
        group = dist.new_group(device_id=device)
        dist.barrier(group=group)
        if self.rank == 0:
            with self.assertRaisesRegex(RuntimeError, "first nccl2 group"):
                dist.shrink_group([1], group=group, pg_options=_psk_options(_TEST_PSK))
        dist.barrier(group=group)
        dist.destroy_process_group()

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_encrypted_allreduce(self) -> None:
        device = torch.device("cuda", self.rank)
        torch.cuda.set_device(device)
        try:
            dist.init_process_group(
                "nccl2",
                world_size=self.world_size,
                rank=self.rank,
                store=dist.FileStore(self.file_name, self.world_size),
                device_id=device,
                pg_options=_psk_options(_TEST_PSK),
            )
        except RuntimeError as e:
            _skip_if_key_refused(e)
            # Both ranks fail locally before connecting.
            self.assertRegex(
                str(e),
                "built without TLS support|ncclCrypt: (failed to open|ncclOsDlsym failed)",
            )
            raise unittest.SkipTest("NCCL built without TLS support") from e
        tensor = torch.full((1024,), self.rank + 1.0, device=device)
        dist.all_reduce(tensor)
        self.assertEqual(tensor, torch.full_like(tensor, 3.0))
        dist.destroy_process_group()


class _ProcessGroupNCCL2OptionsTest(MultiProcContinuousTest):
    """Base for groups initialized with backend specific options."""

    @classmethod
    def backend_str(cls, device) -> str:
        return "nccl2"

    @property
    def device_type(self) -> str:
        return "cuda"

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    def setUp(self) -> None:
        super().setUp()
        torch.cuda.set_device(self.rank)

    def _check_all_reduce(self) -> None:
        t = torch.full((4,), float(self.rank), device=self.device)
        dist.all_reduce(t)
        expected = float(sum(range(self.world_size)))
        self.assertEqual(t, torch.full((4,), expected, device=self.device))


class ProcessGroupNCCL2CommPtrTest(_ProcessGroupNCCL2OptionsTest):
    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_comm_ptr(self) -> None:
        # The legacy backend returns the communicator of the current device.
        torch.cuda.set_device(self.device)
        self._check_all_reduce()
        backend = dist.get_backend_impl(device=self.device)
        self.assertNotEqual(backend.comm_ptr, 0)
        # _comm_ptr() is kept for backwards compatibility.
        self.assertEqual(backend._comm_ptr(), backend.comm_ptr)


class ProcessGroupNCCLLazyCommPtrTest(ProcessGroupNCCL2CommPtrTest):
    @classmethod
    def backend_str(cls, device) -> str:
        return "nccl-lazy"


class ProcessGroupNCCL2LazyInitTest(_ProcessGroupNCCL2OptionsTest):
    """With lazy_init, communicators are created on first use."""

    @staticmethod
    def _lazy_opts() -> "dist.ProcessGroupNCCL.Options":
        opts = dist.ProcessGroupNCCL.Options()
        opts.lazy_init = True
        return opts

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_new_group_defers_comm(self) -> None:
        group = dist.new_group(pg_options=self._lazy_opts(), device_id=self.device)
        backend = group._get_backend(self.device)
        self.assertFalse(backend.supports_splitting)
        self.assertEqual(backend.comm_ptr, 0)

        t = torch.ones(1, device=self.device)
        dist.all_reduce(t, group=group)
        self.assertNotEqual(backend.comm_ptr, 0)
        self.assertEqual(t, torch.full_like(t, self.world_size))

        # Every member initialized it on the all_reduce, so it can be split.
        self.assertTrue(backend.supports_splitting)
        child = group.split_group([self.rank], group_name=f"lazy_child{self.rank}")
        t = torch.ones(1, device=self.device)
        dist.all_reduce(t, group=child)
        self.assertEqual(t, torch.ones_like(t))
        dist.destroy_process_group(group)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_new_group_with_nonmembers(self) -> None:
        # Only members bootstrap the communicator; non-members don't split.
        group = dist.new_group(
            ranks=[0], pg_options=self._lazy_opts(), device_id=self.device
        )
        if self.rank == 0:
            t = torch.ones(1, device=self.device)
            dist.all_reduce(t, group=group)
            self.assertEqual(t, torch.ones_like(t))
            dist.destroy_process_group(group)
        else:
            self.assertEqual(group, dist.GroupMember.NON_GROUP_MEMBER)
        self._check_all_reduce()


class ProcessGroupNCCLLazyLazyInitTest(ProcessGroupNCCL2LazyInitTest):
    @classmethod
    def backend_str(cls, device) -> str:
        return "nccl-lazy"


class ProcessGroupNCCL2DictConfigTest(_ProcessGroupNCCL2OptionsTest):
    """Dict configs, which do not need nccl4py."""

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file) -> None:
        # Makes NCCL read configs at group end.
        os.environ["NCCL_ENQUEUE_REARCH_ENABLE"] = "1"
        super()._init_pg(rank, world_size, rdvz_file)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_requires_nccl_2_31(self) -> None:
        if torch.cuda.nccl.version() >= (2, 31, 0):
            self.skipTest("NCCL 2.31+ supports collective configs")
        tensor = torch.ones(4, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "requires NCCL 2.31 or later"):
            dist.all_reduce(tensor, config={"max_ctas": 2})
        # Empty configs use the plain API.
        dist.all_reduce(tensor, config={"max_ctas": None, "vendor_options": ()})
        self.assertEqual(tensor, torch.full_like(tensor, self.world_size))

    @requires_nccl()
    @requires_nccl_version((2, 31), "Need NCCL 2.31+ for collective configs")
    @skip_if_lt_x_gpu(2)
    def test_time_estimate_config(self) -> None:
        process_group = dist.distributed_c10d._get_default_group()
        tensor = torch.ones(1024, device=self.device)
        with dist._time_estimator(group=process_group, device=self.device) as context:
            dist.all_reduce(tensor, config={"max_ctas": 2, "alg_selection": "ring"})
        self.assertIsNotNone(context.estimated_time)
        self.assertGreater(context.estimated_time, 0)


@instantiate_parametrized_tests
@requires_nccl4py_on_cuda
class ProcessGroupNCCL2CollectiveConfigTest(_ProcessGroupNCCL2OptionsTest):
    def _collective(self, op, config, async_op=True, group=None):
        size = self.world_size
        root = size - 1
        tensor = torch.full((4,), float(self.rank + 1), device=self.device)
        reduced = torch.full_like(tensor, size * (size + 1) / 2)
        rows = [torch.full_like(tensor, rank + 1) for rank in range(size)]
        kwargs = {"config": config, "async_op": async_op, "group": group}
        output = tensor
        expected = reduced
        if op == "broadcast":
            work = dist.broadcast(tensor, src=root, **kwargs)
            expected = rows[root]
        elif op == "all_reduce":
            work = dist.all_reduce(tensor, **kwargs)
        elif op == "reduce":
            work = dist.reduce(tensor, dst=root, **kwargs)
        elif op == "all_gather":
            output = [torch.empty_like(tensor) for _ in range(size)]
            expected = rows
            work = dist.all_gather(output, tensor, **kwargs)
        elif op == "all_gather_single":
            output = torch.empty(size * tensor.numel(), device=self.device)
            expected = torch.cat(rows)
            work = dist.all_gather_single(output, tensor, **kwargs)
        elif op == "reduce_scatter":
            inputs = [tensor.clone() for _ in range(size)]
            work = dist.reduce_scatter(output, inputs, **kwargs)
        elif op == "reduce_scatter_single":
            work = dist.reduce_scatter_single(output, tensor.repeat(size), **kwargs)
        elif op == "all_to_all_single":
            output = torch.empty(size * tensor.numel(), device=self.device)
            expected = torch.cat(rows)
            work = dist.all_to_all_single(output, tensor.repeat(size), **kwargs)
        elif op == "gather_single":
            output = torch.empty(size * tensor.numel(), device=self.device)
            expected = torch.cat(rows)
            work = dist.gather_single(
                tensor, output if self.rank == root else None, dst=root, **kwargs
            )
        else:
            self.fail(f"Unknown collective: {op}")
        if work is not None:
            work.wait()
        if op in ("reduce", "gather_single") and self.rank != root:
            return
        self.assertEqual(output, expected)

    @requires_nccl()
    @requires_nccl_version((2, 31), "Need NCCL 2.31+ for collective configs")
    @skip_if_lt_x_gpu(2)
    @parametrize(
        "op",
        [
            "broadcast",
            "all_reduce",
            "reduce",
            "all_gather",
            "all_gather_single",
            "reduce_scatter",
            "reduce_scatter_single",
            "all_to_all_single",
            "gather_single",
        ],
    )
    @parametrize("async_op", [False, True])
    @parametrize(
        "config_kind", [subtest("object", decorators=[requires_nccl4py]), "dict"]
    )
    def test_collectives(self, op, async_op, config_kind) -> None:
        if config_kind == "dict":
            config = {"min_ctas": 1, "max_ctas": 2, "user_profiler_tag": 3}
        else:
            config = NCCLCollConfig(min_ctas=1, max_ctas=2, cta_policy=0)
        self._collective(op, config, async_op)

    @requires_nccl()
    @requires_nccl_version((2, 31), "Need NCCL 2.31+ for collective configs")
    @skip_if_lt_x_gpu(2)
    @parametrize(
        "op",
        [
            "allreduce_coalesced",
            "allgather_coalesced",
            "all_gather_single_coalesced",
            "reduce_scatter_single_coalesced",
        ],
    )
    def test_coalesced(self, op) -> None:
        inputs = [
            torch.full((n,), float(self.rank + 1), device=self.device) for n in (4, 8)
        ]
        size = self.world_size
        if op == "allreduce_coalesced":
            opts = AllreduceCoalescedOptions()
            outputs = inputs
            args = (inputs, opts)
        elif op == "reduce_scatter_single_coalesced":
            opts = ReduceScatterOptions()
            outputs = [torch.empty_like(tensor) for tensor in inputs]
            args = (outputs, [tensor.repeat(size) for tensor in inputs], opts)
        else:
            opts = AllgatherOptions()
            outputs = [
                [torch.empty_like(tensor) for _ in range(size)]
                if op == "allgather_coalesced"
                else torch.empty(tensor.numel() * size, device=self.device)
                for tensor in inputs
            ]
            args = (outputs, inputs, opts)
        opts.config = coll_config(min_ctas=1, max_ctas=2)
        getattr(self.pg, op)(*args).wait()
        for output, tensor in zip(outputs, inputs):
            if op in ("allreduce_coalesced", "reduce_scatter_single_coalesced"):
                expected = torch.full_like(tensor, size * (size + 1) / 2)
            else:
                expected = [torch.full_like(tensor, rank + 1) for rank in range(size)]
                if op != "allgather_coalesced":
                    expected = torch.cat(expected)
            self.assertEqual(output, expected)

    @requires_nccl()
    @requires_nccl_version((2, 31), "Need NCCL 2.31+ for collective configs")
    @skip_if_lt_x_gpu(2)
    @parametrize(
        "config, exc, error",
        [
            ({"unknown": 1}, ValueError, "Unknown NCCL collective config key"),
            ({"max_ctas": "2"}, TypeError, "'max_ctas' must be an int"),
            ({"max_ctas": 2**31}, ValueError, "'max_ctas' is out of range"),
            ({"alg_selection": 1}, TypeError, "'alg_selection' must be a str"),
            ({"user_profiler_tag": -1}, TypeError, "must be a non-negative int"),
            ({"user_profiler_tag": True}, TypeError, "must be a non-negative int"),
            (
                {"vendor_options": ({"vendor_id": 1},)},
                RuntimeError,
                "vendor_options are not supported",
            ),
        ],
    )
    def test_invalid_config(self, config, exc, error) -> None:
        with self.assertRaisesRegex(exc, error):
            self._collective("all_reduce", config)
        self._collective("all_reduce", coll_config())

    @requires_nccl()
    @requires_nccl_version((2, 31), "Need NCCL 2.31+ for collective configs")
    @skip_if_lt_x_gpu(2)
    def test_invalid_algorithm(self) -> None:
        group = dist.new_group(pg_options=self.opts(), device_id=self.device)
        try:
            config = coll_config(alg_selection="invalid_algorithm")
            with self.assertRaisesRegex(RuntimeError, "NCCL (AllReduce|error)"):
                self._collective("all_reduce", config, group=group)
        finally:
            group.abort()
            dist.destroy_process_group(group)

    @requires_nccl()
    @requires_nccl_version((2, 31), "Need NCCL 2.31+ for collective configs")
    @skip_if_lt_x_gpu(2)
    def test_all_to_all_splits(self) -> None:
        size = self.world_size
        tensor = torch.full((size * 2,), float(self.rank), device=self.device)
        output = torch.empty_like(tensor)
        splits = [2] * size
        dist.all_to_all_single(output, tensor, splits, splits, config=coll_config())
        expected = torch.arange(size, device=self.device).repeat_interleave(2)
        self.assertEqual(output, expected.float())

        splits = [1] * (size - 1) + [size + 1]
        output = torch.empty(splits[self.rank] * size, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "equal all_to_all split sizes"):
            dist.all_to_all_single(
                output,
                tensor,
                [splits[self.rank]] * size,
                splits,
                config=coll_config(),
            )
        self._collective("all_reduce", coll_config())

    @requires_nccl()
    @requires_nccl_version((2, 31), "Need NCCL 2.31+ for collective configs")
    @skip_if_lt_x_gpu(2)
    @parametrize("name", ["all_reduce", "all_gather_single", "reduce_scatter_single"])
    @parametrize("native_batch", [False, True])
    def test_coalescing_config(self, name, native_batch) -> None:
        size = self.world_size
        tensor = torch.ones(size * 2, device=self.device)
        output, expected = {
            "all_reduce": (tensor, torch.full_like(tensor, size)),
            "all_gather_single": (
                torch.empty(size * tensor.numel(), device=self.device),
                torch.ones(size * tensor.numel(), device=self.device),
            ),
            "reduce_scatter_single": (
                torch.empty(2, device=self.device),
                torch.full((2,), float(size), device=self.device),
            ),
        }[name]
        args = (tensor,) if name == "all_reduce" else (output, tensor)
        with dist._coalescing_manager(device=self.device if native_batch else None):
            getattr(dist, name)(*args, config=coll_config(max_ctas=2))
        torch.cuda.synchronize(self.device)
        self.assertEqual(output, expected)

    @requires_nccl()
    @requires_nccl_version((2, 31), "Need NCCL 2.31+ for collective configs")
    @skip_if_lt_x_gpu(2)
    def test_coalescing_equal_configs(self) -> None:
        # Equal but distinct config instances coalesce into one batch.
        size = self.world_size
        tensors = [torch.ones(n, device=self.device) for n in (2, 4, 8)]
        with dist._coalescing_manager(device=self.device):
            for tensor in tensors:
                dist.all_reduce(tensor, config=coll_config(max_ctas=2))
        torch.cuda.synchronize(self.device)
        for tensor in tensors:
            self.assertEqual(tensor, torch.full_like(tensor, size))

    @classmethod
    def opts(cls, high_priority_stream=False):
        return dist.ProcessGroupNCCL2.Options()


class ProcessGroupNCCL2CollectiveConfigNonblockingTest(
    ProcessGroupNCCL2CollectiveConfigTest
):
    @classmethod
    def opts(cls, high_priority_stream=False):
        opts = super().opts(high_priority_stream)
        opts.config.blocking = 0
        return opts

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file) -> None:
        os.environ["NCCL_ENQUEUE_REARCH_ENABLE"] = "1"
        super()._init_pg(rank, world_size, rdvz_file)


@instantiate_parametrized_tests
@requires_nccl4py_on_cuda
class ProcessGroupNCCL2ConfigTracingTest(_ProcessGroupNCCL2OptionsTest):
    @requires_nccl_version((2, 31, 0), "per-collective configuration")
    @parametrize(
        "name",
        [
            "all_reduce",
            "all_gather",
            "all_gather_single",
            "all_gather_into_tensor",
            "_all_gather_base",
            "reduce_scatter",
            "reduce_scatter_single",
            "reduce_scatter_tensor",
            "_reduce_scatter_base",
            "all_to_all_single",
        ],
    )
    @parametrize(
        "frontend", ["inductor", "export_strict", "export_nonstrict", "make_fx"]
    )
    def test_tracing(self, name, frontend):
        import io

        from torch.distributed._functional_collectives import (
            _LegacyToFunctionalCollectiveMode,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        size = self.world_size
        config = coll_config(min_ctas=1, max_ctas=2)
        collective = getattr(dist, name)

        class Module(torch.nn.Module):
            def forward(self, tensor):
                if name == "all_reduce":
                    result = tensor.clone()
                    collective(result, config=config)
                elif name == "all_gather":
                    outputs = [torch.empty_like(tensor) for _ in range(size)]
                    collective(outputs, tensor, config=config)
                    result = torch.cat(outputs)
                elif name in (
                    "all_gather_single",
                    "all_gather_into_tensor",
                    "_all_gather_base",
                ):
                    result = tensor.new_empty(tensor.numel() * size)
                    collective(result, tensor, config=config)
                elif name == "reduce_scatter":
                    result = torch.empty_like(tensor)
                    collective(result, [tensor] * size, config=config)
                elif name in (
                    "reduce_scatter_single",
                    "reduce_scatter_tensor",
                    "_reduce_scatter_base",
                ):
                    result = torch.empty_like(tensor)
                    collective(result, tensor.repeat(size), config=config)
                else:
                    result = torch.empty_like(tensor)
                    collective(result, tensor, config=config)
                return result

        tensor = torch.full((size * 2,), self.rank + 1.0, device=self.device)
        module = Module()
        expected = module(tensor)
        if frontend == "inductor":
            compiled = torch.compile(module, fullgraph=True)
        elif frontend == "make_fx":
            with _LegacyToFunctionalCollectiveMode():
                compiled = make_fx(module)(tensor)
        else:
            exported = torch.export.export(
                module, (tensor,), strict=frontend == "export_strict"
            )
            buffer = io.BytesIO()
            torch.export.save(exported, buffer)
            buffer.seek(0)
            compiled = torch.export.load(buffer).module()
        self.assertEqual(compiled(tensor), expected)
        torch._dynamo.reset()

    @requires_nccl_version((2, 31, 0), "per-collective configuration")
    def test_config_mutation_recompiles(self):
        from torch._dynamo.testing import CompileCounterWithBackend

        config = coll_config(min_ctas=1, max_ctas=2, user_profiler_tag=1)

        def fn(tensor):
            output = tensor.clone()
            dist.all_reduce(output, config=config)
            return output

        counter = CompileCounterWithBackend("eager")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        tensor = torch.ones(4, device=self.device)
        self.assertEqual(compiled(tensor), tensor * self.world_size)
        if isinstance(config, dict):
            config["user_profiler_tag"] = 2
        else:
            config.user_profiler_tag = 2
        self.assertEqual(compiled(tensor), tensor * self.world_size)
        self.assertEqual(counter.frame_count, 2)
        torch._dynamo.reset()


class ProcessGroupNCCL2ConfigTracingNonblockingTest(ProcessGroupNCCL2ConfigTracingTest):
    @classmethod
    def opts(cls, high_priority_stream=False):
        opts = dist.ProcessGroupNCCL2.Options(
            is_high_priority_stream=high_priority_stream
        )
        opts.config.blocking = 0
        return opts

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file) -> None:
        os.environ["NCCL_ENQUEUE_REARCH_ENABLE"] = "1"
        super()._init_pg(rank, world_size, rdvz_file)


class ProcessGroupNCCL2EagerNewGroupTest(_ProcessGroupNCCL2OptionsTest):
    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file) -> None:
        if rdvz_file is None:
            raise AssertionError("Expected rdvz_file to not be None")
        os.environ["LOCAL_RANK"] = str(rank)
        store = dist.FileStore(rdvz_file, world_size)
        device = cls.device_type
        if isinstance(device, property):
            device = device.fget(cls)
        dist.init_process_group(
            backend=cls.backend_str(device),
            world_size=world_size,
            rank=rank,
            store=store,
            pg_options=cls.opts(),
            timeout=cls.timeout,
            device_id=torch.device("cuda", rank),
        )
        cls.pg = dist.distributed_c10d._get_default_group()

    @requires_nccl()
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


class ProcessGroupNCCL2ShrinkTest(_ProcessGroupNCCL2OptionsTest):
    @requires_nccl()
    @requires_nccl_version((2, 27), "Need NCCL 2.27+ for communicator shrink")
    @skip_if_lt_x_gpu(2)
    def test_shrink_group(self) -> None:
        tensor = torch.ones(4, device=self.device)
        group = dist.new_group(device_id=self.device)
        dist.barrier(group=group)
        excluded = list(range(1, self.world_size))

        if self.rank in excluded:
            dist.destroy_process_group(group)
            return

        shrunk = dist.shrink_group(excluded, group=group)
        self.assertEqual(shrunk.size(), 1)
        dist.all_reduce(tensor, group=shrunk)
        self.assertEqual(tensor, torch.ones_like(tensor))
        dist.destroy_process_group(shrunk)


class ProcessGroupNCCL2ConfigTest(_ProcessGroupNCCL2OptionsTest):
    @classmethod
    def opts(cls, high_priority_stream=False):
        opts = dist.ProcessGroupNCCL.Options(is_high_priority_stream=True)
        opts.config.cga_cluster_size = 2
        opts.config.max_ctas = 4
        return opts

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_collective_with_config(self) -> None:
        backend = dist.get_backend_impl(device=self.device)
        self.assertEqual(backend.options.config.cga_cluster_size, 2)
        self.assertEqual(backend.options.config.max_ctas, 4)
        self.assertTrue(backend.options.is_high_priority_stream)
        self._check_all_reduce()


class ProcessGroupNCCL2CommNameTest(_ProcessGroupNCCL2OptionsTest):
    # NCCLX telemetry joins on commName, so nccl2 must keep a user-supplied one
    # and otherwise default to stock ProcessGroupNCCL's "<desc>:<name>".
    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file) -> None:
        # NCCL logs each config field it is handed under NCCL_DEBUG_SUBSYS=ENV.
        cls.nccl_debug_file = f"{rdvz_file}.nccl_debug.{rank}"
        os.environ["NCCL_DEBUG"] = "INFO"
        os.environ["NCCL_DEBUG_SUBSYS"] = "ENV"
        os.environ["NCCL_DEBUG_FILE"] = cls.nccl_debug_file
        super()._init_pg(rank, world_size, rdvz_file)

    @classmethod
    def tearDownClass(cls) -> None:
        try:
            super().tearDownClass()
        finally:
            if cls.rdvz_file is not None:
                for path in glob.glob(f"{cls.rdvz_file}.nccl_debug.*"):
                    os.remove(path)

    def _logged_comm_names(self) -> list[str]:
        prefix = "Comm config Comm name set to "
        with open(self.nccl_debug_file) as f:
            return [line.split(prefix, 1)[1].strip() for line in f if prefix in line]

    @requires_nccl()
    @requires_nccl_version((2, 27, 3), "Need NCCL 2.27.3+ for commName")
    @skip_if_lt_x_gpu(2)
    def test_comm_name(self) -> None:
        self._check_all_reduce()
        before = len(self._logged_comm_names())
        ranks = list(range(self.world_size))
        opts = dist.ProcessGroupNCCL.Options()
        opts.config.comm_name = "zzz_user"
        user = dist.new_group(ranks, pg_options=opts)
        named = dist.new_group(ranks, group_desc="zzz_new")
        default_child = self.pg.split_group(
            ranks, group_name="zzz_split", group_desc="zzz_desc"
        )
        user_child = self.pg.split_group(ranks, opts=opts, group_name="zzz_user_split")
        # Splitting a split child clones its options; it must not inherit the
        # child's generated name.
        grandchild = default_child.split_group(
            ranks, group_name="zzz_grand", group_desc="zzz_gdesc"
        )
        for group in (user, named, default_child, user_child, grandchild):
            dist.all_reduce(torch.ones(1, device=self.device), group=group)

        names = self._logged_comm_names()
        self.assertIn("default_pg:0", names[:before])
        self.assertCountEqual(
            names[before:],
            [
                "zzz_user",
                f"zzz_new:{named.group_name}",
                "zzz_desc:zzz_split",
                "zzz_user",
                "zzz_gdesc:zzz_grand",
            ],
        )
        self.assertIsNone(
            default_child._get_backend(self.device).options.config.comm_name
        )
        self.assertEqual(
            user_child._get_backend(self.device).options.config.comm_name,
            "zzz_user",
        )
        dist.destroy_process_group(user)
        dist.destroy_process_group(named)
        # ProcessGroup.split_group children are not registered with dist.
        for group in (grandchild, default_child, user_child):
            group.shutdown()

    @requires_nccl()
    @requires_nccl_version((2, 27, 3), "Need NCCL 2.27.3+ for commName")
    @skip_if_lt_x_gpu(2)
    def test_shrink_comm_name(self) -> None:
        group = dist.new_group(device_id=self.device, group_desc="zzz_shrink")
        dist.barrier(group=group)
        excluded = list(range(1, self.world_size))
        if self.rank in excluded:
            dist.destroy_process_group(group)
            return

        before = len(self._logged_comm_names())
        shrunk = dist.shrink_group(excluded, group=group)
        # Like stock, the shrunk comm keeps the group's name.
        self.assertEqual(
            self._logged_comm_names()[before:], [f"zzz_shrink:{group.group_name}"]
        )
        dist.destroy_process_group(shrunk)

    @requires_nccl()
    @requires_nccl_version((2, 27, 3), "Need NCCL 2.27.3+ for commName")
    @skip_if_lt_x_gpu(2)
    def test_lazy_comm_name(self) -> None:
        self._check_all_reduce()
        before = len(self._logged_comm_names())
        opts = dist.ProcessGroupNCCL.Options()
        opts.config.comm_name = "zzz_user"
        user = dist.new_group(backend="nccl-lazy", pg_options=opts, group_desc="zzz_l")
        named = dist.new_group(backend="nccl-lazy", group_desc="zzz_named")
        expected = ["zzz_user", f"zzz_named:{named.group_name}"]
        for group in (user, named):
            dist.all_reduce(torch.ones(1, device=self.device), group=group)
            if self.rank > 1:
                continue
            # Pair comms are named by their pair, not the group's comm_name.
            t = torch.ones(1, device=self.device)
            if self.rank == 0:
                dist.send(t, 1, group=group)
            else:
                dist.recv(t, 0, group=group)
            torch.cuda.synchronize()
        if self.rank <= 1:
            expected += [
                f"zzz_l:{user.group_name}/p2p-0-1-",
                f"zzz_named:{named.group_name}/p2p-0-1-",
            ]

        # The pair suffix counts attempts across all groups in the process.
        names = [
            re.sub(r"(/p2p-\d+-\d+-)\d+$", r"\1", n)
            for n in self._logged_comm_names()[before:]
        ]
        self.assertCountEqual(names, expected)
        dist.destroy_process_group(user)
        dist.destroy_process_group(named)

    @requires_nccl()
    @requires_nccl_version((2, 28), "Need NCCL 2.28+ for reconfigure")
    @unittest.skipIf(
        TEST_WITH_ROCM
        and dist.is_nccl_available()
        and torch.cuda.nccl.version() < (2, 30, 7),
        "nccl2 reconfigure requires RCCL 2.30.7 or later",
    )
    @skip_if_lt_x_gpu(2)
    def test_reconfigure_comm_name(self) -> None:
        torch.cuda.set_device(self.device)
        store = dist.distributed_c10d._get_default_store()
        before = len(self._logged_comm_names())
        cases = [
            ("zzz_reconf", None, {}),
            ("zzz_reconf_user", "zzz_user", {}),
            # A commName hint wins over the Options' comm_name.
            ("zzz_reconf_hint", "zzz_user", {"commName": "zzz_hint"}),
        ]
        for name, comm_name, hints in cases:
            opts = dist.ProcessGroupNCCL2.Options()
            opts.enable_reconfigure = True
            opts.group_name = name
            opts.group_desc = "zzz_rdesc"
            if comm_name is not None:
                opts.config.comm_name = comm_name
            backend = dist.ProcessGroupNCCL2(
                dist.PrefixStore(name, store), self.rank, self.world_size, opts
            )
            handles = dist.PrefixStore(f"{name}/handles", store)
            handles.set(str(self.rank), backend.get_reconfigure_handle())
            reconfigure_opts = ReconfigureOptions()
            reconfigure_opts.uuid = 1
            reconfigure_opts.handles = [
                handles.get(str(rank)).decode() for rank in range(self.world_size)
            ]
            reconfigure_opts.timeout = timedelta(seconds=30)
            reconfigure_opts.hints = hints
            backend.reconfigure(reconfigure_opts).wait()
            backend.shutdown()

        self.assertCountEqual(
            self._logged_comm_names()[before:],
            ["zzz_rdesc:zzz_reconf", "zzz_user", "zzz_hint"],
        )


class ProcessGroupNCCL2NonblockingTest(_ProcessGroupNCCL2OptionsTest):
    @classmethod
    def opts(cls, high_priority_stream=False):
        opts = dist.ProcessGroupNCCL2.Options()
        opts.config.blocking = 0
        return opts

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_collectives_with_nonblocking_communicator(self) -> None:
        self._check_all_reduce()

        tensor = torch.full((4,), float(self.rank), device=self.device)
        gathered = (
            [torch.empty_like(tensor) for _ in range(self.world_size)]
            if self.rank == 0
            else None
        )
        dist.gather(tensor, gathered, dst=0)
        if self.rank == 0:
            for rank, output in enumerate(gathered):
                self.assertEqual(output, torch.full_like(output, rank))

        output = torch.empty_like(tensor)
        scatter_list = (
            [torch.full_like(tensor, float(rank)) for rank in range(self.world_size)]
            if self.rank == 0
            else None
        )
        dist.scatter(output, scatter_list, src=0)
        self.assertEqual(output, tensor)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_split_with_nonblocking_communicator(self) -> None:
        backend = dist.get_backend_impl(device=self.device)
        opts = self.opts()
        child = backend.split(dist.distributed_c10d._get_default_store(), [0], opts)
        if self.rank == 0:
            tensor = torch.ones(1, device=self.device)
            child.allreduce([tensor]).wait()
            self.assertEqual(tensor, torch.ones_like(tensor))

    @requires_nccl()
    @requires_nccl_version((2, 27), "Need NCCL 2.27+ for communicator shrink")
    @skip_if_lt_x_gpu(2)
    def test_shrink_with_nonblocking_communicator(self) -> None:
        group = dist.new_group(pg_options=self.opts(), device_id=self.device)
        dist.barrier(group=group)
        excluded = list(range(1, self.world_size))
        if self.rank in excluded:
            dist.destroy_process_group(group)
            return

        shrunk = dist.shrink_group(excluded, group=group)
        tensor = torch.ones(1, device=self.device)
        dist.all_reduce(tensor, group=shrunk)
        self.assertEqual(tensor, torch.ones_like(tensor))
        dist.destroy_process_group(shrunk)


class ProcessGroupNCCL2EnvironmentConfigTest(_ProcessGroupNCCL2OptionsTest):
    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file) -> None:
        os.environ["TORCH_NCCL_HIGH_PRIORITY"] = "1"
        os.environ["TORCH_NCCL_USE_COMM_NONBLOCKING"] = "1"
        os.environ["TORCH_NCCL_ENABLE_TIMING"] = "1"
        os.environ["TORCH_NCCL_CUDA_EVENT_CACHE"] = "0"
        super()._init_pg(rank, world_size, rdvz_file)

    @classmethod
    def opts(cls, high_priority_stream=False):
        return dist.ProcessGroupNCCL2.Options()

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_environment_config(self) -> None:
        backend = dist.get_backend_impl(device=self.device)
        self.assertEqual(backend.options.config.blocking, 0)

        tensor = torch.ones(1024, device=self.device)
        work = dist.all_reduce(tensor, async_op=True)
        work.wait()
        torch.cuda.synchronize(self.device)
        self.assertGreater(work._get_duration(), 0)


class ProcessGroupNCCL2TimingTest(_ProcessGroupNCCL2OptionsTest):
    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file) -> None:
        os.environ["TORCH_NCCL_ENABLE_TIMING"] = "1"
        super()._init_pg(rank, world_size, rdvz_file)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_coalescing_window_keeps_op_duration(self) -> None:
        # The sleep and its events run on the current device.
        torch.cuda.set_device(self.device)
        pg = dist.distributed_c10d._get_default_group()
        first = torch.ones(4, device=self.device)
        last = torch.ones(4, device=self.device)
        sleep_cycles = int(100 * get_cycles_per_ms())
        sleep_start = torch.cuda.Event(enable_timing=True)
        sleep_end = torch.cuda.Event(enable_timing=True)
        self._check_all_reduce()
        pg._start_coalescing(self.device)
        dist.all_reduce(first, async_op=True)
        # Delay the last op so the window starts well before it does.
        sleep_start.record()
        torch.cuda._sleep(sleep_cycles)
        sleep_end.record()
        last_work = dist.all_reduce(last, async_op=True)
        window = pg._end_coalescing(self.device)
        window.wait()
        torch.cuda.synchronize(self.device)
        # _sleep counts shader clock cycles, which can tick faster than during
        # the calibration, so compare against the measured sleep.
        sleep_ms = sleep_start.elapsed_time(sleep_end)
        # A much shorter sleep would put the gap check within launch noise.
        self.assertGreater(sleep_ms, 10)
        # Compare against the last op rather than a fixed bound: rank skew
        # lengthens the last op's wait for its peer, not the gap before it.
        self.assertGreater(
            window._get_duration() - last_work._get_duration(), sleep_ms / 2
        )

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_result_callback_issues_collective(self) -> None:
        # With timing on, FlightRecorderHook holds the Work until its result,
        # and the callback's op releases it on the watchdog.
        ProcessGroupNCCL2Test.test_result_callback_issues_collective(self)
        if self.rank != 0:
            return
        backend = dist.group.WORLD._get_backend(self.device)
        trace = json.loads(
            torch._C._distributed_c10d._dump_fr_trace_json(backend=backend.name())
        )
        # The hook held the op whose callback issued the last one, for its
        # duration.
        e = trace["entries"][-2]
        self.assertGreater(e.get("duration_ms", 0.0), 0.0, msg=str(e))


class ProcessGroupNCCLLazyTimingTest(ProcessGroupNCCL2TimingTest):
    @classmethod
    def backend_str(cls, device) -> str:
        return "nccl-lazy"


class ProcessGroupNCCL2NonblockingOptionPrecedenceTest(_ProcessGroupNCCL2OptionsTest):
    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file) -> None:
        os.environ["TORCH_NCCL_USE_COMM_NONBLOCKING"] = "1"
        super()._init_pg(rank, world_size, rdvz_file)

    @classmethod
    def opts(cls, high_priority_stream=False):
        opts = dist.ProcessGroupNCCL2.Options()
        opts.config.blocking = 1
        return opts

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_explicit_option_takes_precedence(self) -> None:
        backend = dist.get_backend_impl(device=self.device)
        self.assertEqual(backend.options.config.blocking, 1)
        self._check_all_reduce()


class ProcessGroupNCCL2ScalableInitTest(_ProcessGroupNCCL2OptionsTest):
    ranks_per_root = 1

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file) -> None:
        os.environ["TORCH_NCCL_RANKS_PER_ROOT"] = str(cls.ranks_per_root)
        super()._init_pg(rank, world_size, rdvz_file)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_collective_with_scalable_init(self) -> None:
        self._check_all_reduce()


@unittest.skipIf(torch.cuda.device_count() < 3, "requires at least 3 GPUs")
class ProcessGroupNCCL2UnevenScalableInitTest(ProcessGroupNCCL2ScalableInitTest):
    world_size = 3
    ranks_per_root = 2

    @requires_nccl()
    @skip_if_lt_x_gpu(3)
    def test_collective_with_scalable_init(self) -> None:
        self._check_all_reduce()


class _ProcessGroupNCCL2SubgroupTest(MultiProcContinuousTest):
    """Base for tests that tear a group down.

    They run on a throwaway subgroup so the class-wide default group survives;
    a collective on that default group afterwards is what proves the process is
    still alive and healthy.
    """

    @classmethod
    def backend_str(cls, device) -> str:
        return "nccl2"

    @property
    def device_type(self) -> str:
        return "cuda"

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    def setUp(self) -> None:
        super().setUp()
        torch.cuda.set_device(self.rank)

    def _new_subgroup(self, timeout=timedelta(seconds=60)):
        return dist.new_group(
            backend="nccl2",
            use_local_synchronization=True,
            timeout=timeout,
        )

    def _check_all_reduce(self, group=None) -> None:
        t = torch.ones(4, device=self.device)
        dist.all_reduce(t, group=group)
        self.assertEqual(t, torch.full_like(t, self.world_size))

    def _wait_for_rank_zero(self, pg) -> None:
        # A CUDA barrier would wait on the deliberately hung collective.
        store = dist.distributed_c10d._get_process_group_store(pg)
        key = "rank_zero_done"
        if self.rank == 0:
            store.set(key, "1")
        else:
            store.wait([key], timedelta(seconds=90))

    def _abort_timed_out_group(self, pg) -> None:
        # Rank 0's communicator is aborted after its timeout. A graceful
        # destroy on the other ranks would wait for it forever at NCCL 2.31+'s
        # teardown barrier, so every rank aborts instead.
        dist.distributed_c10d._abort_process_group(pg)


class ProcessGroupNCCL2AbortTest(_ProcessGroupNCCL2SubgroupTest):
    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_backend_abort_on_healthy_group(self) -> None:
        pg = self._new_subgroup()
        self._check_all_reduce(pg)

        backend = pg._get_backend(self.device)
        # Must return instead of ::abort()ing the process, like stock NCCL.
        backend.abort()
        self.assertEqual(backend.get_error(), ErrorType.COMM_ERROR)

        dist.destroy_process_group(pg)
        self._check_all_reduce()

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_abort_process_group_on_healthy_group(self) -> None:
        pg = self._new_subgroup()
        self._check_all_reduce(pg)

        dist.distributed_c10d._abort_process_group(pg)
        self._check_all_reduce()

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_destroy_process_group_returns(self) -> None:
        pg = self._new_subgroup()
        self._check_all_reduce(pg)

        dist.destroy_process_group(pg)
        self._check_all_reduce()


class ProcessGroupNCCL2WatchdogNoTearDownTest(_ProcessGroupNCCL2SubgroupTest):
    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_timeout_without_process_abort(self) -> None:
        # NoHandling is how a stock NCCL user opts out of the process being
        # taken down by the watchdog; nccl2 reads the same variable, when the
        # backend is constructed.
        env = {"TORCH_NCCL_ASYNC_ERROR_HANDLING": "0"}
        with mock.patch.dict(os.environ, env):
            pg = self._new_subgroup(timeout=timedelta(seconds=5))
        backend = pg._get_backend(self.device)
        self._check_all_reduce(pg)

        if self.rank == 0:
            dist.set_timeout(timedelta(milliseconds=1), group=pg)
            # Nobody else joins, so this can never complete and the watchdog
            # trips. Without the tear-down the process must survive and the
            # timeout must become readable through get_error().
            dist.all_reduce(
                torch.ones(1024, device=self.device), group=pg, async_op=True
            )
            deadline = time.time() + 60
            while time.time() < deadline and backend.get_error() == ErrorType.SUCCESS:
                time.sleep(0.5)
            self.assertEqual(backend.get_error(), ErrorType.TIMEOUT)
            # The next collective on the timed-out group raises rather than
            # silently proceeding on a dead communicator.
            with self.assertRaises(RuntimeError):
                dist.all_reduce(torch.ones(4, device=self.device), group=pg)

        self._wait_for_rank_zero(pg)
        self._abort_timed_out_group(pg)
        self._check_all_reduce()

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_timeout_publishes_results(self) -> None:
        # The watchdog publishes a timeout, and finalize() resolves a work
        # queued behind the timed-out one, which inherits the timeout, so
        # neither result future hangs. Futures are only waited on:
        # getFutureResult() and Work.wait() poll the work and could resolve it
        # themselves.
        env = {"TORCH_NCCL_ASYNC_ERROR_HANDLING": "0"}
        with mock.patch.dict(os.environ, env):
            pg = self._new_subgroup(timeout=timedelta(seconds=5))
        backend = pg._get_backend(self.device)
        self._check_all_reduce(pg)

        if self.rank == 0:
            t = torch.ones(1024, device=self.device)
            hung = dist.all_reduce(t, group=pg, async_op=True).get_future_result()
            # Long enough that only finalize() can end it.
            dist.set_timeout(timedelta(hours=1), group=pg)
            queued = dist.all_reduce(t, group=pg, async_op=True).get_future_result()
            # Only the watchdog can complete this before shutdown.
            self.assertEqual(WorkResult(_wait_done(hung)), WorkResult.TIMEOUT)
            backend.shutdown()
            self.assertTrue(queued.done())
            self.assertEqual(WorkResult(queued.wait()), WorkResult.TIMEOUT)

        self._wait_for_rank_zero(pg)
        self._abort_timed_out_group(pg)
        self._check_all_reduce()

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_shutdown_drain_timeout_resolves_queued(self) -> None:
        # Shutdown stops the watchdog first, so finalize() itself finds the
        # timeout while the communicator is still healthy; the work queued
        # behind it must report the timeout, not a communicator error.
        env = {"TORCH_NCCL_ASYNC_ERROR_HANDLING": "0"}
        with mock.patch.dict(os.environ, env):
            pg = self._new_subgroup(timeout=timedelta(seconds=5))
        backend = pg._get_backend(self.device)
        self._check_all_reduce(pg)

        if self.rank == 0:
            t = torch.ones(1024, device=self.device)
            hung = dist.all_reduce(t, group=pg, async_op=True).get_future_result()
            dist.set_timeout(timedelta(hours=1), group=pg)
            queued = dist.all_reduce(t, group=pg, async_op=True).get_future_result()
            backend.shutdown()
            self.assertTrue(hung.done())
            self.assertTrue(queued.done())
            self.assertEqual(WorkResult(hung.wait()), WorkResult.TIMEOUT)
            self.assertEqual(WorkResult(queued.wait()), WorkResult.TIMEOUT)

        self._wait_for_rank_zero(pg)
        self._abort_timed_out_group(pg)
        self._check_all_reduce()

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_timeout_with_communicator_cleanup(self) -> None:
        env = {"TORCH_NCCL_ASYNC_ERROR_HANDLING": "2"}
        with mock.patch.dict(os.environ, env):
            pg = self._new_subgroup(timeout=timedelta(seconds=5))
        backend = pg._get_backend(self.device)
        self._check_all_reduce(pg)

        if self.rank == 0:
            dist.set_timeout(timedelta(milliseconds=1), group=pg)
            dist.all_reduce(
                torch.ones(1024, device=self.device), group=pg, async_op=True
            )
            deadline = time.time() + 60
            while time.time() < deadline and backend.get_error() == ErrorType.SUCCESS:
                time.sleep(0.5)
            self.assertEqual(backend.get_error(), ErrorType.TIMEOUT)
            with self.assertRaises(RuntimeError):
                dist.all_reduce(torch.ones(4, device=self.device), group=pg)

        self._wait_for_rank_zero(pg)
        self._abort_timed_out_group(pg)
        self._check_all_reduce()


class ProcessGroupNCCL2BlockingWaitTest(_ProcessGroupNCCL2SubgroupTest):
    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file) -> None:
        os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "1"
        super()._init_pg(rank, world_size, rdvz_file)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_wait_times_out_and_process_survives(self) -> None:
        pg = self._new_subgroup(timeout=timedelta(seconds=5))
        self._check_all_reduce(pg)

        if self.rank == 0:
            dist.set_timeout(timedelta(milliseconds=1), group=pg)
            work = dist.all_reduce(
                torch.ones(1024, device=self.device), group=pg, async_op=True
            )
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                work.wait()

        self._wait_for_rank_zero(pg)
        self._abort_timed_out_group(pg)
        self._check_all_reduce()


class ProcessGroupNCCL2DumpOnTimeoutTest(_ProcessGroupNCCL2SubgroupTest):
    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_flight_recorder_dumped_on_timeout(self) -> None:
        # The dump is written by the abort hook c10d::FlightRecorderHook
        # registers, which nccl2 runs when it detects the timeout. NoHandling
        # both keeps the process alive so the test can read the artifact back,
        # and is the configuration where abortProcess() returns without running
        # any hook -- so this only passes if the hooks fire at detection.
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        env = {
            "TORCH_NCCL_ASYNC_ERROR_HANDLING": "0",
            "TORCH_FR_DUMP_TEMP_FILE": os.path.join(tempdir.name, "trace_"),
        }
        with mock.patch.dict(os.environ, env):
            pg = self._new_subgroup(timeout=timedelta(seconds=5))
            self._check_all_reduce(pg)
            # Gloo records into a FlightRecorder instance of its own. Give it
            # something to hold so the dump below is evidence that only the
            # backend whose abort hook fired reaches disk.
            gloo_pg = dist.new_group(backend="gloo")
            dist.all_reduce(torch.ones(7), group=gloo_pg)

            path = env["TORCH_FR_DUMP_TEMP_FILE"] + str(self.rank)
            if self.rank == 0:
                # Nobody else joins, so this can never complete and the
                # watchdog trips on it.
                dist.all_reduce(torch.ones(1024, device=self.device), group=pg)
                # Healthy collectives must not have dumped anything, or the
                # artifact below would not be evidence of the timeout.
                self.assertFalse(os.path.exists(path))
                # The watchdog wakes once a second; poll until the file is
                # there and complete -- it reads back empty mid-write.
                dump = None
                deadline = time.time() + 60
                while dump is None and time.time() < deadline:
                    try:
                        with open(path, "rb") as f:
                            dump = pickle.load(f)
                    except (OSError, EOFError, pickle.UnpicklingError):
                        time.sleep(0.5)
                self.assertIsNotNone(dump, msg=f"no trace written to {path}")
                self.assertIn("version", dump)
                self.assertIn("pg_config", dump)
                self.assertIn("pg_status", dump)
                # The collective that hung has to be in the trace -- that is the
                # whole point of the post-mortem. timeout_ms pins it to the
                # subgroup that timed out rather than the default group.
                hung = [e for e in dump["entries"] if e["input_sizes"] == [[1024]]]
                self.assertEqual(len(hung), 1)
                self.assertEqual(hung[0]["profiling_name"], "nccl2:all_reduce")
                self.assertEqual(hung[0]["timeout_ms"], 5000)
                # ... and it has to read as unfinished. The watchdog marked this
                # work TIMEDOUT, which Work::isCompleted() also answers true to,
                # so retiring on any result would hide the culprit. Only a
                # SUCCESS result retires an entry.
                self.assertFalse(hung[0]["retired"], msg=str(hung[0]))
                self.assertNotEqual(hung[0]["state"], "completed", msg=str(hung[0]))
                # Unset reads None here; the JSON dump spells the same thing 0.
                self.assertIsNone(hung[0]["time_discovered_completed_ns"])
                # The healthy collectives on the same group did succeed, so the
                # dump distinguishes them.
                healthy = [e for e in dump["entries"] if e["input_sizes"] == [[4]]]
                self.assertTrue(healthy)
                for e in healthy:
                    self.assertTrue(e["retired"], msg=str(e))
                    self.assertEqual(e["state"], "completed", msg=str(e))
                # A culprit with no code location is most of the diagnostic
                # value gone, so the abort dump attempts stack traces (default
                # on, TORCH_INCLUDE_STACK_TRACE) instead of giving up on them
                # because symbolizing may need the GIL. Symbolizing is what is
                # bounded, not skipped.
                frames = hung[0]["frames"]
                self.assertTrue(frames, msg=str(hung[0]))
                self.assertTrue(
                    any(f["filename"].endswith("test_c10d_nccl2.py") for f in frames),
                    msg=str(frames),
                )
                # Only nccl2's instance, matching stock, whose sole
                # DebugInfoWriter caller is ProcessGroupNCCL::dumpDebuggingInfo.
                self.assertEqual(
                    {e["profiling_name"].split(":")[0] for e in dump["entries"]},
                    {"nccl2"},
                )
            self._wait_for_rank_zero(pg)
            if self.rank != 0:
                # A rank that saw no failure must not have written a trace.
                self.assertFalse(os.path.exists(path))

        dist.destroy_process_group(gloo_pg)
        self._abort_timed_out_group(pg)
        self._check_all_reduce()


# Its own class because the abort hook dumps at most once per process, and
# MultiProcContinuousTest reuses the processes across a class's tests.
class ProcessGroupNCCL2DumpTimeoutBoundTest(_ProcessGroupNCCL2SubgroupTest):
    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_flight_recorder_dump_is_bounded(self) -> None:
        # Symbolizing a traceback may need the GIL, so the attempt that
        # includes stack traces is made under a bounded wait and abandoned for
        # one without them if it does not land in time. What may never happen
        # is the rank hanging in the abort hook instead of dying: the hook's
        # one-shot mutex queues every other thread behind it. A zero bound runs
        # both attempts out of time, and the rank still has to come back and a
        # readable trace still has to reach disk.
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        env = {
            "TORCH_NCCL_ASYNC_ERROR_HANDLING": "0",
            "TORCH_FR_DUMP_TEMP_FILE": os.path.join(tempdir.name, "trace_"),
            "TORCH_FR_WAIT_TIMEOUT_DUMP_MILSEC": "0",
        }
        with mock.patch.dict(os.environ, env):
            pg = self._new_subgroup(timeout=timedelta(seconds=5))
            self._check_all_reduce(pg)
            path = env["TORCH_FR_DUMP_TEMP_FILE"] + str(self.rank)
            if self.rank == 0:
                dist.set_timeout(timedelta(milliseconds=1), group=pg)
                dist.all_reduce(
                    torch.ones(1024, device=self.device), group=pg, async_op=True
                )
                dump = None
                deadline = time.time() + 60
                while dump is None and time.time() < deadline:
                    try:
                        with open(path, "rb") as f:
                            dump = pickle.load(f)
                    except (OSError, EOFError, pickle.UnpicklingError):
                        time.sleep(0.5)
                self.assertIsNotNone(dump, msg=f"no trace written to {path}")
                hung = [e for e in dump["entries"] if e["input_sizes"] == [[1024]]]
                self.assertEqual(len(hung), 1)
                self.assertEqual(hung[0]["profiling_name"], "nccl2:all_reduce")
            self._wait_for_rank_zero(pg)

        self._abort_timed_out_group(pg)
        self._check_all_reduce()


class ProcessGroupNCCL2ExpandableSegmentsTest(MultiProcContinuousTest):
    @classmethod
    def backend_str(cls, device) -> str:
        return "nccl2"

    @property
    def device_type(self) -> str:
        return "cuda"

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    def setUp(self) -> None:
        super().setUp()
        torch.cuda.set_device(self.rank)

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file) -> None:
        torch._C._accelerator_setAllocatorSettings("expandable_segments:True")
        super()._init_pg(rank, world_size, rdvz_file)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_large_in_place_all_gather(self) -> None:
        numel = 16 * 1024 * 1024
        output = torch.empty(
            self.world_size * numel, dtype=torch.bfloat16, device=self.device
        )
        input = output.narrow(0, self.rank * numel, numel)
        input.fill_(self.rank)
        self.assertTrue(
            any(segment["is_expandable"] for segment in torch.cuda.memory_snapshot())
        )

        dist.all_gather_single(output, input)

        for rank, chunk in enumerate(output.chunk(self.world_size)):
            self.assertEqual(chunk, torch.full_like(chunk, rank))


class ProcessGroupNCCL2DefaultPoolRegistrationTest(MultiProcContinuousTest):
    register_default_pool = False

    @classmethod
    def backend_str(cls, device) -> str:
        return "nccl"

    @property
    def device_type(self) -> str:
        return "cuda"

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file) -> None:
        # NCCL logs each ncclCommRegister under NCCL_DEBUG_SUBSYS=REG.
        cls.nccl_debug_file = f"{rdvz_file}.nccl_debug.{rank}"
        os.environ["NCCL_DEBUG"] = "INFO"
        os.environ["NCCL_DEBUG_SUBSYS"] = "REG"
        os.environ["NCCL_DEBUG_FILE"] = cls.nccl_debug_file
        os.environ.pop("TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK", None)
        os.environ.pop("NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK", None)
        if cls.register_default_pool:
            os.environ["TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK"] = "1"
        torch._C._accelerator_setAllocatorSettings("expandable_segments:False")
        torch.cuda.set_device(rank)
        super()._init_pg(rank, world_size, rdvz_file)

    @classmethod
    def tearDownClass(cls) -> None:
        try:
            super().tearDownClass()
        finally:
            if cls.rdvz_file is not None:
                for path in glob.glob(f"{cls.rdvz_file}.nccl_debug.*"):
                    os.remove(path)

    def _is_registered(self, tensor: torch.Tensor) -> bool:
        ptr = tensor.data_ptr()
        (segment,) = (
            s
            for s in torch.cuda.memory_snapshot()
            if s["address"] <= ptr < s["address"] + s["total_size"]
        )
        with open(self.nccl_debug_file) as f:
            return f"buffer {hex(segment['address'])} size" in f.read()

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_segment_registration(self) -> None:
        dist.all_reduce(torch.ones(1, device=self.device))
        default = torch.empty(64 << 20, dtype=torch.uint8, device=self.device)
        pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool):
            private = torch.empty(64 << 20, dtype=torch.uint8, device=self.device)
        self.assertEqual(self._is_registered(default), self.register_default_pool)
        self.assertTrue(self._is_registered(private))
        del private, pool


class ProcessGroupNCCL2DefaultPoolRegistrationOptInTest(
    ProcessGroupNCCL2DefaultPoolRegistrationTest
):
    register_default_pool = True


@instantiate_parametrized_tests
class ProcessGroupNCCL2InvalidAllocatorHookFlagTest(TestCase):
    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "subprocess test fails in fbcode")
    @requires_nccl()
    @skip_if_lt_x_gpu(1)
    @parametrize(
        "env_var",
        [
            "TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK",
            "NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK",
        ],
    )
    @parametrize("value", [subtest("", name="empty"), subtest("on", name="invalid")])
    @parametrize("mode", ["eager", "lazy", "uninitialized"])
    def test_invalid_flag(self, env_var, value, mode) -> None:
        child_env = os.environ.copy()
        child_env.pop("TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK", None)
        child_env.pop("NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK", None)
        child_env[env_var] = value
        child_env["TORCH_CPP_LOG_LEVEL"] = "WARNING"
        child_env["PYTORCH_ALLOC_CONF"] = "expandable_segments:False"
        script = """
import sys
import torch
import torch.distributed as dist

mode = sys.argv[1]
if mode == "uninitialized":
    opts = dist.ProcessGroupNCCL.Options()
    opts.lazy_init = True
    pg = dist.ProcessGroupNCCL(dist.HashStore(), 0, 1, opts)
    del pg
else:
    dist.init_process_group(
        "nccl" if mode == "eager" else "nccl-lazy",
        store=dist.HashStore(),
        rank=0,
        world_size=1,
        device_id=torch.device("cuda:0"),
    )
    dist.barrier()
    dist.destroy_process_group()
"""
        result = subprocess.run(
            [sys.executable, "-c", script, mode],
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        error = f"Invalid value for environment variable: {env_var}"
        self.assertIn(error, result.stdout)
        self.assertIn(
            "default-pool NCCL memory registration is disabled", result.stdout
        )


class ProcessGroupNCCL2MemPoolTest(MultiProcContinuousTest):
    """register_mem_pool / deregister_mem_pool: the NCCL user-buffer path that
    Megatron's nccl_allocator drives (megatron/core/nccl_allocator.py)."""

    @classmethod
    def backend_str(cls, device) -> str:
        return "nccl2"

    @property
    def device_type(self) -> str:
        return "cuda"

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file) -> None:
        # The device is set here rather than in setUp because _init_pg is the
        # only hook that runs in the worker processes; setUp runs in the
        # dispatcher, on rank -1. MemPool and use_mem_pool bind to the current
        # device, so without this every rank would pool on device 0 while its
        # tensors live on cuda:rank -- only rank 0 would register anything and
        # the collective below would hang.
        torch.cuda.set_device(rank)
        super()._init_pg(rank, world_size, rdvz_file)

    def _backend(self):
        # nccl2 bootstraps its communicator on the first collective, and
        # register_mem_pool needs it up (as it does on the stock backend, whose
        # test eagerly inits via init_process_group(device_id=...) instead).
        dist.all_reduce(torch.zeros(1, device=self.device))
        torch.cuda.synchronize()
        return dist.get_backend_impl(device=self.device)

    @property
    def _all_reduced(self) -> float:
        return float(sum(range(self.world_size)))

    def _pool_tensor(self, pool, numel: int = 1024 * 1024) -> torch.Tensor:
        with torch.cuda.use_mem_pool(pool):
            return torch.full((numel,), float(self.rank), device=self.device)

    def _check_all_reduce_over_pool(self, symm: bool) -> None:
        backend = self._backend()
        pool = torch.cuda.MemPool(backend.mem_allocator)
        tensor = self._pool_tensor(pool)
        backend.register_mem_pool(pool, symm=symm)
        try:
            dist.all_reduce(tensor)
            torch.cuda.synchronize()
            self.assertEqual(tensor, torch.full_like(tensor, self._all_reduced))
        finally:
            backend.deregister_mem_pool(pool)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_register_mem_pool(self) -> None:
        self._check_all_reduce_over_pool(symm=False)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_register_mem_pool_symmetric(self) -> None:
        self._check_all_reduce_over_pool(symm=True)

    @requires_nccl()
    @unittest.skipUnless(torch.version.hip is not None, "ROCm-only contract")
    @skip_if_lt_x_gpu(2)
    def test_register_mem_pool_symmetric_rejects_unrelated_allocator(
        self,
    ) -> None:
        backend = self._backend()
        pool = torch.cuda.MemPool()
        tensor = self._pool_tensor(pool)
        # register_mem_pool validates provenance before touching any state, so a
        # rejected pool is never recorded.
        with self.assertRaisesRegex(RuntimeError, "mem_allocator|ncclMemAlloc"):
            backend.register_mem_pool(pool, symm=True)
        # Guard the no-leftover-state contract: a revert to insert-then-throw
        # would leave the pool registered and this deregister would succeed.
        with self.assertRaisesRegex(RuntimeError, "not previously registered"):
            backend.deregister_mem_pool(pool)
        del tensor

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_register_mem_pool_round_trip(self) -> None:
        # Megatron re-enters its allocator context once per bucket: deregister,
        # grow the pool, register again. Neither leg may trip over a segment
        # the caching-allocator hook already registered, and the second
        # register has to pick up segments the hook never saw (reused ones).
        backend = self._backend()
        pool = torch.cuda.MemPool(backend.mem_allocator)
        first = self._pool_tensor(pool)
        backend.register_mem_pool(pool, symm=True)
        backend.deregister_mem_pool(pool)
        second = self._pool_tensor(pool)
        backend.register_mem_pool(pool, symm=True)
        try:
            for tensor in (first, second):
                dist.all_reduce(tensor)
            torch.cuda.synchronize()
            for tensor in (first, second):
                self.assertEqual(tensor, torch.full_like(tensor, self._all_reduced))
        finally:
            backend.deregister_mem_pool(pool)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_deregister_unregistered_mem_pool_raises(self) -> None:
        backend = self._backend()
        pool = torch.cuda.MemPool(backend.mem_allocator)
        with self.assertRaisesRegex(RuntimeError, "not previously registered"):
            backend.deregister_mem_pool(pool)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_register_mem_pool_conflicting_symm_raises(self) -> None:
        backend = self._backend()
        pool = torch.cuda.MemPool(backend.mem_allocator)
        backend.register_mem_pool(pool, symm=False)
        try:
            backend.register_mem_pool(pool, symm=False)
            with self.assertRaisesRegex(RuntimeError, "already registered with symm"):
                backend.register_mem_pool(pool, symm=True)
        finally:
            backend.deregister_mem_pool(pool)


class ProcessGroupNCCLLazyMemPoolTest(ProcessGroupNCCL2MemPoolTest):
    @classmethod
    def backend_str(cls, device) -> str:
        return "nccl-lazy"

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_register_mem_pool_with_pair_comms(self) -> None:
        # Once a pair comm exists the allocator hook registers new pool segments
        # with it too; only the primary holds the pool registration. Allocating
        # before register_mem_pool lets symm=True warn instead of raising when
        # symmetric memory is unsupported.
        backend = self._backend()
        nxt = (self.rank + 1) % self.world_size
        prev = (self.rank - 1) % self.world_size

        def ring(send_t: torch.Tensor, recv_t: torch.Tensor) -> None:
            if self.rank % 2 == 0:
                dist.send(send_t, nxt)
                dist.recv(recv_t, prev)
            else:
                dist.recv(recv_t, prev)
                dist.send(send_t, nxt)
            torch.cuda.synchronize()

        ring(torch.zeros(1, device=self.device), torch.empty(1, device=self.device))
        self.assertGreater(backend._num_active_channels(), 0)
        for symm in (False, True):
            pool = torch.cuda.MemPool(backend.mem_allocator)
            tensor = self._pool_tensor(pool)
            recv_t = self._pool_tensor(pool)
            backend.register_mem_pool(pool, symm=symm)
            try:
                ring(tensor, recv_t)
                self.assertEqual(recv_t, torch.full_like(recv_t, float(prev)))
                dist.all_reduce(tensor)
                torch.cuda.synchronize()
                self.assertEqual(tensor, torch.full_like(tensor, self._all_reduced))
            finally:
                backend.deregister_mem_pool(pool)
            del tensor, recv_t, pool


class ProcessGroupNCCL2MemPoolNoWindowTest(MultiProcContinuousTest):
    """register_mem_pool(symm=True) with NCCL window registration disabled, so
    every NCCL_WIN_COLL_SYMMETRIC registration fails."""

    @classmethod
    def backend_str(cls, device) -> str:
        return "nccl2"

    @property
    def device_type(self) -> str:
        return "cuda"

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file) -> None:
        # NCCL reads its environment once per process, before the first comm.
        os.environ["NCCL_WIN_ENABLE"] = "0"
        torch.cuda.set_device(rank)
        super()._init_pg(rank, world_size, rdvz_file)

    @requires_nccl_version((2, 28), "Need NCCL 2.28+ for NCCL_WIN_ENABLE")
    @unittest.skipIf(
        torch.version.hip is not None,
        "RCCL window registration succeeds with NCCL_WIN_ENABLE=0",
    )
    @skip_if_lt_x_gpu(2)
    def test_register_mem_pool_symmetric_later_allocation_raises(self) -> None:
        dist.all_reduce(torch.zeros(1, device=self.device))
        backend = dist.get_backend_impl(device=self.device)
        pool = torch.cuda.MemPool(backend.mem_allocator)
        backend.register_mem_pool(pool, symm=True)
        try:
            with self.assertRaisesRegex(RuntimeError, "does not support symmetric"):
                with torch.cuda.use_mem_pool(pool):
                    torch.ones(1024 * 1024, device=self.device)
            # The failed allocation must not leave the communicator unusable.
            t = torch.ones(4, device=self.device)
            dist.all_reduce(t)
            self.assertEqual(t, torch.full_like(t, self.world_size))
        finally:
            backend.deregister_mem_pool(pool)


class ProcessGroupNCCLLazyTest(ProcessGroupNCCL2Test):
    @classmethod
    def backend_str(cls, device) -> str:
        return "nccl-lazy"

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_reconfigure_not_supported(self) -> None:
        backend = dist.get_backend_impl(device=self.device)
        self.assertFalse(backend.supports_reconfigure)
        with self.assertRaisesRegex(
            RuntimeError, "does not support get_reconfigure_handle"
        ):
            backend.get_reconfigure_handle()
        with self.assertRaisesRegex(RuntimeError, "does not support reconfigure"):
            backend.reconfigure(ReconfigureOptions())

        opts = dist.ProcessGroupNCCL.Options()
        opts.enable_reconfigure = True
        with self.assertRaisesRegex(
            RuntimeError, "nccl-lazy does not support enable_reconfigure"
        ):
            dist.ProcessGroupNCCLLazy(
                dist.HashStore(), self.rank, self.world_size, opts
            )

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_lazy_pair_channels(self) -> None:
        backend = dist.get_backend_impl(device=self.device)
        before_collective = backend._num_active_channels()
        t = torch.full((4,), 1.0, device=self.device)
        dist.all_reduce(t)
        torch.cuda.synchronize()
        self.assertEqual(backend._num_active_channels(), before_collective)

        send_t = torch.full((4,), float(self.rank), device=self.device)
        recv_t = torch.empty((4,), device=self.device)
        nxt = (self.rank + 1) % self.world_size
        prev = (self.rank - 1) % self.world_size
        if self.rank % 2 == 0:
            dist.send(send_t, nxt)
            dist.recv(recv_t, prev)
        else:
            dist.recv(recv_t, prev)
            dist.send(send_t, nxt)
        torch.cuda.synchronize()
        self.assertEqual(recv_t, torch.full((4,), float(prev), device=self.device))

        expected = 1 if nxt == prev else 2
        self.assertGreaterEqual(backend._num_active_channels(), expected)


class ProcessGroupNCCLLazyNonblockingTest(ProcessGroupNCCL2NonblockingTest):
    @classmethod
    def backend_str(cls, device) -> str:
        return "nccl-lazy"

    @unittest.skip("nccl-lazy does not support communicator shrink")
    def test_shrink_with_nonblocking_communicator(self) -> None:
        self.skipTest("nccl-lazy does not support communicator shrink")


def _live_env(name: str) -> str | None:
    # os.environ is a snapshot taken at interpreter startup and does NOT observe
    # values set later by C++ via setenv (which is how the nccl2 backend forces
    # NCCL_ALGO under deterministic mode), so read the live environ via libc.
    libc = ctypes.CDLL(None)
    libc.getenv.restype = ctypes.c_char_p
    val = libc.getenv(name.encode())
    return val.decode() if val is not None else None


class _DeterministicNVLSTest(MultiProcContinuousTest):
    """Base for the nccl2 deterministic-mode NVLS-disable hook.

    Under torch deterministic mode, if the user has not set NCCL_ALGO the nccl2
    backend forces NCCL_ALGO=^NVLS (NVLS can give non-deterministic reductions),
    mirroring the stock ProcessGroupNCCL. The hook runs during PG init and the
    env var persists once set, so each scenario is its own subclass: every class
    gets a freshly spawned process pool (clean deterministic flag / NCCL_ALGO)
    and configures the env in _init_pg before the PG (and thus the hook) runs.
    """

    deterministic: bool = False
    preset_nccl_algo: str | None = None

    @classmethod
    def backend_str(cls, device) -> str:
        return "nccl2"

    @property
    def device_type(self) -> str:
        return "cuda"

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    def setUp(self) -> None:
        super().setUp()
        torch.cuda.set_device(self.rank)

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file) -> None:
        if cls.preset_nccl_algo is not None:
            os.environ["NCCL_ALGO"] = cls.preset_nccl_algo
        else:
            os.environ.pop("NCCL_ALGO", None)
        if cls.deterministic:
            torch.use_deterministic_algorithms(True)
        super()._init_pg(rank, world_size, rdvz_file)

    def _all_reduce_and_read_algo(self) -> str | None:
        # Force the (possibly lazy) nccl2 comm to initialize so the hook runs,
        # and confirm the reduction is numerically correct under the chosen algo.
        t = torch.ones(4, device=self.device)
        dist.all_reduce(t)
        torch.cuda.synchronize()
        self.assertEqual(t, torch.full_like(t, self.world_size))
        return _live_env("NCCL_ALGO")


class ProcessGroupNCCL2DeterministicNVLSDisabledTest(_DeterministicNVLSTest):
    deterministic = True

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_deterministic_disables_nvls(self) -> None:
        self.assertEqual(self._all_reduce_and_read_algo(), "^NVLS")


class ProcessGroupNCCL2DeterministicNVLSPresetTest(_DeterministicNVLSTest):
    deterministic = True
    preset_nccl_algo = "Ring"

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_deterministic_respects_user_nccl_algo(self) -> None:
        self.assertEqual(self._all_reduce_and_read_algo(), "Ring")


class ProcessGroupNCCL2NonDeterministicNVLSTest(_DeterministicNVLSTest):
    deterministic = False

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_non_deterministic_does_not_force_nccl_algo(self) -> None:
        self.assertIsNone(self._all_reduce_and_read_algo())


class ProcessGroupNCCL2ObservabilityTest(MultiProcContinuousTest):
    """What nccl2 reports about a collective to profilers and flight recorders."""

    @classmethod
    def backend_str(cls, device) -> str:
        return "nccl2"

    @property
    def device_type(self) -> str:
        return "cuda"

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    def setUp(self) -> None:
        super().setUp()
        torch.cuda.set_device(self.rank)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_profiler_sequence_number_is_per_group(self) -> None:
        # TracingGuard used to record a process-global counter of its own
        # instead of the issuing group's sequence_number_, so a rank's
        # numbering depended on how it interleaved its other groups'
        # collectives -- and profilers pair collectives across ranks by
        # (process group, sequence number).
        groups = [
            dist.new_group(
                backend=self.backend_str(self.device_type),
                use_local_synchronization=True,
                timeout=timedelta(seconds=60),
            )
            for _ in range(2)
        ]
        t = torch.ones(4, device=self.device)
        try:
            # Bootstrap both communicators outside the profiled region.
            for group in groups:
                dist.all_reduce(t, group=group)
            torch.cuda.synchronize()
            # Three collectives on the first group, one on the second: a
            # process-global counter would number the second group's collective
            # after all of the first group's.
            counts = [3, 1]
            base = [group._get_sequence_number_for_group() for group in groups]

            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=True,
            ) as prof:
                for group, count in zip(groups, counts):
                    for _ in range(count):
                        dist.all_reduce(t, group=group)
                torch.cuda.synchronize()

            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
                trace_path = f.name
            try:
                prof.export_chrome_trace(trace_path)
                with open(trace_path) as f:
                    trace = json.load(f)
            finally:
                os.unlink(trace_path)

            recorded: dict[str, set[int]] = {}
            for ev in trace.get("traceEvents", []):
                args = ev.get("args", {})
                if "Process Group Name" in args and "Seq" in args:
                    recorded.setdefault(args["Process Group Name"], set()).add(
                        args["Seq"]
                    )
            for group, count, first in zip(groups, counts, base):
                self.assertEqual(
                    sorted(recorded.get(group.group_name, set())),
                    [first + i + 1 for i in range(count)],
                )
        finally:
            for group in groups:
                dist.destroy_process_group(group)

    @requires_nccl()
    @skip_if_lt_x_gpu(2)
    def test_split_group_child_global_ranks(self) -> None:
        # nccl2's split() copied everything into the child's options except the
        # parent-global rank map, which FlightRecorderHook then falls back to
        # identity ranks for -- so a child's recorded membership claimed world
        # ranks instead of its own.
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
        if hasattr(child_options.config, "comm_name"):
            # The generated name stays out of the child's Options so that
            # splitting the child computes its own.
            self.assertIsNone(child_options.config.comm_name)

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


_UNINITIALIZED_CUDA_SCRIPT = """\
import torch
import torch.distributed as dist

# Nothing above this point may touch torch.cuda: the caching allocator is
# brought up lazily by the Python torch.cuda layer, and neither CUDAGuard nor
# stream/event creation does it.
dist.init_process_group(
    "cpu:gloo,cuda:nccl2",
    rank=0,
    world_size=1,
    store=dist.HashStore(),
    device_id={device_id},
)
assert not torch.cuda.is_initialized(), "creating a process group initialized CUDA"
{extra}
dist.destroy_process_group()
"""


class ProcessGroupNCCL2UninitializedCudaTest(TestCase):
    """Constructing a process group must not need the CUDA caching allocator up.

    Eager init allocates the barrier buffer before a process necessarily makes
    a torch.cuda call. Runs in a subprocess because the harness calls
    torch.cuda.set_device in setUp, which hides uninitialized-allocator bugs.
    """

    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "subprocess test fails in fbcode")
    @requires_nccl()
    @unittest.skipIf(torch.cuda.device_count() < 2, "requires at least 2 GPUs")
    def test_watchdog_uses_group_device(self) -> None:
        self._run_child(
            """
import time
# Let the watchdog initialize and poll the work queue.
time.sleep(2)
assert torch._C._cuda_hasPrimaryContext(1)
assert not torch._C._cuda_hasPrimaryContext(0), "watchdog created a CUDA context on GPU 0"
""",
            device_id='torch.device("cuda:1")',
        )

    def _run_child(
        self,
        extra: str = "",
        device_id: str = 'torch.device("cuda:0")',
        child_env: dict[str, str] | None = None,
    ) -> None:
        try:
            subprocess.check_output(
                [
                    sys.executable,
                    "-c",
                    _UNINITIALIZED_CUDA_SCRIPT.format(device_id=device_id, extra=extra),
                ],
                stderr=subprocess.STDOUT,
                cwd=os.path.dirname(os.path.realpath(__file__)),
                env=child_env,
                timeout=300,
            )
        except subprocess.TimeoutExpired:
            self.fail("child process timed out")
        except subprocess.CalledProcessError as e:
            self.fail(f"child process failed with:\n{e.output.decode()}")

    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "subprocess test fails in fbcode")
    @requires_nccl()
    @skip_if_lt_x_gpu(1)
    def test_eager_init(self) -> None:
        self._run_child()

    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "subprocess test fails in fbcode")
    @requires_nccl()
    @skip_if_lt_x_gpu(1)
    def test_eager_init_without_device_id(self) -> None:
        self._run_child(device_id="None")

    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "subprocess test fails in fbcode")
    @requires_nccl()
    @unittest.skipIf(torch.cuda.device_count() < 2, "requires at least 2 GPUs")
    def test_eager_init_with_per_rank_visible_device(self) -> None:
        child_env = os.environ.copy()
        visible_devices = child_env.get("CUDA_VISIBLE_DEVICES")
        child_env["CUDA_VISIBLE_DEVICES"] = (
            visible_devices.split(",")[1].strip() if visible_devices else "1"
        )
        child_env["LOCAL_RANK"] = "1"
        self._run_child(device_id="None", child_env=child_env)

    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "subprocess test fails in fbcode")
    @requires_nccl()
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
backend = dist.distributed_c10d._create_nccl2_process_group(opts, None)
backend.shutdown()
"""
        )

    @unittest.skipIf(IS_FBCODE or IS_SANDCASTLE, "subprocess test fails in fbcode")
    @requires_nccl()
    @skip_if_lt_x_gpu(1)
    def test_barrier_after_init(self) -> None:
        # The allocation is merely deferred, so barrier() is the second entrance
        # into the same allocator: without lazyInitDevice() it hits the identical
        # assert one call later.
        self._run_child("dist.barrier()")


if __name__ == "__main__":
    if TEST_CUDA:
        run_tests()
