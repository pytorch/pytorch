# Owner(s): ["oncall: distributed", "module: cuda graphs"]

import os
import unittest
from functools import wraps
from graphlib import TopologicalSorter
from itertools import pairwise

import torch
import torch.distributed as dist
from torch.cuda._utils import _check_cuda_bindings as _check, _ensure_cuda_version
from torch.cuda.graph_hooks import (
    _Graph,
    get_nccl_graph_events,
    NCCLEventNodeGraphHooks,
)
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import MultiProcessTestCase
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
)


def _conditional(raw, deps, value=1):
    from cuda.bindings import driver, runtime

    params = runtime.cudaGraphNodeParams()
    params.type = runtime.cudaGraphNodeType.cudaGraphNodeTypeConditional
    params.conditional.handle = _check(
        runtime.cudaGraphConditionalHandleCreate(raw, value, 1)
    )
    params.conditional.type = driver.CUgraphConditionalNodeType.CU_GRAPH_COND_TYPE_IF
    params.conditional.size = 2
    node = _check(runtime.cudaGraphAddNode(raw, deps, None, len(deps), params))
    return node, params.conditional.phGraph_out


def _pair(raw, deps, event):
    from cuda.bindings import runtime

    wait = _check(runtime.cudaGraphAddEventWaitNode(raw, deps, len(deps), event))
    work = _check(runtime.cudaGraphAddEmptyNode(raw, [wait], 1))
    record = _check(runtime.cudaGraphAddEventRecordNode(raw, [work], 1, event))
    return wait, work, record


def _require_graph_hooks():
    try:
        _ensure_cuda_version(13050, "requires CUDA and cuda-bindings >= 13.5")
    except RuntimeError as e:
        raise unittest.SkipTest(str(e)) from e


def _nccl_settings(test):
    @parametrize("implicit", [0, 1])
    @parametrize("mixing", [0, 1])
    @wraps(test)
    def run(self, device, implicit, mixing, **kwargs):
        # NCCL caches these settings. Set them in a fresh worker before NCCL init.
        os.environ["NCCL_LAUNCH_ORDER_IMPLICIT"] = str(implicit)
        os.environ["NCCL_GRAPH_MIXING_SUPPORT"] = str(mixing)
        self.implicit = implicit
        self.mixing = mixing
        torch.cuda.set_device(self.rank)
        try:
            self._setup_graph()
            test(self, torch.device(torch.device(device).type, self.rank), **kwargs)
        finally:
            self.doCleanups()

    return run


class _GraphTest(MultiProcessTestCase):
    world_size = 1

    def setUp(self):
        super().setUp()
        _require_graph_hooks()
        self._spawn_processes()

    def _setup_graph(self):
        self.graph = torch.cuda.CUDAGraph(keep_graph=True)
        self.addCleanup(self.graph.reset)


class TestNCCLEventNodeGraphHooks(_GraphTest):
    hw_classification = HardwareClassification.CUDA

    def _setup_graph(self):
        super()._setup_graph()
        self.owner = torch.cuda.Event(external=True)
        self.owner.record()
        self.event = self.owner.cuda_event
        self.hooks = NCCLEventNodeGraphHooks([self.event])

    @parametrize("wait_only", [False, True])
    @_nccl_settings
    def test_unpaired_branch(self, device, wait_only):
        from cuda.bindings import runtime

        with torch.cuda.graph(self.graph):
            torch.zeros(1, device=device)
        raw = self.graph.raw_cuda_graph()
        _, bodies = _conditional(raw, [])
        _pair(bodies[0], [], self.event)
        add = (
            runtime.cudaGraphAddEventWaitNode
            if wait_only
            else runtime.cudaGraphAddEventRecordNode
        )
        _check(add(bodies[1], [], 0, self.event))
        with self.assertRaisesRegex(RuntimeError, "conditional body 1"):
            self.hooks.hoist_conditional_events(self.graph)
        self.assertEqual(len(_Graph(bodies[0]).records), 1)
        self.assertFalse(_Graph(raw).waits)

    @_nccl_settings
    def test_nested_hoist(self, device):
        from cuda.bindings import runtime

        from torch.cuda import _graph_annotations as annotations

        with torch.cuda.graph(self.graph, enable_annotations=True):
            torch.zeros(1, device=device)
        raw = self.graph.raw_cuda_graph()
        before = _check(runtime.cudaGraphAddEmptyNode(raw, [], 0))
        outer, bodies = _conditional(raw, [before])
        after = _check(runtime.cudaGraphAddEmptyNode(raw, [outer], 1))
        _, nested = _conditional(bodies[0], [])
        wait, _, end = _pair(nested[1], [], self.event)
        # The conditional body restrictions also apply inside ordinary children.
        child = _check(runtime.cudaGraphCreate(0))
        self.addCleanup(lambda: _check(runtime.cudaGraphDestroy(child)))
        _pair(child, [], self.event)
        embedded = _check(
            runtime.cudaGraphAddChildGraphNode(nested[1], [end], 1, child)
        )
        # Model the source-keyed CUPTI callback for a node in the nested body.
        tools_id = _check(runtime.cudaGraphNodeGetToolsId(wait))
        annotations.record_node_annotation(tools_id, {"name": "nested"})
        annotations.record_node_py_stack(tools_id, "train.py:2:launch")
        _, first, record = _pair(bodies[1], [], self.event)
        _, second, _ = _pair(bodies[1], [record], self.event)
        self.hooks.hoist_conditional_events(self.graph)
        self.assertNotIn(tools_id, annotations.get_kernel_annotations())
        self.assertNotIn(tools_id, annotations.get_kernel_py_stacks())
        result = _Graph(raw)
        (wait,) = result.waits
        (record,) = result.records
        self.assertEqual(result.pred[wait], {before})
        self.assertEqual(result.pred[outer], {wait})
        self.assertEqual(result.pred[record], {outer})
        self.assertEqual(result.pred[after], {record})
        self.assertEqual(_Graph(bodies[1]).pred, {first: set(), second: {first}})
        body = _Graph(nested[1])
        self.assertEqual(len(body.pred), 2)
        self.assertEqual(len(body.children[embedded].pred), 1)
        self.assertEqual(len(_Graph(child).records), 1)
        self.graph.instantiate()
        self.graph.replay()

    @_nccl_settings
    def test_prune_annotations(self, device):
        from cuda.bindings import runtime

        from torch.cuda.graph_annotations import get_kernel_annotations, mark_kernels

        x = torch.zeros(1, device=device)
        self.graph.register_capture_end_hook(self.hooks.prune_redundant_events)
        with torch.cuda.graph(self.graph, enable_annotations=True):
            for name in ("first", "last"):
                with mark_kernels(name):
                    self.owner.wait()
                    x.add_(1)
                    self.owner.record()

        result = _Graph(self.graph.raw_cuda_graph())
        nodes = list(TopologicalSorter(result.pred).static_order())
        names = ("first", "first", "last", "last")
        self.assertEqual(
            dict(get_kernel_annotations()),
            {
                _check(runtime.cudaGraphNodeGetToolsId(node)): [{"name": name}]
                for node, name in zip(nodes, names, strict=True)
            },
        )

    @_nccl_settings
    def test_prune_serial_children(self, device):
        from cuda.bindings import runtime

        with torch.cuda.graph(self.graph):
            torch.zeros(1, device=device)
        raw = self.graph.raw_cuda_graph()
        child = _check(runtime.cudaGraphCreate(0))
        self.addCleanup(lambda: _check(runtime.cudaGraphDestroy(child)))
        _, _, record = _pair(child, [], self.event)
        _pair(child, [record], self.event)
        first = _check(runtime.cudaGraphAddChildGraphNode(raw, [], 0, child))
        middle = _check(runtime.cudaGraphAddChildGraphNode(raw, [first], 1, child))
        last = _check(runtime.cudaGraphAddChildGraphNode(raw, [middle], 1, child))

        # Reusing the parameter buffer must not retarget a saved child handle.
        params = _check(runtime.cudaGraphNodeGetParams(middle))
        original = int(params.graph.graph)
        snapshot = _Graph(params.graph.graph)
        params.graph.graph = child
        self.assertEqual(int(snapshot.raw), original)

        self.hooks.prune_redundant_events(self.graph)
        result = _Graph(raw)
        for node in (first, middle, last):
            embedded = result.children[node]
            self.assertEqual(len(embedded.waits), int(node == first))
            self.assertEqual(len(embedded.records), int(node == last))
            # The two work nodes must remain ordered in every embedded copy.
            work = set(embedded.pred).difference(embedded.waits, embedded.records)
            self.assertEqual(len(work), 2)
            self.assertEqual(sum(len(embedded.pred[n] & work) for n in work), 1)
        self.assertEqual(len(_Graph(child).records), 2)
        self.graph.instantiate()
        self.graph.replay()

    @_nccl_settings
    def test_prune_fork_join_and_child(self, device):
        from cuda.bindings import runtime

        with torch.cuda.graph(self.graph):
            torch.zeros(1, device=device)
        raw = self.graph.raw_cuda_graph()
        child = _check(runtime.cudaGraphCreate(0))
        self.addCleanup(lambda: _check(runtime.cudaGraphDestroy(child)))
        _pair(child, [], self.event)
        left = _check(runtime.cudaGraphAddChildGraphNode(raw, [], 0, child))
        right_wait, right_work, right_record = _pair(raw, [], self.event)
        _, middle, record = _pair(raw, [left, right_record], self.event)
        _, work_a, end_a = _pair(raw, [record], self.event)
        _, work_b, end_b = _pair(raw, [record], self.event)
        other = torch.cuda.Event(external=True)
        other.record()
        user_nodes = _pair(raw, [record], other.cuda_event)
        self.hooks.prune_redundant_events(self.graph)
        result = _Graph(raw)
        self.assertEqual(set(result.waits), {right_wait, user_nodes[0]})
        self.assertEqual(set(result.records), {end_a, end_b, user_nodes[2]})
        self.assertEqual(len(result.children[left].waits), 1)
        self.assertFalse(result.children[left].records)
        self.assertEqual(result.pred[middle], {left, right_work})
        self.assertEqual(result.succ[middle], {work_a, work_b, user_nodes[0]})
        self.graph.instantiate()
        self.graph.replay()

    @_nccl_settings
    def test_prune_record_chain(self, device):
        from cuda.bindings import runtime

        with torch.cuda.graph(self.graph):
            torch.zeros(1, device=device)
        raw = self.graph.raw_cuda_graph()
        wait, first, record = _pair(raw, [], self.event)
        chain = [wait, first]
        for _ in range(8):
            work = _check(runtime.cudaGraphAddEmptyNode(raw, [record], 1))
            record = _check(
                runtime.cudaGraphAddEventRecordNode(raw, [work, record], 2, self.event)
            )
            chain.append(work)
        chain.append(record)
        self.hooks.prune_redundant_events(self.graph)
        result = _Graph(raw)
        self.assertEqual(set(result.records), {record})
        for i in range(1, len(chain)):
            self.assertEqual(result.pred[chain[i]], {chain[i - 1]})


class _NCCLGraphTest(_GraphTest):
    def _get_events(self, group=None):
        if not self.mixing:
            with self.assertRaisesRegex(RuntimeError, "graph mixing enabled"):
                get_nccl_graph_events(group)
            return []
        events = get_nccl_graph_events(group)
        self.assertEqual(len(events), 1 + self.implicit)
        return events

    def _setup_graph(self):
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "nccl", store=store, rank=self.rank, world_size=self.world_size
        )
        self.events = self._get_events()
        self.hooks = NCCLEventNodeGraphHooks(self.events)
        super()._setup_graph()


@unittest.skipUnless(dist.is_nccl_available(), "requires NCCL")
class TestNCCLGraphEvents(_NCCLGraphTest):
    hw_classification = HardwareClassification.CUDA

    @parametrize("taken", [False, True])
    @_nccl_settings
    def test_conditional_capture(self, device, taken):
        from cuda.bindings import runtime

        src = torch.zeros(1, device=device)
        dst = torch.empty_like(src)

        def copy():
            ops = [dist.P2POp(dist.isend, src, 0), dist.P2POp(dist.irecv, dst, 0)]
            for work in dist.batch_isend_irecv(ops):
                work.wait()

        def add_conditional(graph):
            raw = graph.raw_cuda_graph()
            deps = [n for n, outs in _Graph(raw).succ.items() if not outs]
            _, bodies = _conditional(raw, deps, int(not taken))
            stream = torch.cuda.current_stream().cuda_stream
            mode = runtime.cudaStreamCaptureMode.cudaStreamCaptureModeRelaxed
            _check(
                runtime.cudaStreamBeginCaptureToGraph(
                    stream, bodies[1], [], None, 0, mode
                )
            )
            try:
                copy()
                src.add_(1)
                copy()
            finally:
                _check(runtime.cudaStreamEndCapture(stream))
            body = _Graph(bodies[1])
            self.assertEqual(set(body.waits.values()), set(self.events))
            self.assertEqual(set(body.records.values()), set(self.events))

        self.graph.register_capture_end_hook(add_conditional)
        self.graph.register_capture_end_hook(self.hooks.hoist_conditional_events)
        with torch.cuda.graph(self.graph):
            src.add_(1)
            copy()
        result = _Graph(self.graph.raw_cuda_graph())
        # The top-level copy and the conditional each retain their own pair.
        self.assertCountEqual(result.waits.values(), self.events * 2)
        self.assertCountEqual(result.records.values(), self.events * 2)
        for body in next(iter(result.conditions.values())):
            self.assertFalse(body.waits or body.records)
        self.hooks.prune_redundant_events(self.graph)
        result = _Graph(self.graph.raw_cuda_graph())
        self.assertCountEqual(result.waits.values(), self.events)
        self.assertCountEqual(result.records.values(), self.events)
        self.graph.instantiate()
        for i in range(1, 4):
            self.graph.replay()
            self.assertEqual(dst, torch.full_like(dst, i * (1 + taken)))
            if self.mixing:
                copy()

    @parametrize("combined", [False, True])
    @_nccl_settings
    def test_two_communicators(self, device, combined):
        from cuda.bindings import runtime

        other = dist.new_group(backend="nccl")
        other_events = self._get_events(other)
        shared = set(self.events) & set(other_events)
        private = set(other_events) - shared
        self.assertEqual(len(shared), self.implicit * self.mixing)
        self.assertEqual(len(private), self.mixing)
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        src = torch.arange(2, device=device)
        dst = torch.empty_like(src)
        with torch.cuda.graph(self.graph):
            main = torch.cuda.current_stream()
            for stream in streams:
                stream.wait_stream(main)
            for _ in range(2):
                for i, group in enumerate((dist.group.WORLD, other)):
                    with torch.cuda.stream(streams[i]):
                        ops = [
                            dist.P2POp(dist.isend, src[i], 0, group),
                            dist.P2POp(dist.irecv, dst[i], 0, group),
                        ]
                        for work in dist.batch_isend_irecv(ops):
                            work.wait()
            for stream in streams:
                main.wait_stream(stream)

        raw = self.graph.raw_cuda_graph()
        original = _Graph(raw)
        other_records = {n for n, e in original.records.items() if e in private}
        self.assertEqual(len(other_records), 2 * self.mixing)
        all_events = self.events + other_events
        if combined:
            NCCLEventNodeGraphHooks(all_events).prune_redundant_events(self.graph)
        else:
            self.hooks.prune_redundant_events(self.graph)
            self.assertTrue(other_records.issubset(_Graph(raw).records))
            NCCLEventNodeGraphHooks(other_events).prune_redundant_events(self.graph)
        result = _Graph(raw)
        events = set(all_events)
        self.assertCountEqual(result.waits.values(), events)
        self.assertCountEqual(result.records.values(), events)

        # With implicit ordering, A1 -> B1 -> A2 -> B2 must order launches
        # without waiting for the previous communicator's kernel to finish.
        port = runtime.cudaGraphKernelNodePortLaunchCompletion
        if not self.mixing:
            self.assertEqual(result.pred, original.pred)
            self.assertEqual(result.ports, original.ports)
            if self.implicit:
                # NCCL may also emit transitive launch edges such as A1 -> B2.
                kernels = list(TopologicalSorter(result.pred).static_order())
                self.assertEqual(len(kernels), 4)
                for edge in pairwise(kernels):
                    self.assertEqual(result.ports[edge], port)
            else:
                self.assertFalse(result.ports)
        elif shared:
            self.assertEqual(len(original.ports), 4)
            for (kernel, record), original_port in original.ports.items():
                self.assertEqual(original_port, port)
                self.assertIn(original.records[record], shared)
                if record in result.records:
                    self.assertEqual(result.ports[kernel, record], port)
                else:
                    (next_kernel,) = original.succ[record] - original.records.keys()
                    self.assertEqual(result.ports[kernel, next_kernel], port)
        else:
            self.assertFalse(result.ports)

        self.graph.instantiate()
        for _ in range(3):
            src.add_(1)
            self.graph.replay()
            self.assertEqual(dst, src)


@unittest.skipUnless(
    dist.is_nccl_available() and torch.cuda.device_count() >= 2,
    "requires two NCCL GPUs",
)
class TestNCCLGraphMixing(_NCCLGraphTest):
    hw_classification = HardwareClassification.CUDA

    world_size = 2

    @_nccl_settings
    def test_all_reduce(self, device):
        x = torch.ones(1024, device=device)
        dist.all_reduce(x)
        torch.cuda.synchronize()
        graph = self.graph

        def check_original(graph):
            original = _Graph(graph.raw_cuda_graph())
            self.assertCountEqual(original.waits.values(), self.events)
            self.assertCountEqual(list(original.records.values()), self.events * 3)

        graph.register_capture_end_hook(check_original)
        graph.register_capture_end_hook(self.hooks.hoist_conditional_events)
        graph.register_capture_end_hook(self.hooks.prune_redundant_events)
        with torch.cuda.graph(graph):
            for _ in range(3):
                dist.all_reduce(x)
        result = _Graph(graph.raw_cuda_graph())
        self.assertCountEqual(result.waits.values(), self.events)
        self.assertCountEqual(result.records.values(), self.events)
        graph.instantiate()
        replay_stream = torch.cuda.Stream()
        for _ in range(3):
            x.fill_(self.rank + 1)
            if not self.mixing:
                graph.replay()
                self.assertEqual(x, torch.full_like(x, 3 * 2**2))
                continue
            dist.all_reduce(x)
            with torch.cuda.stream(replay_stream):
                graph.replay()
            dist.all_reduce(x)
            # Sum the rank inputs, then double three times in the graph and once eagerly.
            self.assertEqual(x, torch.full_like(x, 3 * 2**4))


instantiate_device_type_tests(TestNCCLEventNodeGraphHooks, globals(), only_for="cuda")
instantiate_device_type_tests(TestNCCLGraphEvents, globals(), only_for="cuda")
instantiate_device_type_tests(TestNCCLGraphMixing, globals(), only_for="cuda")

if __name__ == "__main__":
    run_tests()
