# Owner(s): ["oncall: profiler"]
"""Tests for ``NodeTimerObserver`` -- the minimal always-on per-graph-node timing
consumer of Cuspy. Collection runs through Cuspy, so these need
CUDA >= 13.5 + libcupti >= 13.5 (gated the same way as the rest of the Cuspy suite)."""

import unittest
from contextlib import nullcontext
from unittest.mock import patch

import torch
from torch.testing._internal.common_cuda import TEST_CUDA, TEST_CUPTI, TEST_CUPTI_V13_5
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


def _without_source_node_id(kind: int):
    from torch.profiler._cuspy.records import SOURCE_GRAPH_NODE_FIELD

    return patch.dict(
        SOURCE_GRAPH_NODE_FIELD,
        {k: field for k, field in SOURCE_GRAPH_NODE_FIELD.items() if k != kind},
        clear=True,
    )


def _capture_relu_graph() -> "torch.cuda.CUDAGraph":
    """Warm up, then capture a small in-place elementwise loop into a CUDA graph.
    In-place ops on a fixed buffer keep capture allocation-free; each :meth:`replay`
    re-runs the captured nodes, so their CUPTI graph_node_ids recur across replays."""
    x = torch.randn(512, 512, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            torch.relu_(x)
            x.mul_(0.5)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(4):
            torch.relu_(x)
            x.mul_(0.5)
    return g


@instantiate_parametrized_tests
@unittest.skipIf(not TEST_CUDA, "CUDA required")
class TestCuspyNodeTimerCUDA(TestCase):
    """NodeTimerObserver collection through Cuspy (not via profile)."""

    hw_classification = HardwareClassification.CUDA

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_node_timer_collects_kernel_spans(self):
        # NodeTimerObserver is the minimal timing consumer: it registers just the
        # kernel timing fields (START/END/GRAPH_NODE_ID) and drain() returns flat
        # (graph_node_id, start, end) numpy columns. Eager kernels share node 0.
        import numpy as np

        from torch.profiler._cuspy.observers.node_timer import NodeTimerObserver

        obs = NodeTimerObserver()
        if not obs.available:
            self.skipTest("Cuspy unavailable (v2 subscribe failed)")
        try:
            x = torch.randn(256, 256, device="cuda")
            for _ in range(4):
                x = torch.relu(x @ x)
            x.sum().item()
            torch.cuda.synchronize()
            # drain()'s own flush is plain/best-effort, so deterministically deliver
            # everything via Cuspy's sync flush, then drain.
            obs._cuspy.flush(sync=True)
            gnode, start, end, stream = obs.drain()
            # drain() resets; with no new work the next drain is empty.
            _, start2, _, _ = obs.drain()
        finally:
            obs.close()

        self.assertGreater(len(start), 0)
        self.assertEqual(len(start), len(end))
        self.assertEqual(len(gnode), len(start))
        self.assertEqual(len(stream), len(start))
        self.assertEqual(len(start2), 0)
        # durations are non-negative, and the columns have the documented dtypes.
        self.assertTrue(bool((end >= start).all()))
        self.assertEqual(gnode.dtype, np.dtype("<u8"))
        self.assertEqual(start.dtype, np.dtype("<i8"))
        self.assertEqual(stream.dtype, np.dtype("<u8"))

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_node_timer_drain_annotated_eager(self):
        # With eager naming on (default), eager kernels bracketed by annotate(name) resolve
        # to that region via the correlation_id -> external_id -> name join, and
        # drain_annotated() returns {name: [(start, end), ...]}.
        from torch.profiler._cuspy.observers.base import ObserverAnnotationSettings
        from torch.profiler._cuspy.observers.node_timer import NodeTimerObserver

        obs = NodeTimerObserver(
            annotations=ObserverAnnotationSettings(support_eager_annotations=True)
        )
        if not obs.available:
            self.skipTest("Cuspy unavailable (v2 subscribe failed)")
        try:
            x = torch.randn(128, 128, device="cuda")
            with obs.annotate("regionA"):
                for _ in range(3):
                    x = torch.relu(x @ x)
                x.sum().item()
                torch.cuda.synchronize()
            # drain_annotated()'s flush is best-effort; deliver deterministically first.
            obs._cuspy.flush(sync=True)
            spans = obs.drain_annotated()
        finally:
            obs.close()

        self.assertIn("regionA", spans)
        self.assertGreater(len(spans["regionA"]), 0)
        for start_ns, end_ns in spans["regionA"]:
            self.assertGreaterEqual(end_ns, start_ns)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_node_timer_nested_resolves_to_enclosing_region(self):
        # A kernel launched under an inner (unnamed) external-correlation push -- as a
        # collective would push, leaf and innermost -- nested inside a named region
        # still resolves to that region. The single-kind record carries only the inner
        # id; node_timer recovers the enclosing region from Cuspy's active-id
        # chain at dispatch.
        from torch.profiler._cuspy.observers.base import ObserverAnnotationSettings
        from torch.profiler._cuspy.observers.node_timer import NodeTimerObserver

        obs = NodeTimerObserver(
            annotations=ObserverAnnotationSettings(support_eager_annotations=True)
        )
        if not obs.available:
            self.skipTest("Cuspy unavailable (v2 subscribe failed)")
        mon = obs._cuspy
        try:
            x = torch.randn(128, 128, device="cuda")
            with obs.annotate("outer"):
                # Inner unnamed push (mimics a nested collective tag): innermost id,
                # not a named region -> the kernels must fall back to "outer".
                mon.push_external_correlation_id()
                try:
                    for _ in range(3):
                        x = torch.relu(x @ x)
                    x.sum().item()
                    torch.cuda.synchronize()
                finally:
                    mon.pop_external_correlation_id()
            mon.flush(sync=True)
            spans = obs.drain_annotated()
        finally:
            obs.close()

        self.assertIn("outer", spans)
        self.assertGreater(len(spans["outer"]), 0)
        for start_ns, end_ns in spans["outer"]:
            self.assertGreaterEqual(end_ns, start_ns)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_node_timer_drain_annotated_unnamed_bucket(self):
        # With no annotations configured, drain_annotated() doesn't drop or raise --
        # every span lands in the "" bucket.
        from torch.profiler._cuspy.observers.node_timer import NodeTimerObserver

        obs = NodeTimerObserver()
        if not obs.available:
            self.skipTest("Cuspy unavailable (v2 subscribe failed)")
        try:
            x = torch.randn(128, 128, device="cuda")
            for _ in range(3):
                x = torch.relu(x @ x)
            x.sum().item()
            torch.cuda.synchronize()
            obs._cuspy.flush(sync=True)
            spans = obs.drain_annotated()
        finally:
            obs.close()

        self.assertEqual(set(spans), {""})
        self.assertGreater(len(spans[""]), 0)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_node_timer_collects_graph_node_spans(self):
        # CUDA-graph-captured kernels carry real (non-zero) graph_node_ids -- unlike
        # eager kernels (node 0) -- and the same node recurs across replays, so
        # consumers can key per-node timing. NodeTimerObserver must surface those ids.
        import numpy as np

        from torch.profiler._cuspy.observers.node_timer import NodeTimerObserver

        obs = NodeTimerObserver()
        if not obs.available:
            self.skipTest("Cuspy unavailable (v2 subscribe failed)")
        try:
            g = _capture_relu_graph()
            obs._cuspy.flush(sync=True)
            obs.drain()  # discard warmup spans; keep only the replayed graph nodes
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
            obs._cuspy.flush(sync=True)
            gnode, start, end, stream = obs.drain()
        finally:
            obs.close()

        self.assertGreater(len(start), 0)
        if not bool((gnode != 0).any()):
            self.skipTest("driver did not populate CUPTI graph node ids")
        self.assertTrue(bool((end >= start).all()))
        # A captured node recurs once per replay, so some node id appears >= 2 times.
        _, counts = np.unique(gnode[gnode != 0], return_counts=True)
        self.assertTrue(bool((counts >= 2).any()))

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_node_timer_drain_annotated_graph(self):
        # Graph-first naming: a graph_annotation_resolver maps each captured node id to
        # a region name, and drain_annotated() buckets the replayed spans under it --
        # no extra record kinds, and it survives replay (unlike the eager join).
        from torch.profiler._cuspy.observers.base import ObserverAnnotationSettings
        from torch.profiler._cuspy.observers.node_timer import NodeTimerObserver

        obs = NodeTimerObserver(
            annotations=ObserverAnnotationSettings(
                # The registry's own resolver hands back the node's annotation; the
                # bucket is its "name".
                graph_annotation_resolver=lambda nid: (
                    {"name": "graphregion", "stream": 61} if nid else None
                )
            )
        )
        if not obs.available:
            self.skipTest("Cuspy unavailable (v2 subscribe failed)")
        try:
            g = _capture_relu_graph()
            obs._cuspy.flush(sync=True)
            obs.drain_annotated()  # discard warmup spans
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
            obs._cuspy.flush(sync=True)
            spans = obs.drain_annotated()
        finally:
            obs.close()

        if "graphregion" not in spans:
            self.skipTest("driver did not populate CUPTI graph node ids")
        self.assertGreater(len(spans["graphregion"]), 0)
        for start_ns, end_ns in spans["graphregion"]:
            self.assertGreaterEqual(end_ns, start_ns)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_node_timer_names_source_keyed_graph(self):
        # A graph captured with annotation_config={"key_by": "source"} keeps its
        # annotations on the capture graph, so the exec node id CUPTI reports for a
        # replayed node resolves to nothing; naming has to go through the node's source
        # id. Registering the source field is all-or-nothing, so this also covers that
        # the default (kernel-only) selection gets it.
        from torch.cuda._graph_annotations import source_node_ids_available
        from torch.cuda.graph_annotations import get_kernel_annotations, mark_kernels
        from torch.profiler._cuspy.observers.base import ObserverAnnotationSettings
        from torch.profiler._cuspy.observers.node_timer import NodeTimerObserver

        if not source_node_ids_available():
            self.skipTest("sourceGraphNodeId needs a CUDA driver >= 13.4")

        x = torch.randn(512, 512, device="cuda")
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            torch.relu_(x)
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(
            g, enable_annotations=True, annotation_config={"key_by": "source"}
        ):
            with mark_kernels("sourceregion"):
                for _ in range(4):
                    torch.relu_(x)
        g.instantiate()
        capture_ids = set(get_kernel_annotations())
        self.assertTrue(capture_ids, "capture recorded no annotations")

        obs = NodeTimerObserver(
            annotations=ObserverAnnotationSettings(
                graph_annotation_resolver=lambda nid: (
                    {"name": "sourceregion"} if nid in capture_ids else None
                )
            )
        )
        if not obs.available:
            self.skipTest("Cuspy unavailable (v2 subscribe failed)")
        try:
            self.assertTrue(obs._source_fields, "source node field was not selected")
            obs._cuspy.flush(sync=True)
            obs.drain_annotated()  # discard warmup spans
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
            obs._cuspy.flush(sync=True)
            spans = obs.drain_annotated()
        finally:
            obs.close()

        if not any(spans.values()):
            self.skipTest("driver delivered no graph spans")
        self.assertGreater(len(spans.get("sourceregion", [])), 0)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_source_key_space_names_spans_without_the_exec_field(self):
        # key_space="source" is the caller asserting every graph is source-keyed, so the
        # exec node id is not selected at all -- one field less per record -- and the
        # source id alone both names and identifies a span.
        from torch.cuda._graph_annotations import source_node_ids_available
        from torch.cuda.graph_annotations import get_kernel_annotations, mark_kernels
        from torch.profiler._cuspy.observers.base import ObserverAnnotationSettings
        from torch.profiler._cuspy.observers.node_timer import NodeTimerObserver

        if not source_node_ids_available():
            self.skipTest("sourceGraphNodeId needs a CUDA driver >= 13.4")

        x = torch.randn(512, 512, device="cuda")
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            torch.relu_(x)
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(
            g, enable_annotations=True, annotation_config={"key_by": "source"}
        ):
            with mark_kernels("sourceonly"):
                for _ in range(4):
                    torch.relu_(x)
        g.instantiate()
        capture_ids = set(get_kernel_annotations())

        obs = NodeTimerObserver(
            key_space="source",
            annotations=ObserverAnnotationSettings(
                graph_annotation_resolver=lambda nid: (
                    {"name": "sourceonly"} if nid in capture_ids else None
                )
            ),
        )
        if not obs.available:
            self.skipTest("Cuspy unavailable (v2 subscribe failed)")
        try:
            obs._cuspy.flush(sync=True)
            obs.drain_annotated()  # discard warmup spans
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
            obs._cuspy.flush(sync=True)
            spans = obs.drain_annotated()
            nodes, _, _, _ = obs.drain()
        finally:
            obs.close()

        if not any(spans.values()):
            self.skipTest("driver delivered no graph spans")
        self.assertGreater(len(spans.get("sourceonly", [])), 0)
        # The reported node ids are the capture graph's, not an exec graph's.
        self.assertTrue(set(nodes.tolist()) <= capture_ids | {0})

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    @unittest.skipIf(torch.cuda.device_count() < 2, "requires >= 2 GPUs")
    def test_node_timer_collects_memcpy2_spans(self):
        # Peer-to-peer / cross-device copies surface under MEMCPY2 (not MEMCPY). CUPTI
        # only emits MEMCPY2 when MEMCPY is enabled too, so requesting MEMCPY2 implicitly
        # enables MEMCPY -- a cross-device copy_ then drains as a timed span.
        from cupti.cupti import ActivityKind  # pyrefly: ignore[missing-import]

        from torch.profiler._cuspy.observers.node_timer import NodeTimerObserver

        obs = NodeTimerObserver(kinds=(ActivityKind.MEMCPY2,))
        # MEMCPY2 pulls in MEMCPY implicitly (else CUPTI emits no MEMCPY2 records).
        self.assertIn(int(ActivityKind.MEMCPY), {int(k) for k in obs._kinds})
        if not obs.available:
            self.skipTest("Cuspy unavailable (v2 subscribe failed)")
        try:
            a = torch.randn(1024, 1024, device="cuda:0")
            b = torch.empty(1024, 1024, device="cuda:1")
            for _ in range(4):
                b.copy_(a)
            torch.cuda.synchronize()
            obs._cuspy.flush(sync=True)
            gnode, start, end, stream = obs.drain()
        finally:
            obs.close()

        if len(start) == 0:
            self.skipTest("driver did not emit MEMCPY2 records for the P2P copies")
        self.assertEqual(len(start), len(end))
        self.assertEqual(len(gnode), len(start))
        self.assertEqual(len(stream), len(start))
        self.assertTrue(bool((end >= start).all()))

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    @unittest.skipIf(torch.cuda.device_count() < 2, "requires >= 2 GPUs")
    @parametrize("legacy_catalog", [True, False])
    def test_source_keyed_graph_names_p2p_copy(self, legacy_catalog):
        from cupti.cupti import ActivityKind  # pyrefly: ignore[missing-import]

        from torch.cuda._graph_annotations import source_node_ids_available
        from torch.cuda.graph_annotations import mark_kernels
        from torch.profiler._cuspy.observers.base import (
            default_graph_annotation_resolver,
            ObserverAnnotationSettings,
        )
        from torch.profiler._cuspy.observers.node_timer import NodeTimerObserver
        from torch.profiler._cuspy.records import SOURCE_GRAPH_NODE_FIELD

        if not source_node_ids_available():
            self.skipTest("sourceGraphNodeId needs a CUDA driver >= 13.4")
        if not legacy_catalog and ActivityKind.MEMCPY2 not in SOURCE_GRAPH_NODE_FIELD:
            self.skipTest("MEMCPY2 source graph node ID requires the CUPTI 13.5.1 ABI")

        src = torch.randn(1024, 1024, device="cuda:0")
        dst = torch.empty(1024, 1024, device="cuda:1")
        peer = torch.cuda.Stream(device=1)

        def body():
            # A cross-device copy issues on the destination device's stream, so fork that
            # stream into the capture -- on the default stream it cannot join one.
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(0))
            with torch.cuda.stream(peer):
                peer.wait_event(ev)
                dst.copy_(src)
                done = torch.cuda.Event()
                done.record(peer)
            torch.cuda.current_stream(0).wait_event(done)

        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            body()
        torch.cuda.current_stream().wait_stream(warm)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph(keep_graph=True)
        catalog = (
            _without_source_node_id(int(ActivityKind.MEMCPY2))
            if legacy_catalog
            else nullcontext()
        )
        with catalog:
            with torch.cuda.graph(
                g, enable_annotations=True, annotation_config={"key_by": "source"}
            ):
                with mark_kernels("p2pregion"):
                    body()
            g.instantiate()
            obs = NodeTimerObserver(
                kinds=(ActivityKind.MEMCPY2,),
                key_space="auto" if legacy_catalog else "source",
                annotations=ObserverAnnotationSettings(
                    graph_annotation_resolver=default_graph_annotation_resolver
                ),
            )
        if not obs.available:
            self.skipTest("Cuspy unavailable (v2 subscribe failed)")

        def replay_and_drain():
            obs._cuspy.flush(sync=True)
            obs.drain_annotated()  # discard whatever is already buffered
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
            obs._cuspy.flush(sync=True)
            return obs.drain_annotated()

        try:
            first_exec_alias = g._remapped_exec_id
            first = replay_and_drain()
            g.instantiate()
            second = replay_and_drain()
        finally:
            obs.close()

        if not any(first.values()):
            self.skipTest("driver emitted no MEMCPY2 records for the graphed copy")
        if legacy_catalog:
            self.assertIsNotNone(first_exec_alias)
            self.assertIsNotNone(g._remapped_exec_id)
            self.assertNotEqual(first_exec_alias, g._remapped_exec_id)
        else:
            self.assertIsNone(first_exec_alias)
            self.assertIsNone(g._remapped_exec_id)
        self.assertGreater(len(first.get("p2pregion", [])), 0)
        self.assertGreater(len(second.get("p2pregion", [])), 0)


@unittest.skipIf(not TEST_CUPTI, "requires cupti bindings + generated _cupti_stubs")
class TestNodeTimerConstructionCUDA(TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_source_key_space_rejects_kinds_without_a_source_id(self):
        from cupti.cupti import ActivityKind  # pyrefly: ignore[missing-import]

        from torch.profiler._cuspy.observers.node_timer import NodeTimerObserver

        with (
            _without_source_node_id(int(ActivityKind.MEMCPY2)),
            self.assertRaisesRegex(ValueError, "key_space='source'"),
        ):
            NodeTimerObserver(kinds=(ActivityKind.MEMCPY2,), key_space="source")

    def test_source_key_space_accepts_memcpy2_with_source_node_ids(self):
        from cupti.cupti import ActivityKind  # pyrefly: ignore[missing-import]

        from torch.profiler._cuspy.observers.base import CuspyObserver
        from torch.profiler._cuspy.observers.node_timer import NodeTimerObserver
        from torch.profiler._cuspy.records import (
            GRAPH_NODE_FIELD,
            SOURCE_GRAPH_NODE_FIELD,
        )

        # Model a catalog with source IDs for MEMCPY2 and its implicit MEMCPY.
        source_fields = {int(ActivityKind.MEMCPY): 100, int(ActivityKind.MEMCPY2): 101}
        with (
            patch.dict(SOURCE_GRAPH_NODE_FIELD, source_fields, clear=True),
            patch.object(
                CuspyObserver, "__init__", autospec=True, return_value=None
            ) as init,
        ):
            obs = NodeTimerObserver(kinds=(ActivityKind.MEMCPY2,), key_space="source")

        self.assertEqual(obs._node_fields, source_fields)
        init.assert_called_once()
        fields = init.call_args.args[1]
        for kind, source_field in source_fields.items():
            self.assertIn(source_field, fields[kind])
            self.assertNotIn(GRAPH_NODE_FIELD[kind], fields[kind])


@unittest.skipIf(not TEST_CUPTI, "requires cupti bindings + generated _cupti_stubs")
class TestNodeTimerBucketNameCUDA(TestCase):
    """``_bucket_name`` normalizes whatever a graph annotation resolver returns; no CUDA
    or libcupti at runtime, but importing it pulls in ``records`` -> the build-generated
    ``_cupti_stubs``, which is what TEST_CUPTI gates on."""

    hw_classification = HardwareClassification.CUDA

    def test_shapes(self):
        from torch.profiler._cuspy.observers.node_timer import _bucket_name

        self.assertEqual(_bucket_name({"name": "region", "stream": 61}), "region")
        self.assertEqual(_bucket_name("region"), "region")
        # No "name" means no named region: the unnamed bucket, not a rendered dict.
        for unnamed in (None, {}, {"stream": 61}, ""):
            self.assertEqual(_bucket_name(unnamed), "")


if __name__ == "__main__":
    run_tests()
