# Owner(s): ["oncall: profiler"]
"""Tests for Cuspy and its v2/user-defined-record codec.

Covers Cuspy at every layer: the ``records`` field schema + ``decode`` codec
(pure, no CUDA), collection through ``Cuspy`` directly (CUDA), the native
buffer-pool / v2-record-layout callbacks driven via ctypes, and Cuspy *through*
``torch.profiler.profile`` (trace shape, op/kernel-name parity, record_shapes,
multithread, sync/async export, ...).
"""

import functools
import gzip
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch
from torch._C._profiler import _ExperimentalConfig
from torch._utils import try_import
from torch.profiler import profile, ProfilerActivity, record_function
from torch.profiler._cuspy.observers.observation_window import WindowFinalizerMixin
from torch.testing._internal.common_cuda import (
    SM100OrLater,
    TEST_CUDA,
    TEST_CUDA_GRAPH_TOOLS_ID,
    TEST_CUPTI as TEST_CUPTI_PYTHON,
    TEST_CUPTI_V13_5,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_WINDOWS,
    parametrize,
    run_tests,
    skipIfTorchDynamo,
    TemporaryFileName,
    TestCase,
)


def _isolated(test_fn):
    """Run a cuspy test in a fresh subprocess. Cuspy needs the single
    process-wide CUPTI subscriber, but libkineto grabs it for the process lifetime once
    any kineto-CUDA profile runs, and decoded-record native state can leak between
    tests. Re-running the test alone in a child gives it a clean process, so Cuspy
    subscribes, with no cross-test interference."""

    @functools.wraps(test_fn)
    def wrapper(self):
        if os.environ.get("PYTORCH_CUPTI_ISOLATED_CHILD") == "1":
            return test_fn(self)
        test_id = f"{type(self).__name__}.{test_fn.__name__}"
        env = {**os.environ, "PYTORCH_CUPTI_ISOLATED_CHILD": "1"}
        proc = subprocess.run(
            [sys.executable, __file__, test_id],
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if proc.returncode != 0:
            self.fail(
                f"isolated subprocess for {test_id} failed (rc={proc.returncode})\n"
                f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
            )

    return wrapper


# A minimal protobuf scanner for asserting on .pftrace output (the perfetto python lib is not
# installed). Field numbers come from perfetto.h.


def _pb_varint(b, i):
    """Decode the varint at ``b[i]`` (7 bits per byte, LSB group first, high bit set on every
    byte but the last); return ``(value, offset past it)``."""
    s = r = 0
    while True:
        x = b[i]
        i += 1
        r |= (x & 0x7F) << s
        if not x & 0x80:
            return r, i
        s += 7


def _pb_fields(b):
    """Split one message into ``[(field_no, wire_type, value)]``. Varints (wt 0) are decoded;
    length-delimited fields (wt 2: strings, bytes, nested messages) are returned as raw bytes
    for the caller to decode or recurse into; fixed32/fixed64 (wt 5/1) are skipped."""
    i = 0
    o = []
    while i < len(b):
        k, i = _pb_varint(b, i)
        fn, wt = k >> 3, k & 7
        if wt == 0:
            v, i = _pb_varint(b, i)
            o.append((fn, 0, v))
        elif wt == 2:
            n, i = _pb_varint(b, i)
            o.append((fn, 2, b[i : i + n]))
            i += n
        elif wt == 5:
            i += 4
        elif wt == 1:
            i += 8
    return o


def _pftrace_packets(path):
    """The TracePackets (Trace field 1) of a gzipped .pftrace."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    return [v for fn, _wt, v in _pb_fields(raw) if fn == 1]


def _pftrace_render_stage_extra(packets):
    """``{event_id: {name: value}}`` of each GpuRenderStageEvent's extra_data (TracePacket
    field 53; event_id=1, extra_data=6; ExtraData.name=1, value=2)."""
    per_stage: dict[int, dict[str, str]] = {}
    for pkt in packets:
        for fn, _wt, v in _pb_fields(pkt):
            if fn != 53:
                continue
            event_id = 0
            pairs: dict[str, str] = {}
            for sfn, _swt, sv in _pb_fields(v):
                if sfn == 1:
                    event_id = sv
                elif sfn == 6:
                    ef = {
                        efn: bytes(ev).decode()
                        for efn, ewt, ev in _pb_fields(sv)
                        if ewt == 2
                    }
                    if 1 in ef:
                        pairs[ef[1]] = ef.get(2)
            per_stage[event_id] = pairs
    return per_stage


@instantiate_parametrized_tests
@unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
class TestCuspyRecordsCUDA(TestCase):
    """Pure Cuspy + metadata unit tests (no GPU)."""

    # Needs a CUDA build (cupti stubs) but no device; GENERIC would drop GPU-lane coverage.
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        # Cuspy is a process-wide singleton; drop it so each test builds a fresh one.
        from torch.profiler._cuspy import core as cuspy_core

        cuspy_core._reset_for_test()
        self.addCleanup(cuspy_core._reset_for_test)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_cuspy_normalize_activities(self):
        # A registration request resolves to (kinds, per-kind field selection): a
        # bare kind iterable means "all fields"; a field map selects fields, with
        # "all"/None expanding; *_FIELD_KIND (0) is always included.
        from cupti.cupti import ActivityKind  # pyrefly: ignore[missing-import]

        from torch.profiler._cuspy.core import Cuspy
        from torch.profiler._cuspy.records import FIELD_REGISTRY, Kernel

        m = Cuspy()
        kernel = ActivityKind.CONCURRENT_KERNEL
        memcpy = ActivityKind.MEMCPY
        all_kernel = frozenset(FIELD_REGISTRY[kernel]) | {0}
        all_memcpy = frozenset(FIELD_REGISTRY[memcpy]) | {0}

        kinds, fields = m._normalize_activities([kernel, memcpy])
        self.assertEqual(kinds, frozenset({kernel, memcpy}))
        self.assertEqual(fields[kernel], all_kernel)
        self.assertEqual(fields[memcpy], all_memcpy)

        kinds, fields = m._normalize_activities({kernel: {Kernel.START}, memcpy: "all"})
        self.assertEqual(fields[kernel], frozenset({0, int(Kernel.START)}))
        self.assertEqual(fields[memcpy], all_memcpy)

    @unittest.skipIf(not TEST_CUPTI_PYTHON, "requires the cupti python bindings")
    def test_annotation_column_resolves_source_node_first(self):
        # A graph's annotations sit under its capture node ids or its exec ones depending on
        # that capture's annotation_config["key_by"], and one trace can carry both, so the
        # lookup tries the source (capture) id first and falls back to the exec id. Rows
        # CUPTI reports no source id for carry 0 and go straight to the exec id.
        import numpy as np

        from torch.profiler._cuspy.observers.profiler import _resolve_annotation_column

        cap, ex = {"name": "capture_keyed"}, {"name": "exec_keyed"}
        registry = {10: cap, 21: ex}
        gnid = np.array([20, 21, 22, 21], dtype=np.int64)
        src_gnid = np.array([10, 11, 12, 0], dtype=np.int64)

        out = _resolve_annotation_column(registry.get, gnid, src_gnid)
        self.assertEqual(list(out), [cap, ex, None, ex])
        # No resolver installed -> no lookups at all.
        self.assertEqual(
            list(_resolve_annotation_column(None, gnid, src_gnid)), [None] * 4
        )

    @unittest.skipIf(not TEST_CUPTI_PYTHON, "requires the cupti python bindings")
    def test_configure_and_get_config(self):
        # configure() sets the process-wide config get_config() reports; it is first-come-
        # first-serve. Pure config -- no session, only the cupti python bindings (not
        # libcupti). setUp reset the singleton, so this starts from the defaults: both
        # cadences off (-1, caller-driven) and the approx clock off.
        from torch.profiler._cuspy import core as cuspy_core

        cfg = cuspy_core.get_config()
        self.assertEqual(cfg["buffer_size"], 4 * 1024 * 1024)
        self.assertEqual(cfg["background_flush_period_s"], -1.0)
        self.assertEqual(cfg["background_drain_period_s"], -1.0)
        self.assertFalse(cfg["use_approx_timestamps"])
        self.assertFalse(cfg["configured"])

        cuspy_core.configure(
            buffer_size=2048, background_flush_period_s=0.5, use_approx_timestamps=True
        )
        cfg = cuspy_core.get_config()
        self.assertEqual(cfg["buffer_size"], 2048)
        self.assertEqual(cfg["background_flush_period_s"], 0.5)
        self.assertEqual(
            cfg["background_drain_period_s"], -1.0
        )  # independent; still off
        self.assertTrue(cfg["use_approx_timestamps"])
        self.assertTrue(cfg["configured"])

        # Before collection starts, later calls can supply parsed arguments.
        cuspy_core.configure(buffer_size=4096)
        self.assertEqual(cuspy_core.get_config()["buffer_size"], 4096)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_singleton_snapshots_config(self):
        # Cuspy() is the process-wide singleton: it returns the one instance,
        # built once from the configure() settings.
        from torch.profiler._cuspy import core as cuspy_core
        from torch.profiler._cuspy.core import Cuspy

        cuspy_core.configure(
            buffer_size=2048,
            background_flush_period_s=0.5,
            background_drain_period_s=2.0,
        )
        m = Cuspy()
        self.assertEqual(m.buffer_size, 2048)
        self.assertEqual(m.background_flush_period_s, 0.5)
        self.assertEqual(m.background_drain_period_s, 2.0)
        self.assertIs(Cuspy(), m)

        # Unconfigured, both cadences default off (caller-driven).
        cuspy_core._reset_for_test()
        m = Cuspy()
        self.assertEqual(m.background_flush_period_s, -1.0)
        self.assertEqual(m.background_drain_period_s, -1.0)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_cuspy_use_approx_timestamps_config(self):
        # use_approx_timestamps is a configure() setting the singleton snapshots: OFF by
        # default (the per-subscriber callback only times device records correctly when
        # Cuspy is the first CUPTI consumer), opt-in on. Constructing loads libcupti (>= 13.5).
        from torch.profiler._cuspy import core as cuspy_core
        from torch.profiler._cuspy.core import Cuspy

        self.assertFalse(Cuspy()._timestamp_callback_enabled)
        cuspy_core._reset_for_test()
        cuspy_core.configure(use_approx_timestamps=True)
        self.assertTrue(Cuspy()._timestamp_callback_enabled)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_cuspy_external_correlation_not_started(self):
        # External-correlation push/pop are no-ops until Cuspy is started (no
        # subscriber yet), returning None rather than touching CUPTI's global stack.
        from torch.profiler._cuspy.core import Cuspy

        m = Cuspy()
        self.assertFalse(m._started)
        self.assertIsNone(m.push_external_correlation_id())
        self.assertIsNone(m.pop_external_correlation_id())

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_kernel_latency_timestamps_track_the_field_union(self):
        # The per-subscriber latency-timestamp attribute is only wanted while some
        # observer selects the QUEUED kernel field. It used to latch on and never
        # come back off, so one observer asking for QUEUED left the feature enabled
        # for the rest of the process -- including after that observer unregistered.
        from cupti.cupti import ActivityKind

        from torch.profiler._cuspy.core import Cuspy
        from torch.profiler._cuspy.records import Kernel

        m = Cuspy()
        calls = []

        with patch.object(
            type(m._cupti),
            "enable_kernel_latency_timestamps",
            lambda _self, _sub, enable: calls.append(enable) or True,
        ):
            timing = m.register(
                {ActivityKind.CONCURRENT_KERNEL: [Kernel.START.id, Kernel.END.id]},
                lambda columns: None,
            )
            self.assertEqual(calls, [], "no observer wants QUEUED yet")
            self.assertFalse(m._latency_enabled)

            queued = m.register(
                {ActivityKind.CONCURRENT_KERNEL: [Kernel.START.id, Kernel.QUEUED.id]},
                lambda columns: None,
            )
            self.assertEqual(calls, [True], "QUEUED selected -> enable once")
            self.assertTrue(m._latency_enabled)

            # Dropping the QUEUED observer must turn it back off, not leave it armed.
            m.unregister(queued)
            self.assertEqual(calls, [True, False])
            self.assertFalse(m._latency_enabled)

            m.unregister(timing)

    def test_external_correlation_id_mirror(self):
        # The native per-thread mirror of CUPTI's external-correlation stack lets
        # the current id be read (CUPTI has push/pop but no peek). Pure: the mirror
        # is host-side, no CUDA/CUPTI.
        m = torch._C._profiler._cuspy
        while m.current_external_id():  # drain residue from a prior test (same thread)
            m.note_external_pop()
        self.assertEqual(m.current_external_id(), 0)
        m.note_external_push(7)
        self.assertEqual(m.current_external_id(), 7)
        m.note_external_push(9)
        self.assertEqual(m.current_external_id(), 9)  # top == innermost push
        self.assertEqual(m.note_external_pop(), 9)
        self.assertEqual(m.current_external_id(), 7)
        self.assertEqual(m.note_external_pop(), 7)
        self.assertEqual(m.current_external_id(), 0)
        self.assertEqual(m.note_external_pop(), 0)  # empty -> 0

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_external_id_chain_and_gc(self):
        # The push-time active-id chain: with one kind CUPTI tags a kernel with only
        # the innermost id, so Cuspy snapshots the full active stack per id and
        # exposes external_id_chain(innermost) -> (outermost..innermost) for consumers
        # to recover enclosing contexts. Popped ids' chains are GC'd one generation
        # late (their records arrive after the pop). Drive the state directly -- no
        # CUDA/CUPTI.
        from torch.profiler._cuspy.core import Cuspy

        m = Cuspy()
        # region id 1 encloses collective id 2 (as push_external_correlation_id would
        # record snapshotting this thread's live stack).
        m._id_chains[1] = (1,)
        m._id_chains[2] = (1, 2)
        # The collective's innermost id -> the full active set (region + collective).
        self.assertEqual(m.external_id_chain(2), (1, 2))
        self.assertEqual(m.external_id_chain(1), (1,))
        # An id with no snapshot falls back to itself (already GC'd, or not ours).
        self.assertEqual(m.external_id_chain(9), (9,))
        # GC keeps a popped id's chain through one drain, then drops it; a still-active
        # id (never popped) is retained.
        m._chains_gc_pending = [2]
        m._gc_external_chains()  # 2: pending -> ready, still present
        self.assertIn(2, m._id_chains)
        m._gc_external_chains()  # ready dropped
        self.assertNotIn(2, m._id_chains)
        self.assertIn(1, m._id_chains)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_drain_polls_pm_consumers(self):
        # Regression: PM-sampling frames must be pulled on the drain path. flush() and
        # the background drain loop both funnel through _drain_and_dispatch, so the PM
        # poll is folded there -- the native self-flush thread never touches the PM ring
        # (poll()/deliver are GIL work). Pure: a fake consumer, no CUDA/session.
        import numpy as np

        from torch.profiler._cuspy.core import Cuspy

        class _FakeHandle:
            def __init__(self):
                self.polls = 0

            def poll(self):
                self.polls += 1
                return {"start_ns": np.array([100, 200], dtype=np.int64)}

        m = Cuspy()
        delivered: list = []
        handle = _FakeHandle()
        m._pm_consumers[lambda frame: delivered.append(frame)] = handle

        m._drain_and_dispatch()

        self.assertEqual(handle.polls, 1)
        self.assertEqual(len(delivered), 1)
        self.assertEqual(list(delivered[0]["start_ns"]), [100, 200])

    def test_metadata_store_roundtrip(self):
        # The CollTrace-replacement metadata store: producers put a JSON object keyed
        # by the CURRENT external-correlation id on this thread's stack (pushed around
        # the op), so the put takes no id. Repeated puts under the same id MERGE. It
        # drains alongside the decoded records (folded into drain_decoded's return) so
        # the metadata and the records it annotates come from one snapshot. Pure
        # host-side, no CUDA/CUPTI.
        m = torch._C._profiler._cuspy
        m.drain_decoded()  # clear any residue
        # No id on the stack -> put is a no-op.
        m.metadata_put_external(json.dumps({"func": "AllReduce"}))
        self.assertEqual(m.drain_decoded(), ([], {}))
        # Pushed id keys the object; puts merge recursively (mirrors several
        # producers each contributing fields, incl. nested objects, for one op).
        m.note_external_push(42)
        m.metadata_put_external(json.dumps({"func": "AllReduce", "nested": {"a": 1}}))
        m.metadata_put_external(json.dumps({"count": 4096, "nested": {"b": 2}}))
        m.note_external_pop()
        groups, ext_meta = m.drain_decoded()
        self.assertEqual(groups, [])  # no decode activity
        self.assertEqual(set(ext_meta), {42})
        # Top-level union + nested objects combined (recursive merge).
        self.assertEqual(
            json.loads(ext_meta[42]),
            {"func": "AllReduce", "count": 4096, "nested": {"a": 1, "b": 2}},
        )
        # drained -> empty
        self.assertEqual(m.drain_decoded(), ([], {}))

    def test_attach_metadata_join(self):
        # The CollTrace-replacement join: a blob keyed by external_id is attached as a
        # "metadata" column onto the GPU-op kinds whose correlation_id maps (via the
        # window's EXTERNAL_CORRELATION columns -- all ours, Cuspy is the sole
        # pusher) to that external_id. Pure host-side, columnar.
        import numpy as np

        from torch.profiler._cuspy.observers.profiler import _attach_metadata

        columns = {
            "kernel": {
                "correlation_id": np.array([100, 200, 300]),  # 100->ext 42->blob
                "graph_node_id": np.array([0, 0, 0]),
            },
            "external_correlation": {
                "correlation_id": np.array([100, 200]),
                "external_id": np.array([42, 43]),
            },
        }
        blob = json.dumps({"func": "AllReduce", "count": 4096})
        _attach_metadata(columns, {42: blob}, None)
        meta = columns["kernel"]["metadata"]
        self.assertEqual(json.loads(meta[0]), {"func": "AllReduce", "count": 4096})
        self.assertIsNone(meta[1])  # external id has no blob
        self.assertIsNone(meta[2])  # no correlation -> external mapping
        # No metadata + no resolver is a no-op (the non-collective path pays nothing).
        clean = {
            "kernel": {
                "correlation_id": np.array([100]),
                "graph_node_id": np.array([0]),
            },
            "external_correlation": {
                "correlation_id": np.array([100]),
                "external_id": np.array([42]),
            },
        }
        _attach_metadata(clean, {}, None)
        self.assertNotIn("metadata", clean["kernel"])

    def test_resolver_invalidation_during_lookup(self):
        from torch.profiler._cuspy.observers.base import _CachedResolver

        annotations = {7: "region"}

        def resolve(node_id):
            value = annotations.get(node_id)
            annotations.clear()
            cached.cache_clear()
            return value

        cached = _CachedResolver(resolve)
        self.assertEqual(cached(7), "region")
        self.assertIsNone(cached(7))

    def test_attach_metadata_graph_resolver(self):
        # CUDA-graph-captured collectives have no replay-time external correlation;
        # their blob is resolved by graph_node_id via the metadata resolver (the same
        # mechanism as graph annotation names). Pure host-side, columnar.
        import numpy as np

        from torch.profiler._cuspy.observers.profiler import _attach_metadata

        blob = json.dumps({"func": "AllReduce"})
        registry = {7: blob}  # stack-managed graph_node_id -> blob
        resolver = registry.get

        # Replay op: stable node 7, fresh correlation id, no EXTERNAL_CORRELATION
        # -> the eager join misses but the resolver hits.
        replay = {
            "kernel": {
                "correlation_id": np.array([999]),
                "graph_node_id": np.array([7]),
            }
        }
        _attach_metadata(replay, {}, resolver)
        self.assertEqual(
            json.loads(replay["kernel"]["metadata"][0]), {"func": "AllReduce"}
        )

        # Unknown node -> no blob (None).
        other = {
            "kernel": {
                "correlation_id": np.array([1000]),
                "graph_node_id": np.array([8]),
            }
        }
        _attach_metadata(other, {}, resolver)
        self.assertIsNone(other["kernel"]["metadata"][0])

        # Eager wins over the resolver when both could resolve (and avoids calling it).
        both = {
            "kernel": {
                "correlation_id": np.array([100]),
                "graph_node_id": np.array([7]),
            },
            "external_correlation": {
                "correlation_id": np.array([100]),
                "external_id": np.array([42]),
            },
        }
        eager_blob = json.dumps({"func": "ReduceScatter"})
        _attach_metadata(both, {42: eager_blob}, resolver)
        self.assertEqual(
            json.loads(both["kernel"]["metadata"][0]), {"func": "ReduceScatter"}
        )

    def test_graph_dependency_recorder_is_singleton(self):
        # An observer created mid-run shares the dependency map recorded during capture.
        from torch.profiler._cuspy._graph_deps import (
            _GraphDependencyRecorder,
            _reset_for_test,
        )

        _reset_for_test()
        self.addCleanup(_reset_for_test)
        d = _GraphDependencyRecorder()
        d.deps[9] = [8]
        self.assertIs(_GraphDependencyRecorder(), d)
        self.assertEqual(_GraphDependencyRecorder().deps[9], [8])

    def test_add_graph_event_node_spans(self):
        # The window-bucketed event-node span frame keeps only rows resolved to a graph node
        # (graph_node_id != 0) whose device timestamp is in [start, boundary), and builds point
        # spans with graph_id = node_id >> 32. Pure host-side.
        import numpy as np

        from torch.profiler._cuspy.observers.profiler import _add_graph_event_node_spans

        node = (7 << 32) | 11
        source = (3 << 32) | 11
        cols = {
            "cuda_event": {
                "event_id": np.array([5, 6, 7], dtype=np.int64),
                # row 1 resolved+in-window; row 2 unresolved; row 3 resolved but out of window
                "graph_node_id": np.array([node, 0, node], dtype=np.int64),
                "source_graph_node_id": np.array([source, 0, source], dtype=np.int64),
                "start_ns": np.array([1500, 1500, 9999], dtype=np.int64),
                "end_ns": np.array([1500, 1500, 9999], dtype=np.int64),
                "device_id": np.array([0, 0, 0], dtype=np.int64),
                "context_id": np.array([1, 1, 1], dtype=np.int64),
                "stream_id": np.array([7, 7, 7], dtype=np.int64),
                "correlation_id": np.array([900, 900, 901], dtype=np.int64),
                "annotation": np.array([None, None, None], dtype=object),
            }
        }
        _add_graph_event_node_spans(cols, start_ns=1000, boundary_ns=2000)
        gen = cols["graph_event_node"]
        self.assertEqual(
            gen["graph_node_id"].tolist(), [node]
        )  # only the first row survives
        self.assertEqual(gen["source_graph_node_id"].tolist(), [source])
        self.assertEqual(gen["graph_id"].tolist(), [7])
        self.assertEqual(gen["start_ns"].tolist(), [1500])
        self.assertEqual(gen["stream_id"].tolist(), [7])

        # No resolved rows -> no frame added at all.
        cols2 = {
            "cuda_event": {
                "graph_node_id": np.array([0], dtype=np.int64),
                "source_graph_node_id": np.array([0], dtype=np.int64),
                "start_ns": np.array([1500], dtype=np.int64),
                "end_ns": np.array([1500], dtype=np.int64),
                "device_id": np.array([0], dtype=np.int64),
                "context_id": np.array([0], dtype=np.int64),
                "stream_id": np.array([0], dtype=np.int64),
                "correlation_id": np.array([0], dtype=np.int64),
                "annotation": np.array([None], dtype=object),
            }
        }
        _add_graph_event_node_spans(cols2, 1000, 2000)
        self.assertNotIn("graph_event_node", cols2)

    def test_add_graph_event_node_spans_attaches_lane_columns(self):
        # The span frame is synthesized after the _COLUMN_BUILDERS lane pass has run, so it must
        # attach its own (logical_lane, lane_name); without them the export's reassignment is
        # gated off and the event node strands on its capture stream while the collective's
        # kernel moves to the process-group lane.
        import numpy as np

        from torch.profiler._cuspy.observers.profiler import (
            _add_graph_event_node_spans,
            LOGICAL_LANE_BASE,
        )

        node = (7 << 32) | 11

        def cols_for():
            return {
                "cuda_event": {
                    "event_id": np.array([5], dtype=np.int64),
                    "graph_node_id": np.array([node], dtype=np.int64),
                    "source_graph_node_id": np.array([0], dtype=np.int64),
                    "start_ns": np.array([1500], dtype=np.int64),
                    "end_ns": np.array([1500], dtype=np.int64),
                    "device_id": np.array([0], dtype=np.int64),
                    "context_id": np.array([1], dtype=np.int64),
                    "stream_id": np.array([377], dtype=np.int64),
                    "correlation_id": np.array([900], dtype=np.int64),
                    "annotation": np.array([None], dtype=object),
                }
            }

        # A resolver moves the node off its capture stream onto the named logical lane.
        cols = cols_for()
        _add_graph_event_node_spans(
            cols, 1000, 2000, lane_resolver=lambda g: (61, "DP")
        )
        gen = cols["graph_event_node"]
        # the resolver's ordinal 61, placed in the reserved lane range at assignment time
        self.assertEqual(gen["logical_lane"].tolist(), [LOGICAL_LANE_BASE + 61])
        self.assertEqual(gen["lane_name"].tolist(), ["DP"])
        self.assertEqual(gen["stream_id"].tolist(), [377])  # capture stream preserved

        # No resolver -> no lane columns, and the export leaves the row on its CUDA stream.
        plain = cols_for()
        _add_graph_event_node_spans(plain, 1000, 2000)
        self.assertNotIn("logical_lane", plain["graph_event_node"])

    @parametrize("graph_fields", [True, False])
    def test_cuda_event_columns_uses_installed_resolver(self, graph_fields):
        import numpy as np

        from torch.profiler._cuspy.observers.profiler import (
            _add_graph_event_node_spans,
            _cuda_event_columns,
        )
        from torch.profiler._cuspy.records import CudaEvent

        n0, n1, n2 = [(7 << 32) | i for i in (11, 13, 15)]
        s0, s1, s2 = [(3 << 32) | i for i in (11, 13, 15)]
        graph_nodes = [n1, n0, n1, n2] if graph_fields else [0] * 4
        source_nodes = [s1, s0, 0, s2] if graph_fields else [0] * 4
        # Reused event/sync IDs and out-of-order timestamps must not reorder or merge rows.
        raw = {
            CudaEvent.EVENT_ID.id: np.array([5, 5, 5, 6], dtype=np.uint32),
            CudaEvent.CUDA_EVENT_SYNC_ID.id: np.array([2, 1, 2, 1], dtype=np.uint32),
            CudaEvent.CORRELATION_ID.id: np.array(
                [900, 900, 901, 901], dtype=np.uint32
            ),
            CudaEvent.DEVICE_ID.id: np.array([0, 0, 0, 0], dtype=np.uint32),
            CudaEvent.CONTEXT_ID.id: np.array([1, 1, 1, 1], dtype=np.uint32),
            CudaEvent.STREAM_ID.id: np.array([7, 8, 7, 8], dtype=np.uint32),
            CudaEvent.DEVICE_TIMESTAMP.id: np.array(
                [1800, 1500, 1700, 1600], dtype=np.uint64
            ),
            CudaEvent.GRAPH_NODE_ID.id: np.array(graph_nodes, dtype=np.uint64),
            CudaEvent.SOURCE_GRAPH_NODE_ID.id: np.array(source_nodes, dtype=np.uint64),
        }
        capture = {"roofline_id": "capture", "stream": 61}
        executable = {"roofline_id": "exec", "stream": 62}
        registry = {s1: capture, n0: executable, n1: executable}
        resolver = MagicMock(side_effect=registry.get)
        ce = _cuda_event_columns(raw, lambda ts: ts.astype(np.int64) - 100, resolver)

        self.assertEqual(ce["graph_node_id"].tolist(), graph_nodes)
        self.assertEqual(ce["source_graph_node_id"].tolist(), source_nodes)
        for name, field in (
            ("event_id", CudaEvent.EVENT_ID),
            ("cuda_event_sync_id", CudaEvent.CUDA_EVENT_SYNC_ID),
            ("correlation_id", CudaEvent.CORRELATION_ID),
            ("device_id", CudaEvent.DEVICE_ID),
            ("context_id", CudaEvent.CONTEXT_ID),
            ("stream_id", CudaEvent.STREAM_ID),
        ):
            self.assertEqual(ce[name].tolist(), raw[field.id].tolist())
            self.assertEqual(ce[name].dtype, np.dtype(np.int64))
        self.assertEqual(ce["start_ns"].tolist(), [1700, 1400, 1600, 1500])
        self.assertEqual(ce["end_ns"].tolist(), ce["start_ns"].tolist())
        self.assertEqual(
            ce["annotation"].tolist(),
            [capture, executable, executable, None] if graph_fields else [None] * 4,
        )
        self.assertEqual(
            [c.args[0] for c in resolver.call_args_list],
            [s1, s0, n0, n1, s2, n2] if graph_fields else [],
        )
        columns = {"cuda_event": ce}
        _add_graph_event_node_spans(columns, 1000, 2000)
        if graph_fields:
            spans = columns["graph_event_node"]
            self.assertEqual(spans["graph_node_id"].tolist(), graph_nodes)
            self.assertEqual(spans["source_graph_node_id"].tolist(), source_nodes)
        else:
            self.assertNotIn("graph_event_node", columns)

    def test_graph_event_node_rendered_and_arrowed(self):
        # A resolved graph event-record node renders as an "EventRecord" point span under cat
        # "graph_event_node" on its stream lane, and (with graph_deps) is a dependency-arrow
        # endpoint: an arrow flows from the producing kernel to the event node. No CUDA.
        import numpy as np

        from torch.profiler._cuspy.trace import _FLOW_CATEGORY, _trace_window_entries

        def i64(*v):
            return np.array(v, dtype=np.int64)

        KA = (1 << 32) | 101  # producing kernel node
        EN = (1 << 32) | 102  # event-record node depending on it
        columns = {
            "kernel": {
                "start_ns": i64(1000),
                "end_ns": i64(2000),
                "device_id": i64(0),
                "context_id": i64(1),
                "stream_id": i64(7),
                "correlation_id": i64(11),
                "graph_id": i64(1),
                "graph_node_id": i64(KA),
                "name": np.array(["producer"], dtype=object),
                "annotation": np.array([None], dtype=object),
                "grid_x": i64(1),
                "grid_y": i64(1),
                "grid_z": i64(1),
                "block_x": i64(1),
                "block_y": i64(1),
                "block_z": i64(1),
                "registers_per_thread": i64(0),
                "static_shared_memory": i64(0),
                "dynamic_shared_memory": i64(0),
                "priority": i64(0),
                "queued": i64(0),
                "channel": i64(0),
                "channel_type": i64(0),
            },
            "graph_event_node": {
                "start_ns": i64(2500),
                "end_ns": i64(2500),
                "device_id": i64(0),
                "context_id": i64(1),
                "stream_id": i64(7),
                "correlation_id": i64(11),
                "graph_id": i64(1),
                "graph_node_id": i64(EN),
                "annotation": np.array([None], dtype=object),
            },
        }
        # The event-record node records cudaEvent 0xABC (from graph topology); the EventRecord
        # span is tagged with it so, together with the arrow, the awaited event is visible.
        window = {
            "columns": columns,
            "graph_deps": {EN: [KA]},
            "graph_event_record_events": {EN: 0xABC},
        }
        _, events = _trace_window_entries(window, base_ns=0)
        en = [e for e in events if e.get("cat") == "graph_event_node"]
        self.assertEqual(len(en), 1)
        self.assertEqual(en[0]["name"], "EventRecord")
        self.assertEqual(en[0]["pid"], 0)  # device lane
        self.assertEqual(en[0]["args"]["stream"], 7)
        self.assertEqual(en[0]["args"]["graph node id"], 102)
        self.assertEqual(en[0]["args"]["cuda event"], hex(0xABC))
        # A dependency arrow terminates ON the event node: some flow-finish endpoint lands at
        # the event node's start (kernel -> event_node). _FLOW_CATEGORY is shared by the
        # CPU-launch and graph-dep flows, so match on the event node's timestamp.
        finish_ts = {
            e["ts"]
            for e in events
            if e.get("cat") == _FLOW_CATEGORY and e.get("ph") == "f"
        }
        self.assertIn(2500 / 1000.0, finish_ts)

    def test_window_graph_deps_collapses_event_nodes(self):
        # A dependency arrow must span a kernel -> event_record -> wait_event -> kernel chain
        # (event/wait nodes never render as spans, so they can't be arrow endpoints). The window
        # dep resolver collapses those non-present nodes to the nearest rendered ancestor.
        import numpy as np

        from torch.profiler._cuspy.observers.profiler import (
            _nearest_present_preds,
            _window_graph_deps,
        )

        # kernelA -> event_record -> wait_event -> kernelB
        KA, E, W, KB = 10, 11, 12, 13
        # node -> predecessors, as the _graph_deps recorder stores them
        raw = {E: [KA], W: [E], KB: [W]}
        resolver = raw.get

        # Direct: KB's predecessor collapses through W and E to the rendered kernel KA.
        self.assertEqual(_nearest_present_preds(resolver, KB, {KA, KB}), [KA])
        # A root kernel has no present predecessors.
        self.assertEqual(_nearest_present_preds(resolver, KA, {KA, KB}), [])

        # Through the window API: only kernels KA/KB are present (rendered); the arrow survives.
        columns = {"kernel": {"graph_node_id": np.array([KA, KB], dtype=np.int64)}}
        self.assertEqual(_window_graph_deps(resolver, columns), {KB: [KA]})

        # Backward compat: a plain kernel->kernel edge (no event nodes) is unchanged.
        self.assertEqual(
            _window_graph_deps(
                {KB: [KA]}.get,
                {"kernel": {"graph_node_id": np.array([KA, KB], dtype=np.int64)}},
            ),
            {KB: [KA]},
        )

        # Fan-in: KB depends on two chains, each through an event node, to two kernels.
        KA2 = 20
        raw2 = {E: [KA], 21: [KA2], KB: [E, 21]}  # 21 is a second event_record
        self.assertEqual(
            sorted(_nearest_present_preds(raw2.get, KB, {KA, KA2, KB})), [KA, KA2]
        )

    def test_metadata_blob_rendered_into_trace_args(self):
        # The comms descriptor blob attached as the "metadata" column is spread into the
        # chrome-trace kernel args (so func/count/... show up), the same way a dict
        # annotation is. Drives the columnar merge directly (no CUDA).
        import numpy as np

        from torch.profiler._cuspy.trace import _trace_window_entries

        def col(v):
            return np.array([v], dtype=np.int64)

        blob = json.dumps({"func": "AllReduce", "count": 4096})
        columns = {
            "kernel": {
                "start_ns": col(1000),
                "end_ns": col(2000),
                "device_id": col(0),
                "context_id": col(1),
                "stream_id": col(7),
                "correlation_id": col(5),
                "graph_id": col(0),
                "graph_node_id": col(0),
                "name": np.array(["ncclDevKernel"], dtype=object),
                "annotation": np.array([None], dtype=object),
                "grid_x": col(1),
                "grid_y": col(1),
                "grid_z": col(1),
                "block_x": col(1),
                "block_y": col(1),
                "block_z": col(1),
                "registers_per_thread": col(0),
                "static_shared_memory": col(0),
                "dynamic_shared_memory": col(0),
                "priority": col(0),
                "queued": col(0),
                "channel": col(0),
                "channel_type": col(0),
                "metadata": np.array([blob], dtype=object),
            }
        }
        _, events = _trace_window_entries({"columns": columns}, base_ns=0)
        kernels = [e for e in events if e.get("cat") == "kernel"]
        self.assertEqual(len(kernels), 1)
        args = kernels[0]["args"]
        self.assertEqual(args["func"], "AllReduce")
        self.assertEqual(args["count"], 4096)

    def test_graph_host_node_rendered_in_trace(self):
        # A CUPTI GRAPH_HOST_NODE record (a CPU callback run as a CUDA-graph node) renders as a
        # "HostNode" span under cat "graph_host_node" on the waiting stream's lane, with its
        # graph id / node id and dict annotation patched on like the other graphed ops. When a
        # host_fn name/address is resolved (recorded at graph instantiate), the span is named
        # "HostNode: <fn>" and both surface in args. Drives the columnar merge directly (no CUDA).
        import numpy as np

        from torch.profiler._cuspy.trace import _trace_window_entries

        def col(v):
            return np.array([v], dtype=np.int64)

        columns = {
            "graph_host_node": {
                "start_ns": col(1000),
                "end_ns": col(2000),
                "device_id": col(0),
                "context_id": col(1),
                "stream_id": col(7),
                "correlation_id": col(9),
                "graph_id": col(1),
                # graph id packed into the upper 32 bits; only the lower node id is surfaced
                "graph_node_id": col((1 << 32) | 202),
                "annotation": np.array([{"ann_id": "host"}], dtype=object),
                "process_id": col(4321),
                "thread_id": col(8765),
                "host_fn": np.array(["free"], dtype=object),
                "host_fn_addr": col(0x7FABCD),
            }
        }
        _, events = _trace_window_entries({"columns": columns}, base_ns=0)
        host = [e for e in events if e.get("cat") == "graph_host_node"]
        self.assertEqual(len(host), 1)
        ev = host[0]
        self.assertEqual(ev["name"], "HostNode: free")
        self.assertEqual(ev["pid"], 0)  # rendered on the device lane
        args = ev["args"]
        self.assertEqual(args["stream"], 7)
        self.assertEqual(args["host process"], 4321)
        self.assertEqual(args["host thread"], 8765)
        self.assertEqual(args["graph id"], 1)
        self.assertEqual(args["graph node id"], 202)
        self.assertEqual(args["ann_id"], "host")  # dict annotation spread into args
        self.assertEqual(args["host fn"], "free")
        self.assertEqual(args["host fn addr"], hex(0x7FABCD))

    def test_graph_kernel_reassigned_to_logical_lane(self):
        # A graphed kernel the lane resolver maps to a logical lane is placed on that lane
        # (tid + args["stream"]), its real CUDA stream is preserved as original_stream, the
        # lane is named by the resolver, and its ac2g flow arrow follows -- all in the single
        # merge pass, so no read-trace/reassign/rewrite round trip is needed. A kernel the
        # resolver leaves on its CUDA stream is untouched (no original_stream) and its lane
        # keeps the default "stream N" name. Reassignment is driven by the logical_lane /
        # lane_name columns the observer fills from the lane resolver (supplied here
        # directly). No CUDA.
        import numpy as np

        from torch.profiler._cuspy.trace import _trace_window_entries

        def i64(*vals):
            return np.array(vals, dtype=np.int64)

        columns = {
            "kernel": {
                "start_ns": i64(1000, 3000),
                "end_ns": i64(2000, 4000),
                "device_id": i64(0, 0),
                "context_id": i64(1, 1),
                "stream_id": i64(7, 7),  # both replayed on the capture stream
                "correlation_id": i64(11, 12),
                "graph_id": i64(1, 1),
                # graph id packed into the upper 32 bits; only the lower node id is kept
                "graph_node_id": i64((1 << 32) | 101, (1 << 32) | 102),
                "name": np.array(["graphKernelA", "graphKernelB"], dtype=object),
                "annotation": np.array(
                    [{"ann_id": "a"}, {"ann_id": "b"}], dtype=object
                ),
                # resolver output: A -> lane 8 named "side comms"; B -> its own stream 7 (no move)
                "logical_lane": i64(8, 7),
                "lane_name": np.array(["side comms", None], dtype=object),
                "grid_x": i64(1, 1),
                "grid_y": i64(1, 1),
                "grid_z": i64(1, 1),
                "block_x": i64(1, 1),
                "block_y": i64(1, 1),
                "block_z": i64(1, 1),
                "registers_per_thread": i64(0, 0),
                "static_shared_memory": i64(0, 0),
                "dynamic_shared_memory": i64(0, 0),
                "priority": i64(0, 0),
                "queued": i64(0, 0),
                "channel": i64(0, 0),
                "channel_type": i64(0, 0),
            }
        }
        metadata, events = _trace_window_entries({"columns": columns}, base_ns=0)
        kernels = {e["name"]: e for e in events if e.get("cat") == "kernel"}

        # resolved to a logical lane: moved onto lane 8, real CUDA stream preserved
        a = kernels["graphKernelA"]
        self.assertEqual(a["tid"], 8)
        self.assertEqual(a["args"]["stream"], 8)
        self.assertEqual(a["args"]["original_stream"], 7)
        self.assertEqual(a["args"]["ann_id"], "a")
        self.assertEqual(a["args"]["graph node id"], 101)

        # resolver left it on its CUDA stream lane: untouched, no original_stream
        b = kernels["graphKernelB"]
        self.assertEqual(b["tid"], 7)
        self.assertEqual(b["args"]["stream"], 7)
        self.assertNotIn("original_stream", b["args"])

        # the ac2g flow arrow for the reassigned kernel follows it to lane 8
        flow_by_id = {
            e["id"]: e for e in events if e.get("cat") == "ac2g" and e.get("ph") == "f"
        }
        self.assertEqual(flow_by_id[11]["tid"], 8)
        self.assertEqual(flow_by_id[12]["tid"], 7)

        # the reassigned lane is named by the resolver; the default lane keeps "stream N"
        names = {
            (e["pid"], e["tid"]): e["args"]["name"]
            for e in metadata
            if e.get("ph") == "M" and e.get("name") == "thread_name"
        }
        self.assertEqual(names[(0, 8)], "side comms")
        self.assertEqual(names[(0, 7)].strip(), "stream 7")

    def test_resolve_lane_columns_offsets_and_is_stable(self):
        # Lanes are assigned into the reserved range by a CONSTANT offset -- not "next free id
        # in this window" -- so one logical lane keeps one id whatever streams happen to be
        # live, which is what lets a lane be compared across traces of a job. Covers a lane
        # colliding with a live stream, one colliding with nothing, and a negative ordinal
        # (which the chrome path would otherwise abs()-fold and pftrace would not).
        import numpy as np

        from torch.profiler._cuspy.observers.profiler import (
            _resolve_lane_columns,
            LOGICAL_LANE_BASE,
        )

        def i64(*vals):
            return np.array(vals, dtype=np.int64)

        # node 101 -> lane 9, which stream 9's eager kernel already owns; node 202 -> lane 50,
        # which nothing owns; node 303 -> a negative ordinal; plus an eager row.
        resolver = {101: (9, "a"), 202: (50, "b"), 303: (-5, "c")}.get
        frame = {
            "graph_node_id": i64(101, 202, 303, 0),
            "stream_id": i64(7, 40, 7, 9),
        }
        logical, names = _resolve_lane_columns(resolver, frame)
        b = LOGICAL_LANE_BASE
        self.assertEqual(logical.tolist(), [b + 9, b + 50, b - 5, 9])
        self.assertEqual(names.tolist(), ["a", "b", "c", None])

        # same resolver, wildly different stream occupancy -> same ids
        for streams in ([7, 7, 7, 8], [26674, 1, 2, 3]):
            other = dict(frame, stream_id=i64(*streams))
            self.assertEqual(
                _resolve_lane_columns(resolver, other)[0].tolist()[:3],
                [b + 9, b + 50, b - 5],
                msg=f"{streams}",
            )

        # an ordinal already in the reserved range is left alone, so the offset never stacks
        again, _n = _resolve_lane_columns({101: (b + 9, "a")}.get, frame)
        self.assertEqual(again.tolist()[0], b + 9)

    def test_pftrace_lane_names_are_per_device(self):
        # A lane is (gpu, stream), so the pftrace stream-lane names are interned on that pair,
        # not on the bare stream id: one device's resolver name must not relabel another device's
        # identically-numbered lane. Two collisions in one window -- dev 0's REAL stream 8 vs
        # dev 1's lane 8 named "DP", and lane 9 named differently on each device. Lanes arrive
        # in the reserved range, as _resolve_lane_columns assigns them. No CUDA.
        import numpy as np

        from torch.profiler._cuspy.observers.profiler import LOGICAL_LANE_BASE
        from torch.profiler._cuspy.trace import (
            _assign_render_event_ids,
            _build_render_stages,
            _STREAM_IID_BASE,
        )

        def i64(*vals):
            return np.array(vals, dtype=np.int64)

        b = LOGICAL_LANE_BASE
        columns = {
            "kernel": {
                "start_ns": i64(1000, 3000, 5000, 7000),
                "end_ns": i64(2000, 4000, 6000, 8000),
                "device_id": i64(0, 1, 0, 1),
                "stream_id": i64(8, 7, 7, 7),  # dev 0's eager row is on real stream 8
                "graph_node_id": i64(0, 102, 103, 104),
                "logical_lane": i64(8, b + 8, b + 9, b + 9),
                "lane_name": np.array([None, "DP", "TP", "PP"], dtype=object),
                "name": np.array(["eagerOnEight", "k1", "k2", "k3"], dtype=object),
            },
        }

        event_id, _corr, wait_off, wait_ids = _assign_render_event_ids(columns, {})
        specs, *_ = _build_render_stages(
            columns, 1, {}, [], event_id, (wait_off, wait_ids)
        )
        lane_names = [name for iid, name, _cat in specs if iid >= _STREAM_IID_BASE]
        # One lane per (device, lane id), ordered by that pair; dev 1's stream 7 is absent
        # because both of its ops moved off it. Interning on the bare stream id would collapse
        # this to 2 lanes, labelling dev 0's real stream 8 "DP" and its lane 9 "PP".
        self.assertEqual(
            lane_names,
            [
                "[000008] stream 8",
                f"[{b + 9}] TP",
                f"[{b + 8}] DP",
                f"[{b + 9}] PP",
            ],
        )

    def test_merge_renders_reserved_range_lane(self):
        # End to end through the merge entry point, on a window shaped as the observer hands it
        # over (lanes already in the reserved range): the graphed kernel gets its own lane, named
        # by the resolver, and the stream whose id its ordinal shadows keeps its work and its
        # name. No CUDA.
        import tempfile

        import numpy as np

        from torch.profiler._cuspy.observers.profiler import LOGICAL_LANE_BASE
        from torch.profiler._cuspy.trace import merge_trace_window_into_chrome_trace

        def i64(*vals):
            return np.array(vals, dtype=np.int64)

        columns = {
            "kernel": {
                "start_ns": i64(1000, 3000, 5000),
                "end_ns": i64(2000, 4000, 6000),
                "device_id": i64(0, 0, 0),
                "context_id": i64(1, 1, 1),
                # graphed replayed on stream 7 -> resolver ordinal 9, whose bare value
                # eagerOnNine's stream already owns
                "stream_id": i64(7, 7, 9),
                "correlation_id": i64(11, 12, 13),
                "graph_id": i64(0, 1, 0),
                "graph_node_id": i64(0, 102, 0),
                "logical_lane": i64(7, LOGICAL_LANE_BASE + 9, 9),
                "lane_name": np.array([None, "side comms", None], dtype=object),
                "name": np.array(
                    ["eagerKernel", "graphKernel", "eagerOnNine"], dtype=object
                ),
                "annotation": np.array([None, None, None], dtype=object),
                "grid_x": i64(1, 1, 1),
                "grid_y": i64(1, 1, 1),
                "grid_z": i64(1, 1, 1),
                "block_x": i64(32, 32, 32),
                "block_y": i64(1, 1, 1),
                "block_z": i64(1, 1, 1),
                "registers_per_thread": i64(0, 0, 0),
                "static_shared_memory": i64(0, 0, 0),
                "dynamic_shared_memory": i64(0, 0, 0),
                "priority": i64(0, 0, 0),
                "queued": i64(0, 0, 0),
                "channel": i64(0, 0, 0),
                "channel_type": i64(0, 0, 0),
            },
        }
        window = {"columns": columns, "user_annotations": {}}

        with tempfile.TemporaryDirectory() as d:
            cpu_path = os.path.join(d, "cpu.json")
            with open(cpu_path, "wb") as f:
                f.write(
                    json.dumps({"baseTimeNanoseconds": 0, "traceEvents": []}).encode()
                )
            out_path = os.path.join(d, "out.json")
            merge_trace_window_into_chrome_trace(cpu_path, out_path, window)
            with open(out_path, "rb") as f:
                out = json.loads(f.read())

        kernels = {e["name"]: e for e in out["traceEvents"] if e.get("cat") == "kernel"}
        graphed = kernels["graphKernel"]
        lane = LOGICAL_LANE_BASE + 9
        self.assertEqual(graphed["tid"], lane)
        self.assertEqual(graphed["args"]["stream"], lane)
        self.assertEqual(graphed["args"]["original_stream"], 7)
        self.assertEqual(kernels["eagerKernel"]["tid"], 7)
        self.assertEqual(kernels["eagerOnNine"]["tid"], 9)

        names = {
            (e["pid"], e["tid"]): e["args"]["name"]
            for e in out["traceEvents"]
            if e.get("ph") == "M" and e.get("name") == "thread_name"
        }
        self.assertEqual(names[(0, lane)], "side comms")
        self.assertEqual(names[(0, 9)].strip(), "stream 9")

    def test_gpu_user_annotation_stays_on_capture_stream(self):
        # A GPU-side user annotation stays on its kernels' real capture stream, never a lane the
        # resolver reassigned kernels onto. But when a capture stream has no work left to
        # show (all its ops moved to a logical lane), the span would be orphaned on an empty
        # lane, so it is dropped instead. A stream that still has non-reassigned work keeps
        # its annotation. No CUDA.
        import numpy as np

        from torch.profiler._cuspy.trace import _gpu_user_annotation_events

        def i64(*vals):
            return np.array(vals, dtype=np.int64)

        columns = {
            "external_correlation": {
                "correlation_id": i64(11, 12, 13, 14),
                "user_external_id": i64(555, 666, 777, 999),
            },
            "kernel": {
                "correlation_id": i64(11, 12, 13, 14),
                "device_id": i64(0, 0, 0, 0),
                "stream_id": i64(7, 9, 5, 5),
                "start_ns": i64(1000, 3000, 5000, 5500),
                "end_ns": i64(2000, 4000, 6000, 6500),
                # k11 graphed -> lane 8 (orphans stream 7); k12 eager on 9; k13 graphed -> lane
                # 6 but k14 is eager on the same stream 5, so stream 5 still shows work.
                "graph_node_id": i64(101, 0, 103, 0),
                "logical_lane": i64(8, 9, 6, 5),
            },
        }
        trace_window = {
            "columns": columns,
            "user_annotations": {
                555: "all_reduce",
                666: "matmul",
                777: "reduce_scatter",
            },
        }
        events = _gpu_user_annotation_events(trace_window, base_ns=0)
        by_name = {e["name"]: e for e in events}

        # graphed op moved off stream 7 and nothing else renders there -> annotation dropped
        self.assertNotIn("all_reduce", by_name)
        # eager: stays on the kernel's capture stream
        self.assertEqual(by_name["matmul"]["cat"], "gpu_user_annotation")
        self.assertEqual(by_name["matmul"]["tid"], 9)
        # stream 5 still has non-reassigned work (k14), so its annotation is kept there
        self.assertEqual(by_name["reduce_scatter"]["tid"], 5)

    def test_graph_dependency_flows_json(self):
        # CUDA-graph node->node dependency arrows in the JSON export: one flow per edge from the
        # predecessor's end to the successor's start, resolved within the same replay
        # (correlation_id) so arrows never cross replays, on the ops' display lanes. No CUDA.
        from torch.profiler._cuspy.trace import _graph_dependency_flow_events

        # replay 100: node 11 on lane 7 [1000,2000]; node 12 on lane 8 [3000,4000], 12 -> 11.
        # replay 200 repeats the same nodes and stays self-contained.
        node_rows = [
            (100, 11, 0, 7, 1000, 2000),
            (100, 12, 0, 8, 3000, 4000),
            (200, 11, 0, 7, 5000, 6000),
            (200, 12, 0, 8, 7000, 8000),
        ]
        events = _graph_dependency_flow_events(node_rows, {12: [11]}, base_ns=0)
        starts = [e for e in events if e["ph"] == "s"]
        fins = [e for e in events if e["ph"] == "f"]
        self.assertEqual(len(starts), 2)  # one edge per replay
        self.assertEqual(len(fins), 2)
        s0 = starts[0]
        f0 = next(f for f in fins if f["id"] == s0["id"])
        # arrow leaves the predecessor's end on its lane and lands on the successor's start
        self.assertEqual((s0["tid"], s0["ts"]), (7, 2.0))
        self.assertEqual((f0["tid"], f0["ts"], f0["bp"]), (8, 3.0, "e"))
        self.assertNotEqual(
            starts[0]["id"], starts[1]["id"]
        )  # replays don't share a flow
        # no recorded dependencies -> no flows
        self.assertEqual(_graph_dependency_flow_events(node_rows, {}, base_ns=0), [])

        # Clock skew: predecessor 13 ends at 4400 -- AFTER successor 14 starts at 3500 -- so the
        # flow goes end(4.4) -> start(3.5), i.e. backwards. The JSON export renders that oddly (a
        # known limitation, see the function docstring); the .pftrace export does not.
        skewed = [
            (300, 13, 0, 7, 1000, 4400),
            (300, 14, 0, 8, 3500, 4500),
        ]
        ev = _graph_dependency_flow_events(skewed, {14: [13]}, base_ns=0)
        s = next(e for e in ev if e["ph"] == "s")
        f = next(e for e in ev if e["ph"] == "f")
        self.assertEqual(
            (s["ts"], f["ts"]), (4.4, 3.5)
        )  # end -> start, backwards under skew

    def test_cpu_launch_flow_targets_only_graph_roots(self):
        # With graph node->node arrows drawn (graph_deps present), the CPU-launch -> GPU-op flow
        # links only to root graph nodes; a non-root node gets its incoming edge from the dep
        # arrow, so the cudaGraphLaunch does not fan out to every replayed kernel. Diamond, one
        # replay (shared correlation): A (root) -> B, A -> C, {B, C} -> D. No CUDA.
        import numpy as np

        from torch.profiler._cuspy.trace import _trace_window_entries

        def i64(*v):
            return np.array(v, dtype=np.int64)

        A, B, C, D, corr = 1001, 1002, 1003, 1004, 77
        kernel = {
            "start_ns": i64(1000, 3000, 3000, 5000),  # A, B||C, D
            "end_ns": i64(2000, 4000, 4000, 6000),
            "device_id": i64(0, 0, 0, 0),
            "context_id": i64(1, 1, 1, 1),
            "stream_id": i64(7, 7, 7, 7),
            "correlation_id": i64(corr, corr, corr, corr),
            "graph_id": i64(1, 1, 1, 1),
            "graph_node_id": i64(A, B, C, D),
            "name": np.array(["A", "B", "C", "D"], dtype=object),
            "annotation": np.array([None] * 4, dtype=object),
            "grid_x": i64(1, 1, 1, 1),
            "grid_y": i64(1, 1, 1, 1),
            "grid_z": i64(1, 1, 1, 1),
            "block_x": i64(1, 1, 1, 1),
            "block_y": i64(1, 1, 1, 1),
            "block_z": i64(1, 1, 1, 1),
            "registers_per_thread": i64(0, 0, 0, 0),
            "static_shared_memory": i64(0, 0, 0, 0),
            "dynamic_shared_memory": i64(0, 0, 0, 0),
            "priority": i64(0, 0, 0, 0),
            "queued": i64(0, 0, 0, 0),
            "channel": i64(0, 0, 0, 0),
            "channel_type": i64(0, 0, 0, 0),
        }
        window = {
            "columns": {"kernel": kernel},
            "user_annotations": {},
            "graph_deps": {B: [A], C: [A], D: [B, C]},
        }
        _, events = _trace_window_entries(window, base_ns=0)
        # Launch flow = "f" events keyed by the correlation id; only the root A (ts 1.0us) keeps it.
        launch_ts = [
            e["ts"] for e in events if e.get("ph") == "f" and e.get("id") == corr
        ]
        self.assertEqual(launch_ts, [1.0])
        # The four dep edges are drawn as arrows (1<<40 flow-id base): A->B, A->C, B->D, C->D.
        dep_starts = [
            e for e in events if e.get("ph") == "s" and e.get("id", 0) >= (1 << 40)
        ]
        self.assertEqual(len(dep_starts), 4)
        # Deps OFF: every kernel keeps its launch flow (no suppression).
        window["graph_deps"] = {}
        _, ev_off = _trace_window_entries(window, base_ns=0)
        off = [e for e in ev_off if e.get("ph") == "f" and e.get("id") == corr]
        self.assertEqual(len(off), 4)

    def test_pftrace_render_stages_reassign_lane(self):
        # The pftrace render-stage builder reassigns a graphed kernel onto its logical lane
        # (named by the resolver); a GPU annotation stays on its capture-stream lane (as
        # _window_to_pftrace builds it), not the kernel's reassigned lane. An eager kernel
        # keeps its "stream N" lane. No CUDA.
        import numpy as np

        from torch.profiler._cuspy.trace import (
            _assign_render_event_ids,
            _build_render_stages,
        )

        def i64(*vals):
            return np.array(vals, dtype=np.int64)

        columns = {
            "kernel": {
                "start_ns": i64(1000, 3000),
                "end_ns": i64(2000, 4000),
                "device_id": i64(0, 0),
                "stream_id": i64(7, 9),  # graphed replayed on stream 7; eager on 9
                "graph_node_id": i64(101, 0),
                "logical_lane": i64(8, 9),  # graphed -> lane 8; eager unchanged
                "lane_name": np.array(["side comms", None], dtype=object),
                "name": np.array(["graphKernel", "eagerKernel"], dtype=object),
            },
            # annotation column as _window_to_pftrace builds it: on its capture stream (7).
            "gpu_annotation": {
                "start_ns": i64(900),
                "end_ns": i64(4100),
                "device_id": i64(0),
                "stream_id": i64(7),
                "name": np.array(["all_reduce"], dtype=object),
            },
        }
        event_id, _corr, wait_off, wait_ids = _assign_render_event_ids(columns, {})
        result = _build_render_stages(
            columns, 1, {}, [], event_id, (wait_off, wait_ids)
        )
        self.assertIsNotNone(result)
        specs, _gfx, stage_cols, *_ = result
        name_by_iid = {iid: name for iid, name, _cat in specs}
        # events follow _RENDER_STAGES order: [graphed kernel, eager kernel, annotation]
        # Lane names carry a zero-padded lane-id prefix (for ordering), then the label.
        lanes = [name_by_iid[int(q)] for q in stage_cols[4].tolist()]
        self.assertTrue(
            lanes[0].endswith("side comms")
        )  # graphed kernel moved to named lane
        self.assertNotEqual(
            lanes[2], lanes[0]
        )  # annotation stays off the reassigned lane
        self.assertIn("stream", lanes[2])  # annotation on its capture-stream lane
        self.assertNotEqual(lanes[1], lanes[0])  # eager kernel is elsewhere
        self.assertIn("stream", lanes[1])  # eager kept its default "stream N" lane

    def test_pftrace_graph_event_and_host_nodes_rendered(self):
        # graph_event_node / graph_host_node are render stages too: an event-record node renders
        # as an "EventRecord" stage and a host-callback node as a "HostNode" stage, both threaded
        # through event-id assignment (so they are dependency-arrow endpoints) and the dependency
        # DAG. One replay (shared correlation): kernel A -> event node -> host node. Only the root
        # (A) links to the launch; the arrows carry the rest. The host callback name/address ride
        # the per-row spread blob (they are string/pointer, not numeric extra_data). No CUDA.
        import json as _json

        import numpy as np

        from torch.profiler._cuspy.trace import (
            _assign_render_event_ids,
            _build_render_stages,
        )

        def i64(*vals):
            return np.array(vals, dtype=np.int64)

        gnid_a, gnid_e, gnid_h, corr = 1001, 1002, 1003, 50
        columns = {
            "kernel": {
                "start_ns": i64(1000),
                "end_ns": i64(2000),
                "device_id": i64(0),
                "stream_id": i64(7),
                "correlation_id": i64(corr),
                "graph_node_id": i64(gnid_a),
                "name": np.array(["nodeA"], dtype=object),
            },
            "graph_event_node": {
                "start_ns": i64(2100),
                "end_ns": i64(2100),  # point span
                "device_id": i64(0),
                "stream_id": i64(7),
                "correlation_id": i64(corr),
                "graph_node_id": i64(gnid_e),
            },
            "graph_host_node": {
                "start_ns": i64(2200),
                "end_ns": i64(2300),
                "device_id": i64(0),
                "stream_id": i64(7),
                "correlation_id": i64(corr),
                "graph_node_id": i64(gnid_h),
                "host_fn": np.array(["free"], dtype=object),
                "host_fn_addr": i64(0x1234),
            },
        }
        deps = {
            gnid_e: [gnid_a],
            gnid_h: [gnid_e],
        }  # event waits on A; host waits on event
        event_id, corr_to_eids, wait_off, wait_ids = _assign_render_event_ids(
            columns, deps
        )
        result = _build_render_stages(
            columns, 1, {}, [], event_id, (wait_off, wait_ids)
        )
        self.assertIsNotNone(result)
        specs, _gfx, stage_cols, _extra, _launch, _tables, _panel, meta, *_ = result
        name_by_iid = {iid: name for iid, name, _cat in specs}
        self.assertEqual(name_by_iid[5], "EventRecord")
        self.assertEqual(name_by_iid[6], "HostNode")
        # Rows follow _RENDER_STAGES order: [kernel(1), event node(5), host node(6)].
        self.assertEqual(stage_cols[5].tolist(), [1, 5, 6])
        # Only the root A links to the launch; the event/host nodes are reached via arrows.
        self.assertEqual(corr_to_eids[corr].tolist(), [1])
        # Dependency arrows (event_wait_ids CSR): event node waits on A; host on the event node.
        w_off, w_ids = stage_cols[8]

        def waits(i):
            return w_ids[w_off[i] : w_off[i + 1]].tolist()

        self.assertEqual(waits(0), [])  # kernel A is the root
        self.assertEqual(waits(1), [1])  # event node waits on A (event_id 1)
        self.assertEqual(
            waits(2), [2]
        )  # host node waits on the event node (event_id 2)
        # Host callback name/address ride the per-row spread blob (row 2).
        meta_off, meta_bytes = meta
        blob = bytes(meta_bytes[meta_off[2] : meta_off[3]])
        self.assertEqual(_json.loads(blob)["host fn"], "free")
        self.assertEqual(_json.loads(blob)["host fn addr"], hex(0x1234))
        self.assertEqual(meta_off[1] - meta_off[0], 0)  # kernel row: no spread blob

    def test_pftrace_lane_names_order_by_id(self):
        # Perfetto sorts GPU stream lanes lexicographically by name, so lane names must
        # be prefixed with the zero-padded lane id -> the lane order matches the chrome path's
        # numeric lane-id order. A resolver-named lane must not sort ahead of a lower-id stream
        # lane (regression: "aaa_comm" (lane 50) sorted before "stream 7"). No CUDA.
        import numpy as np

        from torch.profiler._cuspy.trace import (
            _assign_render_event_ids,
            _build_render_stages,
            _STREAM_IID_BASE,
        )

        def i64(*vals):
            return np.array(vals, dtype=np.int64)

        columns = {
            "kernel": {
                "start_ns": i64(1000, 3000),
                "end_ns": i64(2000, 4000),
                "device_id": i64(0, 0),
                "stream_id": i64(7, 40),  # eager on stream 7; graphed replayed on 40
                "graph_node_id": i64(0, 202),
                "logical_lane": i64(7, 50),  # graphed reassigned to lane 50
                # a name that alphabetically sorts before "stream" -- the regression trigger
                "lane_name": np.array([None, "aaa_comm"], dtype=object),
                "name": np.array(["k0", "k1"], dtype=object),
            },
        }
        event_id, _corr, wait_off, wait_ids = _assign_render_event_ids(columns, {})
        specs, *_ = _build_render_stages(
            columns, 1, {}, [], event_id, (wait_off, wait_ids)
        )
        # hw-queue lanes are appended in ascending lane-id order; Perfetto re-sorts by name, so
        # the names sorted lexicographically must equal that ascending-id order.
        lane_names = [name for iid, name, _cat in specs if iid >= _STREAM_IID_BASE]
        self.assertEqual(len(lane_names), 2)
        self.assertEqual(
            sorted(lane_names), lane_names
        )  # lexicographic == lane-id order
        self.assertIn("stream 7", lane_names[0])  # lane 7 first
        self.assertIn("aaa_comm", lane_names[1])  # lane 50 second, despite the name

    def test_pftrace_annotation_column_from_window(self):
        # pftrace builds its GPU annotation render column from the columnar window (kineto emits
        # no gpu_user_annotation in Cuspy mode), on the kernels' capture stream not the
        # reassigned lane. Stream 7 keeps eager work, so the span stays there; one whose stream
        # was fully reassigned is dropped (covered by the annotation commit's test). No CUDA.
        import numpy as np

        from torch.profiler._cuspy.trace import _gpu_annotation_render_column

        def i64(*vals):
            return np.array(vals, dtype=np.int64)

        trace_window = {
            "columns": {
                "external_correlation": {
                    "correlation_id": i64(11, 12),
                    "user_external_id": i64(555, 999),
                },
                "kernel": {
                    "correlation_id": i64(11, 12),
                    "device_id": i64(0, 0),
                    "stream_id": i64(7, 7),  # graphed + eager both on capture stream 7
                    "start_ns": i64(1000, 1200),
                    "end_ns": i64(2000, 2200),
                    "graph_node_id": i64(101, 0),  # first graphed, second eager
                    "logical_lane": i64(
                        8, 7
                    ),  # graphed moved to lane 8; eager stays on 7
                },
            },
            "user_annotations": {555: "all_reduce"},
        }
        col = _gpu_annotation_render_column(trace_window, base_ns=0)
        self.assertIsNotNone(col)
        self.assertEqual(col["name"].tolist(), ["all_reduce"])
        self.assertEqual(col["device_id"].tolist(), [0])
        self.assertEqual(
            col["stream_id"].tolist(), [7]
        )  # on the capture stream, not the reassigned lane
        # no annotations in the window -> no column
        self.assertIsNone(
            _gpu_annotation_render_column(
                {"columns": {}, "user_annotations": {}}, base_ns=0
            )
        )

    def test_chrome_counter_events_from_pm(self):
        # PM counters render as chrome "C" (counter) events in a dedicated per-device
        # "GPU N Counters" process row, separate from the GPU kernel work. No CUDA.
        import numpy as np

        from torch.profiler._cuspy.trace import (
            _build_chrome_counters,
            _build_pm_counters,
            _gpu_counter_process,
            _merge_counters,
            _pm_label,
        )

        # friendly labels for known metrics; unknown metrics fall back to the raw name
        self.assertEqual(
            _pm_label("nvlrx__bytes.avg.pct_of_peak_sustained_elapsed"), "NVLink RX (%)"
        )
        self.assertEqual(
            _pm_label("some__unknown_metric.sum"), "some__unknown_metric.sum"
        )

        name = "sm__cycles_active.avg.pct_of_peak_sustained_elapsed"
        n = 4
        pm = {
            "start_ns": np.arange(1000, 1000 + n * 100, 100, dtype=np.int64),
            "device_id": np.zeros(n, dtype=np.int64),
            name: np.linspace(80.0, 95.0, n),
        }
        # empty active_devices -> no device filtering (keep all samples)
        events = _build_chrome_counters(
            _merge_counters(_build_pm_counters(pm, set())), base_ns=0
        )
        counters = [e for e in events if e["ph"] == "C"]
        self.assertEqual(len(counters), n)  # one metric x n samples
        e = counters[0]
        self.assertEqual(e["pid"], _gpu_counter_process(0))  # "GPU 0 Counters"
        self.assertEqual(
            e["name"], "SM Active (%)"
        )  # friendly label for sm__cycles_active
        self.assertEqual(e["ts"], 1.0)  # (1000 - base_ns) / 1000
        self.assertEqual(e["args"], {"": 80.0})
        # counters go on a dedicated string-pid process row so Perfetto renders them as a
        # separate "GPU N Counters" group, not under the device's kernel process
        self.assertTrue(
            any(
                m["ph"] == "M"
                and m["name"] == "process_sort_index"
                and m["pid"] == _gpu_counter_process(0)
                for m in events
            )
        )

    def test_chrome_counter_events(self):
        # GPU counters render as chrome "C" (counter) events in a dedicated per-device
        # "GPU N Counters" process row, separate from the GPU kernel work. No CUDA.
        import numpy as np

        from torch.profiler._cuspy.trace import (
            _build_chrome_counters,
            _gpu_counter_process,
            _merge_counters,
        )

        name = "Power (W)"
        n = 4
        part = (
            [(1, name)],
            np.zeros(n, dtype=np.int32),  # device (gpu) id
            np.arange(1000, 1000 + n * 100, 100, dtype=np.int64),  # start_ns
            np.ones(n, dtype=np.int32),  # counter_id per sample
            np.linspace(80.0, 95.0, n),  # values
        )
        events = _build_chrome_counters(_merge_counters(part), base_ns=0)
        counters = [e for e in events if e["ph"] == "C"]
        self.assertEqual(len(counters), n)
        e = counters[0]
        self.assertEqual(e["pid"], _gpu_counter_process(0))  # "GPU 0 Counters"
        self.assertEqual(e["name"], name)
        self.assertEqual(e["ts"], 1.0)  # (1000 - base_ns) / 1000
        self.assertEqual(e["args"], {"": 80.0})

    def test_metadata_store_explicit_id(self):
        # put_external(blob, external_id): an explicit non-zero id targets a specific
        # collective rather than the current pushed one -- the seam for a backend to
        # attach metadata outside the push window. external_id 0 (default) still keys
        # by the current id, and the two paths merge. Pure host-side.
        m = torch._C._profiler._cuspy
        m.drain_decoded()  # clear any residue
        try:
            m.metadata_put_external(json.dumps({"backend": "x"}), 77)  # explicit id
        except TypeError:
            self.skipTest("metadata_put_external(blob, external_id) not built yet")
        # Default (0) path keys by the current pushed id and merges with the above.
        m.note_external_push(77)
        m.metadata_put_external(json.dumps({"extra": 1}))
        m.note_external_pop()
        _, ext_meta = m.drain_decoded()
        self.assertEqual(set(ext_meta), {77})
        self.assertEqual(json.loads(ext_meta[77]), {"backend": "x", "extra": 1})

    def test_pftrace_chrome_gpu_slice_parity(self):
        # The .pftrace and chrome-JSON exports are slice-for-slice equivalent for the GPU
        # ops both formats represent (kernels, memcpy, memset, and the GPU-side user
        # annotation). Run the single merge entry point over one synthetic window down both
        # branches and assert the GPU slices agree as a multiset of
        # (name, device, lane, ts_ns, dur_ns): chrome builds event dicts, pftrace builds the
        # native GPU render stages. The pftrace side is compared WITHOUT running (or building)
        # the native encoder: encode_pftrace is stubbed to capture its args, so this stays
        # pure host-side / CI-safe. Legitimate format differences excluded from the compare:
        # chrome also emits CPU ops, ac2g flow (f/s) and metadata (M) events, which the
        # render-stage view represents differently; timestamps are normalized (chrome ts/dur
        # are microsecond floats, render is nanosecond ints -- ns == round(us * 1000)). No CUDA.
        import tempfile

        import numpy as np
        from cupti.cupti import (  # pyrefly: ignore[missing-import]
            Runtime_api_trace_cbid,
        )

        from torch.profiler._cuspy.trace import (
            _runtime_cbid_name,
            merge_trace_window_into_chrome_trace,
        )

        def i64(*vals):
            return np.array(vals, dtype=np.int64)

        # base_ns 0 so chrome ts/dur (us) map to render ns by *1000 with no base offset.
        base_ns = 0
        # cbid of cudaLaunchKernel (the eager-launch runtime API), for the launch records
        # that produce the CPU-launch -> GPU-op arrows down both export paths.
        launch_cbid = next(
            e.value
            for e in Runtime_api_trace_cbid
            if _runtime_cbid_name(e.value) == "cudaLaunchKernel"
        )
        columns = {
            # eager kernel on stream 7; graphed kernel replayed on stream 7 but reassigned
            # by the resolver to logical lane 8 (named "side comms").
            "kernel": {
                "start_ns": i64(1000, 3000),
                "end_ns": i64(2000, 4000),
                "device_id": i64(0, 0),
                "context_id": i64(1, 1),
                "stream_id": i64(7, 7),
                "correlation_id": i64(11, 12),
                "graph_id": i64(0, 1),
                "graph_node_id": i64(0, 102),
                "name": np.array(["eagerKernel", "graphKernel"], dtype=object),
                "annotation": np.array([None, None], dtype=object),
                "logical_lane": i64(7, 8),
                "lane_name": np.array([None, "side comms"], dtype=object),
                "grid_x": i64(1, 1),
                "grid_y": i64(1, 1),
                "grid_z": i64(1, 1),
                "block_x": i64(32, 32),
                "block_y": i64(1, 1),
                "block_z": i64(1, 1),
                "registers_per_thread": i64(0, 0),
                "static_shared_memory": i64(0, 0),
                "dynamic_shared_memory": i64(0, 0),
                "priority": i64(0, 0),
                "queued": i64(0, 0),
                "channel": i64(0, 0),
                "channel_type": i64(0, 0),
            },
            # memcpy + memset on stream 9, non-overlapping.
            "gpu_memcpy": {
                "start_ns": i64(5000),
                "end_ns": i64(6000),
                "device_id": i64(0),
                "context_id": i64(1),
                "stream_id": i64(9),
                "correlation_id": i64(21),
                "graph_id": i64(0),
                "graph_node_id": i64(0),
                "annotation": np.array([None], dtype=object),
                "bytes": i64(4096),
                "copy_kind": i64(1),
                "src_kind": i64(1),
                "dst_kind": i64(3),
                "flags": i64(0),
                "channel": i64(0),
                "channel_type": i64(0),
            },
            "gpu_memset": {
                "start_ns": i64(7000),
                "end_ns": i64(8000),
                "device_id": i64(0),
                "context_id": i64(1),
                "stream_id": i64(9),
                "correlation_id": i64(22),
                "graph_id": i64(0),
                "graph_node_id": i64(0),
                "annotation": np.array([None], dtype=object),
                "bytes": i64(256),
                "value": i64(0),
                "memory_kind": i64(3),
                "flags": i64(0),
                "channel": i64(0),
                "channel_type": i64(0),
            },
            # eager cudaLaunchKernel records on two distinct CPU threads, correlated to the
            # two kernels (11 -> eager, 12 -> graphed) -> the ac2g / gpu_correlation arrows.
            "cuda_runtime": {
                "start_ns": i64(500, 2500),
                "end_ns": i64(600, 2600),
                "cbid": i64(launch_cbid, launch_cbid),
                "process_id": i64(1000, 1000),
                "thread_id": i64(1, 2),
                "correlation_id": i64(11, 12),
            },
            # only corr 12 (the graphed kernel) maps to a named region -> one GPU annotation.
            "external_correlation": {
                "correlation_id": i64(11, 12),
                "external_id": i64(777, 555),
                "user_external_id": i64(777, 555),
            },
        }
        window = {"columns": columns, "user_annotations": {555: "all_reduce"}}
        gpu_cats = {"kernel", "gpu_memcpy", "gpu_memset", "gpu_user_annotation"}

        with tempfile.TemporaryDirectory() as d:
            cpu_path = os.path.join(d, "cpu.json")
            cpu = {"baseTimeNanoseconds": base_ns, "traceEvents": []}
            with open(cpu_path, "wb") as f:
                f.write(json.dumps(cpu).encode())

            # chrome side: real merge, collect the GPU X events as (name, dev, lane, ts, dur)ns.
            merge_trace_window_into_chrome_trace(
                cpu_path, os.path.join(d, "out.json"), window
            )
            with open(os.path.join(d, "out.json"), "rb") as f:
                chrome = json.loads(f.read())
            chrome_slices = [
                (
                    e["name"],
                    int(e["pid"]),
                    int(e["tid"]),
                    round(float(e["ts"]) * 1000),
                    round(float(e["dur"]) * 1000),
                )
                for e in chrome["traceEvents"]
                if e.get("ph") == "X" and e.get("cat") in gpu_cats
            ]

            # pftrace side: stub encode_pftrace to capture (name_table, render) and skip the
            # native encode, then reconstruct the same GPU slices from the render stages.
            captured: dict = {}

            def _capture(
                base_ns,
                tracks,
                name_table,
                cat_table,
                group_tuples,
                render,
                counters,
                compression,
                metadata,
            ):
                captured["tracks"] = tracks
                captured["name_table"] = name_table
                captured["cat_table"] = cat_table
                captured["group_tuples"] = group_tuples
                captured["render"] = render
                return b""

            m = torch._C._profiler._cuspy
            with patch.object(m, "encode_pftrace", _capture, create=True):
                merge_trace_window_into_chrome_trace(
                    cpu_path, os.path.join(d, "out.pftrace"), window
                )

            name_table = captured["name_table"]
            specs, _gfx, stage_cols, *_ = captured["render"]
            ts, dur, event_id, gpu, stream_iid, stage, _context, name_iid, _wait = (
                stage_cols
            )
            # specs maps every iid -> name: the stage iids (Kernel/Memcpy/Memset/Annotation)
            # and the stream-lane iids (labeled "[<padded lane id>] <label>").
            name_by_iid = {int(iid): name for iid, name, _cat in specs}
            render_slices = []
            render_lane_names = {}  # (device, lane_id) -> lane label, id prefix stripped
            render_op_lane = {}  # correlation (render event_id) -> (device, lane_id)
            for i in range(len(ts)):
                niid = int(name_iid[i])
                # Named events use the global table; memsets fall back to the stage name.
                name = name_table[niid - 1] if niid else name_by_iid[int(stage[i])]
                label = name_by_iid[int(stream_iid[i])]
                lane_id = int(label[1 : label.index("]")])
                render_lane_names[(int(gpu[i]), lane_id)] = label[
                    label.index("]") + 1 :
                ].strip()
                eid = int(event_id[i])
                if eid:
                    render_op_lane[eid] = (int(gpu[i]), lane_id)
                # render ts is absolute ns; chrome ts was (start - base) / 1000 us.
                render_slices.append(
                    (name, int(gpu[i]), lane_id, int(ts[i]) - base_ns, int(dur[i]))
                )

            # tracks -> (pid, tid) for the CPU launch (thread) tracks: the arrow's source.
            track_pid_tid = {
                t[0]: (int(t[3]), int(t[4])) for t in captured["tracks"] if not t[2]
            }
            # A launch group carries a per-slice gpu_corr CSR (offsets, event_ids) listing the
            # render-stage event_ids it launched (an eager launch -> its one kernel). Build the
            # set of (CPU (pid, tid) source -> (device, lane) target) arrows off those groups,
            # mapping each event_id to its render stage's lane via render_op_lane.
            pftrace_arrows = set()
            for g in captured["group_tuples"]:
                uu, gpu_corr = g[2], g[9]
                if gpu_corr is None:
                    continue
                offsets = np.asarray(gpu_corr[0]).tolist()
                ids = np.asarray(gpu_corr[1]).tolist()
                for slc, u in enumerate(np.asarray(uu).tolist()):
                    for j in range(offsets[slc], offsets[slc + 1]):
                        eid = int(ids[j])
                        pftrace_arrows.add((track_pid_tid[int(u)], render_op_lane[eid]))

        # 2 kernels + memcpy + memset + 1 GPU annotation, identical down both export paths.
        self.assertEqual(len(chrome_slices), 5)
        self.assertEqual(sorted(chrome_slices), sorted(render_slices))

        # Lane-name parity: chrome carries the lane name in thread_name metadata; pftrace in
        # the hw-queue spec label ("[<id>] <name>"). Every lane with GPU slices must agree
        # after stripping pftrace's id prefix and chrome's trailing space -- so the reassigned
        # lane 8 is "side comms" and the default lanes are "stream N" in both.
        gpu_lanes = {(dev, lane) for _n, dev, lane, _t, _d in render_slices}
        chrome_lane_names = {
            (int(e["pid"]), int(e["tid"])): str(e["args"]["name"]).strip()
            for e in chrome["traceEvents"]
            if e.get("ph") == "M" and e.get("name") == "thread_name"
        }
        self.assertEqual(
            {k: chrome_lane_names[k] for k in gpu_lanes},
            {k: render_lane_names[k] for k in gpu_lanes},
        )

        # Arrow (flow) parity: the CPU-launch -> GPU-op link, both endpoints. Chrome emits
        # ac2g flow events -- ph s on the launching CPU thread (source), ph f on the GPU op's
        # lane (target), keyed by id == correlation. pftrace carries the same link as
        # gpu_correlation: the launch track_event's gpu_corr == correlation (source track ->
        # CPU pid/tid) and the GPU render stage's event_id == correlation (target lane).
        # Compare, per correlation, ((cpu_pid, cpu_tid), (gpu_device, gpu_lane)) across formats
        # -- this confirms the arrow connects the same CPU op to the same GPU op in both.
        flow_src = {
            int(e["id"]): (int(e["pid"]), int(e["tid"]))
            for e in chrome["traceEvents"]
            if e.get("cat") == "ac2g" and e.get("ph") == "s"
        }
        flow_tgt = {
            int(e["id"]): (int(e["pid"]), int(e["tid"]))
            for e in chrome["traceEvents"]
            if e.get("cat") == "ac2g" and e.get("ph") == "f"
        }
        chrome_arrows = {
            c: (flow_src[c], flow_tgt[c]) for c in flow_src if c in flow_tgt
        }
        # both launches (corr 11 -> lane 7, 12 -> lane 8) link; not the un-launched memcpy/memset.
        self.assertEqual(set(chrome_arrows), {11, 12})
        self.assertEqual(set(chrome_arrows.values()), pftrace_arrows)

    def test_pftrace_chrome_lane_order_parity(self):
        # The GPU lane DISPLAY ORDER matches across formats -- both order by numeric lane id.
        # Chrome orders lanes by tid (numeric); pftrace names its stream lanes
        # "[<zero-padded id>] <label>" so that Perfetto's lexicographic sort of those labels
        # reproduces the numeric id order. Assert the id sequences agree and are strictly
        # ascending. The window mixes a low-id "stream" lane (7), a higher-id resolver-named
        # lane (ordinal 17, "side comms" -- rendered in the reserved range as 100017), and a mid
        # "stream" lane (9): the named high-id lane must NOT sort ahead of the low-id stream lane
        # (the regression the id prefix fixes), and the differing digit counts lock the
        # zero-padding -- without it "[100017]" would sort before "[7]". No CUDA.
        import tempfile

        import numpy as np

        from torch.profiler._cuspy.observers.profiler import LOGICAL_LANE_BASE
        from torch.profiler._cuspy.trace import (
            _STREAM_IID_BASE,
            merge_trace_window_into_chrome_trace,
        )

        def i64(*vals):
            return np.array(vals, dtype=np.int64)

        columns = {
            "kernel": {
                "start_ns": i64(1000, 3000, 5000),
                "end_ns": i64(2000, 4000, 6000),
                "device_id": i64(0, 0, 0),
                "context_id": i64(1, 1, 1),
                "stream_id": i64(7, 7, 9),  # graphed k1 replayed on stream 7
                "correlation_id": i64(11, 12, 13),
                "graph_id": i64(0, 1, 0),
                "graph_node_id": i64(0, 202, 0),
                "name": np.array(["k0", "k1", "k2"], dtype=object),
                "annotation": np.array([None, None, None], dtype=object),
                # k1 reassigned to resolver ordinal 17, i.e. the reserved-range id the
                # observer assigns for it
                "logical_lane": i64(7, LOGICAL_LANE_BASE + 17, 9),
                "lane_name": np.array([None, "side comms", None], dtype=object),
                "grid_x": i64(1, 1, 1),
                "grid_y": i64(1, 1, 1),
                "grid_z": i64(1, 1, 1),
                "block_x": i64(1, 1, 1),
                "block_y": i64(1, 1, 1),
                "block_z": i64(1, 1, 1),
                "registers_per_thread": i64(0, 0, 0),
                "static_shared_memory": i64(0, 0, 0),
                "dynamic_shared_memory": i64(0, 0, 0),
                "priority": i64(0, 0, 0),
                "queued": i64(0, 0, 0),
                "channel": i64(0, 0, 0),
                "channel_type": i64(0, 0, 0),
            },
        }
        window = {"columns": columns, "user_annotations": {}}
        gpu_cats = {"kernel", "gpu_memcpy", "gpu_memset", "gpu_user_annotation"}

        with tempfile.TemporaryDirectory() as d:
            cpu_path = os.path.join(d, "cpu.json")
            with open(cpu_path, "wb") as f:
                f.write(
                    json.dumps({"baseTimeNanoseconds": 0, "traceEvents": []}).encode()
                )

            merge_trace_window_into_chrome_trace(
                cpu_path, os.path.join(d, "out.json"), window
            )
            with open(os.path.join(d, "out.json"), "rb") as f:
                chrome = json.loads(f.read())
            # chrome lane order == distinct GPU lanes sorted by tid ascending.
            chrome_order = sorted(
                {
                    int(e["tid"])
                    for e in chrome["traceEvents"]
                    if e.get("ph") == "X" and e.get("cat") in gpu_cats
                }
            )

            captured: dict = {}

            def _capture(
                base_ns,
                tracks,
                name_table,
                cat_table,
                group_tuples,
                render,
                counters,
                compression,
                metadata,
            ):
                captured["render"] = render
                return b""

            m = torch._C._profiler._cuspy
            with patch.object(m, "encode_pftrace", _capture, create=True):
                merge_trace_window_into_chrome_trace(
                    cpu_path, os.path.join(d, "out.pftrace"), window
                )

        specs = captured["render"][0]
        # hw-queue lane specs, sorted lexicographically by label as Perfetto would, then the
        # lane id parsed back out of each "[<padded id>] ..." prefix.
        lane_specs = sorted(
            (name for iid, name, _cat in specs if iid >= _STREAM_IID_BASE)
        )
        pftrace_order = [int(name[1 : name.index("]")]) for name in lane_specs]

        self.assertEqual(chrome_order, [7, 9, LOGICAL_LANE_BASE + 17])
        self.assertEqual(chrome_order, pftrace_order)
        self.assertEqual(pftrace_order, sorted(pftrace_order))  # strictly ascending
        # zero-padding is load-bearing: labels are "[000007]"/"[000009]"/"[100017]", so
        # lexicographic order == id order (unpadded "[100017]" would sort before "[7]").
        self.assertTrue(
            all("]" in name and name.startswith("[0") for name in lane_specs[:2])
        )

    def test_pftrace_categories_and_time_base(self):
        # The pftrace export tags each CPU slice with an interned category (cpu_op /
        # user_annotation / cuda_runtime / ...) so the viewer can total by kind, and
        # threads the trace's base time through to the encoder (-> a ClockSnapshot).
        # encode_pftrace is stubbed to capture its shaped inputs, so this is host-side.
        import tempfile

        import numpy as np
        from cupti.cupti import (  # pyrefly: ignore[missing-import]
            Runtime_api_trace_cbid,
        )

        from torch.profiler._cuspy.trace import (
            _runtime_cbid_name,
            merge_trace_window_into_chrome_trace,
        )

        base_ns = 123_000_000_000
        launch_cbid = next(
            e.value
            for e in Runtime_api_trace_cbid
            if _runtime_cbid_name(e.value) == "cudaLaunchKernel"
        )
        columns = {
            "cuda_runtime": {
                "start_ns": np.array([500], dtype=np.int64),
                "end_ns": np.array([600], dtype=np.int64),
                "cbid": np.array([launch_cbid], dtype=np.int64),
                "process_id": np.array([1000], dtype=np.int64),
                "thread_id": np.array([1], dtype=np.int64),
                "correlation_id": np.array([11], dtype=np.int64),
            },
        }
        window = {"columns": columns, "user_annotations": {}}
        cpu = {
            "baseTimeNanoseconds": base_ns,
            "traceEvents": [
                {
                    "ph": "X",
                    "cat": "cpu_op",
                    "name": "aten::add",
                    "pid": 1000,
                    "tid": 1,
                    "ts": 1.0,
                    "dur": 5.0,
                },
                {
                    "ph": "X",
                    "cat": "user_annotation",
                    "name": "my_region",
                    "pid": 1000,
                    "tid": 1,
                    "ts": 0.0,
                    "dur": 10.0,
                },
            ],
        }

        captured: dict = {}

        def _capture(
            base_ns_arg,
            tracks,
            name_table,
            cat_table,
            group_tuples,
            render,
            counters,
            compression,
            metadata,
        ):
            captured["base_ns"] = base_ns_arg
            captured["name_table"] = name_table
            captured["cat_table"] = cat_table
            captured["group_tuples"] = group_tuples
            return b""

        with tempfile.TemporaryDirectory() as d:
            cpu_path = os.path.join(d, "cpu.json")
            with open(cpu_path, "wb") as f:
                f.write(json.dumps(cpu).encode())
            m = torch._C._profiler._cuspy
            with patch.object(m, "encode_pftrace", _capture, create=True):
                merge_trace_window_into_chrome_trace(
                    cpu_path, os.path.join(d, "out.pftrace"), window
                )

        # (2) the trace base time reaches the encoder verbatim (-> ClockSnapshot).
        self.assertEqual(captured["base_ns"], base_ns)

        # (1) every category is interned once and each slice references its own via cat_iid
        # (group tuple index 10), so the (name -> category) mapping is exact.
        name_table = captured["name_table"]
        cat_table = captured["cat_table"]
        self.assertEqual(set(cat_table), {"cpu_op", "user_annotation", "cuda_runtime"})
        pairs = set()
        for gt in captured["group_tuples"]:
            name_iid, cat_iid = gt[3], gt[10]
            if cat_iid is None:
                continue
            for ni, ci in zip(name_iid.tolist(), cat_iid.tolist()):
                self.assertNotEqual(ci, 0)  # every CPU/runtime slice is categorized
                pairs.add((name_table[ni - 1], cat_table[ci - 1]))
        self.assertEqual(
            pairs,
            {
                ("aten::add", "cpu_op"),
                ("my_region", "user_annotation"),
                ("cudaLaunchKernel", "cuda_runtime"),
            },
        )

    def test_pftrace_kernel_carries_collective_metadata(self):
        # The per-kernel collective descriptor (metadata column) is spread onto the GPU
        # render stage as extra_data (name/value string pairs), mirroring the chrome path
        # which spreads the same blob into the GPU op's args -- so consumers need no
        # correlation-id join. Runs the REAL native encoder end-to-end, gunzips, and decodes
        # the protobuf with a hand-rolled scanner (no perfetto python lib). No CUDA. Field
        # numbers (perfetto.h): TracePacket.gpu_render_stage_event=53;
        # GpuRenderStageEvent.extra_data=6; ExtraData.name=1, ExtraData.value=2.
        import tempfile

        import numpy as np

        from torch.profiler._cuspy.trace import merge_trace_window_into_chrome_trace

        def i64(*vals):
            return np.array(vals, dtype=np.int64)

        descriptor = {"Process Group Name": "0", "dtype": "bf16", "In msg nelems": 1024}
        columns = {
            "kernel": {
                "start_ns": i64(1000),
                "end_ns": i64(2000),
                "device_id": i64(0),
                "context_id": i64(1),
                "stream_id": i64(7),
                "correlation_id": i64(50),
                "graph_id": i64(0),
                "graph_node_id": i64(0),
                "name": np.array(["allreduce_kernel"], dtype=object),
                "annotation": np.array([None], dtype=object),
                "metadata": np.array([json.dumps(descriptor)], dtype=object),
                "grid_x": i64(1),
                "grid_y": i64(1),
                "grid_z": i64(1),
                "block_x": i64(32),
                "block_y": i64(1),
                "block_z": i64(1),
                "registers_per_thread": i64(0),
                "static_shared_memory": i64(0),
                "dynamic_shared_memory": i64(0),
                "priority": i64(0),
                "queued": i64(0),
                "channel": i64(0),
                "channel_type": i64(0),
            },
        }
        window = {"columns": columns, "user_annotations": {}}

        with tempfile.TemporaryDirectory() as d:
            cpu_path = os.path.join(d, "cpu.json")
            with open(cpu_path, "wb") as f:
                f.write(
                    json.dumps({"baseTimeNanoseconds": 0, "traceEvents": []}).encode()
                )
            out_path = os.path.join(d, "out.pftrace")
            merge_trace_window_into_chrome_trace(cpu_path, out_path, window)
            packets = _pftrace_packets(out_path)

        # The extra_data name/value pairs across all GPU render stages.
        extra = {
            k: v
            for pairs in _pftrace_render_stage_extra(packets).values()
            for k, v in pairs.items()
        }

        # Each descriptor field is spread as its own extra_data entry: JSON strings keep
        # their raw value, numbers are stringified via dump().
        self.assertEqual(extra["Process Group Name"], "0")
        self.assertEqual(extra["dtype"], "bf16")
        self.assertEqual(extra["In msg nelems"], "1024")

    def test_pftrace_keeps_overlap_and_chrome_metadata(self):
        # The .pftrace export keeps what the chrome export of the same window carries: GPU
        # render stages that overlap on a lane keep their exact CUPTI durations (not cut at the
        # next op's start), and the chrome JSON's top-level fields are written as
        # ChromeMetadata (name + json_value). Runs the REAL native encoder, gunzips, decodes
        # the protobuf. No CUDA. Field numbers (perfetto.h): TracePacket.chrome_events=5,
        # gpu_render_stage_event=53; ChromeEventBundle.metadata=2; ChromeMetadata.name=1,
        # json_value=5; GpuRenderStageEvent.event_id=1, duration=2.
        import tempfile

        import numpy as np

        from torch.profiler._cuspy.trace import merge_trace_window_into_chrome_trace

        def i64(*vals):
            return np.array(vals, dtype=np.int64)

        # Two eager kernels on one (gpu, stream) lane: A [1000, 3000) overlaps B [2000, 2500).
        columns = {
            "kernel": {
                "start_ns": i64(1000, 2000),
                "end_ns": i64(3000, 2500),
                "device_id": i64(0, 0),
                "context_id": i64(1, 1),
                "stream_id": i64(7, 7),
                "correlation_id": i64(50, 51),
                "graph_id": i64(0, 0),
                "graph_node_id": i64(0, 0),
                "name": np.array(["k_a", "k_b"], dtype=object),
                "annotation": np.array([None, None], dtype=object),
                "metadata": np.array([None, None], dtype=object),
                "grid_x": i64(1, 1),
                "grid_y": i64(1, 1),
                "grid_z": i64(1, 1),
                "block_x": i64(32, 32),
                "block_y": i64(1, 1),
                "block_z": i64(1, 1),
                "registers_per_thread": i64(0, 0),
                "static_shared_memory": i64(0, 0),
                "dynamic_shared_memory": i64(0, 0),
                "priority": i64(0, 0),
                "queued": i64(0, 0),
                "channel": i64(0, 0),
                "channel_type": i64(0, 0),
            },
        }
        window = {"columns": columns, "user_annotations": {}}
        distributed_info = {"backend": "nccl", "rank": 3, "world_size": 8}

        with tempfile.TemporaryDirectory() as d:
            cpu_path = os.path.join(d, "cpu.json")
            with open(cpu_path, "wb") as f:
                f.write(
                    json.dumps(
                        {
                            "baseTimeNanoseconds": 0,
                            "distributedInfo": distributed_info,
                            "traceName": "cpu.json",
                            "traceEvents": [],
                        }
                    ).encode()
                )
            out_path = os.path.join(d, "out.pftrace")
            merge_trace_window_into_chrome_trace(
                cpu_path, out_path, window, trace_name="my_trace"
            )
            packets = _pftrace_packets(out_path)

        dur_by_event: dict[int, int] = {}
        chrome_md: dict[str, str] = {}
        for pkt in packets:
            for fn, _wt, v in _pb_fields(pkt):
                if fn == 53:
                    stage = {sfn: sv for sfn, swt, sv in _pb_fields(v) if swt == 0}
                    dur_by_event[stage[1]] = stage[2]
                elif fn == 5:
                    for bfn, _bwt, bv in _pb_fields(v):
                        if bfn == 2:
                            md = {
                                mfn: bytes(mv).decode()
                                for mfn, _mwt, mv in _pb_fields(bv)
                            }
                            chrome_md[md[1]] = md[5]

        # Row order is stable: row 0 (A) == event_id 1, row 1 (B) == event_id 2.
        self.assertEqual(dur_by_event, {1: 2000, 2: 500})

        self.assertEqual(json.loads(chrome_md["distributedInfo"]), distributed_info)
        self.assertEqual(json.loads(chrome_md["baseTimeNanoseconds"]), 0)
        self.assertNotIn("traceEvents", chrome_md)
        # The export's traceName (as chrome sets it), not the CPU input's own.
        self.assertEqual(json.loads(chrome_md["traceName"]), "my_trace")

    def test_pftrace_render_stage_spreads_graph_annotation(self):
        # A graph-node annotation (mark_kernels region -- e.g. a collective's process-group
        # name recorded at capture via annotate_barrier) is spread onto the GPU render stage as
        # extra_data, the same way the collective metadata column is -- closing the parity gap
        # where chrome spread annotations but the .pftrace render stage dropped them. Also
        # checks annotation + metadata merge. Runs the REAL native encoder, gunzips, decodes
        # the protobuf. No CUDA. Field numbers: gpu_render_stage_event=53, extra_data=6,
        # ExtraData.name=1, ExtraData.value=2.
        import tempfile

        import numpy as np

        from torch.profiler._cuspy.trace import merge_trace_window_into_chrome_trace

        def i64(*vals):
            return np.array(vals, dtype=np.int64)

        # annotation column holds the graph annotation resolver's return: a list of dicts per
        # row (as get_kernel_annotations()[node] yields). A second row also carries an eager
        # metadata blob, to check the two channels merge onto one render stage.
        ann = np.empty(2, dtype=object)
        ann[0] = [{"Process Group Name": "5", "In msg nelems": 2048}]
        ann[1] = [{"Process Group Name": "6"}]
        columns = {
            "kernel": {
                "start_ns": i64(1000, 3000),
                "end_ns": i64(2000, 4000),
                "device_id": i64(0, 0),
                "context_id": i64(1, 1),
                "stream_id": i64(7, 7),
                "correlation_id": i64(50, 51),
                "graph_id": i64(1, 1),
                "graph_node_id": i64((1 << 32) | 10, (1 << 32) | 11),
                "name": np.array(["ar_a", "ar_b"], dtype=object),
                "annotation": ann,
                "metadata": np.array(
                    [None, json.dumps({"dtype": "bf16"})], dtype=object
                ),
                "grid_x": i64(1, 1),
                "grid_y": i64(1, 1),
                "grid_z": i64(1, 1),
                "block_x": i64(32, 32),
                "block_y": i64(1, 1),
                "block_z": i64(1, 1),
                "registers_per_thread": i64(0, 0),
                "static_shared_memory": i64(0, 0),
                "dynamic_shared_memory": i64(0, 0),
                "priority": i64(0, 0),
                "queued": i64(0, 0),
                "channel": i64(0, 0),
                "channel_type": i64(0, 0),
            },
        }
        window = {"columns": columns, "user_annotations": {}}

        with tempfile.TemporaryDirectory() as d:
            cpu_path = os.path.join(d, "cpu.json")
            with open(cpu_path, "wb") as f:
                f.write(
                    json.dumps({"baseTimeNanoseconds": 0, "traceEvents": []}).encode()
                )
            out_path = os.path.join(d, "out.pftrace")
            merge_trace_window_into_chrome_trace(cpu_path, out_path, window)
            per_stage = _pftrace_render_stage_extra(_pftrace_packets(out_path))

        # Row order (from _render_stage_cols) is stable: row 0 == event_id 1, row 1 == 2.
        # Row 0: annotation-only -> its fields spread (numbers stringified).
        self.assertEqual(per_stage[1]["Process Group Name"], "5")
        self.assertEqual(per_stage[1]["In msg nelems"], "2048")
        # Row 1: annotation + metadata merge onto the one render stage.
        self.assertEqual(per_stage[2]["Process Group Name"], "6")
        self.assertEqual(per_stage[2]["dtype"], "bf16")
        # graphNodeId is emitted with only its lower 32-bit node id; the graph id packed in the
        # upper bits is dropped here (it rides along separately as "graph id").
        self.assertEqual(per_stage[1]["graph node id"], "10")
        self.assertEqual(per_stage[2]["graph node id"], "11")

    def test_pftrace_graph_node_dependency_arrows(self):
        # A CUDA-graph replay's node dependency DAG becomes GpuRenderStageEvent.event_wait_ids
        # (node->node flow arrows) and the cudaGraphLaunch's GpuCorrelation lists only its
        # replay's ROOT node event_ids (the rest are reached through the node->node arrows). Two
        # graphed kernels share one correlation (one replay) with distinct graph_node_ids; B
        # depends on A, so only A (the root) is linked. Runs the REAL native encoder end-to-end,
        # gunzips, and decodes the protobuf with a minimal hand-rolled scanner (the perfetto
        # python lib is not installed). No CUDA. Field numbers verified against perfetto.h:
        # TracePacket.gpu_render_stage_event=53, .track_event=11; GpuRenderStageEvent.event_id=1,
        # .event_wait_ids=18; GpuCorrelation is nested at field 3000 with its
        # render_stage_submission_event_ids at field 1.
        import tempfile

        import numpy as np
        from cupti.cupti import (  # pyrefly: ignore[missing-import]
            Runtime_api_trace_cbid,
        )

        from torch.profiler._cuspy.trace import (
            _runtime_cbid_name,
            merge_trace_window_into_chrome_trace,
        )

        def i64(*vals):
            return np.array(vals, dtype=np.int64)

        base_ns = 0
        graph_launch_cbid = next(
            e.value
            for e in Runtime_api_trace_cbid
            if _runtime_cbid_name(e.value) == "cudaGraphLaunch"
        )
        gnid_a, gnid_b, corr = 1001, 1002, 50
        columns = {
            # Two graphed kernels of ONE replay: same correlation (one launch), distinct
            # graph_node_ids, B depends on A. Same stream (CUPTI piles a replay on one stream).
            "kernel": {
                "start_ns": i64(1000, 3000),
                "end_ns": i64(2000, 4000),
                "device_id": i64(0, 0),
                "context_id": i64(1, 1),
                "stream_id": i64(7, 7),
                "correlation_id": i64(corr, corr),
                "graph_id": i64(1, 1),
                "graph_node_id": i64(gnid_a, gnid_b),
                "name": np.array(["nodeA", "nodeB"], dtype=object),
                "annotation": np.array([None, None], dtype=object),
                "grid_x": i64(1, 1),
                "grid_y": i64(1, 1),
                "grid_z": i64(1, 1),
                "block_x": i64(32, 32),
                "block_y": i64(1, 1),
                "block_z": i64(1, 1),
                "registers_per_thread": i64(0, 0),
                "static_shared_memory": i64(0, 0),
                "dynamic_shared_memory": i64(0, 0),
                "priority": i64(0, 0),
                "queued": i64(0, 0),
                "channel": i64(0, 0),
                "channel_type": i64(0, 0),
            },
            # One cudaGraphLaunch record sharing the replay's correlation -> its GpuCorrelation
            # links only to the root node A (B is reached via the node->node dependency arrow).
            "cuda_runtime": {
                "start_ns": i64(500),
                "end_ns": i64(600),
                "cbid": i64(graph_launch_cbid),
                "process_id": i64(1000),
                "thread_id": i64(1),
                "correlation_id": i64(corr),
            },
        }
        window = {
            "columns": columns,
            "user_annotations": {},
            "graph_deps": {gnid_b: [gnid_a]},  # B depends on A
        }

        with tempfile.TemporaryDirectory() as d:
            cpu_path = os.path.join(d, "cpu.json")
            with open(cpu_path, "wb") as f:
                f.write(
                    json.dumps(
                        {"baseTimeNanoseconds": base_ns, "traceEvents": []}
                    ).encode()
                )
            out_path = os.path.join(d, "out.pftrace")
            merge_trace_window_into_chrome_trace(cpu_path, out_path, window)
            packets = _pftrace_packets(out_path)

        # Collect the GPU render stages (field 53) as (event_id, [event_wait_ids]).
        render_stages = []
        for pkt in packets:
            for fn, _wt, v in _pb_fields(pkt):
                if fn != 53:
                    continue
                event_id = 0
                waits = []
                for sfn, _swt, sv in _pb_fields(v):
                    if sfn == 1:
                        event_id = sv
                    elif sfn == 18:
                        waits.append(sv)
                render_stages.append((event_id, waits))

        # Two kernel render stages; exactly one (node B) has event_wait_ids, pointing at the
        # other (node A) -- the node->node dependency arrow.
        self.assertEqual(len(render_stages), 2)
        with_waits = [(e, w) for e, w in render_stages if w]
        self.assertEqual(len(with_waits), 1)
        node_b_event_id, node_b_waits = with_waits[0]
        node_a_event_id = next(e for e, w in render_stages if not w)
        self.assertEqual(node_b_waits, [node_a_event_id])
        self.assertNotEqual(node_a_event_id, node_b_event_id)

        # The cudaGraphLaunch track_event (field 11) carries a GpuCorrelation (nested field
        # 3000) listing only the ROOT node event_id -- node A (render_stage_submission_event_ids
        # at field 1). Node B is not linked from the launch; it is reached via its wait arrow.
        submission_id_sets = []
        for pkt in packets:
            for fn, _wt, v in _pb_fields(pkt):
                if fn != 11:
                    continue
                for sfn, _swt, sv in _pb_fields(v):
                    if sfn == 3000:
                        ids = [gv for gfn, _gwt, gv in _pb_fields(sv) if gfn == 1]
                        submission_id_sets.append(set(ids))
        self.assertEqual(len(submission_id_sets), 1)
        self.assertEqual(submission_id_sets[0], {node_a_event_id})


@unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
@instantiate_parametrized_tests
class TestCuspyHes(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        from torch.profiler._cuspy import core

        core._reset_for_test()
        self.cupti = MagicMock()
        self.cupti.get_version.return_value = 130500
        self.cupti.subscribe.return_value = 1234
        self.native = MagicMock()
        self.native.buffer_request_callback_address.return_value = 1
        self.native.buffer_complete_callback_address.return_value = 2
        self.native.approximate_time_callback_address.return_value = 3
        self.cupti.arm_approx_timestamp_callback.return_value = True
        self.driver = MagicMock()
        self.driver.CUresult.CUDA_SUCCESS = 0
        self.driver.cuInit.return_value = (0,)
        for p in (
            patch.object(core.cupti_python, "pylibcupti", return_value=self.cupti),
            patch.object(core, "_cuspy_native", self.native),
            patch.object(core, "_has_active_cuda_context", return_value=False),
            patch.object(torch.cuda, "is_initialized", return_value=False),
            patch.object(torch.version, "cuda", "13.5"),
            patch.dict(sys.modules, {"cuda.bindings": MagicMock(driver=self.driver)}),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.cuspy = core.Cuspy()
        for p in (
            patch.object(self.cuspy._clock, "calibrate"),
            patch.object(self.cuspy, "flush"),
            patch.object(self.cuspy, "_drain_and_dispatch"),
            patch.object(self.cuspy, "_drain_and_dispatch_loop"),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(core._reset_for_test)
        self.addCleanup(self.cuspy.stop)

    def test_hes_configuration_and_repeated_windows(self):
        from torch.profiler._cuspy import core

        order = MagicMock()
        for method, name in (
            (self.cupti.subscribe, "subscribe"),
            (self.cupti.activity_enable_hes, "hes"),
            (self.driver.cuInit, "init"),
        ):
            order.attach_mock(method, name)
        core.enable_hes_early()
        self.assertEqual([c[0] for c in order.mock_calls], ["subscribe", "hes", "init"])
        self.assertTrue(self.cupti.subscribe.call_args.kwargs["allow_multiple"])
        self.cupti.arm_user_defined_records.assert_not_called()
        self.native.configure_buffers.assert_not_called()
        core.configure(buffer_size=8192, background_flush_period_s=0.5)
        core.configure(background_drain_period_s=0.25)
        for _ in range(2):
            observer = self.cuspy.register([], lambda _columns: None)
            self.assertEqual(self.native.configure_buffers.call_args.args, (8192,))
            self.assertEqual(
                self.native.configure_decoder.call_args.args[4:6], (True, 500_000_000)
            )
            self.assertEqual(self.cuspy.background_drain_period_s, 0.25)
            core.configure(buffer_size=8192)
            with self.assertRaisesRegex(RuntimeError, "configuration cannot change"):
                core.configure(buffer_size=4096)
            self.cuspy.unregister(observer)
            self.assertEqual(self.cuspy._subscriber, 1234)
        self.cupti.subscribe.assert_called_once()
        self.cupti.unsubscribe.assert_not_called()
        core.release_hes()
        self.cupti.unsubscribe.assert_called_once_with(1234)
        self.assertFalse(core.has_live_subscription())
        self.cupti.finalize.assert_not_called()

    @parametrize("failure", ["subscribe", "udr"])
    def test_failed_registration_allows_configuration_and_retry(self, failure):
        from torch.profiler._cuspy import core, cupti_python

        if failure == "subscribe":
            core.configure(use_approx_timestamps=True)
            self.cupti.subscribe.side_effect = [
                cupti_python.CuptiError("subscribe failed"),
                1234,
            ]
        else:
            core.enable_hes_early()
            wrapper = object.__new__(cupti_python._PyLibCupti)
            wrapper._lib = MagicMock()
            wrapper._lib.cuptiActivitySetAttribute_v2.return_value = 0
            wrapper._lib.cuptiActivityRegisterCallbacks_v2.side_effect = [1, 0]
            self.cupti.arm_user_defined_records.side_effect = (
                wrapper.arm_user_defined_records
            )
        with self.assertRaises((RuntimeError, cupti_python.CuptiError)):
            self.cuspy.register([], lambda _columns: None)
        self.assertFalse(self.cuspy._config_frozen)
        self.assertEqual(self.cuspy._observers, [])
        core.configure(buffer_size=8192, use_approx_timestamps=False)
        observer = self.cuspy.register([], lambda _columns: None)
        self.assertEqual(self.cuspy.buffer_size, 8192)
        self.assertTrue(self.cuspy._started)
        self.cuspy.unregister(observer)
        core.release_hes()
        self.assertFalse(core.has_live_subscription())

    @parametrize("before_hes", [False, True])
    def test_approx_requires_exclusive_subscription(self, before_hes):
        from torch.profiler._cuspy import core

        if before_hes:
            core.configure(use_approx_timestamps=True)
            core.enable_hes_early()
            self.assertFalse(self.cupti.subscribe.call_args.kwargs["allow_multiple"])
        else:
            core.enable_hes_early()
            original = core.get_config()
            with self.assertRaisesRegex(
                RuntimeError, "requires exclusive CUPTI ownership"
            ):
                core.configure(buffer_size=8192, use_approx_timestamps=True)
            self.assertEqual(core.get_config(), original)
            self.cupti.unsubscribe.assert_not_called()
        core.configure(buffer_size=8192)
        self.assertEqual(self.cuspy.buffer_size, 8192)
        core.release_hes()

    @parametrize("failure", ["hes", "driver"])
    def test_failed_early_hes_releases_subscription(self, failure):
        from torch.profiler._cuspy import core

        operation = (
            self.cupti.activity_enable_hes if failure == "hes" else self.driver.cuInit
        )
        operation.side_effect = RuntimeError("initialization failed")
        with self.assertRaisesRegex(RuntimeError, "initialization failed"):
            core.enable_hes_early()
        self.cupti.unsubscribe.assert_called_once_with(1234)
        self.assertFalse(core.is_hes_enabled())
        core.configure(buffer_size=8192)
        self.assertEqual(self.cuspy.buffer_size, 8192)

    @parametrize("consumer", ["observer", "callback"])
    def test_release_requires_closed_consumers(self, consumer):
        from torch.profiler._cuspy import core

        core.enable_hes_early()
        if consumer == "observer":
            observer = self.cuspy.register([], lambda _columns: None)

            def close() -> None:
                self.cuspy.unregister(observer)
        else:
            handler = self.cuspy.register_callback_handler(0, 0, lambda *args: None)

            def close() -> None:
                self.cuspy.unregister_callback_handler(handler)

        with self.assertRaisesRegex(
            RuntimeError, "closing all Cuspy activity observers"
        ):
            core.release_hes()
        self.cupti.unsubscribe.assert_not_called()
        close()
        core.release_hes()
        core.release_hes()
        self.cupti.unsubscribe.assert_called_once_with(1234)
        self.assertFalse(core.has_live_subscription())

    def test_release_retries_failed_unsubscribe(self):
        from torch.profiler._cuspy import core, cupti_python

        core.enable_hes_early()
        self.cupti.unsubscribe.side_effect = [
            cupti_python.CuptiError("unsubscribe failed"),
            None,
        ]
        with self.assertRaisesRegex(cupti_python.CuptiError, "unsubscribe failed"):
            core.release_hes()
        self.assertTrue(core.is_hes_enabled())
        core.release_hes()
        self.assertEqual(self.cupti.unsubscribe.call_count, 2)
        self.assertFalse(core.has_live_subscription())

    def test_failed_clock_change_leaves_configuration_unchanged(self):
        from torch.profiler._cuspy import core, cupti_python

        core.configure(use_approx_timestamps=True)
        core.enable_hes_early()
        before = core.get_config()
        self.cupti.disarm_approx_timestamp_callback.return_value = False
        with self.assertRaises(cupti_python.CuptiError):
            core.configure(buffer_size=8192, use_approx_timestamps=False)
        self.assertEqual(core.get_config(), before)

    def test_configuration_waits_for_activity_setup(self):
        from torch.profiler._cuspy import core

        entered, resume, configured = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        errors = []

        def arm(*args):
            entered.set()
            with self.assertRaisesRegex(RuntimeError, "configuration cannot change"):
                core.configure(buffer_size=8192)
            if not resume.wait(5):
                raise RuntimeError("setup did not resume")

        def configure():
            try:
                core.configure(buffer_size=8192)
            except RuntimeError as error:
                errors.append(error)
            finally:
                configured.set()

        self.cupti.arm_user_defined_records.side_effect = arm
        setup = threading.Thread(target=self.cuspy.register_callbacks)
        writer = threading.Thread(target=configure)
        setup.start()
        try:
            self.assertTrue(entered.wait(5))
            writer.start()
            self.assertFalse(configured.wait(0.1))
        finally:
            resume.set()
            setup.join(5)
            if writer.ident is not None:
                writer.join(5)
        self.assertFalse(setup.is_alive())
        self.assertFalse(writer.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIn("configuration cannot change", str(errors[0]))
        self.assertNotEqual(self.cuspy.buffer_size, 8192)


@unittest.skipIf(not TEST_CUDA, "CUDA required")
class TestCuspyCUDA(TestCase):
    """Collection through Cuspy directly (not via torch.profiler.profile)."""

    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        # Cuspy is a process-wide singleton; drop it so each test builds a fresh one.
        from torch.profiler._cuspy import core as cuspy_core

        cuspy_core._reset_for_test()
        self.addCleanup(cuspy_core._reset_for_test)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_fence_enables_sync_transiently(self):
        # flush(sync=True) fences at a SYNCHRONIZATION sync point, enabled only for
        # the fence (even when no observer requested it) and disabled again after.
        from cupti.cupti import ActivityKind  # pyrefly: ignore[missing-import]

        from torch.profiler._cuspy.core import Cuspy
        from torch.profiler._cuspy.records import Kernel

        sync = int(ActivityKind.SYNCHRONIZATION)
        cuspy = Cuspy()
        obs = cuspy.register(
            {ActivityKind.CONCURRENT_KERNEL: {Kernel.END}}, lambda c: None
        )
        self.addCleanup(cuspy.unregister, obs)
        self.assertNotIn(sync, cuspy._enabled)

        x = torch.randn(64, 64, device="cuda")
        (x @ x).relu().sum().item()
        start = time.time()
        cuspy.flush(sync=True)
        self.assertLess(time.time() - start, 2.0)
        self.assertNotIn(sync, cuspy._enabled)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    @unittest.skipIf(
        not TEST_CUDA_GRAPH_TOOLS_ID,
        "requires cudaGraphNodeGetToolsId (cuda-bindings >= 13.1 and CUDA driver >= 13.1)",
    )
    @_isolated
    def test_cuda_event_native_graph_fields(self):
        from collections import Counter

        import numpy as np

        from cuda.bindings import runtime
        from cupti.cupti import ActivityKind

        from torch.cuda._utils import _check_cuda_bindings
        from torch.profiler._cuspy.core import Cuspy
        from torch.profiler._cuspy.records import CudaEvent

        driver_version = _check_cuda_bindings(runtime.cudaDriverGetVersion())
        x = torch.ones(8, 8, device="cuda")
        deep, shallow = torch.cuda.Stream(), torch.cuda.Stream()
        reused, other = torch.cuda.Event(external=True), torch.cuda.Event(external=True)
        deep.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(deep):
            for _ in range(3):
                (x * 2).relu()
        torch.cuda.current_stream().wait_stream(deep)

        # Capture and instantiate before creating the CUPTI subscriber; no hooks are needed.
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g):
            y = x + 1
            deep.wait_stream(torch.cuda.current_stream())
            shallow.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(deep):
                a = (y * 2).relu()
                reused.record()
                a = a + 1
                reused.record()
            with torch.cuda.stream(shallow):
                b = y + 2
                other.record()
            torch.cuda.current_stream().wait_stream(deep)
            torch.cuda.current_stream().wait_stream(shallow)
            a + b
        g.instantiate()
        data = g.get_graph_data()
        event_nodes = [n for n in data["nodes"] if n["node_type"] == "event_record"]
        self.assertEqual(len(event_nodes), 3)
        self.assertEqual(
            sorted(Counter(n["event_ptr"] for n in event_nodes).values()), [1, 2]
        )

        raw = g.raw_cuda_graph()
        _, count = _check_cuda_bindings(runtime.cudaGraphGetNodes(raw, numNodes=0))
        nodes, count = _check_cuda_bindings(
            runtime.cudaGraphGetNodes(raw, numNodes=count)
        )
        source_ids = {}
        for node in nodes[:count]:
            source_id = _check_cuda_bindings(runtime.cudaGraphNodeGetToolsId(node))
            source_ids[source_id & 0xFFFFFFFF] = source_id
        graph_fields = (
            CudaEvent.GRAPH_NODE_ID,
            CudaEvent.GRAPH_ID,
            CudaEvent.SOURCE_GRAPH_ID,
            CudaEvent.SOURCE_GRAPH_NODE_ID,
        )
        expected = []
        for node in event_nodes:
            exec_node_id = node["tools_id"]
            source_node_id = source_ids[node["node_id"]]
            expected.append(
                (
                    exec_node_id,
                    data["exec_graph_id"],
                    source_node_id >> 32,
                    source_node_id,
                )
            )

        kind = ActivityKind.CUDA_EVENT
        fields = {*graph_fields, CudaEvent.EVENT_ID, CudaEvent.DEVICE_TIMESTAMP}
        batches = []

        def collect(cols):
            self.assertEqual(set(cols), {kind})
            batches.append(cols[kind])

        cuspy = Cuspy()
        self.assertFalse(cuspy._started)
        self.assertIsNone(cuspy._subscriber)
        observer = cuspy.register({kind: fields}, collect)
        self.addCleanup(cuspy.unregister, observer)
        replays = 3
        for _ in range(replays):
            g.replay()
        torch.cuda.synchronize()
        # g, reused, and other must remain alive until CUPTI has flushed their records.
        cuspy.flush(sync=True)

        self.assertTrue(batches, "CUDA_EVENT collection returned no records")
        columns = {
            field: np.concatenate([batch[field.id] for batch in batches])
            for field in fields
        }
        self.assertEqual(len(columns[CudaEvent.EVENT_ID]), replays * len(event_nodes))
        actual = list(zip(*(columns[field].tolist() for field in graph_fields)))
        if driver_version >= 13050:
            self.assertCountEqual(actual, expected * replays)
            self.assertTrue((columns[CudaEvent.DEVICE_TIMESTAMP] > 0).all())
        else:
            # CUPTI remains 13.5; an older driver/compat leaves all four graph fields zero.
            self.assertEqual(actual, [(0, 0, 0, 0)] * (replays * len(event_nodes)))

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_v2_columnar_collection(self):
        # End-to-end columnar collection: Cuspy turns on a per-activity field
        # selection, decodes each buffer against CUPTI's captured layout, and hands
        # the observer the columns for its selection.
        from cupti.cupti import ActivityKind  # pyrefly: ignore[missing-import]

        from torch.profiler._cuspy.core import Cuspy
        from torch.profiler._cuspy.cupti_python import CuptiError
        from torch.profiler._cuspy.records import Kernel

        kind = ActivityKind.CONCURRENT_KERNEL
        want = {kind: {Kernel.START, Kernel.END, Kernel.CORRELATION_ID, Kernel.NAME}}

        lock = threading.Lock()
        columns: list = []
        # Fully caller-driven (both periods < 0): no background self-flush and no
        # background drain, so the explicit flush(sync=True) below is the sole,
        # deterministic flush + drain -- nothing races it to consume the decoded columns.
        from torch.profiler._cuspy import core as cuspy_core

        cuspy_core.configure(background_flush_period_s=-1, background_drain_period_s=-1)
        cuspy = Cuspy()

        def on_columns(cols):
            if kind in cols:
                with lock:
                    columns.append(cols[kind])

        try:
            obs = cuspy.register(want, on_columns)
        except CuptiError as e:
            self.skipTest(f"v2 subscribe unavailable on this driver/cupti: {e}")
        self.addCleanup(cuspy.unregister, obs)
        self.assertIsNotNone(cuspy._subscriber)

        x = torch.randn(256, 256, device="cuda")
        for _ in range(4):
            x = torch.relu(x @ x)
        x.sum().item()
        torch.cuda.synchronize()

        cuspy.flush(sync=True)
        cuspy.unregister(obs)

        total = sum(len(c[int(Kernel.START)]) for c in columns)
        self.assertGreater(total, 0)
        for c in columns:
            for fld in want[kind]:
                self.assertIn(int(fld), c)
            start = c[int(Kernel.START)]
            end = c[int(Kernel.END)]
            name = c[int(Kernel.NAME)]
            self.assertEqual(len(start), len(end))
            self.assertEqual(len(start), len(name))
            self.assertTrue(all(int(e) - int(s) >= 0 for s, e in zip(start, end)))
        self.assertTrue(any(len(n) > 0 for c in columns for n in c[int(Kernel.NAME)]))

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_worker_loop_self_flush_delivers_without_caller_flush(self):
        # worker_loop() with a flush period set (self_flush): the native decode thread
        # drives cuptiActivityFlushAll on its cadence and decodes the completed buffers
        # itself, so records surface with NO caller flush(). Background drain is off, so
        # the only Python work is an explicit drain -- flush() is never called.
        from cupti.cupti import ActivityKind  # pyrefly: ignore[missing-import]

        from torch.profiler._cuspy import core as cuspy_core
        from torch.profiler._cuspy.core import Cuspy
        from torch.profiler._cuspy.cupti_python import CuptiError
        from torch.profiler._cuspy.records import Kernel

        kind = ActivityKind.CONCURRENT_KERNEL
        lock = threading.Lock()
        columns: list = []
        # A real (spread-out) cadence, not a tight spin: the decode thread's first flush is
        # backdated to fire at worker start -- before these kernels exist -- so the kernels'
        # buffers are only delivered by the NEXT cadence flush ~period later. Records showing
        # up therefore proves the periodic self-flush actually fires on schedule.
        flush_period_s = 5.0
        cuspy_core.configure(
            background_flush_period_s=flush_period_s, background_drain_period_s=-1
        )
        cuspy = Cuspy()

        def on_columns(cols):
            if kind in cols:
                with lock:
                    columns.append(cols[kind])

        try:
            obs = cuspy.register({kind: {Kernel.START, Kernel.END}}, on_columns)
        except CuptiError as e:
            self.skipTest(f"v2 subscribe unavailable on this driver/cupti: {e}")
        self.addCleanup(cuspy.unregister, obs)

        x = torch.randn(128, 128, device="cuda")
        for _ in range(4):
            x = torch.relu(x @ x)
        x.sum().item()
        torch.cuda.synchronize()

        # Poll past one cadence: the decode thread self-flushes+decodes on its period
        # (buffers_completed grows with no flush()); drain pulls the decoded columns to the
        # observer. Deadline comfortably exceeds the period so the cadence flush lands.
        deadline = time.time() + flush_period_s * 3 + 5.0
        total = 0
        while time.time() < deadline:
            cuspy._drain_and_dispatch()
            with lock:
                total = sum(len(c[int(Kernel.START)]) for c in columns)
            if total > 0:
                break
            time.sleep(0.1)
        self.assertGreater(cuspy.stats()["buffers_completed"], 0)
        self.assertGreater(total, 0)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_worker_loop_no_self_flush_waits_for_caller_flush(self):
        # worker_loop() with no flush period (self_flush off): the decode thread blocks on
        # get_completed() and never self-flushes, so with a normal buffer nothing is
        # delivered until the caller drives flush(). Both cadences off (caller-driven).
        from cupti.cupti import ActivityKind  # pyrefly: ignore[missing-import]

        from torch.profiler._cuspy import core as cuspy_core
        from torch.profiler._cuspy.core import Cuspy
        from torch.profiler._cuspy.cupti_python import CuptiError
        from torch.profiler._cuspy.records import Kernel

        kind = ActivityKind.CONCURRENT_KERNEL
        lock = threading.Lock()
        columns: list = []
        cuspy_core.configure(background_flush_period_s=-1, background_drain_period_s=-1)
        cuspy = Cuspy()

        def on_columns(cols):
            if kind in cols:
                with lock:
                    columns.append(cols[kind])

        try:
            obs = cuspy.register({kind: {Kernel.START, Kernel.END}}, on_columns)
        except CuptiError as e:
            self.skipTest(f"v2 subscribe unavailable on this driver/cupti: {e}")
        self.addCleanup(cuspy.unregister, obs)

        x = torch.randn(128, 128, device="cuda")
        for _ in range(4):
            x = torch.relu(x @ x)
        x.sum().item()
        torch.cuda.synchronize()

        # No self-flush and no caller flush: the idle decode thread decodes nothing.
        time.sleep(0.2)
        cuspy._drain_and_dispatch()
        with lock:
            before = sum(len(c[int(Kernel.START)]) for c in columns)
        self.assertEqual(cuspy.stats()["buffers_completed"], 0)
        self.assertEqual(before, 0)

        # The caller-driven flush is what delivers the records.
        cuspy.flush(sync=True)
        with lock:
            after = sum(len(c[int(Kernel.START)]) for c in columns)
        self.assertGreater(cuspy.stats()["buffers_completed"], 0)
        self.assertGreater(after, 0)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_approx_timestamp_callback_engages_under_udr(self):
        # use_approx hands CUPTI a per-subscriber timestamp callback so records ride the
        # profiler's approx clock. Runs in a child that subscribes before any CUDA context
        # (use_approx is snapshotted at singleton construction). Assert the callback engaged and
        # device records land on the approx clock (< 1e17), not CLOCK_REALTIME (~1e18).
        script = textwrap.dedent(
            """
            import torch
            from cupti.cupti import ActivityKind
            from torch.profiler._cuspy import core as cuspy_core
            from torch.profiler._cuspy.records import Kernel

            assert not torch.cuda.is_initialized()
            kind = ActivityKind.CONCURRENT_KERNEL
            seen = []
            cuspy_core.configure(use_approx_timestamps=True)
            m = cuspy_core.Cuspy()
            obs = m.register({kind: {Kernel.START, Kernel.END}},
                             lambda cols: seen.append(cols[kind]) if kind in cols else None)
            assert m._timestamp_callback_active, "callback did not engage"
            x = torch.randn(256, 256, device="cuda")
            for _ in range(4):
                x = torch.relu(x @ x)
            x.sum().item()
            torch.cuda.synchronize()
            m.flush(sync=True)
            m.unregister(obs)
            starts = [int(v) for c in seen for v in c[int(Kernel.START)]]
            assert starts, "no kernel records"
            assert max(starts) < 1e17, f"device records off the approx clock: {max(starts)}"
            print("OK", len(starts))
            """
        )
        p = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, timeout=300
        )
        self.assertEqual(
            p.returncode, 0, f"child failed:\nstdout={p.stdout}\nstderr={p.stderr}"
        )
        self.assertIn("OK", p.stdout)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_approx_timestamp_callback_engages_with_existing_context(self):
        # With a CUDA context already established, use_approx must still re-time DEVICE records
        # onto the approx clock. Reset the singleton so use_approx (snapshotted at construction)
        # takes effect, establish a context first, then assert the callback engaged and device
        # records land on the approx clock (< 1e17), not CLOCK_REALTIME (~1e18).
        from cupti.cupti import ActivityKind  # pyrefly: ignore[missing-import]

        from torch.profiler._cuspy import core as cuspy_core
        from torch.profiler._cuspy.core import Cuspy
        from torch.profiler._cuspy.cupti_python import CuptiError, pylibcupti
        from torch.profiler._cuspy.records import Kernel

        if pylibcupti().get_version() < 130303:
            self.skipTest(
                "libcupti cannot re-time device records with an existing context"
            )

        cuspy_core._reset_for_test()
        self.addCleanup(cuspy_core._reset_for_test)

        # Establish a CUDA context first: this is the pre-existing-context case.
        torch.randn(8, device="cuda").sum().item()
        torch.cuda.synchronize()
        self.assertTrue(torch.cuda.is_initialized())

        kind = ActivityKind.CONCURRENT_KERNEL
        seen: list = []
        cuspy_core.configure(use_approx_timestamps=True)
        m = Cuspy()

        def on_columns(cols):
            if kind in cols:
                seen.append(cols[kind])

        try:
            obs = m.register({kind: {Kernel.START, Kernel.END}}, on_columns)
        except CuptiError as e:
            self.skipTest(f"v2 subscribe unavailable on this driver/cupti: {e}")
        self.assertTrue(m._timestamp_callback_active, "callback did not engage")
        try:
            x = torch.randn(256, 256, device="cuda")
            for _ in range(4):
                x = torch.relu(x @ x)
            x.sum().item()
            torch.cuda.synchronize()
            m.flush(sync=True)
        finally:
            m.unregister(obs)

        starts = [int(v) for c in seen for v in c[int(Kernel.START)]]
        self.assertTrue(starts, "no kernel records")
        self.assertLess(
            max(starts), 1e17, f"device records off the approx clock: {max(starts)}"
        )

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_noisy_apis_suppressed_at_collection(self):
        # disable_noisy_runtime_apis / disable_noisy_driver_apis (run inside activity_enable)
        # should keep the pure-noise cbids out of the records. Assert 0 records for them while
        # kernels + other records still flow (so the check is not vacuous).
        from cupti.cupti import ActivityKind  # pyrefly: ignore[missing-import]

        from torch.profiler._cuspy import core as cuspy_core
        from torch.profiler._cuspy.core import Cuspy
        from torch.profiler._cuspy.cupti_python import (
            _noisy_driver_cbids,
            _noisy_runtime_cbids,
            CuptiError,
            pylibcupti,
        )
        from torch.profiler._cuspy.records import Api, Kernel

        if pylibcupti().get_version() < 130303:
            self.skipTest("libcupti predates the UDR per-cbid disable fix")

        noisy_runtime = set(_noisy_runtime_cbids())
        noisy_driver = set(_noisy_driver_cbids())
        self.assertTrue(
            noisy_runtime, "no noisy runtime cbids resolved from the cupti enum"
        )

        runtime_seen: dict[int, int] = {}
        driver_seen: dict[int, int] = {}
        kernels = 0

        def cb(cols):
            nonlocal kernels
            for kind, seen in (
                (ActivityKind.RUNTIME, runtime_seen),
                (ActivityKind.DRIVER, driver_seen),
            ):
                col = cols.get(kind)
                if col and int(Api.CBID.id) in col:
                    for v in col[int(Api.CBID.id)]:
                        seen[int(v)] = seen.get(int(v), 0) + 1
            kk = cols.get(ActivityKind.CONCURRENT_KERNEL)
            if kk:
                kernels += len(next(iter(kk.values())))

        cuspy_core.configure(buffer_size=1 << 20)
        m = Cuspy()
        want = {
            ActivityKind.CONCURRENT_KERNEL: {Kernel.START, Kernel.END},
            ActivityKind.RUNTIME: {Api.CBID},
            ActivityKind.DRIVER: {Api.CBID},
        }
        try:
            obs = m.register(want, cb)
        except CuptiError as e:
            self.skipTest(f"v2 subscribe unavailable on this driver/cupti: {e}")
        try:
            x = torch.randn(256, 256, device="cuda")
            for _ in range(50):
                x = torch.relu(
                    x @ x
                )  # each op calls cudaGetDevice/GetLastError internally
            x.sum().item()
            torch.cuda.synchronize()
            m.flush(sync=True)
        finally:
            m.unregister(obs)

        # Records must actually be flowing, else the assertions below are vacuous.
        self.assertGreater(kernels, 0, "no kernel records -- Cuspy not collecting")
        self.assertGreater(
            sum(runtime_seen.values()), 0, "no RUNTIME records collected"
        )

        leaked_rt = {c: n for c, n in runtime_seen.items() if c in noisy_runtime}
        self.assertEqual(
            leaked_rt, {}, f"noisy runtime cbids not suppressed: {leaked_rt}"
        )
        # DRIVER records only flow on some stacks (e.g. NCCL/driver launches); assert only when
        # driver records are present so the check stays meaningful rather than vacuous.
        if driver_seen:
            leaked_dr = {c: n for c, n in driver_seen.items() if c in noisy_driver}
            self.assertEqual(
                leaked_dr, {}, f"noisy driver cbids not suppressed: {leaked_dr}"
            )

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_singleton_flush_accessible(self):
        # A user can reach the process-wide Cuspy singleton through Cuspy()
        # and flush it: Cuspy() constructs/returns the one instance, and
        # flush(sync=True) on it delivers everything collected up to the call.
        from cupti.cupti import ActivityKind  # pyrefly: ignore[missing-import]

        from torch.profiler._cuspy import core as cuspy_core
        from torch.profiler._cuspy.cupti_python import CuptiError
        from torch.profiler._cuspy.records import Kernel

        kernel = ActivityKind.CONCURRENT_KERNEL
        lock = threading.Lock()
        columns: list = []

        def on_columns(cols):
            if kernel in cols:
                with lock:
                    columns.append(cols[kernel])

        mon = cuspy_core.Cuspy()
        self.assertIs(cuspy_core.Cuspy(), mon)
        # Drop the singleton after the observer is torn down so the next Cuspy()
        # caller gets a fresh Cuspy (cleanups run LIFO: unregister first).
        self.addCleanup(setattr, cuspy_core, "_instance", None)
        try:
            obs = mon.register({kernel: {Kernel.START, Kernel.END}}, on_columns)
        except CuptiError as e:
            self.skipTest(f"v2 subscribe unavailable on this driver/cupti: {e}")
        self.addCleanup(mon.unregister, obs)

        x = torch.randn(128, 128, device="cuda")
        for _ in range(3):
            x = torch.relu(x @ x)
        x.sum().item()
        torch.cuda.synchronize()

        # Flush via the singleton fetched from the public accessor, not the local
        # handle, to exercise the user-visible path.
        cuspy_core.Cuspy().flush(sync=True)

        total = sum(len(c[int(Kernel.START)]) for c in columns)
        self.assertGreater(total, 0)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_multiple_observers(self):
        # Cuspy is the multiplexer: it enables the union of fields on its one
        # subscriber, then hands each observer only the columns it selected. Two
        # observers on the same kind with disjoint selections each see only their own
        # slice (plus KIND id 0) and the same set of records.
        from cupti.cupti import ActivityKind  # pyrefly: ignore[missing-import]

        from torch.profiler._cuspy.core import Cuspy
        from torch.profiler._cuspy.cupti_python import CuptiError
        from torch.profiler._cuspy.records import Kernel

        kernel = ActivityKind.CONCURRENT_KERNEL
        lock = threading.Lock()
        a_slices: list = []
        b_slices: list = []

        def collect(sink):
            def cb(cols):
                kc = cols.get(kernel)
                if kc:
                    with lock:
                        sink.append({fid: len(col) for fid, col in kc.items()})

            return cb

        cuspy = Cuspy()
        try:
            obs_a = cuspy.register(
                {kernel: {Kernel.START, Kernel.END}}, collect(a_slices)
            )
        except CuptiError as e:
            self.skipTest(f"v2 subscribe unavailable on this driver/cupti: {e}")
        obs_b = cuspy.register(
            {kernel: {Kernel.CORRELATION_ID, Kernel.NAME}}, collect(b_slices)
        )
        self.addCleanup(cuspy.unregister, obs_b)
        self.addCleanup(cuspy.unregister, obs_a)
        self.assertGreaterEqual(
            set(cuspy._enabled.get(int(kernel), frozenset())),
            {0, int(Kernel.START), int(Kernel.CORRELATION_ID)},
        )

        x = torch.randn(128, 128, device="cuda")
        for _ in range(3):
            x = torch.relu(x @ x)
        x.sum().item()
        torch.cuda.synchronize()
        cuspy.flush(sync=True)

        self.assertTrue(a_slices)
        self.assertTrue(b_slices)
        a_fields = set().union(*(set(s) for s in a_slices))
        b_fields = set().union(*(set(s) for s in b_slices))
        self.assertLessEqual(a_fields, {0, int(Kernel.START), int(Kernel.END)})
        self.assertLessEqual(
            b_fields, {0, int(Kernel.CORRELATION_ID), int(Kernel.NAME)}
        )
        a_count = sum(s[int(Kernel.START)] for s in a_slices)
        b_count = sum(s[int(Kernel.CORRELATION_ID)] for s in b_slices)
        self.assertGreater(a_count, 0)
        self.assertEqual(a_count, b_count)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_small_buffer_chain_no_deadlock(self):
        # A tiny buffer maximizes buffer-completion churn: the decode worker runs
        # constantly and the foreground + background (20ms) flushes drain, dispatch,
        # and GC the chain back-to-back -- where a flush/decode/lock deadlock would
        # surface. Drive chain push/pop (incl. nested) through it; the test completing
        # is the no-deadlock assertion (a regression would hang here), and we also
        # check the pipeline actually delivered. stop() (final sync flush + decoder
        # teardown) on unregister must not hang either.
        from cupti.cupti import ActivityKind  # pyrefly: ignore[missing-import]

        from torch.profiler._cuspy.core import Cuspy
        from torch.profiler._cuspy.cupti_python import CuptiError
        from torch.profiler._cuspy.records import Api, ExternalCorrelation, Kernel

        counts: dict[int, int] = {}

        def cb(cols):
            for k, c in cols.items():
                counts[int(k)] = counts.get(int(k), 0) + (
                    len(next(iter(c.values()))) if c else 0
                )

        from torch.profiler._cuspy import core as cuspy_core

        cuspy_core.configure(buffer_size=1024, background_flush_period_s=0.02)
        m = Cuspy()
        want = {
            ActivityKind.CONCURRENT_KERNEL: {
                Kernel.START,
                Kernel.END,
                Kernel.CORRELATION_ID,
                Kernel.GRAPH_NODE_ID,
                Kernel.NAME,
            },
            ActivityKind.EXTERNAL_CORRELATION: {
                ExternalCorrelation.EXTERNAL_ID,
                ExternalCorrelation.CORRELATION_ID,
            },
            ActivityKind.RUNTIME: {Api.CORRELATION_ID},
            ActivityKind.DRIVER: {Api.CORRELATION_ID},
        }
        try:
            obs = m.register(want, cb)
        except CuptiError as e:
            self.skipTest(f"v2 subscribe unavailable on this driver/cupti: {e}")
        try:
            x = torch.randn(256, 256, device="cuda")
            for i in range(200):
                m.push_external_correlation_id()
                nested = i % 3 == 0
                if nested:
                    m.push_external_correlation_id()
                x = torch.relu(x @ x)
                if nested:
                    m.pop_external_correlation_id()
                m.pop_external_correlation_id()
                if i % 40 == 0:
                    m.flush()  # foreground drain racing the background flush loop
            x.sum().item()
            torch.cuda.synchronize()
            m.flush(sync=True)
            stats = m.stats()
        finally:
            m.unregister(obs)  # stop(): final sync flush + decoder teardown

        self.assertGreater(counts.get(int(ActivityKind.CONCURRENT_KERNEL), 0), 0)
        self.assertGreater(stats["buffers_completed"], 0)


def _graph_node_created_key():
    """The ``(domain, cbid)`` the registry tests exercise: RESOURCE / GRAPHNODE_CREATED.

    Graph-node creation is the motivating consumer, and RESOURCE callbacks need no CUDA work
    beyond building a graph. Resolved from cupti-python rather than hardcoded, and lazily
    because this module must import without it.
    """
    from cupti.cupti import (  # pyrefly: ignore[missing-import]
        CallbackDomain,
        CallbackIdResource,
    )

    return int(CallbackDomain.RESOURCE), int(CallbackIdResource.GRAPHNODE_CREATED)


@unittest.skipIf(not TEST_CUDA, "CUDA required")
# setUp imports Cuspy, which hard-imports the build-generated _cupti_stubs, so the
# whole class has to be gated -- a method-level gate would still let setUp error out where
# the stubs were not generated (see TEST_CUPTI in common_cuda).
@unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
class TestCuspyCallbackRegistryCUDA(TestCase):
    """Cuspy's shared *subscriber-callback* registry -- a separate axis from activity
    records: handlers fire synchronously on the application thread inside the CUDA call."""

    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        from torch.profiler._cuspy import core as cuspy_core

        cuspy_core._reset_for_test()
        self.addCleanup(cuspy_core._reset_for_test)

    def _cuspy(self):
        from torch.profiler._cuspy.core import Cuspy

        return Cuspy()

    def test_capability_flag_advertised(self):
        # Consumers (e.g. an out-of-tree CUPTI subscriber) branch on this to stop taking a
        # subscription of their own. Needs no CUDA/CUPTI.
        from torch.profiler._cuspy import core as cuspy_core

        self.assertTrue(cuspy_core.get_config()["supports_callback_handlers"])

    def test_register_unregister_handler(self):
        cuspy = self._cuspy()
        key = _graph_node_created_key()
        first = cuspy.register_callback_handler(*key, lambda *a: None)
        second = cuspy.register_callback_handler(*key, lambda *a: None)
        self.addCleanup(cuspy.unregister_callback_handler, second)
        self.assertEqual(len(cuspy._callback_handlers[key]), 2)

        cuspy.unregister_callback_handler(first)
        self.assertEqual(cuspy._callback_handlers[key], (second.fn,))
        # Idempotent: removing an already-removed handler leaves the survivor alone.
        cuspy.unregister_callback_handler(first)
        self.assertEqual(cuspy._callback_handlers[key], (second.fn,))

    def test_arm_refcount_disables_only_at_zero(self):
        # Two consumers scoping the same callback to different windows must not disable
        # each other, so cuptiEnableCallback is driven only on the 0->1 and 1->0 edges.
        cuspy = self._cuspy()
        key = _graph_node_created_key()
        handler = cuspy.register_callback_handler(*key, lambda *a: None)
        self.addCleanup(cuspy.unregister_callback_handler, handler)

        calls = []
        real = cuspy._cupti.enable_callback

        def recording(sub, domain, cbid, enable):
            calls.append(enable)
            return real(sub, domain, cbid, enable)

        with patch.object(cuspy._cupti, "enable_callback", recording):
            cuspy.arm_callback(*key)
            cuspy.arm_callback(*key)
            self.assertEqual(calls, [True])
            self.assertEqual(cuspy._callback_armed[key], 2)

            cuspy.disarm_callback(*key)
            self.assertEqual(calls, [True])
            cuspy.disarm_callback(*key)
            self.assertEqual(calls, [True, False])
            self.assertNotIn(key, cuspy._callback_armed)
            # Disarming when not armed is a no-op, not an error.
            cuspy.disarm_callback(*key)
            self.assertEqual(calls, [True, False])

    def test_handler_exception_is_isolated(self):
        # A raise must not reach CUPTI's C dispatch, and one bad handler must not silence
        # the others (order-independent, so check both orderings).
        cuspy = self._cuspy()
        key = _graph_node_created_key()
        seen = []

        def boom(*_args):
            raise RuntimeError("handler blew up")

        bad = cuspy.register_callback_handler(*key, boom)
        good = cuspy.register_callback_handler(*key, lambda *a: seen.append("good"))
        self.addCleanup(cuspy.unregister_callback_handler, good)
        self.addCleanup(cuspy.unregister_callback_handler, bad)

        cuspy._dispatch_callback(0, *key, 0)
        self.assertEqual(seen, ["good"])

    def test_handler_alone_holds_subscription(self):
        # A callback-only consumer must be able to bring CUPTI up and hold it with no
        # activity observers -- the motivating case captures graphs before any profiling.
        cuspy = self._cuspy()
        self.assertIsNone(cuspy._subscriber)

        handler = cuspy.register_callback_handler(
            *_graph_node_created_key(), lambda *a: None
        )
        self.assertIsNotNone(cuspy._subscriber)
        # No user-defined records and no decode worker: the activity path stayed off.
        self.assertFalse(cuspy._started)
        self.assertFalse(cuspy._callbacks_registered)

        cuspy.unregister_callback_handler(handler)
        self.assertIsNone(cuspy._subscriber)

    def test_subscription_survives_activity_session_either_way(self):
        # The subscription is shared, so it must outlive whichever consumer leaves first.
        from cupti.cupti import ActivityKind  # pyrefly: ignore[missing-import]

        from torch.profiler._cuspy.records import Kernel

        cuspy = self._cuspy()
        handler = cuspy.register_callback_handler(
            *_graph_node_created_key(), lambda *a: None
        )
        obs = cuspy.register(
            {ActivityKind.CONCURRENT_KERNEL: {Kernel.END}}, lambda c: None
        )
        self.assertTrue(cuspy._started)
        subscriber = cuspy._subscriber

        # Observer leaves first: stop() disarms user-defined records but must not
        # unsubscribe from under the live handler.
        cuspy.unregister(obs)
        self.assertFalse(cuspy._started)
        self.assertEqual(cuspy._subscriber, subscriber)

        # Handler leaves last -> released.
        cuspy.unregister_callback_handler(handler)
        self.assertIsNone(cuspy._subscriber)

    def test_noop_cb_swap_does_not_clobber_dispatch(self):
        # An out-of-tree consumer that swaps cupti_python._NOOP_CB (to route its own
        # subscription to its own callback) must not steal Cuspy's dispatch, so
        # Cuspy passes its switchboard to subscribe() explicitly.
        from torch.profiler._cuspy import cupti_python

        other = cupti_python._CB_FUNC(lambda *a: None)
        with patch.object(cupti_python, "_NOOP_CB", other):
            cuspy = self._cuspy()
            handler = cuspy.register_callback_handler(
                *_graph_node_created_key(), lambda *a: None
            )
            self.addCleanup(cuspy.unregister_callback_handler, handler)
            self.assertIsNotNone(cuspy._callback_trampoline)
            self.assertIsNot(cuspy._callback_trampoline, other)

    def test_graph_node_callback_fires_during_capture_only(self):
        # End-to-end proof of the mechanism: GRAPHNODE_CREATED fires once per node while
        # armed during a capture, and not at all once disarmed (so replay pays nothing).
        key = _graph_node_created_key()
        n_kernels = 4
        cuspy = self._cuspy()
        fired = []
        handler = cuspy.register_callback_handler(*key, lambda *a: fired.append(a))
        self.addCleanup(cuspy.unregister_callback_handler, handler)

        x = torch.randn(64, 64, device="cuda")
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                x = x + 1
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        cuspy.arm_callback(*key)
        try:
            with torch.cuda.graph(g):
                for _ in range(n_kernels):
                    x = x + 1
        finally:
            cuspy.disarm_callback(*key)
        self.assertGreaterEqual(len(fired), n_kernels)

        # Disarmed: replay must not enter the dispatcher at all.
        before = len(fired)
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize()
        self.assertEqual(len(fired), before)


class TestWindowFinalizer(TestCase):
    """Cover-and-finalize loop of WindowFinalizerMixin -- pure Python, no CUDA/CUPTI.
    A fake user supplies a settable native clock and a synthetic record buffer."""

    hw_classification = HardwareClassification.GENERIC

    class _Fake(WindowFinalizerMixin):
        def __init__(self) -> None:
            self._clock = 0
            self._delivered: list[int] = []  # starts Cuspy has handed over
            self._buf: list[int] = []  # collected, not-yet-finalized record starts
            # (window_id, boundary, [selected starts]) in finalize order
            self.finalized: list[tuple[int, int, list[int]]] = []
            # Huge interval so the poll thread never fires mid-test; we drive
            # _poll_once() by hand for determinism.
            self._init_observation_window(poll_interval_ms=3_600_000)

        def now_record_ns(self) -> int:
            return self._clock

        def deliver(self, *starts: int) -> None:
            self._delivered.extend(starts)

        def _collect_delivered(self, *, sync: bool) -> None:
            self._buf.extend(self._delivered)
            self._delivered.clear()

        def _window_watermark_ns(self) -> int:
            return max(self._buf) if self._buf else -1

        def _finalize_window(self, window_id: int, boundary_ns: int) -> None:
            selected = [s for s in self._buf if s < boundary_ns]
            self._buf = [s for s in self._buf if s >= boundary_ns]
            self.finalized.append((window_id, boundary_ns, selected))

    def test_boundary_defers_until_covered(self):
        w = self._Fake()
        w._clock = 100
        self.assertEqual(w.mark_boundary(), 0)
        w.deliver(10, 20)  # watermark 20 < 100 -> not covered yet
        w._poll_once()
        self.assertEqual(w.finalized, [])
        w.deliver(150)  # 150 >= 100 -> boundary covered
        w._poll_once()
        self.assertEqual(w.finalized, [(0, 100, [10, 20])])
        self.assertEqual(w._buf, [150])  # consumed trimmed, tail kept
        w._stop_observation_window()

    def test_boundaries_finalize_in_order_as_covered(self):
        w = self._Fake()
        w._clock = 100
        w.mark_boundary()
        w._clock = 200
        w.mark_boundary()
        w.deliver(50, 120)  # watermark 120 covers b0(100), not b1(200)
        w._poll_once()
        self.assertEqual(w.finalized, [(0, 100, [50])])
        self.assertEqual(w._buf, [120])
        w.deliver(250)
        w._poll_once()
        self.assertEqual(w.finalized[-1], (1, 200, [120]))
        w._stop_observation_window()

    def test_drain_all_finalizes_remaining_uncovered(self):
        w = self._Fake()
        w._clock = 100
        w.mark_boundary()
        w._clock = 200
        w.mark_boundary()
        w.deliver(50)  # covers neither by watermark
        w._poll_once()
        self.assertEqual(w.finalized, [])
        w._stop_observation_window()  # drain_all -> finalize both regardless of watermark
        self.assertEqual([f[0] for f in w.finalized], [0, 1])

    def test_poll_thread_starts_once_and_stops(self):
        w = self._Fake()
        w._clock = 10
        w.mark_boundary()
        t = w._poll_thread
        self.assertIsNotNone(t)
        w._clock = 20
        w.mark_boundary()
        self.assertIs(w._poll_thread, t)  # not restarted
        w._stop_observation_window()
        self.assertIsNone(w._poll_thread)


class TestCuspyTraceExport(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_cuspy_zstd_perfetto_rejected(self):
        prof = profile(activities=[ProfilerActivity.CPU])
        prof.profiler = MagicMock()
        prof._use_cuspy = True
        with self.assertRaisesRegex(ValueError, "only supported for Chrome JSON"):
            prof.export_chrome_trace("trace.pftrace.zst")
        prof.profiler.export_chrome_trace.assert_not_called()

    def test_cuspy_async_export_requires_backend(self):
        # cuspy_async_export is a cuspy-only option: setting it without
        # the backend is a misconfiguration, not a silent no-op. (Pure config
        # validation -- raises at construction, no CUDA/cupti needed.)
        with self.assertRaisesRegex(ValueError, "cuspy_async_export"):
            profile(
                activities=[ProfilerActivity.CPU],
                experimental_config=_ExperimentalConfig(
                    custom_profiler_config='{"cuspy_async_export":false}'
                ),
            )


@unittest.skipIf(IS_WINDOWS, "Test is flaky on Windows")
@unittest.skipIf(not TEST_CUDA, "CUDA is required")
class TestCuspyProfilerCUDA(TestCase):
    """Cuspy driven through ``torch.profiler.profile`` (trace shape, op/kernel
    parity, record_shapes, sync/async export, multithread thread-assignment, ...)."""

    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        # Cuspy is a process-wide singleton; drop it so each test builds a fresh one.
        from torch.profiler._cuspy import core as cuspy_core

        cuspy_core._reset_for_test()
        self.addCleanup(cuspy_core._reset_for_test)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    @unittest.skipUnless(
        SM100OrLater, "hardware event sampling requires GB200+ (sm_100)"
    )
    def test_cuspy_enable_hes_early_guard(self):
        import subprocess

        subprocess.check_call(
            [
                sys.executable,
                "-c",
                """
import torch
from cupti.cupti import ActivityKind
from torch.profiler._cuspy import core as cuspy_core
from torch.profiler._cuspy.records import Kernel

cuspy_core.enable_hes_early()
if not cuspy_core.is_hes_enabled():
    raise AssertionError("HES was not enabled")
cuspy_core.configure(buffer_size=2 * 1024 * 1024)
collector = cuspy_core.Cuspy()
if collector.buffer_size != 2 * 1024 * 1024:
    raise AssertionError("buffer configuration after early HES was ignored")
subscriber = collector._subscriber
if subscriber is None:
    raise AssertionError("early HES did not retain its subscriber")
cuspy_core.enable_hes_early()
for _ in range(2):
    seen = []
    kind = ActivityKind.CONCURRENT_KERNEL
    observer = collector.register(
        {kind: {Kernel.END}},
        lambda cols: seen.append(cols[kind]) if kind in cols else None,
    )
    torch.randn(256, 256, device="cuda").sum().item()
    collector.flush(sync=True)
    collector.unregister(observer)
    if not any(len(fields[Kernel.END.id]) for fields in seen):
        raise AssertionError("HES + UDR produced no kernel records")
    if collector._subscriber != subscriber:
        raise AssertionError("HES subscriber changed between collection sessions")
cuspy_core.release_hes()
if cuspy_core.has_live_subscription():
    raise AssertionError("release_hes retained the HES subscriber")
""",
            ],
            text=True,
            timeout=60,
        )

        p = subprocess.run(
            [
                sys.executable,
                "-c",
                """
import torch
from torch.profiler._cuspy import core as cuspy_core

torch.randn(1, device="cuda")
cuspy_core.enable_hes_early()
""",
            ],
            text=True,
            timeout=60,
            capture_output=True,
        )
        self.assertNotEqual(p.returncode, 0)
        self.assertIn(
            "enable_hes_early() must be called before CUDA context creation",
            p.stderr,
        )

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    @_isolated
    def test_cuspy_collection_smoke(self):
        from torch.profiler._cuspy import core as cuspy_core
        from torch.profiler._cuspy.observers.node_timer import NodeTimerObserver

        obs = NodeTimerObserver()
        self.assertTrue(obs.available)

        x = torch.randn(64, 64, device="cuda")
        y = torch.relu(x + 1)
        y.sum().item()
        torch.cuda.synchronize()

        cuspy = cuspy_core.Cuspy()
        cuspy.flush(sync=True)
        stats = cuspy.stats()
        _gnode, start, _end, _stream = obs.drain()
        obs.close()

        # The native C++ pool must actually have been exercised: catches a silent
        # regression to a no-op (e.g. broken callback registration or symbol
        # export) that would still pass if the worker never saw a buffer.
        # Cuspy demuxes to columns and the observer drains spans, so real kernel
        # spans (NodeTimerObserver collects CONCURRENT_KERNEL) must come out.
        self.assertGreater(stats["buffers_allocated"], 0)
        self.assertGreater(stats["buffers_completed"], 0)
        self.assertEqual(stats["buffers_pending"], 0)
        self.assertGreater(len(start), 0)

        # obs.close() unregistered the last observer, stopping Cuspy. The pool
        # must survive that: CUPTI can still own buffers it never returned.
        self.assertGreater(torch._C._profiler._cuspy.allocated_buffers(), 0)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    @_isolated
    def test_graph_host_node_collected_on_device(self):
        # End-to-end: a CUDA-graph host node (a CPU callback run as a graph node) is collected
        # as a GRAPH_HOST_NODE record and rendered as a "graph_host_node" span in the exported
        # trace. The graph is captured with torch.cuda.graph (keep_graph so the template stays
        # live), then a host node is grafted onto it via cudaGraphAddHostNode -- stream capture
        # never enqueues a host node, so the one node under test needs the runtime primitive --
        # and the graph is re-instantiated before replay. The node is a libc free(NULL): a safe
        # no-op on every replay. With enable_graph_dependencies (armed before instantiate, as a
        # real early-arm would be), the callback's symbol name is recovered from the graph and
        # the span is named "HostNode: free". Needs a driver new enough to emit the records
        # (CUDA >= 13.2 / cuda-compat); the CUPTI enable succeeds on older drivers but yields
        # nothing, so skip rather than falsely fail.
        import ctypes

        from torch.profiler._cuspy._graph_deps import _GraphDependencyRecorder

        try:
            from cuda.bindings import runtime as cudart
        except ImportError:
            self.skipTest("cuda.bindings required")
        drv = cudart.cudaDriverGetVersion()[1]
        if drv < 13020:
            self.skipTest(f"driver {drv} does not emit GRAPH_HOST_NODE (needs >= 13.2)")

        def ck(ret):
            if int(ret[0]) != int(cudart.cudaError_t.cudaSuccess):
                raise RuntimeError(f"cuda err {ret[0]}")
            return ret[1] if len(ret) > 1 else None

        free_addr = ctypes.cast(ctypes.CDLL(None).free, ctypes.c_void_p).value
        params = cudart.cudaHostNodeParams()
        try:
            params.fn = cudart.cudaHostFn_t(init_value=free_addr)
        except TypeError:
            params.fn = free_addr
        params.userData = 0  # free(NULL): safe no-op on every replay

        # Arm before instantiate so the recorder captures the host node's topology + fn name.
        _GraphDependencyRecorder().arm()
        x = torch.zeros(8, device="cuda")
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            x.add_(1.0)
        # raw_cuda_graph() is an int handle; pass it straight to the binding (no typed wrapper).
        ck(cudart.cudaGraphAddHostNode(graph.raw_cuda_graph(), [], 0, params))
        graph.instantiate()

        cfg = _ExperimentalConfig(
            custom_profiler_config='{"backend":"cuspy","enable_graph_dependencies":true}'
        )
        with TemporaryFileName(mode="w+") as trace_path:
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                experimental_config=cfg,
            ) as prof:
                for _ in range(5):
                    graph.replay()
                torch.cuda.synchronize()
            prof.export_chrome_trace(trace_path)
            gz = trace_path + ".gz"
            if os.path.exists(gz):
                with gzip.open(gz, "rt") as f:
                    data = json.load(f)
            else:
                with open(trace_path) as f:
                    data = json.load(f)

        host = [e for e in data["traceEvents"] if e.get("cat") == "graph_host_node"]
        self.assertGreater(len(host), 0)
        self.assertIn("host thread", host[0]["args"])
        # The grafted node is libc free; its symbol is recovered and names the span.
        self.assertEqual(host[0]["name"], "HostNode: free")
        self.assertEqual(host[0]["args"]["host fn"], "free")

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    @_isolated
    def test_cuspy_collection_repeated_lifecycle(self):
        from torch.profiler._cuspy import core as cuspy_core
        from torch.profiler._cuspy.observers.node_timer import NodeTimerObserver

        # Register/collect/unregister twice: the last observer leaving stops
        # Cuspy, so the second pass exercises the start-after-stop restart path.
        for _ in range(2):
            obs = NodeTimerObserver()
            self.assertTrue(obs.available)

            x = torch.randn(32, 32, device="cuda")
            y = torch.sigmoid(x)
            y.sum().item()
            torch.cuda.synchronize()

            cuspy = cuspy_core.Cuspy()
            cuspy.flush(sync=True)
            _gnode, start, _end, _stream = obs.drain()
            obs.close()

            self.assertGreater(len(start), 0)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    @_isolated
    def test_cuspy_multithread_runtime_thread_assignment(self):
        x1 = torch.randn(256, 256, device="cuda")
        x2 = torch.randn(256, 256, device="cuda")
        y1 = torch.randn(256, 256, device="cuda")
        y2 = torch.randn(256, 256, device="cuda")

        # Warm up kernel/runtime state so the profiled region is dominated by the
        # launches from the two worker threads.
        _ = torch.relu(x1 + y1)
        _ = torch.relu(x2 + y2)
        torch.cuda.synchronize()

        start_evt = threading.Event()

        def worker(name, x, y):
            start_evt.wait()
            with record_function(name):
                z = torch.relu(x + y)
                z.sum().item()
                torch.cuda.synchronize()

        cfg = _ExperimentalConfig(
            profile_all_threads=True,
            custom_profiler_config='{"backend":"cuspy"}',
        )

        with TemporaryFileName(mode="w+") as trace_path:
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                experimental_config=cfg,
            ) as prof:
                threads = [
                    threading.Thread(target=worker, args=("worker_a", x1, y1)),
                    threading.Thread(target=worker, args=("worker_b", x2, y2)),
                ]
                for thread in threads:
                    thread.start()
                start_evt.set()
                for thread in threads:
                    thread.join()

            prof.export_chrome_trace(trace_path)
            # cuspy writes the trace gzipped at <path>.gz (synchronously by default).
            gz = trace_path + ".gz"
            if os.path.exists(gz):
                with gzip.open(gz, "rt") as f:
                    data = json.load(f)
            else:
                with open(trace_path) as f:
                    data = json.load(f)

        events = data["traceEvents"]
        worker_tids = sorted(
            {
                e["tid"]
                for e in events
                if e.get("ph") == "X"
                and e.get("cat") == "user_annotation"
                and e.get("name") in {"worker_a", "worker_b"}
                and isinstance(e.get("tid"), int)
            }
        )
        launch_tids = sorted(
            {
                e["tid"]
                for e in events
                if e.get("ph") == "X"
                and e.get("cat") == "cuda_runtime"
                and e.get("name") == "cudaLaunchKernel"
                and isinstance(e.get("tid"), int)
            }
        )

        self.assertEqual(len(worker_tids), 2)
        self.assertGreater(len(launch_tids), 0)
        self.assertTrue(set(launch_tids).issubset(set(worker_tids)))

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    @_isolated
    def test_cuspy_runtime_thread_without_record_function(self):
        # Regression: CPU-side CUPTI records (cuda_runtime/cuda_driver) must land on the
        # issuing OS thread -- the same lane as their cpu_ops, matching kineto -- even
        # with NO record_function region. The thread map is otherwise only populated by
        # push_annotation (record_function); open_window captures the starting thread so
        # the bare path works too. A cuBLAS GEMM surfaces CUPTI's raw pthread-style
        # threadId, which without the capture lands on a phantom lane.
        import torch.nn as nn

        mlp = (
            nn.Sequential(nn.Linear(512, 2048), nn.GELU(), nn.Linear(2048, 512))
            .cuda()
            .eval()
        )
        x = torch.randn(32, 512, device="cuda")
        cfg = _ExperimentalConfig(
            custom_profiler_config='{"backend":"cuspy"}',
        )
        with TemporaryFileName(mode="w+") as trace_path:
            with (
                torch.no_grad(),
                profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    experimental_config=cfg,
                ) as prof,
            ):
                for _ in range(3):
                    mlp(x)
                torch.cuda.synchronize()
            prof.export_chrome_trace(trace_path)
            gz = trace_path + ".gz"
            if os.path.exists(gz):
                with gzip.open(gz, "rt") as f:
                    events = json.load(f)["traceEvents"]
            else:
                with open(trace_path) as f:
                    events = json.load(f)["traceEvents"]

        def tids(cat):
            return {
                e["tid"]
                for e in events
                if e.get("ph") == "X"
                and e.get("cat") == cat
                and isinstance(e.get("tid"), int)
            }

        cpu_tids = tids("cpu_op")
        runtime_tids = tids("cuda_runtime")
        self.assertGreater(len(cpu_tids), 0)
        self.assertGreater(len(runtime_tids), 0)
        # The CPU-side CUPTI records share the issuing thread with the cpu_ops (no
        # phantom CUPTI-threadId lane).
        self.assertTrue(runtime_tids.issubset(cpu_tids))

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    @_isolated
    def test_cuspy_trace_has_expected_events(self):
        cfg = _ExperimentalConfig(
            custom_profiler_config='{"backend":"cuspy"}',
        )
        with TemporaryFileName(mode="w+") as trace_path:
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                experimental_config=cfg,
            ) as prof:
                with record_function("cuspy_region"):
                    a = torch.randn(128, 128, device="cuda")
                    b = torch.randn(128, 128, device="cuda")
                    c = (a @ b).relu()
                    _ = c.cpu()
                    torch.cuda.synchronize()
            prof.export_chrome_trace(trace_path)
            # cuspy writes the trace gzipped at <path>.gz (synchronously by default).
            gz = trace_path + ".gz"
            if os.path.exists(gz):
                with gzip.open(gz, "rt") as f:
                    events = json.load(f)["traceEvents"]
            else:
                with open(trace_path) as f:
                    events = json.load(f)["traceEvents"]

        cats = {e.get("cat") for e in events if e.get("ph") == "X"}
        for expected in (
            "kernel",
            "cuda_runtime",
            "gpu_memcpy",
            "cpu_op",
            "user_annotation",
        ):
            self.assertIn(
                expected,
                cats,
                f"missing {expected}; got {sorted(c for c in cats if c)}",
            )

        kernels = [e for e in events if e.get("cat") == "kernel" and e.get("ph") == "X"]
        self.assertGreater(len(kernels), 0)
        self.assertTrue(all(e["dur"] > 0 for e in kernels))

        runtime_names = {
            e.get("name") for e in events if e.get("cat") == "cuda_runtime"
        }
        self.assertIn("cudaLaunchKernel", runtime_names)

        user_names = {
            e["name"]
            for e in events
            if e.get("cat") == "user_annotation" and e.get("ph") == "X"
        }
        self.assertIn("cuspy_region", user_names)

    @unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
    @_isolated
    def test_cuspy_observer_registration_failure_is_graceful(self):
        from torch.profiler._cuspy import core as cuspy_core

        cfg = _ExperimentalConfig(custom_profiler_config='{"backend":"cuspy"}')
        error = RuntimeError("simulated observer registration failure")
        with (
            patch.object(cuspy_core.Cuspy, "register", side_effect=error),
            self.assertLogs(
                "torch.profiler._cuspy.observers.base", level="WARNING"
            ) as logs,
            TemporaryFileName(mode="w+") as trace_path,
        ):
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                experimental_config=cfg,
            ) as prof:
                pass
            obs = prof._cuspy_profiler_observer
            self.assertTrue(obs is None or not obs.available)
            prof.export_chrome_trace(trace_path)
            prof.wait_for_exports()
        self.assertIn(str(error), logs.output[0])

    @unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    @_isolated
    def test_cuspy_zstd_export(self):
        import tempfile

        zstd = try_import("pyzstd") or try_import("zstandard")
        if zstd is None:
            self.skipTest("requires zstandard or pyzstd")

        cfg = _ExperimentalConfig(custom_profiler_config='{"backend":"cuspy"}')
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "trace.json.zst")
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                experimental_config=cfg,
            ) as prof:
                a = torch.randn(128, 128, device="cuda")
                (a @ a).relu().sum().item()
                torch.cuda.synchronize()
            prof.export_chrome_trace(path)
            self.assertFalse(os.path.exists(path + ".gz"))
            with zstd.open(path, "rt", encoding="utf-8") as f:
                trace = json.load(f)
            self.assertTrue(any(e.get("cat") == "kernel" for e in trace["traceEvents"]))

    @unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    @_isolated
    def test_cuspy_sync_export_default(self):
        # Default: the cuspy backend exports synchronously -- the merged file is
        # on disk when export_chrome_trace returns, wait_for_exports is a no-op, and no
        # background poll thread is spawned (the finalize runs on the calling thread).
        cfg = _ExperimentalConfig(custom_profiler_config='{"backend":"cuspy"}')
        with TemporaryFileName(mode="w+") as trace_path:
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                experimental_config=cfg,
            ) as prof:
                a = torch.randn(128, 128, device="cuda")
                (a @ a).relu().sum().item()
                torch.cuda.synchronize()
            obs = prof._cuspy_profiler_observer
            self.assertIsNotNone(obs)
            self.assertIsNone(obs._poll_thread)  # sync -> no background poller spawned
            prof.export_chrome_trace(trace_path)
            # Written before return (cuspy writes gzipped at <path>.gz).
            self.assertTrue(
                os.path.exists(trace_path + ".gz") or os.path.exists(trace_path)
            )
            prof.wait_for_exports()  # no-op in sync mode

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    @_isolated
    def test_cuspy_async_export_defers(self):
        # cuspy_async_export=true hands the export off: a background poll thread
        # is spawned and the file is written off-thread, joined by wait_for_exports.
        cfg = _ExperimentalConfig(
            custom_profiler_config=('{"backend":"cuspy","cuspy_async_export":true}'),
        )
        with TemporaryFileName(mode="w+") as trace_path:
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                experimental_config=cfg,
            ) as prof:
                a = torch.randn(128, 128, device="cuda")
                (a @ a).relu().sum().item()
                torch.cuda.synchronize()
            obs = prof._cuspy_profiler_observer
            self.assertIsNotNone(obs._poll_thread)  # async -> background poller running
            prof.export_chrome_trace(trace_path)
            prof.wait_for_exports()
            self.assertTrue(
                os.path.exists(trace_path + ".gz") or os.path.exists(trace_path)
            )

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    @_isolated
    def test_cuspy_record_shapes(self):
        cfg = _ExperimentalConfig(
            custom_profiler_config='{"backend":"cuspy"}',
        )

        def shaped_cpu_ops(record_shapes):
            with TemporaryFileName(mode="w+") as trace_path:
                with profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    record_shapes=record_shapes,
                    experimental_config=cfg,
                ) as prof:
                    a = torch.randn(64, 64, device="cuda")
                    (a @ a).relu()
                    torch.cuda.synchronize()
                prof.export_chrome_trace(trace_path)
                # cuspy writes the trace gzipped at <path>.gz (synchronously by default).
                gz = trace_path + ".gz"
                if os.path.exists(gz):
                    with gzip.open(gz, "rt") as f:
                        events = json.load(f)["traceEvents"]
                else:
                    with open(trace_path) as f:
                        events = json.load(f)["traceEvents"]
            return [
                e
                for e in events
                if e.get("cat") == "cpu_op" and "Input Dims" in e.get("args", {})
            ]

        # record_shapes is a CPU-side setting, so it must flow through Cuspy
        # backend just like the stock profiler.
        self.assertEqual(shaped_cpu_ops(record_shapes=False), [])
        self.assertGreater(len(shaped_cpu_ops(record_shapes=True)), 0)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_cuspy_matches_stock_op_and_kernel_names(self):
        # Run in a FRESH process. This test needs a stock (Kineto) CUDA baseline and
        # then a cuspy session, so it must start from a process that hasn't
        # touched CUPTI -- immune to whatever earlier tests did to this process's
        # CUPTI. Inside it, stock (Kineto) runs first, then cuptiFinalize() releases
        # CUPTI synchronously (rather than Kineto's async TEARDOWN_CUPTI, whose
        # deferred global finalize races and can deadlock Cuspy's teardown) so
        # the following Cuspy session can subscribe.
        import subprocess

        script = textwrap.dedent(
            """
            import gzip, json, os, tempfile
            import torch
            from torch.profiler import profile, ProfilerActivity
            from torch._C._profiler import _ExperimentalConfig

            def trace_summary(use_cuspy):
                cfg = _ExperimentalConfig(
                    custom_profiler_config='{"backend":"cuspy"}'
                    if use_cuspy else "")
                with tempfile.NamedTemporaryFile("w+", suffix=".json") as f:
                    with profile(
                        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                        experimental_config=cfg,
                    ) as prof:
                        a = torch.randn(128, 128, device="cuda")
                        b = torch.randn(128, 128, device="cuda")
                        (a @ b).relu().sum()
                        torch.cuda.synchronize()
                    prof.export_chrome_trace(f.name)
                    # cuspy writes the trace gzipped at <name>.gz (sync by default);
                    # stock writes <name> directly.
                    gz = f.name + ".gz"
                    if os.path.exists(gz):
                        events = json.load(gzip.open(gz))["traceEvents"]
                    else:
                        events = json.load(open(f.name))["traceEvents"]
                aten = {e["name"] for e in events
                        if e.get("cat") == "cpu_op"
                        and e.get("name", "").startswith("aten::")}
                nker = sum(1 for e in events
                           if e.get("cat") == "kernel" and e.get("ph") == "X")
                return aten, nker

            stock_ops, stock_kernels = trace_summary(False)
            # Synchronously release CUPTI from the stock (Kineto) session so
            # Cuspy can subscribe -- cuptiFinalize() now, with nothing else using
            # CUPTI, instead of Kineto's async TEARDOWN_CUPTI finalize (which races
            # and can deadlock Cuspy's teardown).
            from torch.profiler._cuspy.cupti_python import pylibcupti
            pylibcupti().finalize()
            cuspy_ops, cuspy_kernels = trace_summary(True)
            assert stock_kernels > 0, f"stock kernels={stock_kernels}"
            assert cuspy_kernels > 0, f"Cuspy kernels={cuspy_kernels}"
            assert cuspy_ops == stock_ops, (
                f"ops differ: only_stock={sorted(stock_ops - cuspy_ops)} "
                f"only_cuspy={sorted(cuspy_ops - stock_ops)}")
            print("OK", stock_kernels, cuspy_kernels)
            """
        )
        # The child inherits this process's libcupti (LD_PRELOAD/LD_LIBRARY_PATH) via
        # the environment.
        p = subprocess.run(
            [sys.executable, "-c", script],
            text=True,
            capture_output=True,
            timeout=120,
        )
        self.assertEqual(
            p.returncode,
            0,
            f"subprocess failed:\nstdout={p.stdout}\nstderr={p.stderr}",
        )
        self.assertIn("OK", p.stdout)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    def test_cuspy_kineto_parity(self):
        # In a FRESH process (clean CUPTI), profile a couple of representative models
        # under stock (Kineto) and then the cuspy backend, eager AND graphed,
        # and assert the aten-op set + kernel-name multiset are identical between the
        # two backends -- Cuspy must observe the same ops/kernels Kineto does.
        # Stock runs first; cuptiFinalize() then releases CUPTI so Cuspy can
        # subscribe. The child inherits this process's libcupti via the environment.
        import subprocess

        script = textwrap.dedent(
            """
            import gzip, json, os, tempfile
            import torch, torch.nn as nn
            from torch.profiler import profile, ProfilerActivity
            from torch._C._profiler import _ExperimentalConfig

            # HES (hardware events) must be armed before any CUDA context exists;
            # Cuspy must still produce kernel metadata identical to Kineto with it on.
            # Arm it first thing and assert no context exists yet -- a failure here means
            # the harness created a context too early (a test bug), distinct from HES
            # being unsupported on the platform (is_hes_enabled stays False -> SKIP_HES).
            HES = os.environ.get("PARITY_HES") == "1"
            if HES:
                assert not torch.cuda.is_initialized(), "CUDA context exists before HES arm"
                from torch.profiler._cuspy import core as cuspy_core
                from torch.profiler._cuspy.cupti_python import CuptiError
                try:
                    cuspy_core.enable_hes_early()
                except CuptiError as e:
                    # Skip only an explicit unsupported-platform result from the
                    # subscriber-scoped ENABLE_HES attribute; preserve other errors.
                    if (
                        "cuptiActivitySetAttribute_v2(ENABLE_HES) failed with "
                        "CUPTI_ERROR_NOT_SUPPORTED"
                    ) not in str(e):
                        raise
                    print("SKIP_HES"); raise SystemExit(0)
                if not cuspy_core.is_hes_enabled():
                    print("SKIP_HES"); raise SystemExit(0)

            def make_models():
                torch.manual_seed(0)
                mlp = nn.Sequential(nn.Linear(1024, 4096), nn.GELU(),
                                    nn.Linear(4096, 1024), nn.GELU(), nn.Linear(1024, 1024))
                enc = nn.TransformerEncoderLayer(d_model=512, nhead=8,
                        dim_feedforward=2048, batch_first=True, dropout=0.0)
                return {"mlp": (mlp.cuda().eval(), torch.randn(64, 1024, device="cuda")),
                        "transformer": (enc.cuda().eval(),
                                        torch.randn(8, 128, 512, device="cuda"))}

            def capture(model, inp):
                s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3): model(inp)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g): model(inp)
                return g

            def summary(model, inp, mode, use_cuspy):
                # The cuspy backend writes the trace gzipped at <path>.gz
                # (synchronously by default), so export then read the .gz.
                g = capture(model, inp) if mode == "graphed" else None
                cfg = _ExperimentalConfig(
                    custom_profiler_config='{"backend":"cuspy"}' if use_cuspy else "")
                with tempfile.NamedTemporaryFile("w+", suffix=".json") as f:
                    with torch.no_grad(), profile(
                        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                        experimental_config=cfg) as prof:
                        for _ in range(5):
                            g.replay() if mode == "graphed" else model(inp)
                        torch.cuda.synchronize()
                    prof.export_chrome_trace(f.name)
                    gz = f.name + ".gz"
                    if os.path.exists(gz):
                        ev = json.load(gzip.open(gz))["traceEvents"]; os.remove(gz)
                    else:
                        ev = json.load(open(f.name))["traceEvents"]
                aten = frozenset(e["name"] for e in ev
                    if e.get("cat") == "cpu_op" and e.get("name", "").startswith("aten::"))
                # name -> multiset of per-kernel launch configs. Excludes timing
                # (start/end/queued), backend-specific ids (correlation/graph), and
                # the occupancy fields kineto derives; the rest must match exactly.
                META = ("grid", "block", "registers per thread", "shared memory",
                        "device", "context", "channel", "channel_type")
                meta = {}
                for e in ev:
                    if e.get("cat") == "kernel" and e.get("ph") == "X":
                        a = e.get("args") or {}
                        key = tuple(tuple(a[k]) if isinstance(a.get(k), list)
                                    else a.get(k) for k in META)
                        d = meta.setdefault(e["name"], {})
                        d[key] = d.get(key, 0) + 1
                # Launch parity (eager): cudaLaunchKernel calls, and the ac2g flow arrows
                # that terminate at a GPU op (kernel/gpu_memset) -- one inbound launch
                # arrow per GPU op in both backends. (Kineto also draws arrows ending at
                # cuda_runtime correlation hops, which we deliberately ignore.)
                gpu_ops = [e for e in ev if e.get("ph") == "X"
                           and e.get("cat") in ("kernel", "gpu_memset")]
                launches = sum(1 for e in ev if e.get("ph") == "X"
                               and e.get("cat") == "cuda_runtime"
                               and e.get("name") == "cudaLaunchKernel")
                def _on_gpu(fe):
                    p, t, ts = fe.get("pid"), fe.get("tid"), fe.get("ts", 0)
                    return any(x.get("pid") == p and x.get("tid") == t
                               and x.get("ts", 0) <= ts <= x.get("ts", 0) + x.get("dur", 0)
                               for x in gpu_ops)
                arrows = sum(1 for e in ev if e.get("ph") in ("f", "t")
                             and e.get("cat") == "ac2g" and _on_gpu(e))
                launch = {"launches": launches, "arrows": arrows, "gpu_ops": len(gpu_ops)}
                return aten, meta, launch

            # Graphed mode profiles CUDA-graph replay, which needs
            # cudaGraphNodeGetToolsId (cuda-compat / new driver): without it node
            # correlation no-ops and, with HES on, cudaDeviceSynchronize wedges.
            # Run eager-only when the tools-id API is unusable.
            from torch.cuda._graph_annotations import _is_tools_id_unavailable
            if _is_tools_id_unavailable():
                print("SKIP_GRAPHED")
                MODES = ("eager",)
            else:
                MODES = ("eager", "graphed")
            models = make_models()

            def nkernels(meta):
                return sum(sum(c.values()) for c in meta.values())

            # HES is process-global and armed before CUDA init, which perturbs a stock
            # Kineto session (it drops activity records). So compare Cuspy against
            # stock only with HES off; the HES run instead emits its Cuspy metadata for
            # the parent to compare against the HES-off Cuspy (transitively == stock).
            if not HES:
                stock = {(n, mode): summary(m, i, mode, False)
                         for n, (m, i) in models.items() for mode in MODES}
                from torch.profiler._cuspy.cupti_python import pylibcupti
                pylibcupti().finalize()
            mon = {(n, mode): summary(m, i, mode, True)
                   for n, (m, i) in models.items() for mode in MODES}

            if not HES:
                for n in models:
                    for mode in MODES:
                        sa, sm, sx = stock[(n, mode)]; ma, mm, mx = mon[(n, mode)]
                        assert nkernels(sm) > 0, f"{n}/{mode}: no stock kernels"
                        assert nkernels(mm) > 0, f"{n}/{mode}: no Cuspy kernels"
                        assert sa == ma, (f"{n}/{mode} aten differ: "
                            f"only_stock={sorted(sa - ma)} only_mon={sorted(ma - sa)}")
                        # Parity on kernel names, per-kernel launch counts, AND launch
                        # config (grid/block/regs/shared/...) -- everything but timing.
                        assert sm == mm, (f"{n}/{mode} kernel metadata differ: "
                            f"name_only_stock={sorted(set(sm) - set(mm))} "
                            f"name_only_mon={sorted(set(mm) - set(sm))} "
                            f"config_diffs={ {k: (sm.get(k), mm.get(k)) for k in set(sm) & set(mm) if sm[k] != mm[k]} }")
                        if mode == "eager":
                            # One inbound launch arrow per GPU op in both backends, and
                            # cudaLaunchKernel counts match (graphed replays launch via a
                            # single cudaGraphLaunch, so this only holds eager).
                            assert sx["arrows"] == sx["gpu_ops"] == mx["arrows"] == mx["gpu_ops"], (
                                f"{n} launch-arrow parity: stock={sx} Cuspy={mx}")
                            assert sx["launches"] == mx["launches"], (
                                f"{n} cudaLaunchKernel parity: stock={sx} Cuspy={mx}")
            else:
                for n in models:
                    for mode in MODES:
                        assert nkernels(mon[(n, mode)][1]) > 0, f"{n}/{mode}: no Cuspy kernels"

            serial = {f"{n}|{mode}": {name: {repr(ck): cnt for ck, cnt in cfgs.items()}
                                      for name, cfgs in mon[(n, mode)][1].items()}
                      for n in models for mode in MODES}
            print("RESULT", json.dumps(serial))
            print("OK")
            """
        )
        # Run parity once with HES off and once with it on (the HES child self-skips
        # via SKIP_HES when the platform doesn't support hardware events). Each child
        # prints its Cuspy metadata after RESULT; the HES-on Cuspy must match the
        # HES-off Cuspy (which already matched stock above).
        import json

        captured = {}
        for hes in (False, True):
            env = dict(os.environ)
            if hes:
                env["PARITY_HES"] = "1"
            p = subprocess.run(
                [sys.executable, "-c", script],
                text=True,
                capture_output=True,
                timeout=300,
                env=env,
            )
            self.assertEqual(
                p.returncode,
                0,
                f"subprocess failed (hes={hes}):\nstdout={p.stdout}\nstderr={p.stderr}",
            )
            if hes and "SKIP_HES" in p.stdout:
                continue
            self.assertIn("OK", p.stdout)
            line = next(
                (ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")), None
            )
            self.assertIsNotNone(line, f"no RESULT line (hes={hes}):\n{p.stdout}")
            captured[hes] = json.loads(line[len("RESULT ") :])
        if True in captured:
            self.assertEqual(
                captured[False],
                captured[True],
                "Cuspy kernel metadata differs with HES enabled vs disabled",
            )

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    @unittest.skipUnless(
        SM100OrLater,
        "cuda_driver (cuLaunchKernelEx) activity is only emitted by the cuBLAS "
        "kernel-launch path on sm_100+; pre-sm_100 archs route launches through "
        "the runtime API and never surface a DRIVER record",
    )
    def test_cuspy_observed_kinds_present(self):
        # Every activity kind the ProfilerObserver subscribes to must surface in the
        # exported chrome trace. One workload exercises kernels, H2D/D2H memcpy, memset,
        # runtime + driver API, CUPTI overhead, record_function annotations (external
        # correlation), and -- with enable_cuda_sync_events -- CUDA synchronization +
        # event records (cuda_sync, with the wait_on join the trace validator checks).
        import subprocess

        script = textwrap.dedent(
            """
            import gzip, json, os, tempfile, collections
            import torch, torch.nn as nn
            from torch.profiler import profile, ProfilerActivity, record_function
            from torch._C._profiler import _ExperimentalConfig
            from torch.profiler._trace_validator import validate_trace

            mlp = nn.Sequential(nn.Linear(1024, 4096), nn.GELU(),
                                nn.Linear(4096, 1024), nn.GELU(),
                                nn.Linear(1024, 1024)).cuda().eval()

            def workload():
                x = torch.randn(64, 1024).cuda()          # H2D memcpy
                with record_function("region"):           # external correlation
                    y = mlp(x)                            # kernels/runtime/driver/memset
                y.cpu()                                    # D2H memcpy
                e = torch.cuda.Event(); e.record(); e.synchronize()
                torch.cuda.current_stream().wait_event(e)
                torch.cuda.synchronize()

            def categories(sync_on):
                cb = ('{"backend":"cuspy","enable_cuda_sync_events":true}'
                      if sync_on else '{"backend":"cuspy"}')
                cfg = _ExperimentalConfig(custom_profiler_config=cb)
                f = tempfile.NamedTemporaryFile("w+", suffix=".json", delete=False)
                with torch.no_grad(), profile(
                        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                        experimental_config=cfg) as prof:
                    for _ in range(3):
                        workload()
                    torch.cuda.synchronize()
                prof.export_chrome_trace(f.name)
                gz = f.name + ".gz"
                path = gz if os.path.exists(gz) else f.name
                ev = (json.load(gzip.open(gz)) if os.path.exists(gz)
                      else json.load(open(f.name)))["traceEvents"]
                cats = collections.Counter(e.get("cat") for e in ev if e.get("ph") == "X")
                ok, viol = validate_trace(path)
                os.remove(path)
                return cats, ok, [str(v) for v in viol]

            cats, ok, viol = categories(True)
            # CONCURRENT_KERNEL/MEMCPY/MEMSET/RUNTIME/DRIVER/OVERHEAD,
            # EXTERNAL_CORRELATION (-> user_annotation), SYNCHRONIZATION + CUDA_EVENT
            # (-> cuda_sync) must all be represented.
            expected = ["kernel", "gpu_memcpy", "gpu_memset", "cuda_runtime",
                        "cuda_driver", "overhead", "user_annotation",
                        "gpu_user_annotation", "cuda_sync"]
            missing = [c for c in expected if not cats.get(c)]
            assert not missing, f"missing categories {missing}; got {dict(cats)}"
            assert ok, f"trace validator failed: {viol}"

            from torch.profiler._cuspy.cupti_python import pylibcupti
            pylibcupti().finalize()
            off, _, _ = categories(False)
            assert not off.get("cuda_sync"), f"cuda_sync without opt-in: {dict(off)}"
            print("OK", dict(cats))
            """
        )
        p = subprocess.run(
            [sys.executable, "-c", script], text=True, capture_output=True, timeout=300
        )
        self.assertEqual(
            p.returncode, 0, f"subprocess failed:\nstdout={p.stdout}\nstderr={p.stderr}"
        )
        self.assertIn("OK", p.stdout)

    def _assert_schedule_delayed_warmup_and_active_tail(
        self, *, async_export: bool, with_post_window_gpu: bool = True
    ) -> None:
        if async_export and not with_post_window_gpu:
            # Deliver CUPTI records naturally without calling cudaDeviceSynchronize()
            # after close_window(), so join(force=False) exercises the idle-GPU grace
            # path rather than the post-boundary device-sync shortcut.
            from torch.profiler._cuspy import core as cuspy_core

            cuspy_core.configure(
                background_flush_period_s=0.02,
                background_drain_period_s=0.02,
            )
        cfg = _ExperimentalConfig(
            custom_profiler_config=json.dumps(
                {"backend": "cuspy", "cuspy_async_export": async_export}
            ),
        )
        x = torch.ones(4096, device="cuda")
        # Pre-warm ops before profiling so lazy kernel module loading does not
        # eat into the sleep windows inside the isolated subprocess.
        torch.atan(x)
        torch.sin(x)
        torch.cos(x)
        torch.tanh(x)
        torch.cuda.synchronize()
        with TemporaryFileName(mode="w+", suffix=".json.gz") as trace_path:
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                schedule=torch.profiler.schedule(wait=0, warmup=1, active=1, repeat=1),
                experimental_config=cfg,
            ) as prof:
                # Warmup step (ProfilerStep#0): GPU sleep pushes atan past open_window().
                torch.cuda._sleep(50_000_000)
                torch.atan(x)
                prof.step()
                # Active step (ProfilerStep#1): synchronize so warmup's atan executes
                # strictly inside [open_window, close_window) on the GPU, then queue two
                # tail kernels behind a sleep so both execute after close_window().
                torch.cuda.synchronize()
                torch.cuda._sleep(50_000_000)
                torch.sin(x)
                torch.cos(x)
                prof.step()
            if with_post_window_gpu:
                # Launch a post-window kernel before exporting so both sync and async
                # modes exercise post-window exclusion (and async covers immediately).
                torch.tanh(x)
            if with_post_window_gpu or not async_export:
                torch.cuda.synchronize()
            prof.export_chrome_trace(trace_path)
            if async_export:
                obs = prof.take_pending_cuspy_export()
                self.assertIsNotNone(obs)
                if with_post_window_gpu:
                    # Deliver buffered records to the observer, then let the background
                    # poller cover and finalize the window naturally (no force fallback).
                    obs._cuspy.flush(sync=True)
                t0 = time.monotonic()
                obs.join(force=False, timeout_s=5.0)
                self.assertLess(time.monotonic() - t0, 4.0)
            with gzip.open(trace_path, "rt") as f:
                events = json.load(f)["traceEvents"]

        gpu_steps = {
            e["name"]
            for e in events
            if e.get("cat") == "gpu_user_annotation"
            and str(e.get("name", "")).startswith("ProfilerStep#")
        }
        kernels = [e for e in events if e.get("cat") == "kernel"]
        kernel_names = [str(e.get("name", "")).lower() for e in kernels]
        self.assertEqual(gpu_steps, {"ProfilerStep#1"})
        sin_kernels = [e for e in kernels if "sin" in str(e.get("name", "")).lower()]
        self.assertTrue(sin_kernels, kernel_names)
        self.assertTrue(any("cos" in n for n in kernel_names), kernel_names)
        self.assertFalse(any("atan" in n for n in kernel_names), kernel_names)
        self.assertFalse(any("tanh" in n for n in kernel_names), kernel_names)
        # Confirm the active tail actually ran on GPU after ProfilerStep#1 ended on CPU.
        cpu_step1 = [
            e
            for e in events
            if e.get("cat") == "user_annotation" and e.get("name") == "ProfilerStep#1"
        ]
        self.assertTrue(cpu_step1)
        cpu_step1_end = max(e["ts"] + e.get("dur", 0) for e in cpu_step1)
        self.assertGreater(sin_kernels[0]["ts"], cpu_step1_end)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    @_isolated
    def test_schedule_delayed_warmup_and_active_tail_no_step_leak(self) -> None:
        self._assert_schedule_delayed_warmup_and_active_tail(async_export=False)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    @_isolated
    def test_schedule_delayed_warmup_and_active_tail_no_step_leak_async_export(
        self,
    ) -> None:
        self._assert_schedule_delayed_warmup_and_active_tail(async_export=True)

    @unittest.skipIf(not TEST_CUPTI_V13_5, "requires CUDA >= 13.5 + libcupti >= 13.5")
    @_isolated
    def test_schedule_async_export_no_post_window_gpu_work(self) -> None:
        self._assert_schedule_delayed_warmup_and_active_tail(
            async_export=True, with_post_window_gpu=False
        )


@instantiate_parametrized_tests
class TestCuspyPftrace(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
    @unittest.skipIf(
        try_import("torch.profiler._cuspy._cupti_stubs") is None,
        "requires native .pftrace support",
    )
    @parametrize(
        "annotation",
        [
            None,
            {
                "record_function": "copy_region",
                "memory bandwidth (GB/s)": "annotation",
            },
        ],
    )
    @parametrize(
        "suffix, include_copy_kinds",
        [("json", True), ("pftrace.gz", True), ("pftrace.gz", False)],
    )
    @parametrize(
        "copy_bytes, durations_ns, expected",
        [
            ([4096, 1024], [2000, 2000], [2.048, 0.512]),
            ([1, 1], [3, 10**12], [1 / 3, 1e-12]),
            ([0], [1000], [0.0]),
            ([4096], [0], [None]),
            ([1024, 4096, 4096], [2000, 0, -1000], [0.512, None, None]),
        ],
    )
    def test_pftrace_memcpy_bandwidth(
        self, annotation, suffix, include_copy_kinds, copy_bytes, durations_ns, expected
    ):
        import tempfile

        import numpy as np

        from torch.profiler._cuspy.trace import merge_trace_window_into_chrome_trace

        n = len(copy_bytes)
        starts = np.arange(n, dtype=np.int64) * 10000 + 1000
        columns = {
            key: np.full(n, value, dtype=np.int64)
            for key, value in {
                "device_id": 0,
                "context_id": 1,
                "stream_id": 7,
                "correlation_id": 50,
                "graph_id": 0,
                "graph_node_id": 0,
                "copy_kind": 1,
                "src_kind": 2,
                "dst_kind": 3,
                "flags": 0,
                "channel": 0,
                "channel_type": 0,
            }.items()
        }
        columns.update(
            {
                "start_ns": starts,
                "end_ns": starts + np.array(durations_ns, dtype=np.int64),
                "bytes": np.array(copy_bytes, dtype=np.int64),
                "annotation": np.array([annotation] * n, dtype=object),
            }
        )
        if not include_copy_kinds:
            for key in ("copy_kind", "src_kind", "dst_kind"):
                columns.pop(key)
        window = {"columns": {"gpu_memcpy": columns}, "user_annotations": {}}
        key = "memory bandwidth (GB/s)"
        with tempfile.TemporaryDirectory() as directory:
            cpu_path = os.path.join(directory, "cpu.json")
            with open(cpu_path, "w") as f:
                json.dump({"baseTimeNanoseconds": 0, "traceEvents": []}, f)
            output_path = os.path.join(directory, "out." + suffix)
            merge_trace_window_into_chrome_trace(cpu_path, output_path, window)
            if suffix == "json":
                with open(output_path) as f:
                    events = json.load(f)["traceEvents"]
                extras = [e["args"] for e in events if e.get("cat") == "gpu_memcpy"]
            else:
                extras = list(
                    _pftrace_render_stage_extra(_pftrace_packets(output_path)).values()
                )

        self.assertEqual(len(extras), n)
        for args, num_bytes, bandwidth in zip(extras, copy_bytes, expected):
            self.assertEqual(int(args["bytes"]), num_bytes)
            if bandwidth is None:
                self.assertNotIn(key, args)
            else:
                self.assertEqual(float(args[key]), bandwidth)
                if suffix == "json":
                    self.assertIsInstance(args[key], float)
            if annotation is not None:
                self.assertEqual(args["record_function"], "copy_region")

    @staticmethod
    def _copy_render_columns():
        import numpy as np

        def columns(starts, stream):
            ts = np.array(starts, dtype=np.int64)
            return {
                "start_ns": ts,
                "end_ns": ts + 100,
                "device_id": np.zeros(len(ts), dtype=np.int64),
                "stream_id": np.full(len(ts), stream, dtype=np.int64),
            }

        kernel = columns([100, 300], 7)
        kernel["name"] = np.array(["kernel_a", "kernel_a"], dtype=object)
        copies = columns([500, 700, 900, 1100], 8)
        copies.update(
            {
                "bytes": np.full(4, 4096, dtype=np.int64),
                "copy_kind": np.array([1, 1, 8, 8], dtype=np.int64),
                "src_kind": np.array([2, 2, 3, 3], dtype=np.int64),
                "dst_kind": np.full(4, 3, dtype=np.int64),
            }
        )
        return {
            "kernel": kernel,
            "gpu_memcpy": copies,
            "gpu_memset": columns([1300], 9),
        }

    @staticmethod
    def _copy_render_payload(columns):
        import numpy as np

        from torch.profiler._cuspy.trace import _build_render_stages

        n = sum(len(c["start_ns"]) for c in columns.values())
        names = []
        render = _build_render_stages(
            columns,
            1,
            {},
            names,
            np.arange(1, n + 1, dtype=np.uint64),
            (np.zeros(n + 1, dtype=np.int64), np.empty(0, dtype=np.uint64)),
        )
        return names, render

    @unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
    @unittest.skipIf(
        try_import("torch.profiler._cuspy._cupti_stubs") is None,
        "requires native .pftrace support",
    )
    @parametrize("bytes_mode", ["present", "missing", "none"])
    @parametrize("annotated", [False, True])
    def test_pftrace_copy_bandwidth_native(self, bytes_mode, annotated):
        import numpy as np

        from torch._C._profiler import _cuspy as native
        from torch.profiler._cuspy import trace

        columns = self._copy_render_columns()
        copies = columns["gpu_memcpy"]
        copies["bytes"] = np.array([1, 1, 0, 4096], dtype=np.int64)
        copies["end_ns"] = copies["start_ns"] + np.array(
            [3, 10**12, 100, 0], dtype=np.int64
        )
        include_bytes = bytes_mode == "present"
        if bytes_mode == "missing":
            copies.pop("bytes")
        elif bytes_mode == "none":
            copies["bytes"] = None
        if annotated:
            copies["annotation"] = np.array(
                [{"record_function": "copy_region"}] * 4, dtype=object
            )
        with patch.object(
            trace,
            "_memory_bandwidth_args",
            side_effect=AssertionError("Python bandwidth"),
        ):
            names, render = self._copy_render_payload(columns)
        self.assertEqual(render[9], (2, 4) if include_bytes else None)
        if not annotated:
            self.assertEqual(render[7][1], b"")
        raw = gzip.decompress(native.encode_pftrace(0, [], names, [], [], render))
        packets = [v for fn, _wt, v in _pb_fields(raw) if fn == 1]
        extras = _pftrace_render_stage_extra(packets)
        self.assertEqual(set(extras), set(range(1, 8)))
        expected = {3: 1 / 3, 4: 1e-12, 5: 0.0} if include_bytes else {}
        for event_id, args in extras.items():
            key = "memory bandwidth (GB/s)"
            if event_id in expected:
                self.assertEqual(float(args[key]), expected[event_id])
            else:
                self.assertNotIn(key, args)
        if include_bytes:
            self.assertEqual(extras[5]["bytes"], "0")

    @unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
    @unittest.skipIf(
        try_import("torch.profiler._cuspy._cupti_stubs") is None,
        "requires native .pftrace support",
    )
    @parametrize(
        "rows, message",
        [
            ((0,), "2-tuple"),
            ((0, 1, 2), "2-tuple"),
            ((-1, 1), "nonnegative"),
            ((0, -1), "nonnegative"),
            ((8, 0), "exceeds"),
            ((6, 2), "exceeds"),
        ],
    )
    def test_pftrace_copy_bandwidth_invalid_range(self, rows, message):
        from torch._C._profiler import _cuspy as native

        names, render = self._copy_render_payload(self._copy_render_columns())
        render = (*render[:9], rows)
        with self.assertRaisesRegex(ValueError, message):
            native.encode_pftrace(0, [], names, [], [], render)

    @unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
    @parametrize("include_copies", [False, True])
    def test_render_copy_metadata_fast_path(self, include_copies):
        from torch.profiler._cuspy import trace

        columns = self._copy_render_columns()
        if not include_copies:
            columns = {"kernel": columns["kernel"]}
        with patch.object(trace, "_memcpy_name", wraps=trace._memcpy_name) as naming:
            names, render = self._copy_render_payload(columns)
        self.assertEqual(naming.call_count, 2 if include_copies else 0)
        self.assertEqual(render[7][1], b"")
        self.assertEqual(render[7][0].tolist(), [0] * (len(render[2][0]) + 1))
        expected = ["kernel_a", "kernel_a"]
        if include_copies:
            expected += [
                "Memcpy HtoD (Pinned -> Device)",
                "Memcpy HtoD (Pinned -> Device)",
                "Memcpy DtoD (Device -> Device)",
                "Memcpy DtoD (Device -> Device)",
                None,
            ]
        self.assertEqual(
            [names[i - 1] if i else None for i in render[2][7].tolist()], expected
        )
        self.assertEqual(len(render[8]), 3 if include_copies else 0)

    @unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
    @parametrize("shape", [(1,), (4, 1)])
    def test_render_copy_metadata_invalid_shape(self, shape):
        import numpy as np

        columns = self._copy_render_columns()
        columns["gpu_memcpy"]["src_kind"] = np.zeros(shape, dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "one value per event"):
            self._copy_render_payload(columns)

    @unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
    @parametrize(
        "kind_rows, expected_ids, added_names",
        [
            ([], [], []),
            (
                [(8, 3, 3), (1, 2, 3), (8, 3, 3), (2, 3, 2)],
                [3, 2, 3, 4],
                ["Memcpy DtoD (Device -> Device)", "Memcpy DtoH (Device -> Pinned)"],
            ),
            (
                [(255, 255, 255), (0, 99, 99)],
                [3, 3],
                ["Memcpy <unknown> (Unrecognized -> Unrecognized)"],
            ),
            (
                [(999, 999, 999), (-1, -1, -1)],
                [3, 3],
                ["Memcpy <unknown> (Unrecognized -> Unrecognized)"],
            ),
        ],
    )
    def test_memcpy_names_preserve_first_seen_ids(
        self, kind_rows, expected_ids, added_names
    ):
        import numpy as np

        from torch.profiler._cuspy.trace import _intern_memcpy_names

        columns = [
            np.array([row[i] for row in kind_rows], dtype=np.int64) for i in range(3)
        ]
        names = ["existing", "Memcpy HtoD (Pinned -> Device)"]
        expected_names = names + added_names
        name_to_iid = {name: i for i, name in enumerate(names)}
        ids = _intern_memcpy_names(columns, name_to_iid, names)
        self.assertEqual(ids.tolist(), expected_ids)
        self.assertEqual(ids.dtype, np.dtype(np.uint64))
        self.assertEqual(names, expected_names)
        self.assertEqual(
            name_to_iid, {name: i for i, name in enumerate(expected_names)}
        )

    @unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
    @unittest.skipIf(
        try_import("torch.profiler._cuspy._cupti_stubs") is None,
        "requires native .pftrace support",
    )
    @parametrize("annotated", [False, True])
    @parametrize("missing_src", [False, True])
    def test_pftrace_copy_metadata_mixed_stages(self, annotated, missing_src):
        import numpy as np

        columns = self._copy_render_columns()
        copies = columns["gpu_memcpy"]
        if missing_src:
            del copies["src_kind"]
        if annotated:
            copies["annotation"] = np.array(
                [{"record_function": "copy_region", "copy kind": "annotation"}] * 4,
                dtype=object,
            )
        names, render = self._copy_render_payload(columns)
        encoded = gzip.decompress(
            torch._C._profiler._cuspy.encode_pftrace(0, [], names, [], [], render)
        )
        packets = [v for fn, _wt, v in _pb_fields(encoded) if fn == 1]
        extras = _pftrace_render_stage_extra(packets)
        self.assertEqual(len(extras), 7)
        for event_id in (1, 2, 7):
            for key in ("copy kind", "src kind", "dst kind"):
                self.assertNotIn(key, extras[event_id])
        for event_id, direction, source in (
            (3, "HtoD", "pinned"),
            (4, "HtoD", "pinned"),
            (5, "DtoD", "device"),
            (6, "DtoD", "device"),
        ):
            args = extras[event_id]
            self.assertEqual(args["copy kind"], direction)
            self.assertEqual(args["dst kind"], "device")
            self.assertEqual(args["bytes"], "4096")
            if missing_src:
                self.assertNotIn("src kind", args)
            else:
                self.assertEqual(args["src kind"], source)
            if annotated:
                self.assertEqual(args["record_function"], "copy_region")

    @unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
    @unittest.skipIf(
        try_import("torch.profiler._cuspy._cupti_stubs") is None,
        "requires native .pftrace support",
    )
    @parametrize(
        "entry, message",
        [
            (("copy kind", 0, None), "4-tuple"),
            (("copy kind", -1, (1,), {}), "offset must be nonnegative"),
            (("copy kind", 1, (7,), {}), "values exceed the render-stage rows"),
            (("copy kind", 0, (2, 2), {}), "values must be one-dimensional"),
        ],
    )
    def test_pftrace_copy_metadata_invalid_column(self, entry, message):
        import numpy as np

        names, render = self._copy_render_payload(self._copy_render_columns())
        if len(entry) == 4:
            key, offset, shape, mapping = entry
            spec = (key, offset, np.zeros(shape, np.int64), mapping)
        else:
            spec = (entry[0], entry[1], np.zeros(1, np.int64))
        render = (*render[:8], [spec])
        with self.assertRaisesRegex(ValueError, message):
            torch._C._profiler._cuspy.encode_pftrace(0, [], names, [], [], render)

    @unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
    @unittest.skipIf(
        try_import("torch.profiler._cuspy._cupti_stubs") is None,
        "requires native .pftrace support",
    )
    def test_pftrace_copy_metadata_sparse_enum_names(self):
        import numpy as np

        names, render = self._copy_render_payload(self._copy_render_columns())
        values = np.array([-1, 0, 5, 300, 999], dtype=np.int64)
        mapping = {-1: "neg", 0: "zero", 5: "", 300: "high"}
        render = (*render[:8], [("custom kind", 1, values, mapping)])
        encoded = gzip.decompress(
            torch._C._profiler._cuspy.encode_pftrace(0, [], names, [], [], render)
        )
        packets = [v for fn, _wt, v in _pb_fields(encoded) if fn == 1]
        extras = _pftrace_render_stage_extra(packets)
        self.assertEqual(
            [extras[eid]["custom kind"] for eid in range(2, 7)],
            ["neg", "zero", "", "high", "999"],
        )

    @unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
    @unittest.skipIf(
        try_import("torch.profiler._cuspy._cupti_stubs") is None,
        "requires native .pftrace support",
    )
    @parametrize(
        "annotation",
        [None, {"record_function": "copy_region", "copy kind": "annotation"}],
    )
    @parametrize(
        "copy_kind, src_kind, dst_kind, expected, expected_name",
        [
            (
                1,
                1,
                3,
                ("HtoD", "pageable", "device"),
                "Memcpy HtoD (Pageable -> Device)",
            ),
            (1, 2, 3, ("HtoD", "pinned", "device"), "Memcpy HtoD (Pinned -> Device)"),
            (
                2,
                3,
                1,
                ("DtoH", "device", "pageable"),
                "Memcpy DtoH (Device -> Pageable)",
            ),
            (2, 3, 2, ("DtoH", "device", "pinned"), "Memcpy DtoH (Device -> Pinned)"),
            (3, 1, 4, ("HtoA", "pageable", "array"), "Memcpy HtoA (Pageable -> Array)"),
            (4, 4, 1, ("AtoH", "array", "pageable"), "Memcpy AtoH (Array -> Pageable)"),
            (5, 4, 4, ("AtoA", "array", "array"), "Memcpy AtoA (Array -> Array)"),
            (6, 4, 3, ("AtoD", "array", "device"), "Memcpy AtoD (Array -> Device)"),
            (7, 3, 4, ("DtoA", "device", "array"), "Memcpy DtoA (Device -> Array)"),
            (8, 3, 3, ("DtoD", "device", "device"), "Memcpy DtoD (Device -> Device)"),
            (
                8,
                5,
                6,
                ("DtoD", "managed", "device_static"),
                "Memcpy DtoD (Managed -> Device Static)",
            ),
            (
                8,
                6,
                7,
                ("DtoD", "device_static", "managed_static"),
                "Memcpy DtoD (Device Static -> Managed Static)",
            ),
            (
                9,
                1,
                2,
                ("HtoH", "pageable", "pinned"),
                "Memcpy HtoH (Pageable -> Pinned)",
            ),
            (10, 3, 3, ("PtoP", "device", "device"), "Memcpy PtoP (Device -> Device)"),
            (
                0,
                0,
                0,
                (0, "unknown", "unknown"),
                "Memcpy <unknown> (Unknown -> Unknown)",
            ),
            (
                99,
                98,
                97,
                (99, 98, 97),
                "Memcpy <unknown> (Unrecognized -> Unrecognized)",
            ),
        ],
    )
    def test_pftrace_memcpy_direction(
        self, annotation, copy_kind, src_kind, dst_kind, expected, expected_name
    ):
        import tempfile

        import numpy as np

        from torch.profiler._cuspy.trace import merge_trace_window_into_chrome_trace

        def i64(value):
            return np.array([value, value], dtype=np.int64)

        columns = {
            "gpu_memcpy": {
                "start_ns": np.array([1000, 3000], dtype=np.int64),
                "end_ns": np.array([2000, 4000], dtype=np.int64),
                "device_id": i64(0),
                "context_id": i64(1),
                "stream_id": i64(7),
                "correlation_id": i64(50),
                "graph_id": i64(1),
                "graph_node_id": i64(101),
                "annotation": np.array([annotation, annotation], dtype=object),
                "bytes": i64(4096),
                "copy_kind": np.array([copy_kind, 8], dtype=np.int64),
                "src_kind": np.array([src_kind, 3], dtype=np.int64),
                "dst_kind": np.array([dst_kind, 3], dtype=np.int64),
                "flags": i64(0),
                "channel": i64(0),
                "channel_type": i64(0),
            },
        }
        window = {"columns": columns, "user_annotations": {}}
        keys = ("copy kind", "src kind", "dst kind")
        expected_copies = [expected, ("DtoD", "device", "device")]
        expected_names = [expected_name, "Memcpy DtoD (Device -> Device)"]

        with tempfile.TemporaryDirectory() as directory:
            cpu_path = os.path.join(directory, "cpu.json")
            with open(cpu_path, "w") as f:
                json.dump({"baseTimeNanoseconds": 0, "traceEvents": []}, f)
            json_path = os.path.join(directory, "out.json")
            merge_trace_window_into_chrome_trace(cpu_path, json_path, window)
            with open(json_path) as f:
                chrome_events = json.load(f)["traceEvents"]
            copy_events = [e for e in chrome_events if e.get("cat") == "gpu_memcpy"]
            self.assertEqual(len(copy_events), 2)
            self.assertEqual([e["name"] for e in copy_events], expected_names)
            self.assertEqual(
                [tuple(e["args"][key] for key in keys) for e in copy_events],
                expected_copies,
            )

            pftrace_path = os.path.join(directory, "out.pftrace.gz")
            merge_trace_window_into_chrome_trace(cpu_path, pftrace_path, window)
            packets = _pftrace_packets(pftrace_path)
            stages = _pftrace_render_stage_extra(packets)

        names = {}
        render_events = []
        for packet in packets:
            for fn, _wt, value in _pb_fields(packet):
                if fn == 12:  # TracePacket.interned_data
                    for ifn, _iwt, interned in _pb_fields(value):
                        if ifn == 2:  # InternedData.event_names
                            entry = {n: v for n, _w, v in _pb_fields(interned)}
                            names[entry[1]] = entry[2].decode()
                elif fn == 53:  # TracePacket.gpu_render_stage_event
                    render_events.append({n: v for n, _w, v in _pb_fields(value)})
        self.assertEqual([names[event[20]] for event in render_events], expected_names)
        for event in render_events:
            self.assertNotIn(19, event)  # kernel_iid
            self.assertNotIn(21, event)  # launch

        self.assertEqual(len(stages), 2)
        self.assertEqual(
            [tuple(args[key] for key in keys) for args in stages.values()],
            [tuple(map(str, values)) for values in expected_copies],
        )
        for args in stages.values():
            self.assertEqual(args["bytes"], "4096")
            if annotation is None:
                self.assertNotIn("record_function", args)
            else:
                self.assertEqual(args["record_function"], "copy_region")

    @staticmethod
    def _encode_csr(column, offsets, values, n=2):
        import numpy as np

        ts = np.arange(n, dtype=np.int64) + 1000
        ids = np.ones(n, dtype=np.uint64)
        group = [ts, ts + 10, ids, ids, [], [], [], [], None, None, None]
        stages = [
            ts,
            ts + 10,
            np.arange(1, n + 1, dtype=np.int64),
            ts,
            ids,
            ids,
            ids,
            None,
            None,
        ]
        render = [[], [], tuple(stages), [], None, None, None, None]
        csr = (offsets, values)
        if column == "json_annos":
            group[7] = [csr]
        elif column == "gpu_corr":
            group[9] = csr
        elif column == "event_wait":
            stages[8] = csr
            render[2] = tuple(stages)
        else:
            render[7] = csr
        return gzip.decompress(
            torch._C._profiler._cuspy.encode_pftrace(
                0,
                [(1, 0, True, 1, 1, "proc")],
                ["op"],
                [],
                [tuple(group)],
                tuple(render),
            )
        )

    @unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
    def test_csr_offsets_overflow(self):
        import numpy as np

        from torch.profiler._cuspy.trace import _csr_offsets

        offsets = _csr_offsets([range(2**31 - 1), range(8), range(0)])
        self.assertEqual(offsets.dtype, np.dtype(np.int64))
        self.assertEqual(offsets.tolist(), [0, 2**31 - 1, 2**31 + 7, 2**31 + 7])

    @unittest.skipIf(
        try_import("torch.profiler._cuspy._cupti_stubs") is None,
        "requires native .pftrace support",
    )
    @parametrize("column", ["json_annos", "gpu_corr", "event_wait", "render metadata"])
    @parametrize("dtype", ["int32", "int64"])
    @parametrize("n", [0, 2])
    @parametrize("layout", ["contiguous", "unaligned", "strided"])
    def test_pftrace_csr_valid(self, column, dtype, n, layout):
        import numpy as np

        if column in ("json_annos", "render metadata"):
            blobs = [b'{"csr_a":1}', b'{"csr_b":2}'][:n]
            offsets = np.array(
                [0] + list(np.cumsum([len(b) for b in blobs])), dtype=dtype
            )
            values = b"".join(blobs)
        else:
            offsets = np.arange(n + 1, dtype=dtype)
            values = np.array([123, 456][:n], dtype=np.int64)
        if layout == "unaligned":
            aligned = offsets
            offsets = np.ndarray(
                aligned.shape,
                dtype=aligned.dtype,
                buffer=bytearray(aligned.nbytes + 1),
                offset=1,
            )
            offsets[:] = aligned
        elif layout == "strided":
            offsets = np.repeat(offsets, 2)[::2]
        raw = self._encode_csr(column, offsets, values, n)
        packets = [v for fn, _wt, v in _pb_fields(raw) if fn == 1]
        if column == "render metadata":
            expected = {
                i + 1: {f"csr_{name}": str(i + 1)}
                for i, name in enumerate(["a", "b"][:n])
            }
            self.assertEqual(_pftrace_render_stage_extra(packets), expected)
        elif column == "json_annos":
            events = [v for p in packets for fn, _wt, v in _pb_fields(p) if fn == 11]
            annotations = [
                [
                    {fn: v for fn, _wt, v in _pb_fields(a)}
                    for fn, _wt, a in _pb_fields(e)
                    if fn == 4
                ]
                for e in events
                if any(fn == 4 for fn, _wt, _v in _pb_fields(e))
            ]
            self.assertEqual(
                annotations, [[{10: b"csr_a", 4: 1}], [{10: b"csr_b", 4: 2}]][:n]
            )
        elif column == "event_wait":
            stages = [v for p in packets for fn, _wt, v in _pb_fields(p) if fn == 53]
            waits = [[v for fn, _wt, v in _pb_fields(s) if fn == 18] for s in stages]
            self.assertEqual(waits, [[v] for v in values.tolist()])
        else:
            events = [v for p in packets for fn, _wt, v in _pb_fields(p) if fn == 11]
            corrs = [v for e in events for fn, _wt, v in _pb_fields(e) if fn == 3000]
            submitted = [[v for fn, _wt, v in _pb_fields(c) if fn == 1] for c in corrs]
            self.assertEqual(submitted, [[v] for v in values.tolist()])

    @parametrize("column", ["json_annos", "gpu_corr", "event_wait", "render metadata"])
    @parametrize(
        "offsets, error",
        [
            ([], r"n \+ 1"),
            ([0, 1], r"n \+ 1"),
            ([0, 1, 2, 3], r"n \+ 1"),
            ([[0, 1, 2]], "one-dimensional"),
            ([1, 1, 2], "start at zero"),
            ([-2147483638, -2147483631, -2147483624], "start at zero"),
            ([0, -1, 2], "non-decreasing"),
            ([0, 3, 2], "non-decreasing"),
            ([0, 1, 1], "data length"),
            ([0, 1, 3], "data length"),
            ([0, 1, 2**32 + 2], "data length"),
        ],
    )
    def test_pftrace_csr_invalid(self, column, offsets, error):
        import numpy as np

        values = (
            b"{}"
            if column in ("json_annos", "render metadata")
            else np.ones(2, dtype=np.int64)
        )
        with self.assertRaisesRegex(ValueError, f"{column}.*{error}"):
            self._encode_csr(column, np.array(offsets, dtype=np.int64), values)

    @staticmethod
    def _kernel_shmem_columns():
        import numpy as np

        # Kernel 0: static + dynamic (16 + 2048 = 2064)
        # Kernel 1: static only (16 + 0 = 16)
        # Kernel 2: zero shared memory (0 + 0 = 0, explicitly emitted on kernel launches)
        return {
            "start_ns": np.array([1000, 2000, 3000], dtype=np.int64),
            "end_ns": np.array([1500, 2500, 3500], dtype=np.int64),
            "device_id": np.zeros(3, dtype=np.int64),
            "context_id": np.ones(3, dtype=np.int64),
            "stream_id": np.full(3, 7, dtype=np.int64),
            "correlation_id": np.array([1, 2, 3], dtype=np.int64),
            "name": np.array(["k_both", "k_static", "k_zero"], dtype=object),
            "grid_x": np.ones(3, dtype=np.int64),
            "grid_y": np.ones(3, dtype=np.int64),
            "grid_z": np.ones(3, dtype=np.int64),
            "block_x": np.full(3, 128, dtype=np.int64),
            "block_y": np.ones(3, dtype=np.int64),
            "block_z": np.ones(3, dtype=np.int64),
            "registers_per_thread": np.full(3, 32, dtype=np.int64),
            "static_shared_memory": np.array([16, 16, 0], dtype=np.int64),
            "dynamic_shared_memory": np.array([2048, 0, 0], dtype=np.int64),
            "priority": np.zeros(3, dtype=np.int64),
            "queued": np.zeros(3, dtype=np.int64),
            "channel": np.zeros(3, dtype=np.int64),
            "channel_type": np.zeros(3, dtype=np.int64),
            "graph_id": np.zeros(3, dtype=np.int64),
            "graph_node_id": np.zeros(3, dtype=np.int64),
            "annotation": np.array([None, None, None], dtype=object),
        }

    @unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
    def test_kernel_shared_memory_missing_columns(self):
        from torch.profiler._cuspy.trace import _trace_window_entries

        kernels = self._kernel_shmem_columns()
        _, events = _trace_window_entries({"columns": {"kernel": kernels}}, base_ns=0)
        js_kernels = [e for e in events if e.get("cat") == "kernel"]
        self.assertEqual(
            [e["args"]["shared memory"] for e in js_kernels], [2064, 16, 0]
        )

        # Missing either or both shared-memory columns omits shared memory in both
        # Chrome JSON and PFTrace while keeping registers_per_thread (1) and thread_count (3).
        for drop_keys in (
            ("static_shared_memory", "dynamic_shared_memory"),
            ("static_shared_memory",),
            ("dynamic_shared_memory",),
        ):
            with self.subTest(drop_keys=drop_keys):
                partial = {k: v for k, v in kernels.items() if k not in drop_keys}
                _names, render = self._copy_render_payload({"kernel": partial})
                launch_args = render[4][7]
                self.assertEqual([iid for iid, _vals, _skip in launch_args], [1, 3])
                _, partial_events = _trace_window_entries(
                    {"columns": {"kernel": partial}}, base_ns=0
                )
                for e in partial_events:
                    if e.get("cat") == "kernel":
                        self.assertNotIn("shared memory", e["args"])

    @unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
    @unittest.skipIf(
        try_import("torch.profiler._cuspy._cupti_stubs") is None,
        "requires native .pftrace support",
    )
    def test_pftrace_kernel_shared_memory(self):
        import tempfile

        import numpy as np

        from torch.profiler._cuspy.trace import merge_trace_window_into_chrome_trace

        kernels = self._kernel_shmem_columns()
        copies = {
            "start_ns": np.array([4000], dtype=np.int64),
            "end_ns": np.array([5000], dtype=np.int64),
            "device_id": np.zeros(1, dtype=np.int64),
            "context_id": np.ones(1, dtype=np.int64),
            "stream_id": np.full(1, 7, dtype=np.int64),
            "correlation_id": np.array([4], dtype=np.int64),
            "bytes": np.array([4096], dtype=np.int64),
            "copy_kind": np.array([1], dtype=np.int64),
            "src_kind": np.array([2], dtype=np.int64),
            "dst_kind": np.array([3], dtype=np.int64),
            "flags": np.zeros(1, dtype=np.int64),
            "channel": np.zeros(1, dtype=np.int64),
            "channel_type": np.zeros(1, dtype=np.int64),
            "graph_id": np.zeros(1, dtype=np.int64),
            "graph_node_id": np.zeros(1, dtype=np.int64),
            "annotation": np.array([None], dtype=object),
        }
        window = {"columns": {"kernel": kernels, "gpu_memcpy": copies}}

        with tempfile.TemporaryDirectory() as tmp:
            cpu_path = os.path.join(tmp, "cpu.json")
            pf_path = os.path.join(tmp, "out.pftrace.gz")
            js_path = os.path.join(tmp, "out.json")
            with open(cpu_path, "w") as f:
                json.dump({"baseTimeNanoseconds": 0, "traceEvents": []}, f)
            merge_trace_window_into_chrome_trace(cpu_path, pf_path, window)
            merge_trace_window_into_chrome_trace(cpu_path, js_path, window)

            with open(js_path) as f:
                js_events = [
                    e
                    for e in json.load(f)["traceEvents"]
                    if e.get("ph") == "X" and e.get("cat") == "kernel"
                ]
            self.assertEqual(
                [e["args"]["shared memory"] for e in js_events], [2064, 16, 0]
            )

            packets = _pftrace_packets(pf_path)
            arg_names = {}
            for p in packets:
                for fn, _wt, interned in _pb_fields(p):
                    if fn != 12:
                        continue
                    for ifn, _iwt, raw in _pb_fields(interned):
                        if ifn == 1001:
                            kv = {n: v for n, _, v in _pb_fields(raw)}
                            arg_names[kv[1]] = kv[2].decode()
            stage_launch_args = []
            for p in packets:
                for fn, _wt, stage in _pb_fields(p):
                    if fn != 53:
                        continue
                    launches = [v for sfn, _, v in _pb_fields(stage) if sfn == 21]
                    if not launches:
                        stage_launch_args.append(None)
                        continue
                    args = {}
                    for lfn, _, arg in _pb_fields(launches[0]):
                        if lfn == 3:
                            kv = {n: v for n, _, v in _pb_fields(arg)}
                            args[arg_names[kv[1]]] = kv[4]
                    stage_launch_args.append(args)

            # 3 kernels carry shared_mem_dynamic (including 0); memcpy has no launch.
            self.assertEqual(len(stage_launch_args), 4)
            self.assertEqual(
                [a["shared_mem_dynamic"] for a in stage_launch_args[:3]], [2064, 16, 0]
            )
            self.assertIsNone(stage_launch_args[3])


class TestCuspyNative(TestCase):
    """Cuspy's native buffer-pool / v2-record-layout callbacks driven directly
    via ctypes -- pure C++, no CUDA/cupti-python."""

    hw_classification = HardwareClassification.GENERIC

    @skipIfTorchDynamo("native ctypes/CUPTI probe; nothing to compile")
    def test_cuspy_buffer_pool_reuse(self):
        # Cuspy's buffer pool is pure C++ (no CUDA/cupti-python), so
        # drive its native buffer-requested / buffer-completed callbacks directly
        # via ctypes to verify returned buffers are recycled rather than
        # reallocated. The callbacks match cuptiActivityRegisterCallbacks_v2: the
        # request takes a trailing (ignored) info pointer, and the completion takes
        # the buffer + a complete-info pointer (no CUcontext/streamId -- those are
        # selectable record fields -- so completed buffers report ctx/stream of 0).
        import ctypes

        pyprof = torch._C._profiler
        pyprof._cuspy.reset_buffers()
        self.addCleanup(pyprof._cuspy.reset_buffers)
        buffer_size = 64 * 1024
        pyprof._cuspy.configure_buffers(buffer_size)

        request_t = ctypes.CFUNCTYPE(
            None,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
        )
        complete_t = ctypes.CFUNCTYPE(
            None,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
        )
        request = request_t(pyprof._cuspy.buffer_request_callback_address())
        complete = complete_t(pyprof._cuspy.buffer_complete_callback_address())

        def do_request():
            buf = ctypes.c_void_p()
            size = ctypes.c_size_t()
            max_records = ctypes.c_size_t()
            request(
                ctypes.byref(buf),
                ctypes.byref(size),
                ctypes.byref(max_records),
                None,  # CUpti_BufferCallbackRequestInfo*
            )
            return buf.value, size.value

        def do_complete(ptr):
            complete(ctypes.c_void_p(ptr), buffer_size, 4096, None)

        # First request has an empty free list, so it allocates.
        ptr_a, size_a = do_request()
        self.assertEqual(size_a, buffer_size)
        self.assertEqual(pyprof._cuspy.allocated_buffers(), 1)

        # Complete it, drain it, and return it to the pool.
        do_complete(ptr_a)
        self.assertEqual(pyprof._cuspy.pending_buffers(), 1)
        item = pyprof._cuspy.get_completed()
        # (ptr, valid_size, ctx, stream, layouts): ctx/stream 0 (not delivered to the
        # completion callback) and layouts empty (driven with a null complete_info).
        self.assertEqual(item, (ptr_a, 4096, 0, 0, []))
        self.assertEqual(pyprof._cuspy.pending_buffers(), 0)
        pyprof._cuspy.return_buffer(ptr_a)

        # The next request reuses the freed buffer: same pointer, no new alloc.
        ptr_b, _ = do_request()
        self.assertEqual(ptr_b, ptr_a)
        self.assertEqual(pyprof._cuspy.allocated_buffers(), 1)

        # A second concurrently-outstanding buffer forces a fresh allocation.
        ptr_c, _ = do_request()
        self.assertNotEqual(ptr_c, ptr_b)
        self.assertEqual(pyprof._cuspy.allocated_buffers(), 2)

        # After configure_buffers() with a new size, pooled buffers of the old size are
        # freed rather than handed to CUPTI as the new size (CUPTI fills a buffer up to
        # the reported size). 64 MiB is above glibc's largest mmap threshold, so the new
        # buffer cannot land at either old address.
        for ptr in (ptr_b, ptr_c):
            do_complete(ptr)
            pyprof._cuspy.get_completed()
            pyprof._cuspy.return_buffer(ptr)
        new_size = 64 * 1024 * 1024
        pyprof._cuspy.configure_buffers(new_size)
        ptr_d, size_d = do_request()
        self.assertEqual(size_d, new_size)
        self.assertNotIn(ptr_d, (ptr_b, ptr_c))
        self.assertEqual(pyprof._cuspy.allocated_buffers(), 1)

    def test_cuspy_not_imported_without_active_session(self):
        # The optional Cuspy import chain (observers.profiler -> Cuspy ->
        # cupti.cupti) must NOT be pulled in just by using record_function -- only an
        # active cuspy profile imports it. Otherwise a process whose cupti-python
        # is too old for Cuspy's symbols logs an import warning on every record
        # region. Checked in a fresh subprocess so other tests' imports don't pollute
        # sys.modules; needs no cupti-python.
        script = textwrap.dedent(
            """
            import sys
            import torch

            with torch.autograd.profiler.record_function("r"):
                pass
            leaked = sorted(m for m in sys.modules if m.startswith("torch.profiler._cuspy"))
            assert not leaked, f"cuspy chain imported without an active session: {leaked}"
            assert torch.autograd.profiler._active_cuspy_profiler_observer is None
            print("OK")
            """
        )
        out = subprocess.check_output(
            [sys.executable, "-c", script], stderr=subprocess.STDOUT
        )
        self.assertIn(b"OK", out)

    @skipIfTorchDynamo("native ctypes/CUPTI probe; nothing to compile")
    def test_cuspy_v2_record_layout_capture(self):
        # The v2 complete callback parses the CUPTI user-defined record layout
        # (pBufferCompleteInfo->ppRecordLayouts, valid only during the callback) and
        # attaches it to the completed buffer, so the decode thread parses records
        # against each buffer's own layout. Build the CUPTI >= 13.3 complete-info /
        # record-layout structs with ctypes and drive the native v2 callbacks
        # directly (no CUDA/cupti-python); this also pins the C++ ABI mirror.
        import ctypes

        pyprof = torch._C._profiler
        pyprof._cuspy.reset_buffers()
        self.addCleanup(pyprof._cuspy.reset_buffers)
        pyprof._cuspy.configure_buffers(64 * 1024)

        class FieldEntry(ctypes.Structure):
            _fields_ = [
                ("structSize", ctypes.c_size_t),
                ("fieldId", ctypes.c_int),
                ("offset", ctypes.c_size_t),
                ("size", ctypes.c_size_t),
                ("alignment", ctypes.c_size_t),
            ]

        class RecordLayout(ctypes.Structure):
            _fields_ = [
                ("structSize", ctypes.c_size_t),
                ("pEntries", ctypes.POINTER(FieldEntry)),
                ("numFields", ctypes.c_size_t),
                ("recordSize", ctypes.c_size_t),
            ]

        class CompleteInfo(ctypes.Structure):
            _fields_ = [
                ("structSize", ctypes.c_size_t),
                ("threadId", ctypes.c_uint64),
                ("ppRecordLayouts", ctypes.POINTER(ctypes.POINTER(RecordLayout))),
                ("numRecordLayouts", ctypes.c_size_t),
            ]

        # One activity kind (9) with two selected fields; the first must be the
        # *_FIELD_KIND id (0). ppRecordLayouts is indexed by kind, null elsewhere.
        entries = (FieldEntry * 2)(
            FieldEntry(ctypes.sizeof(FieldEntry), 0, 0, 4, 4),
            FieldEntry(ctypes.sizeof(FieldEntry), 5, 8, 8, 8),
        )
        layout = RecordLayout(
            ctypes.sizeof(RecordLayout),
            ctypes.cast(entries, ctypes.POINTER(FieldEntry)),
            2,
            16,
        )
        n_kinds = 10
        layouts_arr = (ctypes.POINTER(RecordLayout) * n_kinds)()
        layouts_arr[9] = ctypes.pointer(layout)
        info = CompleteInfo(
            ctypes.sizeof(CompleteInfo),
            1234,
            ctypes.cast(layouts_arr, ctypes.POINTER(ctypes.POINTER(RecordLayout))),
            n_kinds,
        )

        request_t = ctypes.CFUNCTYPE(
            None,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
        )
        complete_t = ctypes.CFUNCTYPE(
            None,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
        )
        request = request_t(pyprof._cuspy.buffer_request_callback_address())
        complete = complete_t(pyprof._cuspy.buffer_complete_callback_address())

        buf = ctypes.c_void_p()
        size = ctypes.c_size_t()
        max_records = ctypes.c_size_t()
        request(ctypes.byref(buf), ctypes.byref(size), ctypes.byref(max_records), None)
        complete(
            ctypes.c_void_p(buf.value),
            16,
            16,
            ctypes.cast(ctypes.pointer(info), ctypes.c_void_p),
        )
        # The completed buffer carries CUPTI's parsed layout as its 5th field: the
        # per-kind (kind, record_size, [(field_id, offset, size), ...]) list (here
        # kind 9). No epoch / shared state -- the layout travels with the buffer.
        item = pyprof._cuspy.get_completed()
        self.assertEqual(item[4], [(9, 16, [(0, 0, 4), (5, 8, 8)])])
        pyprof._cuspy.return_buffer(item[0])

        # A second buffer with a different selection carries its own layout -- each
        # buffer decodes against the layout it was completed with.
        entries_b = (FieldEntry * 1)(FieldEntry(ctypes.sizeof(FieldEntry), 0, 0, 4, 4))
        layout_b = RecordLayout(
            ctypes.sizeof(RecordLayout),
            ctypes.cast(entries_b, ctypes.POINTER(FieldEntry)),
            1,
            8,
        )
        layouts_arr_b = (ctypes.POINTER(RecordLayout) * 4)()
        layouts_arr_b[3] = ctypes.pointer(layout_b)
        info_b = CompleteInfo(
            ctypes.sizeof(CompleteInfo),
            1234,
            ctypes.cast(layouts_arr_b, ctypes.POINTER(ctypes.POINTER(RecordLayout))),
            4,
        )
        request(ctypes.byref(buf), ctypes.byref(size), ctypes.byref(max_records), None)
        complete(
            ctypes.c_void_p(buf.value),
            8,
            8,
            ctypes.cast(ctypes.pointer(info_b), ctypes.c_void_p),
        )
        item_b = pyprof._cuspy.get_completed()
        self.assertEqual(item_b[4], [(3, 8, [(0, 0, 4)])])
        pyprof._cuspy.return_buffer(item_b[0])


@unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
class TestCuspyClockCUDA(TestCase):
    """Clock-alignment math for the cuspy -- record timestamps -> unix-epoch ns on
    kineto's axis. Drives the production _SynchronizedClock directly (its calibrate() reads
    the native clock through an injected callable), so no CUDA / live CUPTI session is needed;
    a lambda returning CLOCK_REALTIME stands in for cuptiGetTimestamp."""

    # Needs a CUDA build (cupti stubs) but no device; GENERIC would drop GPU-lane coverage.
    hw_classification = HardwareClassification.CUDA

    @staticmethod
    def _realtime():
        return time.clock_gettime_ns(time.CLOCK_REALTIME)

    def test_realtime_fallback_is_identity(self):
        # cuptiGetTimestamp == CLOCK_REALTIME == kineto's unix base: records are already unix
        # ns, so conversion is identity (offset 0) and 0 stays 0.
        import numpy as np

        from torch.profiler._cuspy.core import _SynchronizedClock

        clock = _SynchronizedClock()
        clock.calibrate(callback_active=False, native_now=self._realtime)
        v = self._realtime() + 12_345
        self.assertEqual(clock.convert_unix(v), v)
        col = np.array([self._realtime(), 0, self._realtime() + 50], dtype=np.int64)
        np.testing.assert_array_equal(clock.convert_unix_array(col), col)

    def test_callback_scales_approx_ticks_to_unix(self):
        # Timestamp-callback path: records are approx ticks. calibrate() recovers the
        # converter's slope from two synthetic evaluations and applies it as a linear map (so
        # it never calls the converter per record); pass calibrate a converter we hold and
        # verify convert reproduces it -- to integer-rounding noise -- across a range of ticks.
        import numpy as np

        from torch.profiler._cuspy.core import _SynchronizedClock

        conv = torch._C._profiler._ApproximateClockToUnixTimeConverter()
        clock = _SynchronizedClock()
        clock.calibrate(callback_active=True, native_now=self._realtime, converter=conv)
        a0 = clock.approx_anchor_ns
        ticks = [a0, a0 + 1000, a0 + 10_000_000, a0 + 5_000_000_000]
        for t in ticks:
            self.assertLessEqual(abs(clock.convert_approx(t) - conv.to_unix_ns(t)), 2)
        col = np.array([*ticks, 0], dtype=np.int64)
        got = clock.convert_approx_array(col)
        self.assertEqual(int(got[-1]), 0)  # 0 sentinel preserved
        for i, t in enumerate(ticks):
            self.assertLessEqual(abs(int(got[i]) - conv.to_unix_ns(t)), 2)

    def test_unix_array_bypasses_callback_scaling(self):
        # PM-sampling frames stay on the unix (CLOCK_REALTIME) domain even under the timestamp
        # callback, which moves *records* to the approx domain. convert_unix_array applies the
        # native->unix offset (~identity here, since native == realtime == unix), so native ns
        # land back on ~themselves and 0 stays 0 -- whereas convert_approx_array (the record path
        # under the callback) would misread the same column as approx ticks and diverge wildly.
        import numpy as np

        from torch.profiler._cuspy.core import _SynchronizedClock

        conv = torch._C._profiler._ApproximateClockToUnixTimeConverter()
        clock = _SynchronizedClock()
        clock.calibrate(callback_active=True, native_now=self._realtime, converter=conv)
        col = np.array(
            [self._realtime(), 0, self._realtime() + 1_000_000], dtype=np.int64
        )
        got = clock.convert_unix_array(col)
        self.assertEqual(int(got[1]), 0)  # 0 sentinel preserved
        for i in (0, 2):
            self.assertLessEqual(abs(int(got[i]) - int(col[i])), 100_000)
        self.assertFalse(np.array_equal(clock.convert_approx_array(col), got))


@unittest.skipIf(not TEST_CUPTI_PYTHON, "requires cupti-python")
class TestCuspyWindowCorrelation(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _make_observer(self, *, cuspy: Any = None) -> Any:
        from torch.profiler._cuspy.observers.profiler import ProfilerObserver

        with patch(
            "torch.profiler._cuspy.core.Cuspy",
            side_effect=RuntimeError("mocked"),
        ):
            obs = ProfilerObserver(defer_export=False)
        obs._init_observation_window(auto_start_poller=False)
        obs._obs = object()
        if cuspy is not None:
            obs._cuspy = cuspy
        return obs

    @staticmethod
    def _open_window(obs: Any, ts: int) -> None:
        with (
            patch.object(obs, "_boundary_clock_ns", return_value=ts),
            patch.object(obs, "_record_calling_thread", return_value=None),
            patch("torch.distributed.is_available", return_value=False),
        ):
            obs.open_window()

    def _close_window(self, obs: Any, ts: int) -> int:
        with (
            patch.object(obs, "_boundary_clock_ns", return_value=ts),
            patch.object(obs, "_record_calling_thread", return_value=None),
            patch("torch.distributed.is_available", return_value=False),
        ):
            wid = obs.close_window()
        self.assertIsNotNone(wid)
        return wid

    def test_finalize_window_filters_gpu_by_launch_correlation_and_drops_warmup_names(
        self,
    ) -> None:
        import numpy as np

        obs = self._make_observer()
        obs._ext_names = {10: "ProfilerStep#2", 15: "outer_region"}
        obs._active_ext_ids = {15}

        self._open_window(obs, 1000)
        self.assertEqual(obs._ext_names, {15: "outer_region"})
        obs._ext_names[20] = "ProfilerStep#3"

        # Warmup launch (cpu=900, corr=100) lags on GPU (1050 >= 1000); future launch
        # (cpu=2400, corr=150) has clock-skewed GPU ts=980; active launch (cpu=1500,
        # corr=200) finishes late on GPU (end=2200 >= 2000). Host-timed cuda_sync and
        # overhead must not stretch gpu_end_bound (2200) or overlap across windows.
        obs._timed_frames = [
            (
                "cuda_runtime",
                {
                    "start_ns": np.array([900, 1500, 2400], dtype=np.int64),
                    "end_ns": np.array([910, 1510, 2410], dtype=np.int64),
                    "correlation_id": np.array([100, 200, 150], dtype=np.int64),
                },
            ),
            (
                "kernel",
                {
                    "start_ns": np.array([1050, 980, 2100], dtype=np.int64),
                    "end_ns": np.array([1090, 995, 2200], dtype=np.int64),
                    "correlation_id": np.array([100, 150, 200], dtype=np.int64),
                },
            ),
            (
                "cuda_sync",
                {
                    "start_ns": np.array([1505, 2405], dtype=np.int64),
                    "end_ns": np.array([2900, 2950], dtype=np.int64),
                    "correlation_id": np.array([200, 150], dtype=np.int64),
                },
            ),
            (
                "overhead",
                {
                    "start_ns": np.array([1600, 2100], dtype=np.int64),
                    "end_ns": np.array([1610, 2110], dtype=np.int64),
                    "correlation_id": np.array([0, 0], dtype=np.int64),
                },
            ),
            (
                "pm_sampling",
                {"start_ns": np.array([950, 2050, 2150, 2500], dtype=np.int64)},
            ),
        ]

        wid = self._close_window(obs, 2000)
        obs._finalize_window(wid, 2000)

        built = obs._windows[wid]["built"]
        self.assertEqual(
            built["user_annotations"], {15: "outer_region", 20: "ProfilerStep#3"}
        )
        self.assertEqual(built["columns"]["kernel"]["correlation_id"].tolist(), [200])
        self.assertEqual(
            built["columns"]["cuda_sync"]["correlation_id"].tolist(), [200]
        )
        self.assertEqual(built["columns"]["overhead"]["start_ns"].tolist(), [1600])
        # PM sampling stops at kernel end (2200), not cuda_sync end (2900).
        self.assertEqual(
            built["columns"]["pm_sampling"]["start_ns"].tolist(), [2050, 2150]
        )
        kept = dict(obs._timed_frames)
        self.assertEqual(kept["cuda_runtime"]["correlation_id"].tolist(), [150])
        self.assertEqual(kept["kernel"]["correlation_id"].tolist(), [150])
        self.assertEqual(kept["cuda_sync"]["correlation_id"].tolist(), [150])
        self.assertEqual(kept["overhead"]["start_ns"].tolist(), [2100])
        self.assertEqual(kept["pm_sampling"]["start_ns"].tolist(), [2050, 2150, 2500])

    def test_async_cover_waits_for_post_window_gpu_and_handles_cpu_only_window(
        self,
    ) -> None:
        import numpy as np

        # 1) Window launching two tail kernels K1 (corr=200) and K2 (corr=201) must not
        # finalize when K1 or a lagging warmup kernel arrives past boundary_ns=2000; it
        # finalizes once post-window GPU work (corr=300) arrives.
        obs = self._make_observer()
        self._open_window(obs, 1000)
        wid = self._close_window(obs, 2000)
        obs._timed_frames = [
            (
                "cuda_runtime",
                {
                    "start_ns": np.array([900, 1500, 1600], dtype=np.int64),
                    "end_ns": np.array([910, 1510, 1610], dtype=np.int64),
                    "correlation_id": np.array([100, 200, 201], dtype=np.int64),
                },
            ),
            (
                "kernel",
                {
                    "start_ns": np.array([2010, 2050], dtype=np.int64),
                    "end_ns": np.array([2020, 2060], dtype=np.int64),
                    "correlation_id": np.array([100, 200], dtype=np.int64),
                },
            ),
        ]
        obs._poll_once(drain_all=False, sync=False)
        self.assertIsNone(obs._windows[wid]["built"])

        # K2 and post-window K3 arrive -> now boundary is covered and both K1/K2 land.
        obs._timed_frames.extend(
            [
                (
                    "cuda_runtime",
                    {
                        "start_ns": np.array([2200], dtype=np.int64),
                        "end_ns": np.array([2210], dtype=np.int64),
                        "correlation_id": np.array([300], dtype=np.int64),
                    },
                ),
                (
                    "kernel",
                    {
                        "start_ns": np.array([2100, 2300], dtype=np.int64),
                        "end_ns": np.array([2150, 2350], dtype=np.int64),
                        "correlation_id": np.array([201, 300], dtype=np.int64),
                    },
                ),
            ]
        )
        obs._poll_once(drain_all=False, sync=False)
        self.assertIsNotNone(obs._windows[wid]["built"])
        self.assertEqual(
            obs._windows[wid]["built"]["columns"]["kernel"]["correlation_id"].tolist(),
            [200, 201],
        )

        # 2) CPU-only window (no API launches in [1000, 2000)) finalizes immediately
        # once a post-boundary API record arrives, without stalling on an idle GPU.
        cpu_obs = self._make_observer()
        self._open_window(cpu_obs, 1000)
        cpu_wid = self._close_window(cpu_obs, 2000)
        cpu_obs._timed_frames = [
            (
                "cuda_runtime",
                {
                    "start_ns": np.array([2100], dtype=np.int64),
                    "end_ns": np.array([2110], dtype=np.int64),
                    "correlation_id": np.array([400], dtype=np.int64),
                },
            )
        ]
        cpu_obs._poll_once(drain_all=False, sync=False)
        self.assertIsNotNone(cpu_obs._windows[cpu_wid]["built"])

        # 3) Window that launched GPU work followed by NO post-window GPU work (only
        # post-boundary sync/PM activity) waits during the grace period, does not start
        # the grace timer on a lagging warmup kernel alone, and finalizes naturally once
        # GPU work goes quiet for _post_boundary_grace_s.
        idle_obs = self._make_observer()
        idle_obs._post_boundary_grace_s = 1.0
        self._open_window(idle_obs, 1000)
        idle_wid = self._close_window(idle_obs, 2000)
        idle_obs._timed_frames = [
            (
                "cuda_runtime",
                {
                    "start_ns": np.array([900, 1500], dtype=np.int64),
                    "end_ns": np.array([910, 1510], dtype=np.int64),
                    "correlation_id": np.array([100, 200], dtype=np.int64),
                },
            ),
            (
                "kernel",
                {
                    "start_ns": np.array([2010, 1550], dtype=np.int64),
                    "end_ns": np.array([2020, 1560], dtype=np.int64),
                    "correlation_id": np.array([100, 200], dtype=np.int64),
                },
            ),
        ]
        with patch(
            "torch.profiler._cuspy.observers.profiler.time.monotonic", return_value=10.0
        ):
            idle_obs._poll_once(drain_all=False, sync=False)
        self.assertIsNone(idle_obs._windows[idle_wid]["built"])
        # Warmup kernel alone (corr=100, start=2010) must not arm the grace timer.
        self.assertIsNone(idle_obs._windows[idle_wid]["cover"].post_boundary_since)

        # Post-boundary non-GPU record arrives -> arms grace timer, waits before grace,
        # then finalizes once grace elapses with no new GPU work.
        idle_obs._timed_frames.append(
            ("pm_sampling", {"start_ns": np.array([2100], dtype=np.int64)})
        )
        with patch(
            "torch.profiler._cuspy.observers.profiler.time.monotonic", return_value=10.0
        ):
            idle_obs._poll_once(drain_all=False, sync=False)
        self.assertIsNone(idle_obs._windows[idle_wid]["built"])
        with patch(
            "torch.profiler._cuspy.observers.profiler.time.monotonic", return_value=11.1
        ):
            idle_obs._poll_once(drain_all=False, sync=False)
        self.assertIsNotNone(idle_obs._windows[idle_wid]["built"])
        self.assertEqual(
            idle_obs._windows[idle_wid]["built"]["columns"]["kernel"][
                "correlation_id"
            ].tolist(),
            [200],
        )

        # 4) Out-of-order incremental delivery: post-window GPU kernel arrives on an
        # earlier poll tick than its RUNTIME record -> still covers immediately once the
        # RUNTIME record arrives on the next tick.
        ooo_obs = self._make_observer()
        self._open_window(ooo_obs, 1000)
        ooo_wid = self._close_window(ooo_obs, 2000)
        ooo_obs._timed_frames = [
            (
                "cuda_runtime",
                {
                    "start_ns": np.array([1500], dtype=np.int64),
                    "end_ns": np.array([1510], dtype=np.int64),
                    "correlation_id": np.array([200], dtype=np.int64),
                },
            ),
            (
                "kernel",
                {
                    "start_ns": np.array([1550, 2300], dtype=np.int64),
                    "end_ns": np.array([1560, 2350], dtype=np.int64),
                    "correlation_id": np.array([200, 300], dtype=np.int64),
                },
            ),
        ]
        ooo_obs._poll_once(drain_all=False, sync=False)
        self.assertIsNone(ooo_obs._windows[ooo_wid]["built"])
        ooo_obs._timed_frames.append(
            (
                "cuda_runtime",
                {
                    "start_ns": np.array([2200], dtype=np.int64),
                    "end_ns": np.array([2210], dtype=np.int64),
                    "correlation_id": np.array([300], dtype=np.int64),
                },
            )
        )
        ooo_obs._poll_once(drain_all=False, sync=False)
        self.assertIsNotNone(ooo_obs._windows[ooo_wid]["built"])
        self.assertEqual(
            ooo_obs._windows[ooo_wid]["built"]["columns"]["kernel"][
                "correlation_id"
            ].tolist(),
            [200],
        )

        # 5) Pending post-window launch suppresses quiescence so long (> grace) GPU
        # tails are not truncated while a launch is pending; a post-window non-launch
        # API (e.g. cudaLaunchHostFunc / non-launch CBID) does not suppress grace;
        # post-boundary cudaDeviceSynchronize covers immediately.
        from torch.profiler._cuspy.observers.profiler import (
            _DEVICE_SYNC_CBIDS,
            _GPU_LAUNCH_CBIDS,
        )

        rt_launch_cbids = _GPU_LAUNCH_CBIDS["cuda_runtime"]
        self.assertTrue(rt_launch_cbids)
        launch_cbid = next(iter(rt_launch_cbids))
        long_obs = self._make_observer()
        long_obs._post_boundary_grace_s = 0.25
        self._open_window(long_obs, 1000)
        long_wid = self._close_window(long_obs, 2000)
        long_obs._timed_frames = [
            (
                "cuda_runtime",
                {
                    "start_ns": np.array([1500, 1600, 2005], dtype=np.int64),
                    "end_ns": np.array([1510, 1610, 2015], dtype=np.int64),
                    "correlation_id": np.array([200, 201, 300], dtype=np.int64),
                    "cbid": np.array(
                        [launch_cbid, launch_cbid, launch_cbid], dtype=np.int64
                    ),
                },
            ),
            (
                "kernel",
                {
                    "start_ns": np.array([2050], dtype=np.int64),
                    "end_ns": np.array([2060], dtype=np.int64),
                    "correlation_id": np.array([200], dtype=np.int64),
                },
            ),
        ]
        with patch(
            "torch.profiler._cuspy.observers.profiler.time.monotonic", return_value=10.0
        ):
            long_obs._poll_once(drain_all=False, sync=False)
        # Even 10s later, K2 (corr=201) is not truncated because post-window launch 300
        # is still pending.
        with patch(
            "torch.profiler._cuspy.observers.profiler.time.monotonic", return_value=20.0
        ):
            long_obs._poll_once(drain_all=False, sync=False)
        self.assertIsNone(long_obs._windows[long_wid]["built"])
        long_obs._timed_frames.append(
            (
                "kernel",
                {
                    "start_ns": np.array([2400, 2500], dtype=np.int64),
                    "end_ns": np.array([2450, 2550], dtype=np.int64),
                    "correlation_id": np.array([201, 300], dtype=np.int64),
                },
            )
        )
        long_obs._poll_once(drain_all=False, sync=False)
        self.assertIsNotNone(long_obs._windows[long_wid]["built"])
        self.assertEqual(
            long_obs._windows[long_wid]["built"]["columns"]["kernel"][
                "correlation_id"
            ].tolist(),
            [200, 201],
        )
        self.assertNotIn("cover", long_obs._windows[long_wid])

        # Non-launch post-window API (e.g. cudaLaunchHostFunc / non-launch CBID) must
        # NOT suppress the grace timer.
        non_launch_obs = self._make_observer()
        non_launch_obs._post_boundary_grace_s = 0.25
        self._open_window(non_launch_obs, 1000)
        non_launch_wid = self._close_window(non_launch_obs, 2000)
        non_launch_obs._timed_frames = [
            (
                "cuda_runtime",
                {
                    "start_ns": np.array([1500, 2005], dtype=np.int64),
                    "end_ns": np.array([1510, 2015], dtype=np.int64),
                    "correlation_id": np.array([200, 300], dtype=np.int64),
                    "cbid": np.array([launch_cbid, 0], dtype=np.int64),
                },
            ),
        ]
        with patch(
            "torch.profiler._cuspy.observers.profiler.time.monotonic", return_value=10.0
        ):
            non_launch_obs._poll_once(drain_all=False, sync=False)
        self.assertIsNone(non_launch_obs._windows[non_launch_wid]["built"])
        with patch(
            "torch.profiler._cuspy.observers.profiler.time.monotonic", return_value=10.3
        ):
            non_launch_obs._poll_once(drain_all=False, sync=False)
        self.assertIsNotNone(non_launch_obs._windows[non_launch_wid]["built"])

        rt_sync_cbids = _DEVICE_SYNC_CBIDS["cuda_runtime"]
        self.assertTrue(rt_sync_cbids)
        sync_cbid = next(iter(rt_sync_cbids))
        sync_obs = self._make_observer()
        sync_obs._post_boundary_grace_s = 100.0
        self._open_window(sync_obs, 1000)
        sync_wid = self._close_window(sync_obs, 2000)
        sync_obs._timed_frames = [
            (
                "cuda_runtime",
                {
                    "cbid": np.array([0, sync_cbid], dtype=np.int64),
                    "start_ns": np.array([1500, 2010], dtype=np.int64),
                    "end_ns": np.array([1510, 2020], dtype=np.int64),
                    "correlation_id": np.array([200, 201], dtype=np.int64),
                },
            ),
            (
                "kernel",
                {
                    "start_ns": np.array([1550], dtype=np.int64),
                    "end_ns": np.array([1560], dtype=np.int64),
                    "correlation_id": np.array([200], dtype=np.int64),
                },
            ),
        ]
        sync_obs._poll_once(drain_all=False, sync=False)
        self.assertIsNotNone(sync_obs._windows[sync_wid]["built"])

        # 6) Straddling RUNTIME/DRIVER records sharing a correlation_id across start_ns
        # or boundary_ns stay in the earlier window and do not falsely trigger cover
        # regardless of whether cuda_runtime or nested cuda_driver is delivered first.
        rt_frame = (
            "cuda_runtime",
            {
                "start_ns": np.array([995, 1995], dtype=np.int64),
                "end_ns": np.array([1005, 2005], dtype=np.int64),
                "correlation_id": np.array([100, 200], dtype=np.int64),
            },
        )
        dr_frame = (
            "cuda_driver",
            {
                "start_ns": np.array([1001, 2001], dtype=np.int64),
                "end_ns": np.array([1004, 2004], dtype=np.int64),
                "correlation_id": np.array([100, 200], dtype=np.int64),
            },
        )
        kern_frame = (
            "kernel",
            {
                "start_ns": np.array([1020, 2020], dtype=np.int64),
                "end_ns": np.array([1030, 2030], dtype=np.int64),
                "correlation_id": np.array([100, 200], dtype=np.int64),
            },
        )
        for api_order in ([rt_frame, dr_frame], [dr_frame, rt_frame]):
            straddle_obs = self._make_observer()
            self._open_window(straddle_obs, 1000)
            s_wid = self._close_window(straddle_obs, 2000)
            # Before any kernel arrives, nested driver-first delivery must not arm grace.
            straddle_obs._timed_frames = list(api_order)
            with patch(
                "torch.profiler._cuspy.observers.profiler.time.monotonic",
                return_value=10.0,
            ):
                straddle_obs._poll_once(drain_all=False, sync=False)
            cover = straddle_obs._windows[s_wid]["cover"]
            self.assertFalse(cover.future_corrs)
            self.assertFalse(cover.has_post_zero_corr_api)
            self.assertIsNone(cover.post_boundary_since)
            straddle_obs._timed_frames.append(kern_frame)
            straddle_obs._poll_once(drain_all=False, sync=False)
            self.assertIsNone(straddle_obs._windows[s_wid]["built"])
            straddle_obs._finalize_window(s_wid, 2000)
            self.assertEqual(
                straddle_obs._windows[s_wid]["built"]["columns"]["kernel"][
                    "correlation_id"
                ].tolist(),
                [200],
            )

        # 7) Multi-window queued in _boundaries: wid0 finalizes and resets _timed_frames
        # (_frames_reset_gen), then wid1 covers cleanly on the remaining post-window work.
        mw_obs = self._make_observer()
        self._open_window(mw_obs, 1000)
        mw_wid0 = self._close_window(mw_obs, 2000)
        self._open_window(mw_obs, 2000)
        mw_wid1 = self._close_window(mw_obs, 3000)
        mw_obs._timed_frames = [
            (
                "cuda_runtime",
                {
                    "start_ns": np.array([1500, 2500, 3500], dtype=np.int64),
                    "end_ns": np.array([1510, 2510, 3510], dtype=np.int64),
                    "correlation_id": np.array([200, 300, 400], dtype=np.int64),
                },
            ),
            (
                "kernel",
                {
                    "start_ns": np.array([1550, 2550, 3550], dtype=np.int64),
                    "end_ns": np.array([1560, 2560, 3560], dtype=np.int64),
                    "correlation_id": np.array([200, 300, 400], dtype=np.int64),
                },
            ),
        ]
        mw_obs._poll_once(drain_all=False, sync=False)
        self.assertIsNotNone(mw_obs._windows[mw_wid0]["built"])
        self.assertIsNotNone(mw_obs._windows[mw_wid1]["built"])
        self.assertEqual(
            mw_obs._windows[mw_wid0]["built"]["columns"]["kernel"][
                "correlation_id"
            ].tolist(),
            [200],
        )
        self.assertEqual(
            mw_obs._windows[mw_wid1]["built"]["columns"]["kernel"][
                "correlation_id"
            ].tolist(),
            [300],
        )

    def test_empty_window_drops_lagging_warmup_and_zero_ts_graph_events(self) -> None:
        import numpy as np

        obs = self._make_observer()
        self._open_window(obs, 1000)
        # No API frames in _timed_frames: lagging warmup GPU kernel and graph_event_node
        # must be dropped, not matched by timestamp.
        obs._timed_frames = [
            (
                "kernel",
                {
                    "start_ns": np.array([1050, 2600], dtype=np.int64),
                    "end_ns": np.array([1090, 2700], dtype=np.int64),
                    "correlation_id": np.array([100, 300], dtype=np.int64),
                },
            ),
        ]
        obs._ext_frames = [
            (
                "cuda_event",
                {
                    "start_ns": np.array([1055, 2605], dtype=np.int64),
                    "end_ns": np.array([1055, 2605], dtype=np.int64),
                    "device_id": np.array([0, 0], dtype=np.int64),
                    "context_id": np.array([1, 1], dtype=np.int64),
                    "stream_id": np.array([7, 7], dtype=np.int64),
                    "correlation_id": np.array([100, 300], dtype=np.int64),
                    "graph_node_id": np.array([11, 22], dtype=np.int64),
                    "source_graph_node_id": np.array([11, 22], dtype=np.int64),
                    "annotation": np.array(["", ""], dtype=object),
                },
            )
        ]
        wid = self._close_window(obs, 2000)
        obs._finalize_window(wid, 2000)
        built = obs._windows[wid]["built"]
        self.assertNotIn("kernel", built["columns"])
        self.assertNotIn("graph_event_node", built["columns"])
        kept = dict(obs._timed_frames)
        self.assertEqual(kept["kernel"]["correlation_id"].tolist(), [300])

        # Also verify that an in-window graphed CUDA_EVENT with DEVICE_TIMESTAMP == 0
        # does not emit a bogus graph_event_node span at timestamp 0.
        obs2 = self._make_observer()
        self._open_window(obs2, 1000)
        obs2._timed_frames = [
            (
                "cuda_runtime",
                {
                    "start_ns": np.array([1500], dtype=np.int64),
                    "end_ns": np.array([1510], dtype=np.int64),
                    "correlation_id": np.array([200], dtype=np.int64),
                },
            ),
        ]
        obs2._ext_frames = [
            (
                "cuda_event",
                {
                    "start_ns": np.array([0, 1550], dtype=np.int64),
                    "end_ns": np.array([0, 1550], dtype=np.int64),
                    "device_id": np.array([0, 0], dtype=np.int64),
                    "context_id": np.array([1, 1], dtype=np.int64),
                    "stream_id": np.array([7, 7], dtype=np.int64),
                    "correlation_id": np.array([200, 200], dtype=np.int64),
                    "graph_node_id": np.array([11, 22], dtype=np.int64),
                    "source_graph_node_id": np.array([11, 22], dtype=np.int64),
                    "annotation": np.array(["", ""], dtype=object),
                },
            )
        ]
        wid2 = self._close_window(obs2, 2000)
        obs2._finalize_window(wid2, 2000)
        gn = obs2._windows[wid2]["built"]["columns"]["graph_event_node"]
        self.assertEqual(gn["graph_node_id"].tolist(), [22])
        self.assertEqual(gn["start_ns"].tolist(), [1550])

    def test_finalize_window_splits_ext_frames_and_prunes_orphaned_metadata(
        self,
    ) -> None:
        import numpy as np

        obs = self._make_observer()
        self._open_window(obs, 1000)
        obs._ext_names = {10: "inner_done", 15: "outer_region"}
        obs._active_ext_ids = {15}
        obs._ext_metadata = {
            9: "orphan_warmup",
            15: "active_outer_comm",
            20: "win0_comm",
            30: "win1_comm",
            35: "inflight_future_comm",
        }
        obs._timed_frames = [
            (
                "cuda_runtime",
                {
                    "start_ns": np.array([900, 1500, 2400], dtype=np.int64),
                    "end_ns": np.array([910, 1510, 2410], dtype=np.int64),
                    "correlation_id": np.array([100, 200, 300], dtype=np.int64),
                },
            ),
            (
                "kernel",
                {
                    "start_ns": np.array([1520], dtype=np.int64),
                    "end_ns": np.array([2200], dtype=np.int64),
                    "correlation_id": np.array([200], dtype=np.int64),
                    "graph_node_id": np.array([0], dtype=np.int64),
                },
            ),
        ]
        # corr=99 is an orphaned warmup row (<= max_old_corr=200) and must be pruned;
        # corr=305 is an in-flight future row (> max_old_corr=200) arriving ahead of its
        # RUNTIME record and must stay buffered along with its metadata; active enclosing
        # ext id 15 must retain its metadata across windows.
        obs._ext_frames = [
            (
                "external_correlation",
                {
                    "correlation_id": np.array(
                        [99, 100, 200, 200, 300, 305], dtype=np.int64
                    ),
                    "external_id": np.array([9, 10, 15, 20, 30, 35], dtype=np.int64),
                },
            ),
            (
                "cuda_event",
                {
                    "start_ns": np.array([800, 1900, 2300, 0], dtype=np.int64),
                    "end_ns": np.array([800, 1900, 2300, 0], dtype=np.int64),
                    "correlation_id": np.array([99, 0, 0, 305], dtype=np.int64),
                },
            ),
        ]
        wid0 = self._close_window(obs, 2000)
        self.assertEqual(obs._ext_names, {15: "outer_region"})
        obs._finalize_window(wid0, 2000)

        built = obs._windows[wid0]["built"]
        self.assertEqual(
            built["columns"]["external_correlation"]["external_id"].tolist(), [15, 20]
        )
        self.assertEqual(built["columns"]["kernel"]["metadata"].tolist(), ["win0_comm"])
        self.assertEqual(built["columns"]["cuda_event"]["start_ns"].tolist(), [1900])
        kept_ext = dict(obs._ext_frames)
        self.assertEqual(
            kept_ext["external_correlation"]["external_id"].tolist(), [30, 35]
        )
        self.assertEqual(kept_ext["cuda_event"]["correlation_id"].tolist(), [0, 305])
        self.assertEqual(obs._dropped_uncorrelated_rows, 2)
        self.assertEqual(
            obs._ext_metadata,
            {
                15: "active_outer_comm",
                30: "win1_comm",
                35: "inflight_future_comm",
            },
        )

    def test_annotation_lifecycle_and_post_close_drain_resolution(self) -> None:
        import numpy as np

        stack: list[int] = []
        next_id = [0]
        recorded_meta: list[dict[str, Any]] = []

        def push_id() -> int:
            next_id[0] += 1
            stack.append(next_id[0])
            return next_id[0]

        def pop_id() -> int:
            return stack.pop()

        cuspy_stub = SimpleNamespace(
            push_external_correlation_id=push_id,
            pop_external_correlation_id=pop_id,
            add_collective_metadata=lambda **kw: recorded_meta.append(kw),
        )
        obs = self._make_observer(cuspy=cuspy_stub)

        # Enclosing annotation (id=1) stays open across open_window/close_window;
        # warmup annotation (id=2) closes before open_window and is dropped;
        # collective metadata push/pop tracks _active_ext_ids cleanly.
        with patch.object(obs, "_record_calling_thread", return_value=None):
            outer_id = obs.push_annotation("outer_region")
            warmup_id = obs.push_annotation("warmup_step")
            self.assertEqual(obs.pop_annotation(), warmup_id)
            obs._push_collective_kernel_metadata({"Seq": 1})
            self.assertIn(3, obs._active_ext_ids)
            self.assertEqual(obs.pop_annotation(), 3)
            self.assertNotIn(3, obs._active_ext_ids)

            self._open_window(obs, 1000)
            self.assertEqual(obs.annotation_names(), {outer_id: "outer_region"})
            active_id = obs.push_annotation("ProfilerStep#1")
            self.assertEqual(obs.pop_annotation(), active_id)

            wid0 = self._close_window(obs, 2000)
            self.assertEqual(obs.annotation_names(), {outer_id: "outer_region"})
            self.assertEqual(obs.pop_annotation(), outer_id)
            self.assertEqual(
                obs.annotation_names(reset=True), {outer_id: "outer_region"}
            )
            self.assertEqual(obs.annotation_names(), {})

        # Post-close drain still resolves closed-window annotation names (id=4).
        obs._cuspy.external_id_chain = (
            lambda eid: (active_id, 99) if eid == 99 else (eid,)
        )
        ext_frame = {
            "correlation_id": np.array([200], dtype=np.int64),
            "external_id": np.array([99], dtype=np.int64),
            "user_external_id": np.array([99], dtype=np.int64),
        }
        obs._resolve_user_external_ids(ext_frame)
        self.assertEqual(ext_frame["user_external_id"].tolist(), [active_id])
        self.assertEqual(recorded_meta, [{"Seq": 1}])
        self.assertEqual(obs._windows[wid0]["annotations"][active_id], "ProfilerStep#1")


if __name__ == "__main__":
    run_tests()
