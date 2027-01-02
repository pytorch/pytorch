# mypy: allow-untyped-defs
"""Chrome-trace observer for the CUPTI activity multiplexer: accumulates Cuspy's
decoded records + trace metadata into the window dict ``trace`` splices into a
Kineto trace. Collection, annotation join, and window management live here."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

import numpy as np
from cupti.cupti import (  # pyrefly: ignore[missing-import]
    ActivityKind,
    Driver_api_trace_cbid,
    Runtime_api_trace_cbid,
)

import torch
from torch.profiler._cuspy.cupti_python import OVERHEAD_KIND_NAMES
from torch.profiler._cuspy.observers.base import (
    CuspyObserver,
    default_graph_annotation_resolver,
    ObserverAnnotationSettings,
)
from torch.profiler._cuspy.observers.observation_window import WindowFinalizerMixin
from torch.profiler._cuspy.records import (
    Api,
    CudaEvent,
    Environment,
    ExternalCorrelation,
    Field,
    GraphHostNode,
    Kernel,
    Memcpy,
    Memcpy2,
    Memset,
    Overhead,
    Sync,
)
from torch.profiler._cuspy.trace import (
    _driver_requires_flow,
    _load_cbid_names,
    _runtime_is_launch,
    merge_trace_window_into_chrome_trace,
)


logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from torch.distributed._hooks.collective_annotations import CollectiveMetadata


def _current_thread_resource_tuple() -> tuple[int, int, int]:
    # (pid, opaque 32-bit thread id, system thread id) for trace lane naming.
    opaque_tid = ctypes.c_int32(threading.get_ident() & 0xFFFFFFFF).value
    return (os.getpid(), opaque_tid, threading.get_native_id())


_DEMANGLE_CACHE: dict[str, str] = {}


def _demangle_symbol(name: str) -> str:
    cached = _DEMANGLE_CACHE.get(name)
    if cached is None:
        cached = _DEMANGLE_CACHE[name] = torch._C._demangle(name)
    return cached


# GPU work plus the CPU-side runtime/driver/overhead records and external correlation for
# the annotation join. Omits fields the chrome trace never consumes (which also have no v2
# user-defined-record id).
PROFILER_FIELDS: dict[ActivityKind, set[Field]] = {
    ActivityKind.CONCURRENT_KERNEL: {
        Kernel.START,
        Kernel.END,
        Kernel.DEVICE_ID,
        Kernel.CONTEXT_ID,
        Kernel.STREAM_ID,
        Kernel.CORRELATION_ID,
        Kernel.GRAPH_NODE_ID,
        Kernel.GRAPH_ID,
        Kernel.NAME,
        # Launch config (kineto reports these; the only source for eager kernels).
        Kernel.GRID_X,
        Kernel.GRID_Y,
        Kernel.GRID_Z,
        Kernel.BLOCK_X,
        Kernel.BLOCK_Y,
        Kernel.BLOCK_Z,
        Kernel.REGISTERS_PER_THREAD,
        Kernel.STATIC_SHARED_MEMORY,
        Kernel.DYNAMIC_SHARED_MEMORY,
        Kernel.LAUNCH_PRIORITY,
        Kernel.QUEUED,
        Kernel.CHANNEL_ID,
        Kernel.CHANNEL_TYPE,
    },
    ActivityKind.MEMCPY: {
        Memcpy.START,
        Memcpy.END,
        Memcpy.DEVICE_ID,
        Memcpy.CONTEXT_ID,
        Memcpy.STREAM_ID,
        Memcpy.CORRELATION_ID,
        Memcpy.GRAPH_NODE_ID,
        Memcpy.GRAPH_ID,
        Memcpy.BYTES,
        Memcpy.COPY_KIND,
        Memcpy.SRC_KIND,
        Memcpy.DST_KIND,
        Memcpy.FLAGS,
        # Copies run on their own channel (CUPTI_CHANNEL_TYPE_ASYNC_MEMCPY), distinct from the
        # compute channel kernels use -- select it like the kernel path does.
        Memcpy.CHANNEL_ID,
        Memcpy.CHANNEL_TYPE,
    },
    # Peer-to-peer / cross-device copies (e.g. tensor.to(other_gpu), pipeline sends). CUPTI
    # records these under MEMCPY2, NOT MEMCPY, so without this they never appear as GPU spans
    # even though they drive NVLink. Folded into the same "gpu_memcpy" frame (see
    # _memcpy2_columns) so they render as Memcpy spans on the issuing device's lane.
    ActivityKind.MEMCPY2: {
        Memcpy2.START,
        Memcpy2.END,
        Memcpy2.DEVICE_ID,
        Memcpy2.CONTEXT_ID,
        Memcpy2.STREAM_ID,
        Memcpy2.CORRELATION_ID,
        Memcpy2.GRAPH_NODE_ID,
        Memcpy2.GRAPH_ID,
        Memcpy2.BYTES,
        Memcpy2.COPY_KIND,
        Memcpy2.SRC_KIND,
        Memcpy2.DST_KIND,
        Memcpy2.FLAGS,
        Memcpy2.CHANNEL_ID,
        Memcpy2.CHANNEL_TYPE,
    },
    ActivityKind.MEMSET: {
        Memset.START,
        Memset.END,
        Memset.DEVICE_ID,
        Memset.CONTEXT_ID,
        Memset.STREAM_ID,
        Memset.CORRELATION_ID,
        Memset.GRAPH_NODE_ID,
        Memset.GRAPH_ID,
        Memset.BYTES,
        Memset.VALUE,
        Memset.MEMORY_KIND,
        Memset.FLAGS,
        Memset.CHANNEL_ID,
        Memset.CHANNEL_TYPE,
    },
    # Graph host nodes run a CPU callback as a CUDA-graph node; CUPTI reports them with a
    # graph_node_id + start/end on the stream that waits for them, so they render like the
    # other graphed GPU ops (attributed via the graph annotation resolver).
    ActivityKind.GRAPH_HOST_NODE: {
        GraphHostNode.START,
        GraphHostNode.END,
        GraphHostNode.DEVICE_ID,
        GraphHostNode.CONTEXT_ID,
        GraphHostNode.STREAM_ID,
        GraphHostNode.CORRELATION_ID,
        GraphHostNode.GRAPH_NODE_ID,
        GraphHostNode.GRAPH_ID,
        GraphHostNode.PROCESS_ID,
        GraphHostNode.THREAD_ID,
    },
    ActivityKind.RUNTIME: {
        Api.CBID,
        Api.START,
        Api.END,
        Api.PROCESS_ID,
        Api.THREAD_ID,
        Api.CORRELATION_ID,
    },
    ActivityKind.DRIVER: {
        Api.CBID,
        Api.START,
        Api.END,
        Api.PROCESS_ID,
        Api.THREAD_ID,
        Api.CORRELATION_ID,
    },
    ActivityKind.EXTERNAL_CORRELATION: {
        ExternalCorrelation.EXTERNAL_KIND,
        ExternalCorrelation.EXTERNAL_ID,
        ExternalCorrelation.CORRELATION_ID,
    },
    ActivityKind.OVERHEAD: {
        Overhead.OVERHEAD_KIND,
        Overhead.START,
        Overhead.END,
        Overhead.CORRELATION_ID,
    },
}


# SYNCHRONIZATION carries kineto's cuda_sync spans; selected only under enable_cuda_sync_events.
# The CUDA_EVENT records these spans join against (the wait_on inputs) live in EVENT_FIELDS.
SYNC_FIELDS: dict[ActivityKind, set[Field]] = {
    ActivityKind.SYNCHRONIZATION: {
        Sync.TYPE,
        Sync.START,
        Sync.END,
        Sync.CORRELATION_ID,
        Sync.CONTEXT_ID,
        Sync.STREAM_ID,
        Sync.CUDA_EVENT_ID,
        Sync.CUDA_EVENT_SYNC_ID,
    },
}


# CUDA_EVENT records provide the wait_on join inputs for cuda_sync spans and the
# device timestamps / graph IDs for graph event-record node spans. Both are selected
# under enable_cuda_sync_events.
EVENT_FIELDS: dict[ActivityKind, set[Field]] = {
    ActivityKind.CUDA_EVENT: {
        CudaEvent.CORRELATION_ID,
        CudaEvent.CONTEXT_ID,
        CudaEvent.STREAM_ID,
        CudaEvent.EVENT_ID,
        CudaEvent.DEVICE_ID,
        CudaEvent.CUDA_EVENT_SYNC_ID,
        CudaEvent.GRAPH_NODE_ID,
        CudaEvent.SOURCE_GRAPH_NODE_ID,
        # Device-side GPU timestamp of the event-record node, in the kernel START/END clock
        # domain -- used to place graph event-record nodes as spans (see _cuda_event_columns).
        CudaEvent.DEVICE_TIMESTAMP,
    },
}


# Periodically-sampled GPU environment (power/clock/thermal/cooling), selected only under
# enable_environment_counters. Rendered as counter tracks; DATA is the 20-byte metric union,
# split by ENVIRONMENT_KIND. Opt-in: the sampling adds overhead, so it is off by default.
ENVIRONMENT_FIELDS: dict[ActivityKind, set[Field]] = {
    ActivityKind.ENVIRONMENT: {
        Environment.DEVICE_ID,
        Environment.TIMESTAMP,
        Environment.ENVIRONMENT_KIND,
        Environment.ENVIRONMENT_KIND_DATA,
    },
}


# Timed activity kinds grouped by window-bucketing behavior:
# - _API_KINDS: host CUDA API launches sliced by CPU [start, boundary_ns); their
#   correlation_ids define which downstream records belong to the window.
# - _GPU_WORK_KINDS: timed stream execution kinds correlated to _API_KINDS by
#   launch correlation_id; they may lag past boundary_ns, extend gpu_end_bound
#   for GPU counter tracks, and drive post-window cover detection.
# - _HOST_CORRELATED_KINDS: host-timed records (cuda_sync, overhead) attributed
#   by launch correlation_id without stretching gpu_end_bound or triggering
#   immediate GPU cover (post-boundary rows can still arm the idle-GPU fallback).
_API_KINDS = ("cuda_runtime", "cuda_driver")
_GPU_WORK_KINDS = (
    "kernel",
    "gpu_memcpy",
    "gpu_memset",
    "graph_host_node",
)
_HOST_CORRELATED_KINDS = ("cuda_sync", "overhead")


def _build_api_cbid_sets() -> tuple[
    dict[str, frozenset[int]], dict[str, frozenset[int]]
]:
    """Resolve CUPTI runtime/driver CBIDs for device-wide syncs and GPU launches."""
    rt_names = _load_cbid_names(Runtime_api_trace_cbid)
    dr_names = _load_cbid_names(Driver_api_trace_cbid)
    sync_cbids: dict[str, frozenset[int]] = {
        "cuda_runtime": frozenset(
            int(v) for v, name in rt_names.items() if name == "cudaDeviceSynchronize"
        ),
        "cuda_driver": frozenset(
            int(v)
            for v, name in dr_names.items()
            if name.startswith("cuCtxSynchronize")
        ),
    }
    launch_cbids: dict[str, frozenset[int]] = {
        "cuda_runtime": frozenset(
            int(v) for v, name in rt_names.items() if _runtime_is_launch(name)
        ),
        "cuda_driver": frozenset(
            int(v) for v, name in dr_names.items() if _driver_requires_flow(name)
        ),
    }
    return sync_cbids, launch_cbids


_DEVICE_SYNC_CBIDS, _GPU_LAUNCH_CBIDS = _build_api_cbid_sets()


def _unique_nonzero_corrs(chunks: list[Any]) -> Any:
    if not chunks:
        return np.empty(0, dtype=np.int64)
    arr = np.unique(np.concatenate(chunks))
    return arr[arr != 0]


def _partition_api_frames(
    timed_frames: list[tuple[str, dict[str, Any]]],
    start_ns: int,
    boundary_ns: int,
) -> tuple[
    Any,
    Any,
    Any,
    list[tuple[str, dict[str, Any]]],
    list[tuple[str, dict[str, Any]]],
    list[tuple[str, dict[str, Any]]],
    list[tuple[str, dict[str, Any]]],
]:
    """Partition API frames by CPU ``[start_ns, boundary_ns)`` and return sanitized
    ``(pre, window, future)`` correlation_id arrays alongside non-API frame buckets."""
    pre_corrs: list[Any] = []
    window_corrs: list[Any] = []
    future_corrs: list[Any] = []
    in_api: list[tuple[str, dict[str, Any]]] = []
    keep_api: list[tuple[str, dict[str, Any]]] = []
    correlated_frames: list[tuple[str, dict[str, Any]]] = []
    counter_frames: list[tuple[str, dict[str, Any]]] = []
    for kind_str, frame in timed_frames:
        if kind_str in _API_KINDS:
            s = frame["start_ns"]
            corr = frame["correlation_id"]
            pre_mask = s < start_ns
            if pre_mask.any():
                pre_corrs.append(corr[pre_mask])
            in_mask = (s >= start_ns) & (s < boundary_ns)
            if in_mask.any():
                window_corrs.append(corr[in_mask])
                in_api.append((kind_str, _slice_frame(frame, in_mask)))
            post_mask = s >= boundary_ns
            if post_mask.any():
                future_corrs.append(corr[post_mask])
                keep_api.append((kind_str, _slice_frame(frame, post_mask)))
        elif kind_str in _GPU_WORK_KINDS or kind_str in _HOST_CORRELATED_KINDS:
            correlated_frames.append((kind_str, frame))
        else:
            counter_frames.append((kind_str, frame))

    pre_corr_arr = _unique_nonzero_corrs(pre_corrs)
    window_corr_arr = _unique_nonzero_corrs(window_corrs)
    future_corr_arr = _unique_nonzero_corrs(future_corrs)
    # Exclude straddling IDs whose RUNTIME launch started in an earlier window
    # even if a nested DRIVER record landed at or after the boundary.
    if len(window_corr_arr) and len(pre_corr_arr):
        window_corr_arr = np.setdiff1d(
            window_corr_arr, pre_corr_arr, assume_unique=True
        )
    if len(future_corr_arr):
        if len(pre_corr_arr):
            future_corr_arr = np.setdiff1d(
                future_corr_arr, pre_corr_arr, assume_unique=True
            )
        if len(future_corr_arr) and len(window_corr_arr):
            future_corr_arr = np.setdiff1d(
                future_corr_arr, window_corr_arr, assume_unique=True
            )
    return (
        pre_corr_arr,
        window_corr_arr,
        future_corr_arr,
        in_api,
        keep_api,
        correlated_frames,
        counter_frames,
    )


@dataclass(slots=True)
class _WindowCoverState:
    reset_gen: int
    list_id: int
    scan_idx: int = 0
    pre_corrs: set[int] = field(default_factory=set)
    window_corrs: set[int] = field(default_factory=set)
    future_corrs: set[int] = field(default_factory=set)
    pending_gpu_corrs: set[int] = field(default_factory=set)
    post_gpu_corrs: set[int] = field(default_factory=set)
    has_post_zero_corr_api: bool = False
    has_post_other_record: bool = False
    pending_future_launch_corrs: set[int] = field(default_factory=set)
    post_boundary_since: float | None = None


class ProfilerObserver(WindowFinalizerMixin, CuspyObserver):
    """Accumulates decoded records and exports them as chrome-trace windows. A window opens
    at trace start (:meth:`open_window`), closes at stop (:meth:`close_window`), and its
    merge + write is deferred until the records are naturally delivered -- no device sync on
    the measured timeline (see :class:`WindowFinalizerMixin`)."""

    def __init__(
        self,
        metadata_resolver: Callable[[int], str | None] | None = None,
        enable_cuda_sync: bool = False,
        enable_environment_counters: bool = False,
        defer_export: bool = True,
        enable_pm_sampling: bool = False,
        pm_metrics: Iterable[str] | None = None,
        pm_sampling_interval_ms: float | None = None,
        pm_lookback_window_ms: float | None = None,
        enable_graph_dependencies: bool = False,
        pftrace_compression_level: int = 1,
    ) -> None:
        self._lock = threading.Lock()
        # gzip level for the native .pftrace encoder (0-9; 1 = fast, the default).
        self._pftrace_compression_level = pftrace_compression_level
        # Decoded activity kept COLUMNAR (frames of named numpy columns, not per-record
        # dicts), so window bucketing is a mask and the build is vectorized. CPU API
        # frames slice by [start, boundary_ns); correlated GPU/host frames match by
        # launch correlation_id; periodic GPU counters span [start, gpu_end_bound).
        self._timed_frames: list[tuple[str, dict[str, Any]]] = []
        # Incremented whenever _timed_frames is replaced/cleared (not on appends),
        # so incremental async cover scans know when to reset their index.
        self._frames_reset_gen = 0
        # Grace window after any post-boundary record before finalizing an idle-GPU
        # window with no subsequent GPU work (reset on each newly delivered GPU frame).
        self._post_boundary_grace_s = 0.25
        # Count of unmatched old-ID correlated rows dropped during finalization
        # (typically lagging warmup work whose API records were cleared at open_window).
        self._dropped_uncorrelated_rows = 0
        # Join inputs (EXTERNAL_CORRELATION, CUDA_EVENT): sliced by correlation_id
        # on window finalize (CUDA_EVENT also carries device start_ns/end_ns).
        self._ext_frames: list[tuple[str, dict[str, Any]]] = []
        # {external_id: blob} from the metadata store, joined via correlation_id ->
        # external_id -> blob at finalize. Single-consumer (the store is process-global).
        self._ext_metadata: dict[int, str] = {}
        # graph_node_id -> blob for graph-captured collectives (no external-correlation link
        # on replay); resolved like graph-node names. NOT reclaimed per graph, reset per run.
        self._metadata_resolver = metadata_resolver
        # pid -> {opaque_tid: system_tid}, for naming GPU/CPU lanes.
        self._thread_resource_map: dict[int, dict[int, int]] = {}
        self._open_start: int | None = None  # open window start (None when none open)
        # window_id -> pending state (start, annotations/thread map, paths, built dict);
        # written + dropped once built AND paths are present.
        self._windows: dict[int, dict[str, Any]] = {}
        selection = {k: set(v) for k, v in PROFILER_FIELDS.items()}
        if enable_cuda_sync:
            selection.update({k: set(v) for k, v in EVENT_FIELDS.items()})
            selection.update({k: set(v) for k, v in SYNC_FIELDS.items()})
        if enable_environment_counters:
            selection.update({k: set(v) for k, v in ENVIRONMENT_FIELDS.items()})
        # Graph naming on via the default registry resolver (the profiler always wants graph
        # captures named -- it's free when there are none and a no-op for eager-only runs).
        # Eager naming stays off (the default): the full profiler already selects
        # EXTERNAL_CORRELATION + RUNTIME and does the correlation -> external_id -> annotation
        # join in the trace build itself, so the base eager machinery would be redundant.
        super().__init__(
            selection,
            annotations=ObserverAnnotationSettings(
                graph_annotation_resolver=default_graph_annotation_resolver,
                # Node->node dependency arrows are opt-in at Cuspy level (extra work at
                # graph instantiate + arrow rendering): the observer records the topology into
                # its own map and draws the arrows only when this is set.
                record_graph_dependencies=enable_graph_dependencies,
            ),
        )
        if self.available:
            # defer_export=False (synchronous export) finalizes on the calling thread in
            # join(), so the background poll thread is never needed -- don't spawn one.
            self._init_observation_window(
                poll_interval_ms=20,
                thread_name="cupti-profiler-export",
                auto_start_poller=defer_export,
            )
        # Opt-in PM sampling (true SM-active % + DRAM-throughput %) is a Cuspy feature:
        # it registers us as a consumer (with our metrics) of the current device's shared
        # session, delivering decoded frames to on_pm_samples (they render as GPU counter tracks).
        # Off by default; also a no-op when no metrics are configured (pm_metrics).
        self._pm_metrics = list(pm_metrics or [])
        self._pm_enabled = (
            enable_pm_sampling
            and bool(self._pm_metrics)
            and self.available
            and torch.cuda.is_available()
        )
        # PM samples are timestamped, so they bucket into windows over [start, gpu_end_bound)
        # covering tail GPU work (via _timed_frames); no separate buffer. Per-device max
        # start_ns delivered: a monotonic guard so each sample is enqueued at most once.
        self._pm_last_ns: dict[int, int] = {}
        if self._pm_enabled and self._cuspy is not None:
            self._cuspy.request_pm_sampling(
                self.on_pm_samples,
                self._pm_metrics,
                sampling_interval_ms=pm_sampling_interval_ms,
                lookback_window_ms=pm_lookback_window_ms,
            )

    def _boundary_clock_ns(self) -> int:
        # Stamp the boundary in the converted clock the events' start_ns use (convert_time
        # is monotonic, so the comparison stays order-equivalent).
        return self.convert_time(self.now_record_ns())

    def _on_activities(self, columns: dict[Any, dict[int, Any]]) -> None:
        # Worker thread: build a named-column frame per kind (convert/demangle/resolve while
        # the active-id chain is live) and accumulate -- but only while a window is open or
        # pending, else drop the columns no window will consume.
        if not columns:
            return
        with self._lock:
            active = self._open_start is not None or bool(self._windows)
        if not active:
            return
        convert = self.convert_time_array
        timed: list[tuple[str, dict[str, Any]]] = []
        ext: list[tuple[str, dict[str, Any]]] = []
        for kind, cols in columns.items():
            spec = _COLUMN_BUILDERS.get(int(kind))
            if spec is None:
                continue
            kind_str, builder, is_timed = spec
            frame = builder(cols, convert, self._annotation_resolver)
            if frame is None or _named_len(frame) == 0:
                continue
            # Pluggable graphed-op lane assignment: attach (logical_lane, lane_name) columns
            # for work kinds so the trace builder can reassign graphed ops onto a dedicated
            # lane. No-op when no resolver is installed.
            if (
                self._lane_resolver is not None
                and is_timed
                and "graph_node_id" in frame
                and "stream_id" in frame
            ):
                frame["logical_lane"], frame["lane_name"] = _resolve_lane_columns(
                    self._lane_resolver, frame
                )
            # Host nodes: attach the recorded callback name/address (see _resolve_host_fn_columns).
            if kind_str == "graph_host_node" and self._graph_host_fns:
                frame["host_fn"], frame["host_fn_addr"] = _resolve_host_fn_columns(
                    self._graph_host_fns, frame
                )
            (timed if is_timed else ext).append((kind_str, frame))
        if not timed and not ext:
            return
        for kind_str, frame in ext:
            if kind_str == "external_correlation":
                self._resolve_user_external_ids(frame)
        meta = self._cuspy.take_external_metadata() if self._cuspy is not None else {}
        with self._lock:
            self._timed_frames.extend(timed)
            self._ext_frames.extend(ext)
            if meta:
                self._ext_metadata.update(meta)

    def _resolve_user_external_ids(self, frame: dict[str, Any]) -> None:
        """Override each EXTERNAL_CORRELATION row's ``user_external_id`` with the innermost
        ENCLOSING named-region id (via Cuspy's live active-id chain), so a kernel
        nested below a named region gets that region's name. Defaults to the raw id."""
        if self._cuspy is None:
            return
        names = set(self.annotation_names())
        with self._lock:
            for w in self._windows.values():
                if w["built"] is None and w["annotations"]:
                    names.update(w["annotations"])
        if not names:
            return
        chain = self._cuspy.external_id_chain
        resolved = frame["user_external_id"].tolist()
        cache: dict[int, int] = {}
        for i, eid in enumerate(frame["external_id"].tolist()):
            mapped = cache.get(eid)
            if mapped is None:
                mapped = cache[eid] = next(
                    (c for c in reversed(chain(eid)) if c in names), eid
                )
            resolved[i] = mapped
        frame["user_external_id"] = np.asarray(resolved, dtype=np.int64)

    def push_annotation(self, name: str) -> int | None:
        # Record the calling thread (for lane naming) on top of the base push.
        self._record_calling_thread()
        return super().push_annotation(name)

    def _record_calling_thread(self) -> None:
        pid, opaque_tid, sys_tid = _current_thread_resource_tuple()
        with self._lock:
            self._thread_resource_map.setdefault(pid, {})[opaque_tid] = sys_tid

    # --- async window API (the cuspy profiler backend drives these) ----

    def on_pm_samples(self, frame: dict[str, Any]) -> None:
        # Cuspy flush-thread hook: enqueue the frame as a timed frame so each finalized window
        # slices its [start, gpu_end_bound) samples covering tail GPU work launched in the
        # window (samples >= boundary_ns stay buffered for subsequent windows -- see
        # _finalize_window). Keep only samples newer than the last per device:
        # decode drains (each delivered once, in increasing start_ns), so this is a cheap monotonic
        # guard against any duplicate or out-of-order delivery.
        ts = frame.get("start_ns")
        if ts is None or not len(ts):
            return
        dev = frame["device_id"]
        with self._lock:
            keep = np.zeros(len(ts), dtype=bool)
            for d in np.unique(dev):
                keep |= (dev == d) & (ts > self._pm_last_ns.get(int(d), -1))
            if not keep.any():
                return
            kept = _slice_frame(frame, keep)
            kts, kdev = kept["start_ns"], kept["device_id"]
            for d in np.unique(kdev):
                self._pm_last_ns[int(d)] = int(kts[kdev == d].max())
            self._timed_frames.append(("pm_sampling", kept))

    def open_window(self) -> None:
        """Start a trace window; records before this are excluded (no prepare-phase leak)."""
        # Capture the starting thread so its RUNTIME/DRIVER records map to the OS tid
        # (matching its cpu_ops) -- else CUPTI's raw threadId lands them on a phantom lane.
        self._record_calling_thread()
        with self._lock:
            self._open_start = self._boundary_clock_ns()
            # Drop annotations already closed during warmup while keeping any
            # still-open enclosing annotations across open_window().
            self.annotation_names(reset=True)
            if not self._windows:
                self._timed_frames.clear()
                self._frames_reset_gen += 1
                self._ext_frames.clear()
                self._ext_metadata.clear()
        # Tag c10d collectives' kernels for the window only: warmup collectives would
        # pay for annotations the window drops.
        if self.available and torch.distributed.is_available():
            from torch.distributed._hooks.collective_annotations import (
                register_collective_annotation_hooks,
            )

            register_collective_annotation_hooks(
                self, self._push_collective_kernel_metadata, self.pop_annotation
            )

    def _push_collective_kernel_metadata(self, metadata: CollectiveMetadata) -> None:
        """Attach a collective's ``record_param_comms`` fields to the kernels it
        launches. Cuspy doesn't see ``record_param_comms``, so c10d calls this from a
        pre-hook (see ``register_collective_annotation_hooks`` in
        ``torch.distributed._hooks.collective_annotations``) and
        :meth:`pop_annotation` from the post-hook, while the window is open.

        Pushes a new external correlation id and attaches ``metadata`` to it, so the
        fields land on every kernel this thread launches until the pop.
        """
        ext_id = self._cuspy.push_external_correlation_id()
        if ext_id is not None:
            with self._ann_lock:
                self._active_ext_ids.add(ext_id)
        self._cuspy.add_collective_metadata(**metadata)

    def close_window(self) -> int | None:
        """End the open window and queue it for deferred export; snapshots its annotations +
        thread map now. Pair with :meth:`set_export` for the paths. Returns the window id."""
        if not self.available:
            return None
        if torch.distributed.is_available():
            from torch.distributed._hooks.collective_annotations import (
                unregister_collective_annotation_hooks,
            )

            unregister_collective_annotation_hooks(self)
        with self._lock:
            start = self._open_start if self._open_start is not None else 0
            self._open_start = None
            annotations = self.annotation_names(reset=True)
            thread_map = {
                pid: dict(mapping) for pid, mapping in self._thread_resource_map.items()
            }
            window_id = self.mark_boundary()
            self._windows[window_id] = {
                "start": start,
                "annotations": annotations,
                "thread_map": thread_map,
                "cpu": None,
                "out": None,
                "built": None,
            }
        return window_id

    def set_export(
        self,
        window_id: int,
        cpu_trace_path: str | os.PathLike[str],
        output_path: str | os.PathLike[str],
    ) -> None:
        """Supply the captured Kineto CPU trace + output path for a closed window. The merged
        file is written once the window's records are covered (now, or by the poller)."""
        with self._lock:
            w = self._windows.get(window_id)
            if w is None:
                return
            w["cpu"] = os.fspath(cpu_trace_path)
            # Default to gzip unless a compression suffix was requested.
            out = os.fspath(output_path)
            w["out"] = out if out.endswith((".gz", ".zst")) else out + ".gz"
        self._maybe_write(window_id)

    def join(self, *, force: bool = True, timeout_s: float = 30.0) -> None:
        """Finalize + write every pending window, then unregister. Idempotent. ``force``
        (default) sync-flushes the tail, for use on the training thread. ``force=False`` (an
        off-thread finalize) must NOT flush, so it waits up to ``timeout_s`` for the poller to
        cover the windows, force-draining only if it stalls."""
        # Release PM sampling first: its final tail decode must land in _timed_frames BEFORE the
        # windows finalize, so those samples can be sliced into the closing window.
        if self._pm_enabled and self._cuspy is not None:
            self._cuspy.release_pm_sampling(self.on_pm_samples)
        if getattr(self, "_boundaries", None) is not None:
            sync = force
            if not force:
                deadline = time.monotonic() + timeout_s
                while time.monotonic() < deadline:
                    with self._win_lock:
                        if not self._boundaries:
                            break
                    time.sleep(self._poll_interval_s)
                with self._win_lock:
                    sync = bool(
                        self._boundaries
                    )  # stalled -> fall back to a forced drain
            self._stop_observation_window(sync=sync)
        # Write on the foreground (here and in set_export), never the poll thread, so it
        # stays inside the caller's temp-dir lifetime.
        for window_id in list(self._windows):
            self._maybe_write(window_id)
        super().close()

    # --- WindowFinalizerMixin hooks -------------------------------------------

    def _collect_delivered(self, *, sync: bool) -> None:
        # Events build in _on_activities as buffers arrive; only flush the tail at teardown.
        if sync and self._cuspy is not None:
            self._cuspy.flush(sync=True)

    def _is_boundary_covered(self, window_id: int, boundary_ns: int) -> bool:
        """Return whether delivered records cover ``(window_id, boundary_ns)``.

        Called sequentially from the single ``_PollThread`` (never concurrently with
        itself). Covers immediately when:
        - a genuinely post-window GPU work record arrives (launched at >= boundary_ns
          or uncorrelated with start_ns >= boundary_ns),
        - a device-wide synchronization API (``cudaDeviceSynchronize`` /
          ``cuCtxSynchronize``) starts at/after ``boundary_ns`` (covers the window
          immediately; in multi-GPU processes this does not distinguish which
          device was synced), or
        - the window had no correlated CUDA API records (``window_corrs`` is empty)
          and a post-boundary API record arrived.

        If a window launched CUDA APIs and no further GPU work or device sync follows
        (e.g. CPU/sync/PM-only aftermath with no pending post-window launches), any
        post-boundary record (or an in-window GPU tail) arms a short quiescence grace
        period (``_post_boundary_grace_s``, reset on each newly delivered GPU-work
        frame) so async ``join(force=False)`` finalizes naturally instead of timing
        out. Pending post-window launches suppress the quiescence timer so long GPU
        tails (> ``_post_boundary_grace_s``) are not truncated during active
        workloads; if no post-window launch follows, a silent kernel running longer
        than ``_post_boundary_grace_s`` can still be cut off by the grace timer.

        Note: CUPTI flushes GPU records in completion/buffer-fill order across streams,
        so a fast post-window kernel on another stream can cover before a long in-window
        kernel completes (same multi-stream caveat as start-time watermarking).
        """
        with self._lock:
            w = self._windows.get(window_id)
            if w is None:
                return True
            start = w["start"]
            reset_gen = self._frames_reset_gen
            list_id = id(self._timed_frames)
            cover: _WindowCoverState | None = w.get("cover")
            if (
                cover is None
                or cover.reset_gen != reset_gen
                or cover.list_id != list_id
                or len(self._timed_frames) < cover.scan_idx
            ):
                cover = _WindowCoverState(reset_gen=reset_gen, list_id=list_id)
                w["cover"] = cover
            scan_idx = cover.scan_idx
            new_frames = self._timed_frames[scan_idx:]

        saw_new_gpu_work = False
        pre_corrs = cover.pre_corrs
        window_corrs = cover.window_corrs
        future_corrs = cover.future_corrs
        pending_gpu_corrs = cover.pending_gpu_corrs
        post_gpu_corrs = cover.post_gpu_corrs
        pending_future_launch_corrs = cover.pending_future_launch_corrs

        for kind_str, frame in new_frames:
            s = frame["start_ns"]
            if kind_str in _API_KINDS:
                corr = frame["correlation_id"]
                cbid = frame.get("cbid")
                sync_set = _DEVICE_SYNC_CBIDS.get(kind_str, frozenset())
                if cbid is not None and sync_set:
                    if any(int(c) in sync_set for c in cbid[s >= boundary_ns].tolist()):
                        cover.scan_idx = scan_idx + len(new_frames)
                        return True
                pre_mask = s < start
                if pre_mask.any():
                    pc = corr[pre_mask]
                    new_pre = set(pc[pc != 0].tolist())
                    pre_corrs.update(new_pre)
                    window_corrs.difference_update(new_pre)
                    future_corrs.difference_update(new_pre)
                    pending_gpu_corrs.difference_update(new_pre)
                    post_gpu_corrs.difference_update(new_pre)
                    pending_future_launch_corrs.difference_update(new_pre)
                in_mask = (s >= start) & (s < boundary_ns)
                if in_mask.any():
                    wc = corr[in_mask]
                    new_win = set(wc[wc != 0].tolist()) - pre_corrs
                    window_corrs.update(new_win)
                    future_corrs.difference_update(new_win)
                    pending_gpu_corrs.difference_update(new_win)
                    pending_future_launch_corrs.difference_update(new_win)
                post_mask = s >= boundary_ns
                if post_mask.any():
                    fc = corr[post_mask]
                    new_fut = set(fc[fc != 0].tolist()) - pre_corrs - window_corrs
                    if (fc == 0).any():
                        cover.has_post_zero_corr_api = True
                    if new_fut:
                        future_corrs.update(new_fut)
                        launch_set = _GPU_LAUNCH_CBIDS.get(kind_str, frozenset())
                        if cbid is None or not launch_set:
                            pending_future_launch_corrs.update(new_fut)
                        else:
                            post_cbids = cbid[post_mask].tolist()
                            for c_id, c_cbid in zip(fc.tolist(), post_cbids):
                                if c_id in new_fut and int(c_cbid) in launch_set:
                                    pending_future_launch_corrs.add(c_id)
            elif kind_str in _GPU_WORK_KINDS:
                saw_new_gpu_work = True
                corr = frame["correlation_id"]
                post_mask = s >= boundary_ns
                if ((corr == 0) & post_mask).any():
                    cover.scan_idx = scan_idx + len(new_frames)
                    return True
                nz = corr[corr != 0]
                if len(nz):
                    new_gpu = set(nz.tolist())
                    pending_gpu_corrs.update(new_gpu - pre_corrs - window_corrs)
                if post_mask.any():
                    pg = corr[post_mask]
                    new_post_gpu = set(pg[pg != 0].tolist()) - pre_corrs
                    post_gpu_corrs.update(new_post_gpu)
            else:
                if (s >= boundary_ns).any():
                    cover.has_post_other_record = True

        cover.scan_idx = scan_idx + len(new_frames)

        # Immediate cover: post-window GPU work arrived, or pure-CPU window passed boundary.
        if future_corrs and not future_corrs.isdisjoint(pending_gpu_corrs):
            return True
        has_post_api = bool(future_corrs) or cover.has_post_zero_corr_api
        if has_post_api and not window_corrs:
            return True

        # Idle-GPU quiescence fallback: only when no post-window GPU launch is pending.
        has_post_record = (
            has_post_api
            or cover.has_post_other_record
            or not window_corrs.isdisjoint(post_gpu_corrs)
        )
        if has_post_record and not pending_future_launch_corrs:
            now = time.monotonic()
            if saw_new_gpu_work or cover.post_boundary_since is None:
                cover.post_boundary_since = now
            if (now - cover.post_boundary_since) >= self._post_boundary_grace_s:
                return True
        elif not has_post_record:
            cover.post_boundary_since = None
        return False

    def _finalize_window(self, window_id: int, boundary_ns: int) -> None:
        # Poll thread: build the trace-window dict and drop consumed rows. API frames
        # slice by CPU [start, boundary_ns); correlated GPU/host frames match by launch
        # correlation_id sets.
        with self._lock:
            w = self._windows.get(window_id)
            if w is None:
                return
            w.pop("cover", None)
            start = w["start"]
            (
                pre_corr_arr,
                window_corr_arr,
                future_corr_arr,
                in_window,
                keep,
                correlated_frames,
                counter_frames,
            ) = _partition_api_frames(self._timed_frames, start, boundary_ns)
            max_old_corr = max(
                int(pre_corr_arr[-1]) if len(pre_corr_arr) else 0,
                int(window_corr_arr[-1]) if len(window_corr_arr) else 0,
            )

            gpu_end_bound = boundary_ns
            dropped_uncorrelated = 0
            for kind_str, frame in correlated_frames:
                in_mask, keep_mask, unmatched_drops = _correlation_window_masks(
                    frame,
                    start,
                    boundary_ns,
                    window_corr_arr,
                    pre_corr_arr,
                    future_corr_arr,
                    max_old_corr,
                )
                dropped_uncorrelated += unmatched_drops
                if in_mask.any():
                    sliced = _slice_frame(frame, in_mask)
                    in_window.append((kind_str, sliced))
                    if kind_str in _GPU_WORK_KINDS:
                        gpu_end_bound = max(gpu_end_bound, int(sliced["end_ns"].max()))
                if keep_mask.any():
                    keep.append((kind_str, _slice_frame(frame, keep_mask)))

            for kind_str, frame in counter_frames:
                s = frame["start_ns"]
                in_mask = (s >= start) & (s < gpu_end_bound)
                if in_mask.any():
                    in_window.append((kind_str, _slice_frame(frame, in_mask)))
                # Subsequent windows open at or after boundary_ns, so counter samples
                # at >= boundary_ns stay buffered even when included in this window's tail.
                keep_mask = s >= boundary_ns
                if keep_mask.any():
                    keep.append((kind_str, _slice_frame(frame, keep_mask)))

            self._timed_frames = keep
            self._frames_reset_gen += 1

            ext: list[tuple[str, dict[str, Any]]] = []
            keep_ext: list[tuple[str, dict[str, Any]]] = []
            prev_ext_ids: set[int] = set()
            keep_ext_ids: set[int] = set()
            for kind_str, frame in self._ext_frames:
                if kind_str == "external_correlation":
                    prev_ext_ids.update(frame["external_id"].tolist())
                in_mask, keep_mask, unmatched_drops = _correlation_window_masks(
                    frame,
                    start,
                    boundary_ns,
                    window_corr_arr,
                    pre_corr_arr,
                    future_corr_arr,
                    max_old_corr,
                )
                dropped_uncorrelated += unmatched_drops
                if in_mask.any():
                    ext.append((kind_str, _slice_frame(frame, in_mask)))
                if keep_mask.any():
                    kept_frame = _slice_frame(frame, keep_mask)
                    keep_ext.append((kind_str, kept_frame))
                    if kind_str == "external_correlation":
                        keep_ext_ids.update(kept_frame["external_id"].tolist())
            self._ext_frames = keep_ext
            if dropped_uncorrelated:
                self._dropped_uncorrelated_rows += dropped_uncorrelated
                logger.debug(
                    "Dropped %d uncorrelated rows while finalizing window %d",
                    dropped_uncorrelated,
                    window_id,
                )
            meta = dict(self._ext_metadata)
            with self._ann_lock:
                active_ext = set(self._active_ext_ids)
            for eid in prev_ext_ids - (keep_ext_ids | active_ext):
                self._ext_metadata.pop(eid, None)
        columns = _concat_frames_by_kind(in_window + ext)
        # Attach the per-collective blob as a "metadata" column on the GPU-op kinds (these
        # columns are this thread's now, no lock). No-op without comms metadata.
        _attach_metadata(columns, meta, self._metadata_resolver)
        _add_graph_event_node_spans(columns, lane_resolver=self._lane_resolver)
        graph_deps = _window_graph_deps(self._dependency_resolver, columns)
        with self._lock:
            w = self._windows.get(window_id)
            if w is None:
                return
            w["built"] = {
                "columns": columns,
                "user_annotations": w["annotations"],
                "thread_resource_map": w["thread_map"],
                "start_ns": start,
                "graph_deps": graph_deps,
                # event-record node graph_node_id -> cudaEvent_t handle, to tag EventRecord
                # spans at render (the CUDA_EVENT record has no event field). Snapshot the
                # shared recorder map so a later graph-destroy purge can't race the merge.
                "graph_event_record_events": dict(self._graph_event_record_events),
            }

    def _maybe_write(self, window_id: int) -> None:
        # Write once the window is both built and has its paths; foreground-only. The
        # del-under-lock makes the writer single.
        with self._lock:
            w = self._windows.get(window_id)
            if w is None or w["built"] is None or w["out"] is None:
                return
            built, cpu, out = w["built"], w["cpu"], w["out"]
            del self._windows[window_id]
        try:
            merge_trace_window_into_chrome_trace(
                cpu,
                out,
                built,
                trace_name=out,
                pftrace_compression_level=self._pftrace_compression_level,
            )
        finally:
            with contextlib.suppress(OSError):  # the CPU trace is a throwaway snapshot
                os.remove(cpu)


# --- raw columns -> named-column frames --------------------------------------
# Turn Cuspy's per-kind columns ({field_id: array}) into named numpy columns the merge
# consumes directly. Owns column shape, demangling, clock conversion, and graph-annotation
# resolution -- on the worker thread while the active-id chain is live.


def _named_len(frame: dict[str, Any]) -> int:
    for col in frame.values():
        return len(col)
    return 0


def _slice_frame(frame: dict[str, Any], mask: Any) -> dict[str, Any]:
    return {name: col[mask] for name, col in frame.items()}


def _correlation_window_masks(
    frame: dict[str, Any],
    start_ns: int,
    boundary_ns: int,
    window_corr_arr: Any,
    pre_corr_arr: Any,
    future_corr_arr: Any,
    max_old_corr: int,
) -> tuple[Any, Any, int]:
    """Compute ``(in_mask, keep_mask, unmatched_drop_count)`` for a frame correlated by
    launch ``correlation_id``.

    Nonzero IDs match by launch-window membership: rows in ``pre_corr_arr`` are always
    dropped without being counted in ``unmatched_drop_count``; rows in ``window_corr_arr``
    enter this window; rows in ``future_corr_arr`` or (when ``max_old_corr > 0``) newer
    than ``max_old_corr`` (arriving ahead of their API record across a CUPTI buffer
    boundary) stay buffered. When ``start_ns`` is present, ``correlation_id == 0`` rows
    fall back to ``[start_ns, boundary_ns)`` and unmatched rows with
    ``start_ns >= boundary_ns`` stay buffered, while older unmatched rows with
    ``start_ns < boundary_ns`` (e.g. lagging warmup kernels whose API records were cleared
    at ``open_window``) are dropped and counted. When ``start_ns`` is absent
    (``external_correlation``), ``correlation_id == 0`` rows enter this window and
    unmatched old nonzero IDs (including rows arriving ahead of their post-window API row
    when ``max_old_corr == 0``) are dropped and counted.
    """
    corr = frame["correlation_id"]
    in_corr = np.isin(corr, window_corr_arr)
    is_pre = np.isin(corr, pre_corr_arr)
    is_future = np.isin(corr, future_corr_arr) | (
        (max_old_corr > 0) & (corr > max_old_corr)
    )
    if "start_ns" in frame:
        s = frame["start_ns"]
        in_mask = in_corr | ((corr == 0) & (s >= start_ns) & (s < boundary_ns))
        keep_mask = (~in_mask) & (~is_pre) & (is_future | (s >= boundary_ns))
    else:
        in_mask = in_corr | (corr == 0)
        keep_mask = (~in_mask) & (~is_pre) & is_future
    unmatched_drops = int(((corr != 0) & (~in_mask) & (~keep_mask) & (~is_pre)).sum())
    return in_mask, keep_mask, unmatched_drops


def _concat_frames_by_kind(
    frames: list[tuple[str, dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Group same-kind frames and concatenate their columns (same-kind frames share a column
    set); a single frame is passed through without a copy."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for kind_str, frame in frames:
        grouped.setdefault(kind_str, []).append(frame)
    out: dict[str, dict[str, Any]] = {}
    for kind_str, group in grouped.items():
        if len(group) == 1:
            out[kind_str] = group[0]
        else:
            out[kind_str] = {
                name: np.concatenate([g[name] for g in group]) for name in group[0]
            }
    return out


def _attach_metadata(
    columns: dict[str, dict[str, Any]],
    external_metadata: dict[int, str],
    metadata_resolver: Any,
) -> None:
    """Attach the per-collective blob as a ``metadata`` object column on the GPU-op kinds by
    two routes: eager ``correlation_id -> external_id -> blob`` and graph ``graph_node_id``
    via ``metadata_resolver``. Mutates ``columns`` in place; no-op when neither applies."""
    if not external_metadata and metadata_resolver is None:
        return
    # Scope to ids we have a blob for: an op may carry an EXTERNAL_CORRELATION record per
    # active kind, so this picks the collective's and avoids a region id shadowing it.
    corr_to_ext: dict[int, int] = {}
    ext = columns.get("external_correlation")
    if external_metadata and ext is not None:
        corr_to_ext = {
            corr: external_id
            for corr, external_id in zip(
                ext["correlation_id"].tolist(), ext["external_id"].tolist()
            )
            if external_id in external_metadata
        }
    for kind_str in ("kernel", "gpu_memcpy", "gpu_memset"):
        c = columns.get(kind_str)
        if not c or not len(c["correlation_id"]):
            continue
        corr_l = c["correlation_id"].tolist()
        gnid_l = c["graph_node_id"].tolist()
        meta = np.empty(len(corr_l), dtype=object)
        meta[:] = None
        for i in range(len(corr_l)):
            if external_metadata:
                external_id = corr_to_ext.get(corr_l[i])
                if external_id is not None:
                    blob = external_metadata.get(external_id)
                    if blob is not None:
                        meta[i] = blob
                        continue  # eager hit; don't also consult the graph resolver
            if metadata_resolver is not None:
                node = gnid_l[i] or 0
                if node:
                    blob = metadata_resolver(node)
                    if blob is not None:
                        meta[i] = blob
        c["metadata"] = meta


def _add_graph_event_node_spans(
    columns: dict[str, dict[str, Any]],
    start_ns: int | None = None,
    boundary_ns: int | None = None,
    lane_resolver: Any = None,
) -> None:
    """Derive a timed ``graph_event_node`` span frame from the resolved CUDA_EVENT records in
    this window, so graph event-record nodes render as (point) spans and become dependency-arrow
    endpoints. Keeps only rows resolved to a graph node (``graph_node_id != 0``) with a nonzero
    device timestamp (``start_ns > 0``). When ``start_ns`` and ``boundary_ns`` are provided
    (standalone callers), additionally filters to ``[start_ns, boundary_ns)``; ``_finalize_window``
    omits them because ``columns["cuda_event"]`` is already correlation-filtered. Older drivers
    report zero graph IDs and produce none."""
    ce = columns.get("cuda_event")
    if ce is None or "graph_node_id" not in ce or "start_ns" not in ce:
        return
    gnid = ce["graph_node_id"]
    s = ce["start_ns"]
    mask = (gnid != 0) & (s > 0)
    if start_ns is not None and boundary_ns is not None:
        mask = mask & (s >= start_ns) & (s < boundary_ns)
    if not mask.any():
        return
    g = gnid[mask]
    frame = {
        "start_ns": s[mask],
        "end_ns": ce["end_ns"][mask],
        "device_id": ce["device_id"][mask],
        "context_id": ce["context_id"][mask],
        "stream_id": ce["stream_id"][mask],
        "correlation_id": ce["correlation_id"][mask],
        "graph_node_id": g,
        "source_graph_node_id": ce["source_graph_node_id"][mask],
        "graph_id": g >> 32,
        "annotation": ce["annotation"][mask],
    }
    # This frame is synthesized after _on_activities has already run the lane resolver over the
    # _COLUMN_BUILDERS frames, so it has to attach its own lane columns -- without them the
    # export's reassignment is gated off and an event node strands on its capture stream while
    # the collective's kernel moves to the process-group lane.
    if lane_resolver is not None:
        frame["logical_lane"], frame["lane_name"] = _resolve_lane_columns(
            lane_resolver, frame
        )
    columns["graph_event_node"] = frame


def _nearest_present_preds(resolver: Any, node: int, present: set[int]) -> list[int]:
    """Predecessors of ``node`` collapsed to the nearest ones that render as spans.

    Walks the recorded predecessor edges, stepping THROUGH nodes absent from ``present``
    (event_record / wait_event / empty -- graph nodes CUPTI does not render as GPU-op spans, so
    they can never be arrow endpoints) until it reaches present ancestors. This is what lets a
    dependency arrow span a kernel -> event_record -> wait_event -> kernel chain (e.g. the nodes
    NCCL inserts under NCCL_GRAPH_MIXING_SUPPORT) instead of vanishing at the non-rendered node.
    """
    out: list[int] = []
    seen: set[int] = set()
    stack = list(resolver(node) or ())
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        if p in present:
            out.append(p)
        else:
            stack.extend(resolver(p) or ())
    return out


def _window_graph_deps(
    resolver: Any, columns: dict[str, dict[str, Any]]
) -> dict[int, list[int]]:
    """Resolve the graph node->node dependency edges for the graph_node_ids present in this
    window, so the export can draw node->node arrows. Predecessors are collapsed through
    non-rendered nodes (see :func:`_nearest_present_preds`) so an arrow reaches the nearest node
    that actually renders; for kernel-only graphs this is identical to the raw one-hop edges.
    Empty when there is no resolver, no graphed ops, or no recorded dependencies."""
    if resolver is None:
        return {}
    present: set[int] = set()
    for kind_str in (
        "kernel",
        "gpu_memcpy",
        "gpu_memset",
        "graph_event_node",
        "graph_host_node",
    ):
        c = columns.get(kind_str)
        if c is not None and "graph_node_id" in c:
            present.update(int(g) for g in np.unique(c["graph_node_id"]) if g)
    deps: dict[int, list[int]] = {}
    for g in present:
        preds = _nearest_present_preds(resolver, g, present)
        if preds:
            deps[g] = preds
    return deps


def _demangle_column(names: Any) -> Any:
    out = np.empty(len(names), dtype=object)
    for i, raw in enumerate(names.tolist()):
        out[i] = _demangle_symbol(raw)
    return out


def _source_gnid(cols, cat, gnid: Any) -> Any:
    """Per-row source (capture-graph) node id, 0 where CUPTI reports none -- either this ABI
    predates the field or the kind lacks it (e.g. GRAPH_HOST_NODE). A node id
    is never 0 (its graph id occupies the high word and starts at 1), so the column says
    which rows carry a real source id rather than quietly repeating the exec one."""
    field = getattr(cat, "SOURCE_GRAPH_NODE_ID", None)
    col = None if field is None else cols.get(field.id)
    return np.zeros_like(gnid) if col is None else col.astype(np.int64)


def _resolve_node_id(resolver, src: int, exec_id: int) -> Any:
    """Resolve one node against the registry, source node first, then the exec node id (0
    source = none reported, so straight to the exec id). Which key a graph's entries are
    under is that capture's choice (annotation_config["key_by"]: rekeyed to each exec graph,
    or left on the capture graph for CUPTI's sourceGraphNodeId), and a trace can mix graphs
    that chose differently, so both are tried. The two key spaces hold different graph ids,
    so a hit is never ambiguous."""
    if resolver is None:
        return None
    hit = resolver(src) if src else None
    return hit or (resolver(exec_id) if exec_id != src else None)


def _resolve_annotation_column(resolver, gnid: Any, src_gnid: Any) -> Any:
    """Per-row graph annotation as an object column. None resolver -> all-None column, no
    calls. The resolver is memoized per node id by the observer (see
    CuspyObserver._annotation_resolver), so distinct nodes resolve once for its
    lifetime."""
    n = len(gnid)
    out = np.empty(n, dtype=object)
    if resolver is None:
        out[:] = None
        return out
    for i, (g, s) in enumerate(zip(gnid.tolist(), src_gnid.tolist())):
        out[i] = _resolve_node_id(resolver, s, g)
    return out


def _resolve_host_fn_columns(host_fns: dict[int, Any], frame: dict[str, Any]) -> Any:
    """Per-row (host_fn name, host_fn addr) for host-node rows, from the recorder's
    graph_node_id -> (name, addr) map (recorded at graph instantiate; host nodes carry no
    name in the CUPTI record). name is None and addr 0 for nodes not in the map."""
    gnid = frame["graph_node_id"]
    n = len(gnid)
    names = np.full(n, None, dtype=object)
    addrs = np.zeros(n, dtype=np.int64)
    for i, g in enumerate(gnid.tolist()):
        entry = host_fns.get(g)
        if entry is not None:
            names[i], addrs[i] = entry
    return names, addrs


# Where a resolver's lane ordinal lands (see LaneResolver). Above any CUDA stream id, so a lane
# and a stream are never the same display lane, and a constant rather than "next free id in this
# window" so one logical lane keeps one id across traces of a job -- consumers compare lanes
# between traces. Readable on sight: 100008 is resolver lane 8.
LOGICAL_LANE_BASE = 100_000


def _resolve_lane_columns(lane_resolver, frame: dict[str, Any]) -> Any:
    """Per-row (logical_lane, lane_name) for graphed ops. Graphed rows (graph_node_id != 0)
    get the resolver's (lane, name), or keep their CUDA stream when it returns None; eager rows
    keep their CUDA stream and no name (Cuspy names those "stream N"). The resolver is
    keyed and memoized on graph_node_id by the observer (see CuspyObserver._lane_resolver),
    so distinct nodes resolve once for its lifetime.

    A resolver returns an ordinal in its own space, which is placed in the reserved lane range
    here (LOGICAL_LANE_BASE) -- lanes share the CUDA stream namespace, so an un-offset ordinal
    would be indistinguishable from a stream id, and the two would render as one lane. This is
    the only place lanes are assigned, so it is the only place that has to hold the invariant.
    Returning the op's own stream number is therefore still a distinct logical lane; None is how
    a resolver says "leave it on its CUDA stream"."""
    gnid = frame["graph_node_id"]
    src_gnid = frame.get("source_graph_node_id")
    if src_gnid is None:
        src_gnid = gnid
    n = len(gnid)
    logical = np.array(
        frame["stream_id"], dtype=np.int64
    )  # default: the op's CUDA stream
    names = np.full(n, None, dtype=object)
    for i, (g, s) in enumerate(zip(gnid.tolist(), src_gnid.tolist())):
        if not g:
            continue
        # A lane is read off the node's annotation, so it resolves in whichever key space
        # that graph kept its annotations in (see _resolve_node_id).
        res = _resolve_node_id(lane_resolver, s, g)
        if res is not None:
            lane, names[i] = res
            logical[i] = lane + (0 if lane >= LOGICAL_LANE_BASE else LOGICAL_LANE_BASE)
    return logical, names


def _kernel_columns(cols, convert, resolver):
    gnid = cols[Kernel.GRAPH_NODE_ID.id].astype(np.int64)
    src_gnid = _source_gnid(cols, Kernel, gnid)
    corr = cols[Kernel.CORRELATION_ID.id].astype(np.int64)
    return {
        "start_ns": convert(cols[Kernel.START.id]),
        "end_ns": convert(cols[Kernel.END.id]),
        "device_id": cols[Kernel.DEVICE_ID.id].astype(np.int64),
        "context_id": cols[Kernel.CONTEXT_ID.id].astype(np.int64),
        "stream_id": cols[Kernel.STREAM_ID.id].astype(np.int64),
        "correlation_id": corr,
        "graph_node_id": gnid,
        "source_graph_node_id": src_gnid,
        "graph_id": cols[Kernel.GRAPH_ID.id].astype(np.int64),
        "name": _demangle_column(cols[Kernel.NAME.id]),
        "annotation": _resolve_annotation_column(resolver, gnid, src_gnid),
        "grid_x": cols[Kernel.GRID_X.id].astype(np.int64),
        "grid_y": cols[Kernel.GRID_Y.id].astype(np.int64),
        "grid_z": cols[Kernel.GRID_Z.id].astype(np.int64),
        "block_x": cols[Kernel.BLOCK_X.id].astype(np.int64),
        "block_y": cols[Kernel.BLOCK_Y.id].astype(np.int64),
        "block_z": cols[Kernel.BLOCK_Z.id].astype(np.int64),
        "registers_per_thread": cols[Kernel.REGISTERS_PER_THREAD.id].astype(np.int64),
        "static_shared_memory": cols[Kernel.STATIC_SHARED_MEMORY.id].astype(np.int64),
        "dynamic_shared_memory": cols[Kernel.DYNAMIC_SHARED_MEMORY.id].astype(np.int64),
        "priority": cols[Kernel.LAUNCH_PRIORITY.id].astype(np.int64),
        "queued": convert(cols[Kernel.QUEUED.id]),
        "channel": cols[Kernel.CHANNEL_ID.id].astype(np.int64),
        "channel_type": cols[Kernel.CHANNEL_TYPE.id].astype(np.int64),
    }


def _memcpy_columns(cols, convert, resolver):
    gnid = cols[Memcpy.GRAPH_NODE_ID.id].astype(np.int64)
    src_gnid = _source_gnid(cols, Memcpy, gnid)
    corr = cols[Memcpy.CORRELATION_ID.id].astype(np.int64)
    return {
        "start_ns": convert(cols[Memcpy.START.id]),
        "end_ns": convert(cols[Memcpy.END.id]),
        "device_id": cols[Memcpy.DEVICE_ID.id].astype(np.int64),
        "context_id": cols[Memcpy.CONTEXT_ID.id].astype(np.int64),
        "stream_id": cols[Memcpy.STREAM_ID.id].astype(np.int64),
        "correlation_id": corr,
        "graph_node_id": gnid,
        "source_graph_node_id": src_gnid,
        "graph_id": cols[Memcpy.GRAPH_ID.id].astype(np.int64),
        "annotation": _resolve_annotation_column(resolver, gnid, src_gnid),
        "bytes": cols[Memcpy.BYTES.id].astype(np.int64),
        "copy_kind": cols[Memcpy.COPY_KIND.id].astype(np.int64),
        "src_kind": cols[Memcpy.SRC_KIND.id].astype(np.int64),
        "dst_kind": cols[Memcpy.DST_KIND.id].astype(np.int64),
        "flags": cols[Memcpy.FLAGS.id].astype(np.int64),
        "channel": cols[Memcpy.CHANNEL_ID.id].astype(np.int64),
        "channel_type": cols[Memcpy.CHANNEL_TYPE.id].astype(np.int64),
    }


def _memcpy2_columns(cols, convert, resolver):
    # Peer-to-peer (MEMCPY2): same output columns as _memcpy_columns so the frames concatenate
    # under one "gpu_memcpy" kind; reads the MEMCPY2 field ids (src/dst device fields shift
    # correlation/graph ids). src/dst device aren't surfaced (the span on the issuing device's
    # lane is what's wanted), but they're available on Memcpy2 if needed later.
    gnid = cols[Memcpy2.GRAPH_NODE_ID.id].astype(np.int64)
    src_gnid = _source_gnid(cols, Memcpy2, gnid)
    corr = cols[Memcpy2.CORRELATION_ID.id].astype(np.int64)
    return {
        "start_ns": convert(cols[Memcpy2.START.id]),
        "end_ns": convert(cols[Memcpy2.END.id]),
        "device_id": cols[Memcpy2.DEVICE_ID.id].astype(np.int64),
        "context_id": cols[Memcpy2.CONTEXT_ID.id].astype(np.int64),
        "stream_id": cols[Memcpy2.STREAM_ID.id].astype(np.int64),
        "correlation_id": corr,
        "graph_node_id": gnid,
        "source_graph_node_id": src_gnid,
        "graph_id": cols[Memcpy2.GRAPH_ID.id].astype(np.int64),
        "annotation": _resolve_annotation_column(resolver, gnid, src_gnid),
        "bytes": cols[Memcpy2.BYTES.id].astype(np.int64),
        "copy_kind": cols[Memcpy2.COPY_KIND.id].astype(np.int64),
        "src_kind": cols[Memcpy2.SRC_KIND.id].astype(np.int64),
        "dst_kind": cols[Memcpy2.DST_KIND.id].astype(np.int64),
        "flags": cols[Memcpy2.FLAGS.id].astype(np.int64),
        "channel": cols[Memcpy2.CHANNEL_ID.id].astype(np.int64),
        "channel_type": cols[Memcpy2.CHANNEL_TYPE.id].astype(np.int64),
    }


def _memset_columns(cols, convert, resolver):
    gnid = cols[Memset.GRAPH_NODE_ID.id].astype(np.int64)
    src_gnid = _source_gnid(cols, Memset, gnid)
    corr = cols[Memset.CORRELATION_ID.id].astype(np.int64)
    return {
        "start_ns": convert(cols[Memset.START.id]),
        "end_ns": convert(cols[Memset.END.id]),
        "device_id": cols[Memset.DEVICE_ID.id].astype(np.int64),
        "context_id": cols[Memset.CONTEXT_ID.id].astype(np.int64),
        "stream_id": cols[Memset.STREAM_ID.id].astype(np.int64),
        "correlation_id": corr,
        "graph_node_id": gnid,
        "source_graph_node_id": src_gnid,
        "graph_id": cols[Memset.GRAPH_ID.id].astype(np.int64),
        "annotation": _resolve_annotation_column(resolver, gnid, src_gnid),
        "bytes": cols[Memset.BYTES.id].astype(np.int64),
        "value": cols[Memset.VALUE.id].astype(np.int64),
        "memory_kind": cols[Memset.MEMORY_KIND.id].astype(np.int64),
        "flags": cols[Memset.FLAGS.id].astype(np.int64),
        "channel": cols[Memset.CHANNEL_ID.id].astype(np.int64),
        "channel_type": cols[Memset.CHANNEL_TYPE.id].astype(np.int64),
    }


def _graph_host_node_columns(cols, convert, resolver):
    gnid = cols[GraphHostNode.GRAPH_NODE_ID.id].astype(np.int64)
    src_gnid = _source_gnid(cols, GraphHostNode, gnid)
    return {
        "start_ns": convert(cols[GraphHostNode.START.id]),
        "end_ns": convert(cols[GraphHostNode.END.id]),
        "device_id": cols[GraphHostNode.DEVICE_ID.id].astype(np.int64),
        "context_id": cols[GraphHostNode.CONTEXT_ID.id].astype(np.int64),
        "stream_id": cols[GraphHostNode.STREAM_ID.id].astype(np.int64),
        "correlation_id": cols[GraphHostNode.CORRELATION_ID.id].astype(np.int64),
        "graph_node_id": gnid,
        "source_graph_node_id": src_gnid,
        "graph_id": cols[GraphHostNode.GRAPH_ID.id].astype(np.int64),
        "annotation": _resolve_annotation_column(resolver, gnid, src_gnid),
        "process_id": cols[GraphHostNode.PROCESS_ID.id].astype(np.int64),
        "thread_id": cols[GraphHostNode.THREAD_ID.id].astype(np.int64),
    }


def _api_columns(cols, convert, resolver):
    del resolver
    return {
        "cbid": cols[Api.CBID.id].astype(np.int64),
        "start_ns": convert(cols[Api.START.id]),
        "end_ns": convert(cols[Api.END.id]),
        "process_id": cols[Api.PROCESS_ID.id].astype(np.int64),
        "thread_id": cols[Api.THREAD_ID.id].astype(np.int64),
        "correlation_id": cols[Api.CORRELATION_ID.id].astype(np.int64),
    }


def _external_correlation_columns(cols, convert, resolver):
    del convert, resolver
    external_id = cols[ExternalCorrelation.EXTERNAL_ID.id].astype(np.int64)
    return {
        "external_kind": cols[ExternalCorrelation.EXTERNAL_KIND.id].astype(np.int64),
        "external_id": external_id,
        "correlation_id": cols[ExternalCorrelation.CORRELATION_ID.id].astype(np.int64),
        # Default to the raw innermost id; _resolve_user_external_ids overrides the
        # rows that resolve to an enclosing named region (chain is live at dispatch).
        "user_external_id": external_id.copy(),
    }


def _overhead_columns(cols, convert, resolver):
    del resolver
    kinds = cols[Overhead.OVERHEAD_KIND.id].astype(np.int64)
    names = np.empty(len(kinds), dtype=object)
    for i, k in enumerate(kinds.tolist()):
        names[i] = OVERHEAD_KIND_NAMES.get(k, f"overhead_{k}")
    return {
        "start_ns": convert(cols[Overhead.START.id]),
        "end_ns": convert(cols[Overhead.END.id]),
        "correlation_id": cols[Overhead.CORRELATION_ID.id].astype(np.int64),
        "name": names,
    }


def _sync_columns(cols, convert, resolver):
    del resolver
    return {
        "sync_type": cols[Sync.TYPE.id].astype(np.int64),
        "start_ns": convert(cols[Sync.START.id]),
        "end_ns": convert(cols[Sync.END.id]),
        "context_id": cols[Sync.CONTEXT_ID.id].astype(np.int64),
        "stream_id": cols[Sync.STREAM_ID.id].astype(np.int64),
        "correlation_id": cols[Sync.CORRELATION_ID.id].astype(np.int64),
        "cuda_event_id": cols[Sync.CUDA_EVENT_ID.id].astype(np.int64),
        "cuda_event_sync_id": cols[Sync.CUDA_EVENT_SYNC_ID.id].astype(np.int64),
    }


def _cuda_event_columns(cols, convert, resolver):
    # CUPTI 13.5 reports these IDs directly; older drivers leave them zero.
    gnid = cols[CudaEvent.GRAPH_NODE_ID.id].astype(np.int64)
    src = _source_gnid(cols, CudaEvent, gnid)
    # start_ns is the event-record node's device timestamp (0 when device timestamps are off);
    # a point span (end == start). The frame stays a join input (is_timed=False); the timed
    # graph_event_node span frame is derived from it per window in _add_graph_event_node_spans.
    start_ns = convert(cols[CudaEvent.DEVICE_TIMESTAMP.id])
    return {
        "cuda_event_sync_id": cols[CudaEvent.CUDA_EVENT_SYNC_ID.id].astype(np.int64),
        "correlation_id": cols[CudaEvent.CORRELATION_ID.id].astype(np.int64),
        "device_id": cols[CudaEvent.DEVICE_ID.id].astype(np.int64),
        "context_id": cols[CudaEvent.CONTEXT_ID.id].astype(np.int64),
        "stream_id": cols[CudaEvent.STREAM_ID.id].astype(np.int64),
        "event_id": cols[CudaEvent.EVENT_ID.id].astype(np.int64),
        "graph_node_id": gnid,
        "source_graph_node_id": src,
        "annotation": _resolve_annotation_column(resolver, gnid, src),
        "start_ns": start_ns,
        "end_ns": start_ns,
    }


def _environment_columns(cols, convert, resolver):
    del resolver
    # DATA is the union's first 8 bytes (u64): the primary metric pair (e.g. POWER ->
    # power | powerLimit<<32, SPEED -> smClock | memoryClock<<32). Split by environment_kind
    # in the consumer (trace) into the counter tracks.
    return {
        "start_ns": convert(cols[Environment.TIMESTAMP.id]),
        "device_id": cols[Environment.DEVICE_ID.id].astype(np.int64),
        "environment_kind": cols[Environment.ENVIRONMENT_KIND.id].astype(np.int64),
        "data": cols[Environment.ENVIRONMENT_KIND_DATA.id].astype(np.uint64),
    }


# kind -> (chrome-trace tag, column builder, is_timed). Timed kinds live in _timed_frames;
# join inputs (external_correlation, cuda_event) live in _ext_frames and are sliced by
# launch correlation_id on finalize.
_COLUMN_BUILDERS: dict[int, tuple[str, Any, bool]] = {
    int(ActivityKind.CONCURRENT_KERNEL): ("kernel", _kernel_columns, True),
    int(ActivityKind.MEMCPY): ("gpu_memcpy", _memcpy_columns, True),
    int(ActivityKind.MEMCPY2): ("gpu_memcpy", _memcpy2_columns, True),
    int(ActivityKind.MEMSET): ("gpu_memset", _memset_columns, True),
    int(ActivityKind.GRAPH_HOST_NODE): (
        "graph_host_node",
        _graph_host_node_columns,
        True,
    ),
    int(ActivityKind.RUNTIME): ("cuda_runtime", _api_columns, True),
    int(ActivityKind.DRIVER): ("cuda_driver", _api_columns, True),
    int(ActivityKind.EXTERNAL_CORRELATION): (
        "external_correlation",
        _external_correlation_columns,
        False,
    ),
    int(ActivityKind.OVERHEAD): ("overhead", _overhead_columns, True),
    int(ActivityKind.SYNCHRONIZATION): ("cuda_sync", _sync_columns, True),
    int(ActivityKind.CUDA_EVENT): ("cuda_event", _cuda_event_columns, False),
    int(ActivityKind.ENVIRONMENT): ("environment", _environment_columns, True),
}
