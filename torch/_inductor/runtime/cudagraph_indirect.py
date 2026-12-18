from __future__ import annotations

import bisect
import ctypes
import dataclasses
import threading
from collections import defaultdict, deque
from typing import Any

from torch.utils._ordered_set import OrderedSet


_MAX_SNAPSHOT_BYTES = 64 << 20


@dataclasses.dataclass(frozen=True)
class HostCopy:
    source: int
    destination: int
    size: int
    image: bytes | None
    stream: int
    ordered: bool = False
    captured: bool | None = None
    completion: int = 0


@dataclasses.dataclass(frozen=True)
class IndirectCopy:
    node: int | None
    destination: int
    image: bytes
    # Byte offset, range index (-1 for a constant), displacement or pointer.
    fields: tuple[tuple[int, int, int], ...]


class _RuntimeCopy(ctypes.Structure):
    _fields_ = [
        ("dst", ctypes.c_void_p),
        ("src", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("kind", ctypes.c_int),
        ("stream", ctypes.c_void_p),
    ]


class _DriverCopy(ctypes.Structure):
    _fields_ = [
        ("dst", ctypes.c_void_p),
        ("src", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("stream", ctypes.c_void_p),
    ]


class _Handles(ctypes.Structure):
    _fields_ = [("first", ctypes.c_void_p), ("second", ctypes.c_void_p)]


class HostCopyRecorder:
    r"""Snapshot H2D sources and their stream ordering during one capture."""

    def __init__(self, stream: int):
        self.stream = stream
        self.records: tuple[HostCopy, ...] = ()
        self._cupti: Any = None
        self._subscriber: int | None = None
        self._callback_handle: Any = None
        self._operations: dict[tuple[int, int], str] = {}
        self._pending: dict[tuple[int, int, int, int], tuple[str, Any]] = {}
        self._runtime_copies: dict[int, int] = defaultdict(int)
        self._copies: list[HostCopy] = []
        self._streams: dict[int, OrderedSet[int]] = defaultdict(OrderedSet)
        self._events: dict[int, OrderedSet[int]] = {}
        self._fences: list[int] = []
        self._error: BaseException | None = None
        self._lock = threading.RLock()

    def _snapshot(self, operation: str, pointer: int) -> HostCopy | None:
        runtime = operation.startswith("runtime")
        params = (_RuntimeCopy if runtime else _DriverCopy).from_address(pointer)
        source, destination, size = (
            int(params.src or 0),
            int(params.dst or 0),
            params.size,
        )
        if not source or not destination or not size:
            return None
        default_copy = operation.startswith("driver_default") or (
            runtime and params.kind == 4
        )
        if default_copy:
            from cuda.bindings import runtime as cuda

            from torch.cuda._utils import _check_cuda_bindings

            src = _check_cuda_bindings(cuda.cudaPointerGetAttributes(source))
            dst = _check_cuda_bindings(cuda.cudaPointerGetAttributes(destination))
            if int(src.type) not in (0, 1) or int(dst.type) != 2:
                return None
        elif runtime and params.kind != 1:
            return None
        synchronous = operation.endswith("_sync")
        stream = 0 if synchronous else int(params.stream or 0)
        image = ctypes.string_at(source, size) if size <= _MAX_SNAPSHOT_BYTES else None
        return HostCopy(source, destination, size, image, stream, synchronous)

    def _callback(self, _userdata, domain, cbid, data):
        try:
            with self._lock:
                if self._error is not None:
                    return
                if not hasattr(data, "callback_site"):
                    data = self._cupti.CallbackData.from_ptr(data)
                thread = threading.get_ident()
                domain, cbid = int(domain), int(cbid)
                key = (thread, domain, cbid, int(data.correlation_id))
                if int(data.callback_site) == 0:
                    operation = self._operations[domain, cbid]
                    pointer = int(data.function_params)
                    if operation.startswith(("runtime", "driver")):
                        if (
                            operation.startswith("driver")
                            and self._runtime_copies[thread]
                        ):
                            return
                        arguments = self._snapshot(operation, pointer)
                        if arguments is None:
                            return
                        from cuda.bindings import runtime

                        from torch.cuda._utils import _check_cuda_bindings

                        status = _check_cuda_bindings(
                            runtime.cudaStreamIsCapturing(arguments.stream)
                        )
                        arguments = dataclasses.replace(
                            arguments, captured=int(status) == 1
                        )
                        if operation.startswith("runtime"):
                            self._runtime_copies[thread] += 1
                    elif operation == "device_sync":
                        arguments = ()
                    else:
                        params = _Handles.from_address(pointer)
                        first = int(params.first or 0)
                        arguments = (first,)
                        if operation in ("event_record", "stream_wait"):
                            arguments += (int(params.second or 0),)
                    self._pending[key] = operation, arguments
                    return
                pending = self._pending.pop(key, None)
                if pending is None:
                    return
                operation, arguments = pending
                if operation.startswith("runtime"):
                    self._runtime_copies[thread] -= 1
                result = int(data.function_return_value)
                if result and ctypes.c_int.from_address(result).value == 0:
                    if (
                        operation.startswith(("runtime", "driver"))
                        and not arguments.ordered
                        and arguments.captured is False
                    ):
                        from cuda.bindings import runtime

                        from torch.cuda._utils import _check_cuda_bindings

                        event = int(
                            _check_cuda_bindings(
                                runtime.cudaEventCreateWithFlags(
                                    runtime.cudaEventDisableTiming
                                )
                            )
                        )
                        self._fences.append(event)
                        _check_cuda_bindings(
                            runtime.cudaEventRecord(event, arguments.stream)
                        )
                        arguments = dataclasses.replace(arguments, completion=event)
                    self._complete(operation, arguments)
        except BaseException as error:
            self._error = error

    def _complete(self, operation, arguments):
        if operation.startswith(("runtime", "driver")):
            self._streams[arguments.stream].add(len(self._copies))
            self._copies.append(arguments)
            return
        if operation == "event_record":
            event, stream = arguments
            self._events[event] = self._streams[stream].copy()
            return
        if operation == "stream_wait":
            stream, event = arguments
            self._streams[stream].update(self._events.get(event, ()))
            return
        if operation == "device_sync":
            copies = range(len(self._copies))
        elif operation == "event_sync":
            copies = self._events.get(arguments[0], ())
        else:
            copies = self._streams[arguments[0]]
        for index in copies:
            self._copies[index] = dataclasses.replace(self._copies[index], ordered=True)

    def __enter__(self):
        from torch._inductor.cudagraph_runtime import CaptureDeclined

        try:
            from cupti import cupti  # pyrefly: ignore[missing-import]
        except ImportError as error:
            raise CaptureDeclined(
                "cudagraph_runtime_indirect_pointers requires optional cupti-python>=13.2"
            ) from error
        self._cupti = cupti
        runtime = {
            "runtime_sync": ("cudaMemcpy_v3020", "cudaMemcpy_ptds_v7000"),
            "runtime_async": ("cudaMemcpyAsync_v3020", "cudaMemcpyAsync_ptsz_v7000"),
            "stream_sync": (
                "cudaStreamSynchronize_v3020",
                "cudaStreamSynchronize_ptsz_v7000",
                "cudaStreamQuery_v3020",
                "cudaStreamQuery_ptsz_v7000",
            ),
            "event_sync": ("cudaEventSynchronize_v3020", "cudaEventQuery_v3020"),
            "event_record": (
                "cudaEventRecord_v3020",
                "cudaEventRecord_ptsz_v7000",
                "cudaEventRecordWithFlags_v11010",
                "cudaEventRecordWithFlags_ptsz_v11010",
            ),
            "stream_wait": (
                "cudaStreamWaitEvent_v3020",
                "cudaStreamWaitEvent_ptsz_v7000",
            ),
            "device_sync": ("cudaDeviceSynchronize_v3020",),
        }
        driver = {
            "driver_sync": ("cuMemcpyHtoD_v2", "cuMemcpyHtoD_v2_ptds"),
            "driver_async": ("cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync_v2_ptsz"),
            "driver_default_sync": ("cuMemcpy", "cuMemcpy_ptds"),
            "driver_default_async": ("cuMemcpyAsync", "cuMemcpyAsync_ptsz"),
            "stream_sync": (
                "cuStreamSynchronize",
                "cuStreamSynchronize_ptsz",
                "cuStreamQuery",
                "cuStreamQuery_ptsz",
            ),
            "event_sync": ("cuEventSynchronize", "cuEventQuery"),
            "event_record": (
                "cuEventRecord",
                "cuEventRecord_ptsz",
                "cuEventRecordWithFlags",
                "cuEventRecordWithFlags_ptsz",
            ),
            "stream_wait": ("cuStreamWaitEvent", "cuStreamWaitEvent_ptsz"),
            "device_sync": ("cuCtxSynchronize",),
        }
        for domain, enums, operations in (
            (cupti.CallbackDomain.RUNTIME_API, cupti.Runtime_api_trace_cbid, runtime),
            (cupti.CallbackDomain.DRIVER_API, cupti.Driver_api_trace_cbid, driver),
        ):
            for operation, names in operations.items():
                for name in names:
                    if member := enums.__members__.get(name):
                        self._operations[int(domain), int(member)] = operation
        try:
            self._callback_handle = self._callback
            self._subscriber = int(cupti.subscribe(self._callback_handle, None))
            for domain, cbid in self._operations:
                cupti.enable_callback(1, self._subscriber, domain, cbid)
        except BaseException as error:
            if self._subscriber is not None:
                cupti.unsubscribe(self._subscriber)
                self._subscriber = None
            self._callback_handle = None
            if not isinstance(error, Exception):
                raise
            raise CaptureDeclined(
                "could not subscribe CUPTI for indirect-pointer discovery"
            ) from error
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            if self._subscriber is not None:
                self._cupti.unsubscribe(self._subscriber)
        finally:
            self._subscriber = None
            self._callback_handle = None
            try:
                for index in self._streams[self.stream]:
                    copy = self._copies[index]
                    if exc_type is None and copy.captured is False and not copy.ordered:
                        from cuda.bindings import runtime

                        from torch._inductor.cudagraph_runtime import CaptureDeclined
                        from torch.cuda._utils import _check_cuda_bindings

                        if not copy.completion:
                            raise CaptureDeclined(
                                "eager upload has no completion fence"
                            )
                        # Wait only through this upload; later stream work can
                        # depend on captured kernels that have not run yet.
                        _check_cuda_bindings(
                            runtime.cudaEventSynchronize(copy.completion)
                        )
                    self._copies[index] = dataclasses.replace(copy, ordered=True)
            finally:
                self.records = tuple(self._copies)
                if self._fences:
                    from cuda.bindings import runtime

                    from torch.cuda._utils import _check_cuda_bindings

                    for event in self._fences:
                        _check_cuda_bindings(runtime.cudaEventDestroy(event))
                    self._fences.clear()
        if exc_type is None and self._error is not None:
            from torch._inductor.cudagraph_runtime import CaptureDeclined

            raise CaptureDeclined("CUPTI host-copy observation failed") from self._error


def _captured_sources(capture):
    from torch._inductor.cudagraph_runtime import CaptureDeclined

    sources = defaultdict(deque)
    for index, copy in enumerate(capture.host_copies):
        sources[copy.source, copy.destination, copy.size].append(index)
    dependencies = [len(node["dependencies"]) for node in capture.nodes]
    children: list[list[int]] = [[] for _ in dependencies]
    for node, metadata in enumerate(capture.nodes):
        for parent in metadata["dependencies"]:
            children[parent].append(node)
    ready = deque(i for i, count in enumerate(dependencies) if count == 0)
    matched = {}
    used = OrderedSet()
    while ready:
        index = ready.popleft()
        node = capture.nodes[index]
        if node["kind"] == "memcpy" and node.get("copy_kind", 3) == 1:
            candidates = sources[node["src"], node["dst"], node["bytes"]]
            while candidates and candidates[0] in used:
                candidates.popleft()
            if not candidates:
                # CUDA may capture its own staging source for a pageable copy.
                alternatives = [
                    i
                    for i, copy in enumerate(capture.host_copies)
                    if i not in used
                    and copy.destination == node["dst"]
                    and copy.size == node["bytes"]
                    and copy.captured is not False
                ]
                if not alternatives:
                    raise CaptureDeclined(
                        "captured host copy has no CUPTI source snapshot"
                    )
                source = alternatives[0]
            else:
                source = candidates.popleft()
            if capture.host_copies[source].captured is False:
                raise CaptureDeclined("host-copy capture status disagrees with graph")
            matched[index] = source
            used.add(source)
        for child in children[index]:
            dependencies[child] -= 1
            if dependencies[child] == 0:
                ready.append(child)
    return matched


def _overlaps(index, address, size):
    next_range = bisect.bisect_left(index.starts, address)
    return index.find(address) is not None or (
        next_range < len(index.starts) and index.starts[next_range] < address + size
    )


def indirect_copies(first, second, ranges, rng=(), host=None):
    r"""Discover captured host images and eager workspace pointer updates."""
    from torch._inductor.cudagraph_runtime import (
        _pointer_fields,
        _RangeIndex,
        _SHIFT,
        CaptureDeclined,
    )

    a_nodes, b_nodes = _captured_sources(first), _captured_sources(second)
    if a_nodes.keys() != b_nodes.keys():
        raise CaptureDeclined("captured host-copy topology changed")
    pairs = [
        (node, first.host_copies[a], second.host_copies[b_nodes[node]])
        for node, a in a_nodes.items()
    ]
    a_used, b_used = OrderedSet(a_nodes.values()), OrderedSet(b_nodes.values())
    eager_a = [copy for i, copy in enumerate(first.host_copies) if i not in a_used]
    eager_b = [copy for i, copy in enumerate(second.host_copies) if i not in b_used]
    other_ranges = _RangeIndex(second.ranges)
    candidates = []
    for side, (copies, index) in enumerate(
        ((eager_a, ranges), (eager_b, other_ranges))
    ):
        selected = []
        for copy in copies:
            if copy.image is None or len(copy.image) != copy.size:
                raise CaptureDeclined(
                    "host-copy snapshot is unavailable or exceeds 64 MiB"
                )
            if copy.captured:
                raise CaptureDeclined("captured host copy is missing its memcpy node")
            if _overlaps(index, copy.destination, copy.size):
                raise CaptureDeclined(
                    "eager host copy targets aliased placeholder memory"
                )
            if any(
                index.find(value := int.from_bytes(copy.image[at : at + 8], "little"))
                is not None
                or any(value == pair[side] for pair in rng)
                for at in range(0, copy.size - 7, 4)
            ):
                selected.append(copy)
        candidates.append(selected)
    eager_a, eager_b = candidates
    if len(eager_a) != len(eager_b):
        raise CaptureDeclined("eager host-copy sequence changed")
    pairs.extend((None, a, b) for a, b in zip(eager_a, eager_b))
    result = []
    for node, a, b in pairs:
        if (
            a.size != b.size
            or a.image is None
            or b.image is None
            or len(a.image) != a.size
            or len(b.image) != b.size
        ):
            raise CaptureDeclined("host-copy snapshot size changed or exceeds 64 MiB")
        if node is None and (
            _overlaps(ranges, a.destination, a.size)
            or _overlaps(other_ranges, b.destination, b.size)
        ):
            raise CaptureDeclined("eager host copy targets aliased placeholder memory")
        if node is None and (a.captured or b.captured):
            raise CaptureDeclined("captured host copy is missing its memcpy node")
        fields = list(_pointer_fields(a.image, b.image, ranges, rng, host))
        covered = OrderedSet(
            [byte for offset, _, _ in fields for byte in range(offset, offset + 8)]
        )
        for offset in range(0, a.size - 7, 4):
            if covered.intersection(range(offset, offset + 8)):
                continue
            left = int.from_bytes(a.image[offset : offset + 8], "little")
            right = int.from_bytes(b.image[offset : offset + 8], "little")
            if (left, right) in rng:
                fields.append((offset, -1, left))
                covered.update(range(offset, offset + 8))
                continue
            if ranges.find(left) is not None and right != left + _SHIFT:
                raise CaptureDeclined(
                    "indirect pointer allocation or interior offset changed"
                )
        fields.sort()
        if node is None:
            if not fields:
                continue
            if not a.ordered or not b.ordered:
                raise CaptureDeclined(
                    "eager workspace copy is not ordered before replay"
                )
            for capture, copy in ((first, a), (second, b)):
                position = next(
                    i
                    for i, candidate in enumerate(capture.host_copies)
                    if candidate is copy
                )
                for later in capture.host_copies[position + 1 :]:
                    if later.captured:
                        continue
                    if any(
                        copy.destination + offset < later.destination + later.size
                        and later.destination < copy.destination + offset + 8
                        for offset, _, _ in fields
                    ):
                        raise CaptureDeclined(
                            "indirect pointer is overwritten by a later eager copy"
                        )
        result.append(IndirectCopy(node, a.destination, a.image, tuple(fields)))
    return result


def host_source(node, image):
    from cuda.bindings import runtime

    import torch
    from torch.cuda._utils import _check_cuda_bindings

    source = torch.empty(len(image), dtype=torch.uint8, pin_memory=True)
    ctypes.memmove(source.data_ptr(), image, len(image))
    _check_cuda_bindings(
        runtime.cudaGraphMemcpyNodeSetParams1D(
            node["node"],
            node["dst"],
            source.data_ptr(),
            len(image),
            runtime.cudaMemcpyKind.cudaMemcpyHostToDevice,
        )
    )
    return source
