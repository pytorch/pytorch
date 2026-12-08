"""Offline analysis of the CUDA driver events in a PyTorch memory snapshot."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from os.path import basename
from typing import Any


# Frames are innermost first. PyTorch can call a library which then allocates, so
# a PyTorch frame alone is insufficient evidence of a caching allocator request.
def _requester(frames):
    torch_caller = False
    for frame in frames:
        module = basename(frame["module"]).partition(".so")[0]
        if torch_caller and module not in ("libc10_cuda", "libtorch_cuda"):
            break
        if module == "libnccl":
            return "NCCL"
        if module in ("libcublas", "libcublasLt"):
            return "cuBLAS"
        if module == "libcudnn" or module.startswith("libcudnn_"):
            return "cuDNN"
        if module in ("libcuda", "libcudart", "libcupti"):
            continue
        if module in ("libc10_cuda", "libtorch_cuda"):
            torch_caller = True
            if (
                "CachingAllocator" in frame["name"]
                or "CUDAMallocAsyncAllocator" in frame["name"]
            ):
                return "PyTorch"
            # Walk helpers within the same PyTorch library. Do not cross into
            # another caller to attribute an unrecognized PyTorch allocation.
            continue
        break
    return "unknown"


def _location(event):
    if event.get("api") == "cuMemAllocManaged" or event.get("allocation_type") == 2:
        return "managed", None
    if event["action"] == "pool_create" and event.get("allocation_type") != 1:
        return "unknown", None
    if "location_type" in event:
        kind = {1: "device", 2: "host", 3: "host_numa", 4: "host_numa_current"}.get(
            event["location_type"], "unknown"
        )
        return kind, event.get("location_id") if kind in (
            "device",
            "host_numa",
        ) else None
    if "device" in event:
        return "device", event["device"]
    return "unknown", None


@dataclass(eq=False)
class _Backing:
    row: tuple
    size: int = 0


def analyze(snapshot: dict[str, Any]) -> dict[str, Any]:
    history = snapshot.get("cuda_driver_history")
    if history is None:
        raise ValueError(
            "Snapshot has no CUDA driver history. Enable record_cuda_driver before capture."
        )
    if history.get("version") != 1:
        raise ValueError(
            "CUDA driver history version 1 is required for lifecycle analysis."
        )

    segments = defaultdict(list)
    for segment in snapshot["segments"]:
        start = segment["address"]
        segments[segment["device"]].append((start, start + segment["total_size"]))

    def outside(row, start, end):
        # Live allocator segments on one device are disjoint.
        return (
            end
            - start
            - sum(
                max(0, min(end, high) - max(start, low))
                for low, high in segments[row[2]]
            )
        )

    counts = defaultdict(Counter)
    unmatched = Counter()
    direct = {}
    pools = {}
    handles = {}
    mappings = []
    reservations = {}
    for e in history["events"]:
        action = e["action"]
        requester = _requester(e.get("frames", ()))
        loc = _location(e)
        if action == "alloc" and ("pool" in e or "stream" in e):
            # Neither the current context nor an async call's recording device
            # identifies the backing device of an unknown pool or stream.
            loc = pools.get(e.get("pool"), ("unknown", None))
        row = (requester, *loc)
        if e["result"] != 0:
            counts[row]["failed_calls"] += 1
            continue
        addr = e.get("addr")
        size = e.get("size", 0)
        handle = e.get("handle")
        if action in ("pool_create", "pool_device"):
            # cuDeviceGetMemPool returns the device's current pool. Only a
            # create or a default-pool lookup identifies physical placement.
            if action == "pool_create" or e["api"] == "cuDeviceGetDefaultMemPool":
                pools[e["pool"]] = loc
        elif action == "pool_destroy":
            pools.pop(e["pool"], None)
        elif action == "alloc":
            requested = e["width"] * e["height"] if "width" in e else size
            counts[row]["direct_requested_bytes"] += requested
            key = (e["context_id"], addr)
            if key in direct:
                unmatched["alloc"] += 1
            direct[key] = row, size
        elif action == "free" and addr:
            key = (e["context_id"], addr)
            if key not in direct:
                # Stream-ordered frees may use a different context.
                matches = [k for k in direct if k[1] == addr]
                if len(matches) == 1:
                    key = matches[0]
            if direct.pop(key, None) is None:
                unmatched[action] += 1
        elif action == "reserve":
            reservations[addr] = row, size
        elif action == "address_free":
            if reservations.pop(addr, None) is None:
                unmatched[action] += 1
        elif action == "create":
            counts[row]["backing_requested_bytes"] += size
            handles[handle] = (_Backing(row, size), 1)
        elif action in ("import", "retain"):
            if handle in handles:
                obj, refs = handles[handle]
            else:
                obj = None
                if action == "retain":
                    obj = next(
                        (o for low, high, o in mappings if low <= addr < high), None
                    )
                    if obj is None:
                        unmatched[action] += 1
                # Imported handles give neither the size nor the physical
                # location of the original allocation in the exporting process.
                obj = obj or _Backing(
                    (requester, "imported" if action == "import" else "unknown", None)
                )
                refs = 0
            handles[handle] = obj, refs + 1
        elif action == "release":
            if handle not in handles:
                unmatched[action] += 1
            else:
                obj, refs = handles[handle]
                if refs == 1:
                    del handles[handle]
                else:
                    handles[handle] = obj, refs - 1
        elif action == "map":
            if handle in handles:
                obj = handles[handle][0]
            else:
                unmatched[action] += 1
                obj = _Backing(("unknown", "unknown", None))
            mappings.append((addr, addr + size, obj))
        elif action == "unmap":
            end = addr + size
            remaining = []
            removed = 0
            for low, high, obj in mappings:
                if high <= addr or end <= low:
                    remaining.append((low, high, obj))
                    continue
                removed += min(high, end) - max(low, addr)
                if low < addr:
                    remaining.append((low, addr, obj))
                if end < high:
                    remaining.append((end, high, obj))
            if removed != size:
                unmatched[action] += 1
            mappings = remaining

    for (_, addr), (row, size) in direct.items():
        counts[row]["direct_live_bytes"] += size
        if row[1] == "device":
            counts[row]["direct_outside_allocator_bytes"] += outside(
                row, addr, addr + size
            )
    for row, size in reservations.values():
        counts[row]["reserved_address_bytes"] += size
    backing = {obj for obj, _ in handles.values()}
    for low, high, obj in mappings:
        backing.add(obj)
        counts[obj.row]["mapped_bytes"] += high - low
        if obj.row[1] == "device":
            counts[obj.row]["mapped_outside_allocator_bytes"] += outside(
                obj.row, low, high
            )
    for obj in backing:
        if obj.size:
            counts[obj.row]["backed_bytes"] += obj.size
    return {
        "rows": [
            {"requester": who, "location": kind, "location_id": index, **metrics}
            for (who, kind, index), metrics in counts.items()
        ],
        "collection_errors": history["errors"],
        "unmatched_events": dict(unmatched),
    }
