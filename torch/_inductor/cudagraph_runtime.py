"""Two concrete captures feeding the native host-trace allocation/patch runtime.

No symbolic tensors, host tracing, or changes to operator implementations are
needed. The captures are never replayed on their placeholder backing. Pointer
identification assumes direct 64-bit pointer fields: a second capture shifts
all pool allocations by 256 bytes. This is an experimental observation-based
method, not a proof that arbitrary kernel parameter bytes are pointers.
"""

from __future__ import annotations

import bisect
import dataclasses
import gc
import struct
import threading
import traceback
import weakref
from collections import defaultdict, deque
from contextlib import contextmanager, nullcontext
from itertools import pairwise
from types import SimpleNamespace
from typing import Any, TYPE_CHECKING

import torch
from torch._dynamo.utils import counters, preserve_rng_state
from torch._inductor.cudagraph_utils import (
    CUDAGraphPolicy,
    log_cudagraph_skip_and_bump_counter,
)
from torch._logging import trace_structured
from torch.cuda._host_trace_memory_plan import MemoryUsage, plan_steps
from torch.utils._ordered_set import OrderedSet


if TYPE_CHECKING:
    from collections.abc import Sequence


_SHIFT = 256
_WARMED_UP = object()
_MISSING = object()
_recording_lock = threading.RLock()
_variant_caches: weakref.WeakSet[_VariantCache] = weakref.WeakSet()
_variant_caches_lock = threading.Lock()


class CaptureDeclined(RuntimeError):
    pass


@dataclasses.dataclass(frozen=True)
class _Range:
    address: int
    size: int
    argument: int | None = None


@dataclasses.dataclass
class _Capture:
    graph: Any
    pool: Any
    ranges: tuple[_Range, ...]
    nodes: list[dict[str, Any]]
    outputs: tuple[Any, ...]
    inputs: list[Any]
    input_storages: tuple[int | None, ...]
    host_ranges: tuple[_Range, ...]
    events: tuple[tuple[int, int], ...]
    empty_inputs: tuple[torch.Tensor, ...]
    host_copies: tuple[Any, ...] = ()

    def close(self, *, keep_graph=False):
        self.outputs = ()
        self.inputs.clear()
        self.empty_inputs = ()
        if keep_graph:
            self.graph.release_pool_memory()
        else:
            self.graph.reset()
        self.pool = None


def _metadata(t: torch.Tensor) -> tuple:
    return (
        t.dtype,
        t.device,
        tuple(t.size()),
        tuple(t.stride()),
        t.storage_offset(),
        t.requires_grad,
        t.is_conj(),
        t.is_neg(),
    )


def _scalar_bytes(t: torch.Tensor) -> bytes:
    value = t.detach().resolve_conj().resolve_neg().reshape(1)
    return bytes(value.view(torch.uint8).tolist())


def _key(inputs) -> tuple:
    try:
        return torch._C._cuda_graph_input_key(inputs)
    except ValueError as error:
        raise CaptureDeclined(str(error)) from error


def _placeholder_inputs(inputs) -> list[Any]:
    storages = {}
    result = []
    for x in inputs:
        if not isinstance(x, torch.Tensor):
            result.append(x)
            continue
        original, _, nbytes = torch._C._cuda_graph_storage_info(x)
        storage = storages.get(original)
        if storage is None:
            storage = torch.UntypedStorage(nbytes, device=x.device)
            if x.device.type == "cpu":
                storage.copy_(x.untyped_storage())
            storages[original] = storage
        tensor = torch.empty(0, dtype=x.dtype, device=x.device).set_(
            storage, x.storage_offset(), x.size(), x.stride()
        )
        if x.is_conj():
            tensor = tensor.conj()
        if x.is_neg():
            tensor = torch._neg_view(tensor)
        tensor.requires_grad_(x.requires_grad)
        result.append(tensor)
    return result


def _capture(
    model, inputs, graph, allocator, stream, *, indirect_pointers=False
) -> _Capture:
    torch._C._cuda_graph_clear_workspaces(stream.cuda_stream)
    pool = torch.cuda.MemPool(allocator)
    device = stream.device_index
    torch._C._cuda_hostTracePoolLog(device, pool.id, True, True)
    args, outputs = [], ()
    try:
        with torch.cuda.use_mem_pool(pool):
            args = _placeholder_inputs(inputs)
        info = tuple(
            torch._C._cuda_graph_storage_info(t)
            if isinstance(t, torch.Tensor)
            else None
            for t in args
        )
        # Keep empty storage identities stable after the callable drops inputs.
        empty_inputs = tuple(
            t for t, item in zip(args, info) if item is not None and not item[2]
        )
        arguments = {
            item[1]: i
            for i, item in reversed(tuple(enumerate(info)))
            if item is not None and item[2]
        }
        host_values = {
            i: (t, _scalar_bytes(t))
            for i, t in enumerate(args)
            if isinstance(t, torch.Tensor) and t.device.type == "cpu"
        }
        host_ranges = tuple(
            _Range(item[1], item[2])
            for i in host_values
            if (item := info[i]) is not None
        )
        observer: Any = nullcontext()
        if indirect_pointers:
            from torch._inductor.runtime.cudagraph_indirect import HostCopyRecorder

            observer = HostCopyRecorder(stream.cuda_stream)
        with observer as copies:
            with torch.cuda.graph(
                graph, pool=pool, stream=stream, capture_error_mode="thread_local"
            ):
                outputs = model(args)
                if isinstance(outputs, (tuple, list)):
                    outputs = tuple(outputs)
                args.clear()
        if any(_scalar_bytes(t) != value for t, value in host_values.values()):
            raise CaptureDeclined("capture mutated a CPU scalar input")
        torch._C._cuda_graph_clear_workspaces(stream.cuda_stream)
        allocated = torch._C._cuda_hostTracePoolLog(device, pool.id, False)
        if not isinstance(outputs, (tuple, list)):
            raise CaptureDeclined("compiled callable must return a tuple or list")
        ranges = tuple(_Range(a, n, arguments.get(a)) for a, n in allocated if n)
        try:
            nodes = (
                torch._C._cuda_graph_runtime_nodes(graph, True)
                if indirect_pointers
                else torch._C._cuda_graph_runtime_nodes(graph)
            )
        except RuntimeError as error:
            if "requires completion dependencies" not in str(error):
                raise
            from torch._inductor.runtime.cudagraph_nodes import complete_dependencies

            complete_dependencies(graph)
            nodes = (
                torch._C._cuda_graph_runtime_nodes(graph, True)
                if indirect_pointers
                else torch._C._cuda_graph_runtime_nodes(graph)
            )
        return _Capture(
            graph,
            pool,
            ranges,
            nodes,
            tuple(outputs),
            list(inputs),
            tuple(item[0] if item is not None else None for item in info),
            host_ranges,
            tuple(allocated),
            empty_inputs,
            () if copies is None else copies.records,
        )
    except BaseException as error:
        torch._C._cuda_hostTracePoolLog(device, pool.id, False)
        # Tracebacks must not retain placeholder tensors beyond pool destruction.
        traceback.clear_frames(error.__traceback__)
        args.clear()
        outputs = ()
        graph.reset()
        pool = None
        raise


class _RangeIndex:
    def __init__(self, ranges: tuple[_Range, ...]):
        self.ranges = ranges
        self.order = sorted(range(len(ranges)), key=lambda i: ranges[i].address)
        self.starts = [ranges[i].address for i in self.order]
        for a, b in pairwise(self.order):
            if ranges[a].address + ranges[a].size > ranges[b].address:
                raise CaptureDeclined("capture allocation ranges overlap")

    def find(self, pointer: int) -> tuple[int, int] | None:
        position = bisect.bisect_right(self.starts, pointer) - 1
        if position >= 0:
            i = self.order[position]
            offset = pointer - self.ranges[i].address
            if offset < self.ranges[i].size:
                return i, offset
        return None


def _pointer_fields(
    a: bytes, b: bytes, ranges: tuple[_Range, ...] | _RangeIndex, rng=(), host=None
) -> tuple[tuple[int, int, int], ...]:
    if len(a) != len(b):
        raise CaptureDeclined("kernel parameter size changed between captures")
    lookup = ranges if isinstance(ranges, _RangeIndex) else _RangeIndex(ranges)
    covered = OrderedSet()
    fields = []
    for offset in range(0, len(a) - 7, 4):
        if any(i in covered for i in range(offset, offset + 8)):
            continue
        first = int.from_bytes(a[offset : offset + 8], "little")
        second = int.from_bytes(b[offset : offset + 8], "little")
        if host is not None and host.find(first) is not None:
            raise CaptureDeclined("CPU scalar storage used as a kernel pointer")
        if any(first == x and second == y for x, y in rng):
            covered.update(range(offset, offset + 8))
            continue
        found = lookup.find(first)
        if found is not None and second == first + _SHIFT:
            index, displacement = found
            fields.append((offset, index, displacement))
            covered.update(range(offset, offset + 8))
    # Library argument structs can contain padding and per-launch bookkeeping.
    # Preserve the first capture's bytes except for observed pointer shifts.
    return tuple(fields)


class _Rows:
    def __init__(self):
        self.instructions = []
        self.constants = {}

    def constant(self, value: int | torch.SymInt) -> int:
        if value not in self.constants:
            self.constants[value] = len(self.instructions)
            self.instructions.append(("constant", value))
        return self.constants[value]

    def pointer(self, argument: int) -> int:
        row = len(self.instructions)
        self.instructions.append(("pointer", argument))
        return row


def dependency_masks(dependencies: Sequence[Sequence[int]]) -> tuple[int, ...]:
    """Compute completion predecessors without recursive walks or quadratic sets."""
    remaining = [len(parents) for parents in dependencies]
    children: list[list[int]] = [[] for _ in dependencies]
    masks = [0] * len(dependencies)
    for node, parents in enumerate(dependencies):
        for parent in parents:
            children[parent].append(node)
    ready = deque(node for node, count in enumerate(remaining) if count == 0)
    visited = 0
    while ready:
        node = ready.popleft()
        visited += 1
        for child in children[node]:
            masks[child] |= masks[node] | (1 << node)
            remaining[child] -= 1
            if remaining[child] == 0:
                ready.append(child)
    if visited != len(dependencies):
        raise RuntimeError("CUDA graph dependency metadata contains a cycle")
    return tuple(masks)


def _memory_usage(ranges, events, escaping, inputs, allocation_count):
    # Pointer arguments miss later indirect reads through device workspaces.
    # Replay the allocator's own allocation/free order, including input frees.
    terminal = len(events) + 1
    births, deaths = {}, {}
    for seq, (address, size) in enumerate(events):
        if size:
            if address in births:
                raise CaptureDeclined("capture reused an allocation address")
            births[address] = seq
        else:
            if address not in births or address in deaths:
                raise CaptureDeclined("capture allocation/free log is inconsistent")
            deaths[address] = seq
    allocations = [(terminal, terminal, terminal)] * allocation_count
    used, arguments, argument_launches = {}, {}, {}
    owners = defaultdict(list)
    for a, tensor in enumerate(inputs):
        if isinstance(tensor, torch.Tensor):
            owners[torch._C._cuda_graph_storage_info(tensor)[0]].append(a)
    escapes = OrderedSet()
    base = 0
    for index, r in enumerate(ranges):
        if r.argument is not None:
            aliases = owners[torch._C._cuda_graph_storage_info(inputs[r.argument])[0]]
            for a in aliases:
                if index in escaping:
                    arguments[a] = OrderedSet([1])
                else:
                    arguments[a] = OrderedSet([0])
                    if r.address in deaths:
                        argument_launches[a] = (0, deaths[r.address])
            continue
        first = births[r.address]
        allocations[base] = (first, first, deaths.get(r.address, terminal))
        used[base] = OrderedSet([0])
        if index in escaping:
            escapes.add(base)
        base += 1
    # Zero-byte output storages have no address or launch use.
    escapes.update(range(base, allocation_count))
    return MemoryUsage(
        tuple(allocations),
        (terminal - 1,),
        frozenset((0,)),
        escapes,
        used,
        OrderedSet(),
        arguments,
        argument_launches,
    )


def _paired_nodes(first: _Capture, second: _Capture):
    if len(first.nodes) != len(second.nodes):
        raise CaptureDeclined("graph node count changed between captures")
    dependencies = []
    for a, b in zip(first.nodes, second.nodes):
        if a["kind"] != b["kind"] or a["dependencies"] != b["dependencies"]:
            raise CaptureDeclined("graph topology changed between captures")
        dependencies.append(a["dependencies"])
        if a["kind"] == "kernel":
            if a.get("packed", False) != b.get("packed", False):
                raise CaptureDeclined("kernel argument format changed between captures")
            for field in ("function", "grid", "block", "smem"):
                if a[field] != b[field]:
                    raise CaptureDeclined(f"kernel {field} changed between captures")
            if len(a["images"]) != len(b["images"]):
                raise CaptureDeclined("kernel parameter count changed")
    return dependency_masks(dependencies)


def _build_variant(
    first: _Capture, second: _Capture, inputs, *, device: int, kernels=()
):
    if (
        len(first.events) != len(second.events)
        or any(
            b != a + _SHIFT or m != n
            for (a, n), (b, m) in zip(first.events, second.events)
        )
        or len(first.ranges) != len(second.ranges)
        or any(
            b.address != a.address + _SHIFT
            or a.size != b.size
            or a.argument != b.argument
            for a, b in zip(first.ranges, second.ranges)
        )
    ):
        raise CaptureDeclined("capture allocation sequence changed")
    range_index = _RangeIndex(first.ranges)
    host_index = (
        _RangeIndex(tuple(OrderedSet(first.host_ranges))) if first.host_ranges else None
    )
    _paired_nodes(first, second)
    first_rng = first.graph._rng_state_addresses()
    second_rng = second.graph._rng_state_addresses()
    if len(first_rng) != len(second_rng) or len(first_rng) > 1:
        raise CaptureDeclined("unsupported captured generator correspondence")
    rng = []
    for a, b in zip(first_rng, second_rng):
        if a[2] != b[2]:
            raise CaptureDeclined("RNG consumption changed between captures")
        rng.extend(zip(a[:2], b[:2]))
    indirect = []
    if first.host_copies or second.host_copies:
        from torch._inductor.runtime.cudagraph_indirect import indirect_copies

        indirect = indirect_copies(first, second, range_index, rng, host_index)
    host_updates = {copy.node: copy for copy in indirect if copy.node is not None}
    rows = _Rows()
    zero = rows.constant(0)
    valid = rows.constant(1)
    relocations = []
    for j, (a, b) in enumerate(zip(first.nodes, second.nodes)):
        if a["kind"] == "kernel":
            fields = []
            for param, (x, y) in enumerate(zip(a["images"], b["images"])):
                try:
                    pointers = _pointer_fields(x, y, range_index, rng, host_index)
                except CaptureDeclined as error:
                    raise CaptureDeclined(
                        f"kernel node {j}, parameter {param}: {error}"
                    ) from error
                for offset, index, displacement in pointers:
                    fields.append((param, offset, index, displacement))
            relocations.append(fields)
        elif a["kind"] == "memset":
            if any(
                a[k] != b[k]
                for k in ("value", "element_size", "width", "height", "pitch")
            ):
                raise CaptureDeclined("memset geometry changed")
            found = range_index.find(a["dst"])
            if found is None or b["dst"] != a["dst"] + _SHIFT:
                raise CaptureDeclined("unclassified memset destination")
            index, offset = found
            relocations.append([(0, 0, index, offset)])
        elif a["kind"] == "memcpy":
            if a["bytes"] != b["bytes"] or a.get("copy_kind", 3) != b.get(
                "copy_kind", 3
            ):
                raise CaptureDeclined("memcpy extent changed")
            fields = []
            host_copy = a.get("copy_kind", 3) == 1
            if host_copy and j not in host_updates:
                raise CaptureDeclined("host copy requires indirect-pointer discovery")
            for name in ("dst",) if host_copy else ("dst", "src"):
                found = range_index.find(a[name])
                if (
                    host_copy
                    and found is None
                    and _RangeIndex(second.ranges).find(b[name]) is None
                    and a[name] == b[name]
                ):
                    fields.append((0, 0, -1, a[name]))
                    continue
                if found is None or b[name] != a[name] + _SHIFT:
                    raise CaptureDeclined("unclassified memcpy operand")
                index, offset = found
                if host_copy and offset + a["bytes"] > first.ranges[index].size:
                    raise CaptureDeclined("host copy exceeds captured allocation")
                fields.append((0, 0, index, offset))
            relocations.append(fields)
        else:
            relocations.append([])

    escaping = OrderedSet()
    output_refs = []
    tensor_outputs = []
    output_layout = []
    empty_inputs = {
        first.input_storages[i]: i
        for i, t in enumerate(first.inputs)
        if isinstance(t, torch.Tensor) and not torch._C._cuda_graph_storage_info(t)[2]
    }
    empty_pairs = {
        first.input_storages[i]: second.input_storages[i]
        for i, a in enumerate(first.inputs)
        if isinstance(a, torch.Tensor) and not torch._C._cuda_graph_storage_info(a)[2]
    }
    for a, b in zip(first.outputs, second.outputs):
        if not isinstance(a, torch.Tensor):
            if type(a) not in (int, bool, float, type(None)) or type(a) is not type(b):
                raise CaptureDeclined("unsupported constant output")
            equal = (
                struct.pack("<d", a) == struct.pack("<d", b)
                if type(a) is float
                else a == b
            )
            if not equal:
                raise CaptureDeclined("constant output changed between captures")
            output_layout.append((False, a))
            continue
        if not isinstance(b, torch.Tensor):
            raise CaptureDeclined("output type changed between captures")
        output_layout.append((True, len(output_refs)))
        tensor_outputs.append(a)
        if _metadata(a) != _metadata(b):
            raise CaptureDeclined("output metadata changed")
        if not a.untyped_storage().nbytes():
            if b.untyped_storage().nbytes():
                raise CaptureDeclined("empty output storage changed")
            left, right = a.untyped_storage()._cdata, b.untyped_storage()._cdata
            if (left in empty_pairs and empty_pairs[left] != right) or (
                left not in empty_pairs and right in empty_pairs.values()
            ):
                raise CaptureDeclined("empty output storage aliases changed")
            empty_pairs[left] = right
            output_refs.append((None, left))
            continue
        found = range_index.find(a.untyped_storage().data_ptr())
        if found is None:
            raise CaptureDeclined("output storage is not a captured allocation")
        index, offset = found
        if b.untyped_storage().data_ptr() != a.untyped_storage().data_ptr() + _SHIFT:
            raise CaptureDeclined("output allocation did not shift")
        escaping.add(index)
        output_refs.append((index, offset))
    if len(first.outputs) != len(second.outputs):
        raise CaptureDeclined("output count changed")

    bases = {}
    allocations = []
    for i, r in enumerate(first.ranges):
        if r.argument is not None:
            continue
        bases[i] = (len(allocations), 0)
        nbytes = rows.constant(r.size)
        allocations.append(((nbytes,), (valid,), torch.uint8, nbytes))

    argument_rows = {}
    for r in first.ranges:
        if r.argument is not None and r.argument not in argument_rows:
            argument_rows[r.argument] = rows.pointer(r.argument)

    def source(index, displacement):
        if index == -1:
            return rows.constant(displacement), -1, 0
        r = first.ranges[index]
        if r.argument is not None:
            t = first.inputs[r.argument]
            return (
                argument_rows[r.argument],
                -1,
                displacement - t.storage_offset() * t.element_size(),
            )
        base, offset = bases[index]
        return zero, base, offset + displacement

    launches: list[tuple[Any, ...]] = []
    indirect_specs = []
    for node_index, (node, fields) in enumerate(zip(first.nodes, relocations)):
        if node["kind"] == "kernel":
            images = tuple(node["images"])
            launches.append(
                (
                    0,
                    node["node"],
                    node["function"],
                    tuple(rows.constant(x) for x in node["block"]),
                    rows.constant(node["smem"]),
                    tuple(rows.constant(x) for x in node["grid"]),
                    images,
                    tuple(
                        (param, offset, 8, True, *source(index, displacement))
                        for param, offset, index, displacement in fields
                    ),
                    node.get("packed", False),
                )
            )
        elif node["kind"] == "memset":
            _, _, index, offset = fields[0]
            launches.append(
                (
                    1,
                    node["node"],
                    source(index, offset),
                    node["value"],
                    node["element_size"],
                    *(rows.constant(node[k]) for k in ("width", "height", "pitch")),
                )
            )

        elif node["kind"] == "memcpy":
            if node.get("copy_kind", 3) == 1:
                from torch._inductor.runtime.cudagraph_indirect import host_source

                copy = host_updates[node_index]
                owner = host_source(node, copy.image)
                _, _, index, offset = fields[0]
                dst = (
                    source(index, offset)
                    if index >= 0
                    else (rows.constant(offset), -1, 0)
                )
                src = rows.constant(owner.data_ptr()), -1, 0
                indirect_specs.append(
                    (
                        len(launches),
                        0,
                        copy.image,
                        tuple((at, source(i, delta)) for at, i, delta in copy.fields),
                        owner,
                    )
                )
                launches.append(
                    (2, node["node"], dst, src, rows.constant(node["bytes"]), 1, -1)
                )
            else:
                dst, src = (source(index, offset) for _, _, index, offset in fields)
                launches.append(
                    (2, node["node"], dst, src, rows.constant(node["bytes"]), 3, -1)
                )

    for copy in indirect:
        if copy.node is None:
            indirect_specs.append(
                (
                    -1,
                    copy.destination,
                    copy.image,
                    tuple((at, source(i, delta)) for at, i, delta in copy.fields),
                    None,
                )
            )

    views = []
    outputs = []
    aliases = {}
    empty_bases = {}
    for t, (index, offset) in zip(tensor_outputs, output_refs):
        if id(t) in aliases:
            outputs.append((3, aliases[id(t)]))
            continue
        aliases[id(t)] = len(outputs)
        if index is None:
            byte_offset = 0
            argument = offset in empty_inputs
            if argument:
                base = empty_inputs[offset]
            else:
                base = empty_bases.get(offset)
                if base is None:
                    base = empty_bases[offset] = len(allocations)
                    allocations.append(((zero,), (valid,), torch.uint8, zero))
        else:
            r = first.ranges[index]
            if r.argument is not None:
                argument, base, byte_offset = True, r.argument, offset
            else:
                base, at = bases[index]
                argument, byte_offset = False, at + offset
        if byte_offset % t.element_size():
            raise CaptureDeclined("unaligned output view")
        views.append(
            (
                argument,
                base,
                tuple(rows.constant(x) for x in t.size()),
                tuple(rows.constant(x) for x in t.stride()),
                rows.constant(byte_offset // t.element_size() + t.storage_offset()),
                t.dtype,
            )
        )
        outputs.append((1, len(views) - 1))

    first.graph.instantiate()
    hooks = torch.cuda.graphs
    usage = _memory_usage(
        first.ranges, first.events, escaping, first.inputs, len(allocations)
    )
    plan = plan_steps(usage)
    spec = SimpleNamespace(
        program=torch._C._HostTraceProgram(rows.instructions, len(inputs)),
        valid=valid,
        base_count=len(allocations),
        graph=first.graph,
        launches=tuple(launches),
        allocations=tuple(allocations),
        views=tuple(views),
        steps=(0,),
        memory=tuple(
            (m.tensors, m.temporaries, m.drops, m.order, m.arguments)
            for m in plan.steps
        ),
        outputs=tuple(outputs),
        result_kind=2,
        device=device,
        disagreement=RuntimeError,
        replay_hooks=(hooks._global_replay_start_hooks, hooks._global_replay_end_hooks),
        argument_pairs=(),
        indirects=tuple(indirect_specs),
    )
    flags = tuple((t.is_conj(), t.is_neg()) for t in tensor_outputs)
    if not any(conj or neg for conj, neg in flags) and not any(
        isinstance(t, torch.Tensor) and (t.is_conj() or t.is_neg())
        for t in first.inputs
    ):
        flags = ()
    functions = OrderedSet(
        node["function"] for node in first.nodes if node["kind"] == "kernel"
    )
    native = torch._C._HostTraceVariant(spec)
    if indirect:
        counters["inductor"]["cudagraph_runtime_indirect_host_copies"] += len(
            host_updates
        )
        counters["inductor"]["cudagraph_runtime_indirect_device_updates"] += sum(
            copy.node is None for copy in indirect
        )
        counters["inductor"]["cudagraph_runtime_indirect_pointer_fields"] += sum(
            len(copy.fields) for copy in indirect
        )
    return _ConcreteVariant(
        native,
        tuple(output_layout),
        flags,
        tuple(kernel for kernel in kernels if kernel.function in functions),
    )


class _ConcreteVariant:
    def __init__(self, native, output_layout, flags, kernels=()):
        self.native = native
        self.kernels = kernels
        self.output_layout = output_layout
        self.flags = flags
        self.tensor_only = all(tensor for tensor, _ in output_layout)

    def call(self, inputs):
        result = self.native.call_boxed(inputs)
        if result[0] != 3 or (self.tensor_only and not self.flags):
            return result
        outcome, tensors = result
        if self.flags:
            restored = {}
            values = []
            for tensor, (conj, neg) in zip(tensors, self.flags):
                key = id(tensor), conj, neg
                value = restored.get(key)
                if value is None:
                    value = tensor.conj() if tensor.is_conj() != conj else tensor
                    if value.is_neg() != neg:
                        value = torch._neg_view(value)
                    restored[key] = value
                values.append(value)
            tensors = tuple(values)
        return outcome, tuple(
            tensors[value] if tensor else value for tensor, value in self.output_layout
        )


class RuntimeGraphPolicy(CUDAGraphPolicy):
    """Opt-in concrete-capture frontend for the native parameterized runtime."""

    def __init__(self, *, strict: bool = False, indirect_pointers: bool = False):
        self.strict = strict
        self.indirect_pointers = indirect_pointers

    def cudagraphify(
        self, model, example_inputs, static_input_idxs, *, device_index, **kwargs
    ):
        if kwargs.get("kernel_free_cudagraph", False):
            return model
        return _Installation(
            model, device_index, self.strict, indirect_pointers=self.indirect_pointers
        )


class _VariantCache:
    def __init__(self, lock):
        self.lock = lock
        self.variants: dict[tuple, Any] = {}
        with _variant_caches_lock:
            _variant_caches.add(self)


class _ThreadState(threading.local):
    def __init__(self, lock):
        self.cache = _VariantCache(lock)


def reset_cudagraph_runtime():
    # Other threads can own backward graphs that keep NCCL communicators alive.
    with _variant_caches_lock:
        caches = tuple(_variant_caches)
    for cache in caches:
        with cache.lock:
            cache.variants.clear()


@contextmanager
def _preserve_triton_modules():
    from triton.compiler.compiler import CompiledKernel

    # GC state is process-wide, so recordings must restore it in nested order.
    with _recording_lock:
        # A dead Python cycle can otherwise unload a CUDA module during capture.
        kernels = tuple(
            value
            for value in gc.get_objects()
            if type(value) is CompiledKernel and value.module is not None
        )
        # Frozen modules are invisible to get_objects(), but new owners can cycle.
        restore_gc = gc.isenabled() and gc.get_freeze_count() > 0
        if restore_gc:
            gc.disable()
        try:
            yield kernels
        finally:
            if restore_gc:
                gc.enable()


class _Installation:
    def __init__(self, model, device, strict, *, indirect_pointers=False):
        self.model = model
        self.device = device
        self.strict = strict
        self.indirect_pointers = indirect_pointers
        self.lock = threading.RLock()
        self.local = _ThreadState(self.lock)
        self.stream = None

    def __call__(self, inputs):
        with self.lock:
            return self._call(inputs)

    def _call(self, inputs):
        current = torch.cuda.current_stream(self.device)
        if self.stream is not None and current != self.stream:
            current.wait_stream(self.stream)
        self.stream = current
        try:
            key = _key(inputs)
        except CaptureDeclined as error:
            return self._fallback(inputs, error)
        variants = self.local.cache.variants
        variant = variants.get(key, _MISSING)
        if variant is _MISSING:
            outputs = self.model(inputs)
            variants[key] = _WARMED_UP
            counters["inductor"]["cudagraph_runtime_direct_calls"] += 1
            return outputs
        if variant is _WARMED_UP:
            try:
                variant = self._record(inputs)
            except (CaptureDeclined, RuntimeError) as error:
                if self.strict:
                    raise
                variant = None
                self._report(error)
            variants[key] = variant
        if variant is None:
            return self.model(inputs)
        outcome, outputs = variant.call(inputs)
        if outcome != 3:
            # These native outcomes precede graph launch; retrying eagerly is safe.
            return self._fallback(
                inputs, CaptureDeclined(f"native replay declined: {outcome}")
            )
        counters["inductor"]["cudagraph_runtime_replays"] += 1
        return outputs

    def _record(self, inputs):
        if torch.cuda.get_allocator_backend() != "native":
            raise CaptureDeclined("parameterized capture requires the native allocator")
        if torch.cuda.is_current_stream_capturing():
            raise CaptureDeclined("cannot install parameterized replay during capture")
        first_graph = torch.cuda.CUDAGraph(keep_graph=True)
        second_graph = torch.cuda.CUDAGraph(keep_graph=True)
        first_allocator, second_allocator = torch._C._cuda_graph_capture_allocators(
            first_graph.get_mem_allocator()
        )
        with (
            _preserve_triton_modules() as kernels,
            torch.cuda.device(self.device),
            preserve_rng_state(),
        ):
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                first = second = None
                try:
                    first = _capture(
                        self.model,
                        inputs,
                        first_graph,
                        first_allocator,
                        stream,
                        indirect_pointers=self.indirect_pointers,
                    )
                    second = _capture(
                        self.model,
                        inputs,
                        second_graph,
                        second_allocator,
                        stream,
                        indirect_pointers=self.indirect_pointers,
                    )
                    if any(
                        node["kind"] == "memcpy" for node in first.nodes + second.nodes
                    ):
                        from torch._inductor.runtime.cudagraph_nodes import (
                            replace_device_copies,
                        )

                        replace_device_copies(first, stream)
                        replace_device_copies(second, stream)
                    variant = _build_variant(
                        first, second, inputs, device=self.device, kernels=kernels
                    )
                except BaseException as error:
                    traceback.clear_frames(error.__traceback__)
                    if second is not None:
                        second.close()
                    if first is not None:
                        first.close()
                    raise
                second.close()
                first.close(keep_graph=True)
                stream.synchronize()
            torch.cuda.current_stream().wait_stream(stream)
        counters["inductor"]["cudagraph_runtime_captures"] += 2
        return variant

    def _report(self, error):
        counters["inductor"]["cudagraph_runtime_declines"] += 1
        trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": "cudagraph_runtime_decline",
                "encoding": "string",
            },
            payload_fn=lambda: str(error),
        )
        log_cudagraph_skip_and_bump_counter(f"parameterized runtime: {error}")

    def _fallback(self, inputs, error):
        if self.strict:
            raise error
        self._report(error)
        return self.model(inputs)
