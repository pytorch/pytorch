# Shared operand descriptors and tvm-ffi launch glue. Compile against fake operands, then pass
# torch tensors directly (5.98us versus 19.16us with per-call wrapping). Keep the stream explicit:
# ENV detection misses tensors inside lists and packed-id lookup deadlocks capture. read_only()
# exports COW inputs through const_data_ptr() to avoid forbidden materialization in backward.

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, NamedTuple, overload, TYPE_CHECKING

import cuda.bindings.driver as cuda  # pyrefly: ignore[missing-import]

import cutlass
import cutlass.cute as cute

import torch
from torch._native.utils.tensor import const_data_ptr
from torch.utils._pytree import tree_leaves
from torch.utils.dlpack import ReadOnlyTensorWrapper

from .compile_lock import CUTEDSL_COMPILE_LOCK


if TYPE_CHECKING:
    from tvm_ffi import Function  # pyrefly: ignore[missing-import]


def sym(divisibility: int = 1) -> cute.SymInt:
    """A dynamic extent or stride divisible by divisibility, allowing one wide-load
    kernel to serve every matching value.
    """
    return cute.sym_int(divisibility=divisibility)


def fake_compact(
    dtype: type[cutlass.Numeric],
    shape: Sequence[int | cute.SymInt],
    *,
    stride_order: tuple[int, ...] | None = None,
    align: int | None = None,
) -> cute.Tensor:
    """Describe a compact compile-time operand. `stride_order` gives each mode's
    compactness rank (0 is stride-1); the pointer must satisfy `align`.
    """
    return cute.runtime.make_fake_compact_tensor(
        dtype, tuple(shape), stride_order=stride_order, assumed_align=align
    )


def fake_rows(
    dtype: type[cutlass.Numeric], cols: int | cute.SymInt, divisor: int, *, align: int
) -> cute.Tensor:
    """Describe (rows, cols) rows at a runtime 64-bit pitch divisible by `divisor`, so
    packed and pitched rows share one compiled kernel."""
    return cute.runtime.make_fake_tensor(
        dtype,
        (sym(), cols),
        (cute.sym_int64(divisibility=divisor), 1),
        assumed_align=align,
    )


def supported_alignment(tensor: torch.Tensor, maximum: int) -> int:
    """Return the largest power-of-two alignment up to `maximum` supported by `tensor`."""
    ptr = const_data_ptr(tensor)
    alignment = maximum
    while alignment > tensor.element_size() and ptr % alignment:
        alignment //= 2
    return alignment


@overload
def read_only(t: torch.Tensor) -> ReadOnlyTensorWrapper: ...


@overload
def read_only(t: None) -> None: ...


def read_only(t: torch.Tensor | None) -> ReadOnlyTensorWrapper | None:
    """Export an input through const_data_ptr() without materializing COW storage.
    Outputs must remain writable. Non-DLPack operations are rejected, so wrap only
    the final-shape tensor.
    """
    if t is None:
        return None
    with torch._C.DisableTorchFunctionSubclass():
        return ReadOnlyTensorWrapper(t)


def compile_kernel(op: Callable[..., Any], *args: Any, options: str = "") -> "Function":
    """Compile `op` against FAKE operands, for the fast tvm-ffi arg convention."""
    with CUTEDSL_COMPILE_LOCK:
        return cute.compile(op, *args, options=f"--enable-tvm-ffi {options}".rstrip())


def stream(device_index: int | None = None) -> cuda.CUstream:
    # Read the live stream each call because callers can change device or capture stream.
    if device_index is None:
        device_index = torch.cuda.current_device()
    return cuda.CUstream(torch._C._cuda_getCurrentRawStream(device_index))


class _View(NamedTuple):
    slot: int  # -1 for the recorded input, -2 for the bound output, else a buffer index
    whole: bool  # the operand is the slot's tensor itself
    size: tuple[int, ...]
    stride: tuple[int, ...]
    offset: int


_RECORD: ContextVar["LaunchRecord | None"] = ContextVar("_RECORD", default=None)


def _storage_id(t: torch.Tensor) -> int:
    # The StorageImpl address: data_ptr() would materialize a COW input.
    return t.untyped_storage()._cdata


def _geometry(t: torch.Tensor) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    return tuple(t.shape), t.stride(), int(t.storage_offset())


def launch(fn: "Function", device: int, ins: Any, *args: Any) -> None:
    """Call compiled `fn` on `device`'s current stream. `ins`, a tensor or a list of
    tensors, is exported read-only; tensors in `args`, bare or in lists, are outputs.
    This calls fn(read-only ins, *args, stream), so kernels are compiled with the stream
    as their last parameter and callers do not pass it.

    While recording, launches must follow LaunchRecord's replay contract; a direct
    compiled-kernel call is missing from the replay.
    """
    record = _RECORD.get()
    if record is not None:
        record.add(fn, device, ins, args)
    ins = [read_only(t) for t in ins] if isinstance(ins, list) else read_only(ins)
    fn(ins, *args, stream(device))


class LaunchRecord:
    """The launches that computed outputs from `x`, replayable on any input that matches
    x's dtype, device, sizes, strides, storage offset, storage size and pointer alignment.

    A replay allocates every buffer uninitialized and repeats only the launches, so
    callers must ensure that no recorded launch depends on an output buffer's contents
    from before the recorded launches wrote it (later launches may read earlier
    launches' outputs, e.g. gensplit2 combines gensplit1's partials), that every
    compiled-kernel call goes through launch(), and that no torch op writes data to a
    launch buffer while recording (resizes that do not grow the storage are fine).
    finish() catches a direct call only when it writes a storage no launch has seen and a
    launch then reads that storage, or that storage is returned without a launch writing
    it. Non-tensor launch arguments (boxed geometry, plan values) are frozen at record
    time, so they must depend only on the replay key (x's metadata above and the
    caller's own key fields) or on state that does not change while replays are live.
    finish() returns None unless every operand views `x` or a buffer whose storage first
    appeared in a launch's output position, before any input position, and every output
    views a distinct such buffer. Torch-op results that a launch reads, or that are
    returned without a launch writing them, therefore decline, as do operands that view
    `x` at another dtype than `x.dtype`, or a buffer at another dtype than its first
    sighting; the first rule above is what protects tensors first passed as launch
    outputs. Buffers are keyed by storage, since views made below autograd do not
    record their base.

    A bound output `out`, which must not share x's storage, is like x: a replay writes
    the caller's tensor in its place, so the replay key must cover out's metadata too.
    """

    def __init__(self, x: torch.Tensor, out: torch.Tensor | None = None) -> None:
        self._device = x.device
        self._slots = {_storage_id(x): -1}
        # x and the bound output, by slot.
        self._bound = {-1: x}
        if out is not None:
            if _storage_id(out) == _storage_id(x):
                raise AssertionError("a bound output must not share x's storage")
            self._slots[_storage_id(out)] = -2
            self._bound[-2] = out
        # Holding the buffers keeps their storage ids unique while recording.
        self._buffers: list[torch.Tensor] = []
        self._allocs: list[tuple[int, torch.dtype]] = []
        self._launches: list[tuple[Function, int, Any, tuple[Any, ...]]] = []
        self._ok = True

    @staticmethod
    def input_key(x: torch.Tensor, max_align: int) -> tuple[Any, ...]:
        """The metadata of `x` a replay must match, alignment capped at `max_align`."""
        # Routes and compiled kernels assume the pointer's alignment, and a storage base
        # need not be allocator-aligned (e.g. a sliced UntypedStorage).
        return (
            x.dtype,
            x.get_device(),
            x.shape,
            x.stride(),
            x.storage_offset(),
            x.untyped_storage().nbytes(),
            supported_alignment(x, max_align),
        )

    def _view(self, t: torch.Tensor, written: bool) -> _View | None:
        slot = self._slots.get(_storage_id(t))
        if slot is None:
            if not written:
                return None
            slot = self._slots[_storage_id(t)] = len(self._buffers)
            self._buffers.append(t)
            numel = t.untyped_storage().nbytes() // t.element_size()
            self._allocs.append((numel, t.dtype))
        if slot < 0:
            bound = self._bound[slot]
            dtype, whole = bound.dtype, _geometry(bound)
        else:
            numel, dtype = self._allocs[slot]
            whole = ((numel,), (1,), 0)
        if t.dtype != dtype:
            return None
        return _View(slot, _geometry(t) == whole, *_geometry(t))

    def _template(self, value: Any, written: bool) -> Any:
        if isinstance(value, list):
            return [self._template(v, written) for v in value]
        if isinstance(value, torch.Tensor):
            view = self._view(value, written)
            self._ok = self._ok and view is not None
            return view
        # Replays substitute bare tensors and tensors in lists only; others go stale.
        if any(isinstance(leaf, torch.Tensor) for leaf in tree_leaves(value)):
            self._ok = False
        return value

    def add(self, fn: "Function", device: int, ins: Any, args: tuple[Any, ...]) -> None:
        ins = self._template(ins, written=False)
        args = tuple(self._template(a, written=True) for a in args)
        self._launches.append((fn, device, ins, args))

    def finish(self, outs: Sequence[torch.Tensor]) -> "LaunchReplay | None":
        views = [self._view(out, written=False) for out in outs]
        bufs = [view for view in views if view is not None and view.slot != -1]
        if not self._ok or not outs or len({view.slot for view in bufs}) < len(outs):
            return None
        devices = list(dict.fromkeys(device for _, device, _, _ in self._launches))
        launches = [
            _ReplayLaunch(fn, devices.index(device), *_compile_params([ins, *args]))
            for fn, device, ins, args in self._launches
        ]
        return LaunchReplay(self._device, self._allocs, devices, launches, bufs)


# (path of the list holding the slot, index in it, view, whether a COW input is wrapped)
_Slot = tuple[tuple[int, ...], int, _View, bool]


class _ReplayLaunch(NamedTuple):
    fn: "Function"
    device: int  # index into LaunchReplay's devices
    params: tuple[Any, ...]  # fn's arguments before the stream, tensor slots unfilled
    lists: tuple[tuple[int, ...], ...]  # paths of lists holding slots, outer first
    slots: tuple[_Slot, ...]


def _compile_params(
    params: list[Any],
) -> tuple[tuple[Any, ...], tuple[tuple[int, ...], ...], tuple[_Slot, ...]]:
    lists: list[tuple[int, ...]] = []
    slots: list[_Slot] = []

    def walk(values: list[Any], path: tuple[int, ...]) -> bool:
        start = len(slots)
        for i, value in enumerate(values):
            if isinstance(value, _View):
                # launch() exports ins, params[0], read-only; of x and the bound out,
                # which may both be COW, only x is read.
                wrapped = (path + (i,))[0] == 0 and value.slot == -1
                slots.append((path, i, value, wrapped))
            elif isinstance(value, list):
                at = len(lists)
                lists.append(path + (i,))
                if not walk(value, path + (i,)):
                    del lists[at:]
        return len(slots) > start

    walk(params, ())
    return tuple(params), tuple(lists), tuple(slots)


@contextmanager
def recording(
    x: torch.Tensor, out: torch.Tensor | None = None
) -> Iterator[LaunchRecord]:
    """Record the launches made from `x` (writing the bound `out`, if given) in this
    context. Recordings must not nest: a nested recording would hide its launches from
    the outer one, so nesting raises."""
    if _RECORD.get() is not None:
        raise RuntimeError("launch recordings must not nest")
    record = LaunchRecord(x, out)
    token = _RECORD.set(record)
    try:
        yield record
    finally:
        _RECORD.reset(token)


def recording_active() -> bool:
    return _RECORD.get() is not None


class LaunchReplay:
    """Fresh buffers and the recorded launches on them; see LaunchRecord. Replays call
    the compiled kernels directly, so no recording sees them; replay_reduce never
    replays under a recording."""

    def __init__(
        self,
        device: torch.device,
        allocs: list[tuple[int, torch.dtype]],
        devices: list[int],
        launches: list[_ReplayLaunch],
        outs: list[_View],
    ) -> None:
        self._device = device
        self._allocs = allocs
        self._devices = devices
        self._launches = launches
        self._outs = outs
        views = [v for ln in launches for _, _, v, _ in ln.slots] + outs
        self._binds_out = any(v.slot == -2 for v in views)

    def __call__(
        self, x: torch.Tensor, out: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, ...]:
        """Replay on `x`, writing `out` where the recording wrote its bound output."""
        if self._binds_out and out is None:
            raise AssertionError("this replay writes a bound output")
        bufs = [
            torch.empty(numel, dtype=dtype, device=self._device)
            for numel, dtype in self._allocs
        ]
        # Wrapping costs about 1.5 us, so only a COW input (or a subclass, which launch()
        # would strip) is exported through read_only().
        wrap = type(x) is not torch.Tensor or torch._C._is_cow_tensor(x)
        streams = [stream(device) for device in self._devices]
        # Slots -1 and -2 (x and the bound output) index this pair from the end.
        bound = (x if out is None else out, x)
        for fn, device, template, lists, slots in self._launches:
            params = list(template)
            for path in lists:
                parent = params
                for i in path[:-1]:
                    parent = parent[i]
                parent[path[-1]] = list(parent[path[-1]])
            for path, i, view, wrapped in slots:
                t = bound[view.slot] if view.slot < 0 else bufs[view.slot]
                if not view.whole:
                    t = t.as_strided(view.size, view.stride, view.offset)
                if wrapped and wrap:
                    t = read_only(t)
                parent = params
                for j in path:
                    parent = parent[j]
                parent[i] = t
            fn(*params, streams[device])
        results = []
        for view in self._outs:
            if view.slot == -2:
                results.append(bound[-2])
                continue
            res = bufs[view.slot]
            if not view.whole:
                # Outputs own their storage rather than viewing a buffer.
                res.as_strided_(view.size, view.stride, view.offset)
            results.append(res)
        return tuple(results)
