# mypy: allow-untyped-defs
"""A CUDA graph of a region's own: what runs the function Inductor compiled
for a block that builds no autograd history, in the place of Inductor's
tree of CUDA graphs.

Why. Inductor's tree lets graphs whose results are alive at the same time
share one pool of memory: a graph that runs while another's results live is
recorded as its child, with those results where they are. A region hands
out a copy of every result that the program has in memory of its own
(torch/_rust_inductor/results.py), so nothing a region's graph returned is
alive when the next one runs. Every region is then a root of the tree: it
looks for a child that is not there, walks the last graph's results to end
its execution, and runs a second time; and a region's input, now a copy and
no tensor of the pool, is copied into the graph on every call. The tree
has no job left for such a block, and what is left of it is decided here
once, when a graph is recorded, and not looked at again per call.

Given: ``policy()``, set as ``torch._inductor.config.cudagraph_policy``
while Inductor compiles one graph. Inductor asks it for the function to run
only where it found nothing against CUDA graphs itself (an operator a
capture cannot hold, a tensor on the CPU, a write to an input).

Guarantees:
- Only a graph that Inductor compiled for inference (no backward is made,
  none is pending), that writes in place to static inputs only, and whose
  inputs are all strided tensors on the graph's CUDA device is run by
  ``Replay``; ``Policy.took`` says whether it was. Any other is given to
  Inductor's tree, as without a policy.
- A call of a ``Replay``: the inputs Inductor calls static (a block's
  weights) are read where they are, the others are copied into tensors of
  the recording, the graph is replayed, and what the recording returned is
  returned: the same tensors on every call, over the recording's memory.
  Whoever calls it copies what it hands on (results.py does).
- A static input is read, and written if the graph writes it, where it
  is. A recording is of one thread, of the thread's current CUDA stream
  and of the static inputs at their addresses: a call on another stream,
  or with a static input at another address (a weight whose memory moved;
  another layer run by the same compiled function), is recorded for
  itself. The first call with a stream and a set of addresses runs the
  function as it is, on the stream the capture will be made on
  (``torch.cuda.graph``'s default one), so that what a library makes at
  its first use, on each stream it meets (a cuDNN handle), is not made
  inside a capture; the second is recorded. Around that first call the
  streams are put in order as Inductor's tree does around its warm-up:
  after ``torch.cuda.synchronize()`` the capture stream waits for the
  caller's, the function runs, and the caller's stream waits for the
  capture stream before the call returns, so what the caller does next on
  its own stream reads finished results.
- The recordings of one thread and stream share one pool of memory, and
  none of them keeps any of it allocated: after its capture a recording
  lets go of the memory its inputs are copied into and of its results, and
  keeps tensors over the same addresses that own nothing. The addresses
  stay the pool's while a recording of the pool lives (the allocator hands
  a pool's memory to a capture into that pool only), so a later capture
  may be given them: the inputs, the intermediate values and the results
  of every recording lie on each other. So a recording's memory holds its
  values from the copy of its inputs to the thread's next replay on that
  stream, and no longer: the caller copies before it runs anything else
  (results.py does, before the region's function returns), and a result
  must not be read after the last recording of its pool is gone. A result
  in the storage of an input or of a constant of the compiled code is the
  tensor the function returned.
- A call from a region that was entered while another region of the thread
  had not yet copied what its lowering returned (code the interpreter runs
  unasked between the two: a signal handler, a finalizer) runs the
  compiled function as it is, and touches no recording's memory
  (results.py ``lent``).
- Captures are one at a time in the process, under the lock Inductor's
  tree records under, and so are the first calls: a capture of another
  thread on that stream would record what a first call launches there.
- What is not recorded runs the compiled function as it is, without a CUDA
  graph, and returns what it returns: a capture that raised (then every
  later call of the thread too), a result that is neither a strided tensor
  on the device nor a plain value, a capture after which the allocator
  does not say of each tensor to let go that it is an allocation of the
  pool (a result that the function did not make in the capture and that
  is no input's and no constant's; a capture of another thread on the
  same stream, whose pool took some), a static input the graph writes
  that is not 16-byte aligned (the graph would write a copy of it), and a
  set of addresses beyond ``RECORDINGS`` of them.

May not assume: that a static input holds what it held (it is read on
every replay); that its tensor object is the one of the recording (an
address is compared, and the caller's checks hold the shape, strides and
dtype to those of the compile).

Costs: between calls the recordings of a thread and stream keep their pool
reserved, which is as large as the largest of them needs, and nothing
allocated; a recording of a weight that died is not let go before its
compiled function is.
"""

import threading
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch._inductor.compile_fx import index_expanded_dims_and_copy_
from torch._inductor.cudagraph_trees import graph_capture_lock
from torch._inductor.cudagraph_utils import CUDAGraphPolicy
from torch._inductor.output_code import get_expanded_dims
from torch._inductor.utils import ALIGNMENT
from torch._rust_inductor.results import lent
from torch.cuda.memory import caching_allocator_alloc, caching_allocator_delete


# How many sets of static addresses one compiled function records per
# thread (the layers one function serves; a weight whose memory moved).
RECORDINGS = 64
_VALUES = (int, float, bool, type(None))
# Per thread: `pools`, the pool of the recordings of a (device, stream).
_shared = threading.local()


def _pool(device_index: int, stream: int) -> Any:
    try:
        pools = _shared.pools
    except AttributeError:
        pools = _shared.pools = {}
    key = (device_index, stream)
    if key not in pools:
        pools[key] = torch.cuda.graph_pool_handle()
    return pools[key]


class _Recording:
    __slots__ = ("copies", "graph", "odd", "outputs")

    def __init__(self, graph, copies, odd, outputs) -> None:
        self.graph = graph
        # (the recording's tensor, the input's index): plain copies.
        self.copies = copies
        # The same with the dimensions an input is expanded in.
        self.odd = odd
        self.outputs = outputs


def _capture_stream() -> torch.cuda.Stream:
    # What torch.cuda.graph captures on when it is given no stream; it makes
    # it at its first use, as here.
    if torch.cuda.graph.default_capture_stream is None:
        torch.cuda.graph.default_capture_stream = torch.cuda.Stream()
    return torch.cuda.graph.default_capture_stream


def _address(t: torch.Tensor) -> int:
    # Read, not asked for (see torch.vm._guards.address).
    return torch._C._data_address(t) + t.storage_offset() * t.element_size()


def _nbytes(t: torch.Tensor) -> int:
    # What torch.empty_strided(t.size(), t.stride()) holds.
    if t.numel() == 0:
        return 0
    last = sum((n - 1) * step for n, step in zip(t.size(), t.stride()))
    return (last + 1) * t.element_size()


def _over(storage: Any, like: torch.Tensor, offset: int = 0) -> torch.Tensor:
    """A tensor of ``like``'s dtype, sizes and strides at ``offset`` in
    ``storage``."""
    meta = {
        "dtype": like.dtype,
        "size": like.size(),
        "stride": like.stride(),
        "storage_offset": offset,
    }
    return torch._C._construct_CUDA_Tensor_From_Storage_And_Metadata(meta, storage)


def _allocated(device_index: int, pool: Any) -> set[int]:
    """Where the allocations of ``pool`` are, by the allocator's snapshot."""
    found = set()
    for segment in torch.cuda.memory_snapshot():
        if segment["device"] == device_index and segment["segment_pool_id"] == pool:
            at = segment["address"]
            for block in segment["blocks"]:
                if block["state"] == "active_allocated":
                    found.add(at)
                at += block["size"]
    return found


def _unowned(
    outputs: list[Any], known: set[int], held: list[int], device_index: int, pool: Any
) -> bool:
    """Puts, for every tensor of ``outputs`` that a capture into ``pool``
    allocated, a tensor over the same memory that owns nothing in its
    place, so that the allocation ends with the caller's last reference to
    what ``outputs`` had. False, with ``outputs`` as they were, unless the
    allocator says that each of these and of ``held`` (the addresses
    allocated for the inputs) is an allocation of the pool. ``known``: the
    storages that are not the capture's (its inputs', the constants'); a
    result in one, and one without memory, stays the tensor it is."""
    fresh = {}
    for k, o in enumerate(outputs):
        if isinstance(o, torch.Tensor):
            storage = o.untyped_storage()
            if storage._cdata not in known and storage.nbytes():
                if o.requires_grad:
                    # A history is no part of what a replay computes again.
                    return False
                fresh[k] = (storage._cdata, torch._C._data_address(o), storage.nbytes())
    live = {*held, *(at for _, at, _ in fresh.values())}
    # Asked the short way first: these and no others. Another allocation in
    # the pool (the workspace a library made inside the capture) is its
    # owner's, and stays one.
    if not torch._C._cuda_checkPoolLiveAllocations(device_index, pool, live):
        if not live <= _allocated(device_index, pool):
            return False
    over: dict[int, Any] = {}
    for k, (cdata, at, nbytes) in fresh.items():
        o = outputs[k]
        if cdata not in over:
            over[cdata] = torch._C._construct_storage_from_data_pointer(
                at, o.device, nbytes
            )
        new = _over(over[cdata], o, o.storage_offset())
        if o.is_conj():
            new = torch.conj(new)
        if o.is_neg():
            new = torch._neg_view(new)
        outputs[k] = new
    return True


class Replay:
    """The function of a list of inputs that Inductor's code calls: see the
    module's docstring."""

    def __init__(
        self,
        model: Callable,
        static: Sequence[int],
        device_index: int,
        written: Sequence[int] = (),
        constants: Sequence[Any] = (),
    ) -> None:
        self.model = model
        self.static = tuple(sorted(set(static)))
        # The static inputs the graph writes in place.
        self.written = frozenset(written)
        self.device_index = device_index
        # What the compiled code holds itself and may return.
        self.constants = tuple(
            t
            for t in constants
            if isinstance(t, torch.Tensor) and t.layout is torch.strided
        )
        # Per thread: `recordings` (stream and addresses -> a recording, or
        # None after the first call with them) and `plain` (no recording
        # could be made).
        self._local = threading.local()

    def __call__(self, new_inputs: list[Any]) -> Any:
        local = self._local
        try:
            recordings = local.recordings
        except AttributeError:
            recordings = local.recordings = {}
            local.plain = False
        if lent.depth > 1:
            # Called by a region that was entered inside another's turn
            # (results.py): the pool may hold what that one has not copied.
            return self.model(new_inputs)
        stream = torch._C._cuda_getCurrentStream(self.device_index)[0]
        key = (stream, *[_address(new_inputs[i]) for i in self.static])
        rec = recordings.get(key)
        if rec is None:
            if local.plain:
                return self.model(new_inputs)
            if key not in recordings:
                if len(recordings) < RECORDINGS:
                    recordings[key] = None
                    return self._first(new_inputs)
                return self.model(new_inputs)
            rec = self._record(new_inputs, stream)
            if rec is None:
                local.plain = True
                del recordings[key]
                return self.model(new_inputs)
            recordings[key] = rec
        for dst, i in rec.copies:
            dst.copy_(new_inputs[i])
        for dst, i, dims in rec.odd:
            index_expanded_dims_and_copy_(dst, new_inputs[i], dims)
        new_inputs.clear()
        rec.graph.replay()
        # A list of its own: the recording's is not the caller's to change.
        return list(rec.outputs)

    def _first(self, inputs: list[Any]) -> Any:
        """The call before a recording: the function as it is, run on the
        stream the capture will run on, between the caller's stream's work
        before it and after it (see the module's docstring)."""
        capture = _capture_stream()
        with graph_capture_lock, torch.cuda.device(self.device_index):
            current = torch.cuda.current_stream()
            torch.cuda.synchronize()
            capture.wait_stream(current)
            with torch.cuda.stream(capture):
                outputs = self.model(inputs)
            current.wait_stream(capture)
        return outputs

    def _record(self, inputs: list[Any], stream: int) -> _Recording | None:
        """A recording on the current stream (``stream``) for the static
        inputs where ``inputs`` has them; None if the capture raised,
        returned what a replay cannot stand for, or made a result outside
        the pool. ``inputs`` is left as it is, and nothing of the recording
        is allocated when this returns."""
        copied = []
        for i, x in enumerate(inputs):
            if not isinstance(x, torch.Tensor):
                return None
            if i in self.static and _address(x) % ALIGNMENT == 0:
                continue
            # (A static input that is not aligned is copied like the others:
            # Inductor's code is for aligned memory.)
            if i in self.written:
                return None
            copied.append(i)
        placed = list(inputs)
        places = {}
        held: list[int] = []
        graph = torch.cuda.CUDAGraph()
        pool = _pool(self.device_index, stream)
        capture = _capture_stream()
        try:
            try:
                # One capture at a time in the process, Inductor's tree's
                # too: what is allocated while two overlap goes to one of
                # their pools.
                with (
                    graph_capture_lock,
                    torch.cuda.device(self.device_index),
                    torch.cuda.graph(
                        graph, pool=pool, capture_error_mode="thread_local"
                    ),
                ):
                    for i in copied:
                        x = inputs[i]
                        nbytes = _nbytes(x)
                        # Memory of the pool, and no tensor made: a new
                        # tensor's fill (under deterministic algorithms)
                        # would be recorded, and replayed over the input.
                        at = 0
                        if nbytes:
                            at = caching_allocator_alloc(nbytes, x.device, capture)
                            held.append(at)
                        places[i] = placed[i] = _over(
                            torch._C._construct_storage_from_data_pointer(
                                at, x.device, nbytes
                            ),
                            x,
                        )
                    known = {t.untyped_storage()._cdata for t in placed}
                    known.update(t.untyped_storage()._cdata for t in self.constants)
                    outputs = self.model(placed)
            except Exception:
                # Whatever it was, the function as it is raises it again if
                # it was the call's own.
                return None
            outputs = list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]
            for o in outputs:
                if isinstance(o, torch.Tensor):
                    on_device = o.is_cuda and o.device.index == self.device_index
                    if not on_device or o.layout is not torch.strided:
                        return None
                elif type(o) not in _VALUES:
                    return None
            if not _unowned(outputs, known, held, self.device_index, pool):
                return None
        finally:
            for at in held:
                caching_allocator_delete(at)
        copies, odd = [], []
        for i, dst in places.items():
            dims = get_expanded_dims(inputs[i])
            if dims or torch._debug_has_internal_overlap(dst) != 0:
                odd.append((dst, i, dims))
            else:
                copies.append((dst, i))
        return _Recording(graph, copies, odd, outputs)


class Policy(CUDAGraphPolicy):
    """For one compile of Inductor's: ``took`` is the ``Replay`` that runs
    the graph, if it is one this module runs; ``left`` says that Inductor
    asked for a graph that is its tree's."""

    def __init__(self) -> None:
        self.took: Replay | None = None
        self.left = False

    def cudagraphify(
        self,
        model: Callable[..., Any],
        example_inputs: Sequence[Any],
        static_input_idxs: Sequence[int],
        *,
        device_index: int,
        is_backward: bool,
        is_inference: bool,
        **kwargs: Any,
    ) -> Callable[..., Any]:
        written = tuple(kwargs.get("mutated_input_idxs") or ())
        mine = (
            self.took is None
            and is_inference
            and not is_backward
            and set(written) <= set(static_input_idxs)
            and not kwargs.get("kernel_free_cudagraph")
            and all(
                isinstance(x, torch.Tensor)
                and x.layout is torch.strided
                and x.is_cuda
                and x.device.index == device_index
                for x in example_inputs
            )
        )
        if not mine:
            self.left = True
            return super().cudagraphify(
                model,
                example_inputs,
                static_input_idxs,
                device_index=device_index,
                is_backward=is_backward,
                is_inference=is_inference,
                **kwargs,
            )
        self.took = Replay(
            model,
            static_input_idxs,
            device_index,
            written,
            kwargs.get("constants") or (),
        )
        return self.took
