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
  function as it is, on the stream the capture will be made on (one of
  this module's own per device, made on that device), so that what a
  library makes at its first use, on each stream it meets (a cuDNN
  handle), is not made inside a capture; the second is recorded. Around
  that first call the streams are put in order as Inductor's tree does
  around its warm-up: after ``torch.cuda.synchronize()`` the capture
  stream waits for the caller's, the function runs, and the caller's
  stream waits for the capture stream before the call returns, so what
  the caller does next on its own stream reads finished results.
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
- A pool holds nothing but its recordings' memory. After a capture the
  allocator is asked whether the pool's allocations are exactly the memory
  the inputs are copied into and the fresh results; if there is another
  (what the function, or code that ran inside the capture, allocated and
  somebody keeps), there is no recording, and that allocation may already
  lie where an earlier recording of the pool writes on its next replay.
  The pool is then retired: none of its recordings is replayed again (each
  is recorded again, into a new pool, when it is next called), and no
  later capture is made into it, so what was left there is its owner's
  alone. The same holds for a capture that raised and left an allocation.
  The one allocation a library is known to keep, a cached cuBLAS
  workspace (``TORCH_CUBLAS_WORKSPACE_CACHE=1``), is let go before and
  after a capture as Inductor's tree does (``_no_cublas_workspaces``).
- A call from a region that was entered while another region of the thread
  had not yet copied what its lowering returned (code the interpreter runs
  unasked between the two: a signal handler, a finalizer) runs the
  compiled function as it is, and touches no recording's memory
  (results.py ``lent``).
- Captures are one at a time in the process, under the lock Inductor's
  tree records under, and so are the first calls: a capture of another
  thread on that stream would record what a first call launches there.
- What is not recorded runs the compiled function as it is, without a CUDA
  graph, and returns what it returns: whatever raised between the
  decision to record and the recording, the capture or anything around it
  (then every later call of the thread too; the call itself raises only
  what the function as it is raises), a result that is neither a strided
  tensor on the device nor a plain value, a capture after which the
  allocator does not say that the pool's allocations are the recording's
  and no others (a result that the function did not make in the capture
  and that is no input's and no constant's; an allocation somebody
  keeps), a static input the graph writes that is not 16-byte aligned
  (the graph would write a copy of it), and a set of addresses beyond
  ``RECORDINGS`` of them.

May not assume: that a static input holds what it held (it is read on
every replay); that its tensor object is the one of the recording (an
address is compared, and the caller's checks hold the shape, strides and
dtype to those of the compile); that a call waits for another stream
(the inputs are copied, and the graph is launched, on the caller's
current stream, where the function itself would read them: a tensor that
another stream is still computing is the caller's to wait for, as it is
for the function).

Costs: between calls the recordings of a thread and stream keep their pool
reserved, which is as large as the largest of them needs, and nothing
allocated; a recording of a weight that died is not let go before its
compiled function is, and a retired pool stays reserved until each of its
recordings was called again or let go with its function.
"""

import contextlib
import threading
from collections.abc import Callable, Generator, Sequence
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
# Per thread: `pools`, the pool the recordings of a (device, stream) are
# made into.
_shared = threading.local()
# Per device: the stream of the first calls and the captures.
_streams: dict[int, torch.cuda.Stream] = {}


class _Pool:
    """The memory the recordings of one thread, device and stream share."""

    __slots__ = ("handle", "retired")

    def __init__(self) -> None:
        self.handle = torch.cuda.graph_pool_handle()
        # A capture left in it what is no recording's: its recordings are
        # not replayed again, and nothing more is captured into it.
        self.retired = False


def _pool(device_index: int, stream: int) -> _Pool:
    try:
        pools = _shared.pools
    except AttributeError:
        pools = _shared.pools = {}
    key = (device_index, stream)
    if key not in pools:
        pools[key] = _Pool()
    return pools[key]


def _retire(device_index: int, stream: int, pool: _Pool) -> None:
    pool.retired = True
    if _shared.pools.get((device_index, stream)) is pool:
        del _shared.pools[device_index, stream]


class _Recording:
    __slots__ = ("copies", "graph", "odd", "outputs", "pool")

    def __init__(self, graph, copies, odd, outputs, pool) -> None:
        self.graph = graph
        # (the recording's tensor, the input's index): plain copies.
        self.copies = copies
        # The same with the dimensions an input is expanded in.
        self.odd = odd
        self.outputs = outputs
        self.pool = pool


def _capture_stream(device_index: int) -> torch.cuda.Stream:
    """The stream of ``device_index`` that this module's first calls and
    captures run on. One per device, made on it: entering a stream makes
    its device the current one, so a stream of another device would have a
    block captured there. Asked for under ``graph_capture_lock``."""
    stream = _streams.get(device_index)
    if stream is None:
        stream = _streams[device_index] = torch.cuda.Stream(device=device_index)
    return stream


@contextlib.contextmanager
def _no_cublas_workspaces() -> Generator[None, None, None]:
    """Around a capture: the cached cuBLAS workspaces of the process are let
    go before and after it, as around the captures and warm-ups of
    Inductor's tree (its ``clear_cublas_manager``). A cached workspace
    (``TORCH_CUBLAS_WORKSPACE_CACHE=1``; without it a workspace lives for
    one call and these do nothing) is kept by cuBLAS's handle and stream,
    and the recorded kernels keep its address. Let go before, the capture
    makes its own inside the pool; let go after, that one is a free block
    of the pool like the place of any intermediate value: no allocation
    the pool keeps, and none outside the pool that its owner could free
    under the recording. Letting one go takes nothing from its user: it is
    scratch of one call, whoever calls cuBLAS next makes and binds a new
    one, and the allocator gives the freed block to the stream it was
    made on only, behind what is queued there."""
    torch._C._cuda_clearCublasWorkspaces()
    try:
        yield
    finally:
        torch._C._cuda_clearCublasWorkspaces()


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


def _unowned(
    outputs: list[Any], known: set[int], held: list[int], device_index: int, pool: Any
) -> bool:
    """Puts, for every tensor of ``outputs`` that a capture into ``pool``
    allocated, a tensor over the same memory that owns nothing in its
    place, so that the allocation ends with the caller's last reference to
    what ``outputs`` had. False, with ``outputs`` as they were, unless the
    allocator says that these and ``held`` (the addresses allocated for
    the inputs) are the allocations of the pool, each of them and no
    other. ``known``: the storages that are not the capture's (its
    inputs', the constants'); a result in one, and one without memory,
    stays the tensor it is."""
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
    # These and no others: another allocation in the pool is its owner's,
    # and the pool's memory is the recordings' to write.
    if not torch._C._cuda_checkPoolLiveAllocations(device_index, pool, live):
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
        if rec is not None and rec.pool.retired:
            # Its memory is not the recordings' alone any more.
            rec = recordings[key] = None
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
        before it and after it (see the module's docstring). Where the
        streams cannot be put in order: the function as it is where the
        caller is, and no recording of the thread."""
        with graph_capture_lock, torch.cuda.device(self.device_index):
            try:
                capture = _capture_stream(self.device_index)
                current = torch.cuda.current_stream()
                torch.cuda.synchronize()
                capture.wait_stream(current)
            except Exception:
                capture = None
            if capture is not None:
                with torch.cuda.stream(capture):
                    outputs = self.model(inputs)
                current.wait_stream(capture)
                return outputs
        self._local.plain = True
        return self.model(inputs)

    def _record(self, inputs: list[Any], stream: int) -> _Recording | None:
        """A recording on the current stream (``stream``) for the static
        inputs where ``inputs`` has them, or None: whatever raised on the
        way to one, a capture that returned what a replay cannot stand for,
        and one that left in the pool what is not the recording's. Raises
        nothing. ``inputs`` is left as it is, and nothing of the recording
        is allocated when this returns. A pool in which a capture without a
        recording left an allocation is retired."""
        try:
            pool = _pool(self.device_index, stream)
        except Exception:
            return None
        try:
            rec = self._capture(inputs, pool)
        except Exception:
            # Whatever it was, the function as it is raises it again if it
            # was the call's own.
            rec = None
        if rec is None:
            # What the capture allocated and somebody keeps may lie where an
            # earlier recording of the pool writes on its next replay.
            try:
                empty = torch._C._cuda_checkPoolLiveAllocations(
                    self.device_index, pool.handle, set()
                )
            except Exception:
                empty = False
            if not empty:
                _retire(self.device_index, stream, pool)
        return rec

    def _capture(self, inputs: list[Any], pool: _Pool) -> _Recording | None:
        """``_record``'s recording into ``pool``, or None; may raise."""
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
        try:
            # One capture at a time in the process, Inductor's tree's too:
            # what is allocated while two overlap goes to one of their
            # pools.
            with (
                graph_capture_lock,
                torch.cuda.device(self.device_index),
                _no_cublas_workspaces(),
            ):
                capture = _capture_stream(self.device_index)
                with torch.cuda.graph(
                    graph,
                    pool=pool.handle,
                    stream=capture,
                    capture_error_mode="thread_local",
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
            outputs = list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]
            for o in outputs:
                if isinstance(o, torch.Tensor):
                    on_device = o.is_cuda and o.device.index == self.device_index
                    if not on_device or o.layout is not torch.strided:
                        return None
                elif type(o) not in _VALUES:
                    return None
            if not _unowned(outputs, known, held, self.device_index, pool.handle):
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
        return _Recording(graph, copies, odd, outputs, pool)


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
