r"""Breakable CUDA graphs for PyTorch."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import threading
import warnings
import weakref
from typing import Any, overload, TYPE_CHECKING, TypeGuard

import torch

from . import _gpu_trace
from .graphs import graph as _graph


if TYPE_CHECKING:
    import logging
    from collections.abc import Callable
    from types import TracebackType
    from typing import ParamSpec

    from torch.utils._pytree import TreeSpec

    from . import _POOL_HANDLE
    from .graphs import _GraphPool

    _P = ParamSpec("_P")


__all__ = [
    "BreakableCUDAGraph",
    "breakable_graph",
    "no_graph",
    "force_no_graph",
]

# cudaErrorStreamCaptureUnjoined; same value on HIP.
_STREAM_CAPTURE_UNJOINED_ERROR = 904

_current_breakable_graph_ctx: contextvars.ContextVar[breakable_graph | None] = (
    contextvars.ContextVar("current_breakable_graph_ctx", default=None)
)

_active_captures: set[breakable_graph] = set()
_active_captures_lock: threading.Lock = threading.Lock()


def _active_ctx() -> breakable_graph | None:
    # Contexts copied during a capture keep the object after it ends.
    ctx = _current_breakable_graph_ctx.get()
    return ctx if ctx is not None and ctx._token is not None else None


def _capturing_into_breakable_graph() -> bool:
    # Identifies the capture, so this also works on forked side streams.
    if not _active_captures:
        return False
    # Unlike the call below, this does not create a context on the device.
    if not torch.cuda.is_current_stream_capturing():
        return False
    try:
        graph = torch._C._CUDAGraph.get_currently_capturing_graph()
    except RuntimeError:  # Capture not started by a CUDAGraph.
        return False
    with _active_captures_lock:
        return any(c._current_graph is graph for c in _active_captures)


def _name(fn: Callable[..., Any]) -> str:
    return getattr(fn, "__qualname__", None) or repr(fn)


def _is_in_breakable_graph() -> bool:
    # Breaks may still raise, e.g. from another thread or after a failure.
    return _active_ctx() is not None


# Off-by-default logging artifact. Its side-stream tracking enables GPU tracing,
# which is irreversible and slows the whole process.
_LOG_ARTIFACT = "breakable_cuda_graphs"
_debug_log: logging.Logger | None = None


def _debug_logger() -> logging.Logger | None:
    if not torch._logging._internal.log_state.is_artifact_enabled(_LOG_ARTIFACT):
        return None
    global _debug_log
    if _debug_log is None:
        _debug_log = torch._logging.getArtifactLogger(__name__, _LOG_ARTIFACT)
    return _debug_log


def _debug_ctx() -> breakable_graph | None:
    ctx = _active_ctx()
    if ctx is None or ctx._debug_log is None:
        return None
    return ctx if ctx._owner_thread == threading.get_ident() else None


def _on_event_record(event_id: int, stream_id: int) -> None:
    ctx = _debug_ctx()
    if ctx is not None:
        # The streams whose work the event is ordered after.
        joined = ctx._joined_into.get(stream_id, set())
        ctx._event_stream_ids[event_id] = {stream_id} | joined


def _on_event_wait(event_id: int, stream_id: int) -> None:
    ctx = _debug_ctx()
    if ctx is None:
        return
    stream_ids = ctx._event_stream_ids.get(event_id)
    if stream_ids is None:
        return
    # Waits on external events count as joins, though they are not.
    if ctx._is_capturing_stream_id(stream_id):
        ctx._forked_stream_ids -= stream_ids
        return
    ctx._joined_into.setdefault(stream_id, set()).update(stream_ids)
    if ctx._capture_stream_id in stream_ids or stream_ids & ctx._forked_stream_ids:
        ctx._forked_stream_ids.add(stream_id)


_gpu_trace_initialized: bool = False
_gpu_trace_lock: threading.Lock = threading.Lock()


def _ensure_gpu_trace() -> None:
    global _gpu_trace_initialized
    if _gpu_trace_initialized:
        return
    with _gpu_trace_lock:
        if _gpu_trace_initialized:
            return
        torch._C._activate_gpu_trace()
        _gpu_trace.register_callback_for_event_record(_on_event_record)
        _gpu_trace.register_callback_for_event_wait(_on_event_wait)
        _gpu_trace_initialized = True


def _is_cuda_tensor(x: object) -> TypeGuard[torch.Tensor]:
    return isinstance(x, torch.Tensor) and x.is_cuda


def _is_c_wrapper_tensor(x: torch.Tensor) -> bool:
    # Their type is torch.Tensor, but they have no storage to alias.
    return (
        torch._C._functorch.is_functorch_wrapped_tensor(x)
        or torch._C._functorch.is_legacy_batchedtensor(x)
        or torch._is_functional_tensor(x)
    )


def _is_plain_strided_tensor(x: torch.Tensor) -> bool:
    # issubclass, not isinstance: isinstance(x, Parameter) is also true for
    # tensor subclasses such as DTensor wrapped as parameters.
    return (
        (type(x) is torch.Tensor or issubclass(type(x), torch.nn.Parameter))
        and not _is_c_wrapper_tensor(x)
        and x.layout == torch.strided
        and not (x.is_quantized or x.is_nested or x._is_zerotensor())
    )


def _describe(x: torch.Tensor) -> str:
    if _is_c_wrapper_tensor(x):
        return "wrapper tensor without storage"
    for kind in ("quantized", "nested"):
        if getattr(x, f"is_{kind}"):
            return kind
    if x._is_zerotensor():
        return "zero tensor"
    return f"{type(x).__name__}, {x.layout}"


def _make_replay_tensor_alias(x: torch.Tensor) -> torch.Tensor:
    # Alias the whole storage to keep the view's storage offset and size;
    # torch._from_blob cannot express that.
    us = x.untyped_storage()
    data_ptr = us.data_ptr()
    nbytes = us.nbytes()
    storage = torch._C._construct_storage_from_data_pointer(data_ptr, x.device, nbytes)
    metadata = {
        "data_ptr": data_ptr,
        "nbytes": nbytes,
        "device": x.device,
        "size": list(x.shape),
        "stride": list(x.stride()),
        "storage_offset": x.storage_offset(),
        "dtype": x.dtype,
    }
    with torch.inference_mode(x.is_inference()):
        alias = torch._C._construct_CUDA_Tensor_From_Storage_And_Metadata(
            metadata, storage
        )
    torch._C._set_conj(alias, x.is_conj())
    torch._C._set_neg(alias, x.is_neg())
    return alias


class _ReplayTensor:
    # Replays the original tensor while it is alive, so it keeps its type and
    # attributes, else a non-owning alias, so replay does not extend lifetimes.
    __slots__ = ("ref", "alias")

    def __init__(self, x: torch.Tensor) -> None:
        self.ref = weakref.ref(x)
        self.alias = _make_replay_tensor_alias(x)

    def get(self) -> torch.Tensor:
        x = self.ref()
        return self.alias if x is None else x


def _call_returning_none(
    fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> None:
    result = fn(*args, **kwargs)
    if result is not None:
        raise TypeError(
            f"`{_name(fn)}` must return None, got {type(result).__name__}. "
            "Write results into caller-owned tensors or state instead."
        )


@overload
def no_graph(
    fn: Callable[_P, None],
    /,
    *,
    enabled: bool = True,
    on_capture: Callable[_P, None] | None = None,
) -> Callable[_P, None]: ...


@overload
def no_graph(
    fn: None = None,
    /,
    *,
    enabled: bool = True,
    on_capture: Callable[..., None] | None = None,
) -> Callable[[Callable[_P, None]], Callable[_P, None]]: ...


def no_graph(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    enabled: bool = True,
    on_capture: Callable[..., Any] | None = None,
) -> Callable[..., Any]:
    r"""Run a function eagerly between the CUDA graph segments of a
    :class:`~torch.cuda.breakable_graph`.

    During capture, a call ends the current segment and is recorded, not run;
    replay runs it between the surrounding segments with the same arguments,
    on the capture device and under the grad, autocast and inference mode
    active at replay.
    Outside a breakable capture, the function is called directly (under
    :class:`torch.cuda.graph`, captured inline). ``torch.compile`` graph-breaks
    on calls. Only the function reruns on
    replay; surrounding Python code runs once, at capture. Warm up eagerly
    before capturing.

    The function must return ``None`` and write CUDA results into tensors
    allocated before the call. Replay passes each CUDA tensor argument while it
    is alive, else a plain-``Tensor`` alias of its memory that does not own it.
    So these tensors must keep their storage allocated and their metadata
    unchanged (no ``resize_``, ``set_``, ``.data =``, ``t_``
    or ``requires_grad_``) while the graph may be replayed, and the function must
    not keep its arguments past the call or rely on ``record_stream`` for them.
    ``check_input_liveness`` does not cover these arguments.
    Pytree containers are flattened at capture and rebuilt on each replay, so
    the function's changes to them are lost; other objects are passed as is,
    unchecked.

    CUDA tensor arguments must be plain strided tensors or ``nn.Parameter``. Under
    grad mode, tensor arguments must not require grad: breaks are not
    differentiable.

    Args:
        fn: Function to decorate, or ``None`` for ``@no_graph(...)``.
        enabled: If ``False``, return ``fn`` unchanged.
        on_capture: Called with ``fn``'s original arguments at the break during
            capture only, e.g. to set host state that captured code after the
            break reads. Runs eagerly, as do ``no_graph`` functions it calls.
            Must return ``None``.

    .. warning::
        This API is in prototype and may change in future releases.
    """

    if on_capture is not None and not callable(on_capture):
        raise TypeError(f"`on_capture` must be callable, got {type(on_capture)}")

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        if not enabled:
            return fn

        @functools.cache
        def signature() -> inspect.Signature | None:
            try:
                return inspect.signature(fn, follow_wrapped=False)
            except Exception:  # No usable signature, e.g. some builtins.
                return None

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> None:
            ctx = _active_ctx()
            if ctx is None:
                # Under other captures, e.g. torch.cuda.graph, run inline.
                if _capturing_into_breakable_graph():
                    raise RuntimeError(
                        f"`{_name(fn)}` was called into a breakable_graph "
                        "capture from a thread that did not enter it, e.g. an "
                        "autograd worker; run backward under "
                        "torch.autograd.set_multithreading_enabled(False)."
                    )
                _call_returning_none(fn, args, kwargs)
                return
            if ctx._owner_thread != threading.get_ident():
                raise RuntimeError(
                    f"`{_name(fn)}` was called from a thread other than the "
                    "one that entered breakable_graph."
                )
            if ctx._failure is not None:
                raise RuntimeError(
                    f"`{_name(fn)}` was called after this breakable_graph "
                    "capture failed."
                )
            if ctx._graph_ctx is None:
                # Called from an on_capture hook, between segments.
                _call_returning_none(fn, args, kwargs)
                return

            # Ending the segment elsewhere would leave the capture stream capturing.
            if torch.cuda.current_stream() != ctx._capture_stream:
                raise RuntimeError(
                    f"`{_name(fn)}` must be called on the breakable_graph capture "
                    "stream."
                )
            # A segment's end pops the top dispatch mode, which must be its
            # liveness tracker.
            g = ctx._current_graph
            if g is not None and g._tracker is not None:
                from torch.utils._python_dispatch import _get_current_dispatch_mode

                if _get_current_dispatch_mode() is not g._tracker._dispatch_mode:
                    raise RuntimeError(
                        f"`{_name(fn)}` was called inside a dispatch mode entered "
                        "during the segment; with check_input_liveness, dispatch "
                        "modes must not span graph breaks."
                    )
            # Ending the segment destroys the graph that open annotation scopes
            # refer to.
            if ctx._graph_kwargs["enable_annotations"]:
                from torch.cuda._graph_annotations import _current_region

                if _current_region() is not None:
                    raise RuntimeError(
                        f"`{_name(fn)}` was called inside an annotation scope; "
                        "annotation scopes must not span graph breaks."
                    )
            # Wrong arguments would otherwise fail only at replay.
            sig = signature()
            if sig is not None:
                try:
                    sig.bind(*args, **kwargs)
                except TypeError as e:
                    raise TypeError(f"`{_name(fn)}` got invalid arguments: {e}") from e
            leaves, spec = torch.utils._pytree.tree_flatten((args, kwargs))
            # Replay aliases only preserve plain strided tensors.
            for leaf in leaves:
                if (
                    isinstance(leaf, torch.Tensor)
                    and leaf.is_cuda
                    and not _is_plain_strided_tensor(leaf)
                ):
                    raise TypeError(
                        f"`{_name(fn)}` got an unsupported CUDA tensor "
                        f"({_describe(leaf)}); graph breaks take plain strided "
                        "CUDA tensors or nn.Parameter."
                    )
            # Autograd cannot record a body that does not run during capture.
            if torch.is_grad_enabled() and any(
                isinstance(leaf, torch.Tensor) and leaf.requires_grad for leaf in leaves
            ):
                raise RuntimeError(
                    f"`{_name(fn)}` got a tensor that requires grad; graph "
                    "breaks are not differentiable. Detach it or call under "
                    "torch.no_grad()."
                )
            # Record what was checked, before on_capture can change it.
            leaves = [_ReplayTensor(x) if _is_cuda_tensor(x) else x for x in leaves]

            # Any error between segments fails the capture, even if caught.
            try:
                ctx._had_break = True
                ctx._end_segment()
                if on_capture is not None:
                    _call_returning_none(on_capture, args, kwargs)
                ctx._insert_eager(fn, leaves, spec)
                if ctx._debug_log is not None:
                    ctx._debug_log.debug("graph break at %s", _name(fn))
                ctx._begin_segment()
            except BaseException as e:
                ctx._failure = e
                raise

        return wrapper

    if fn is not None:
        return decorator(fn)
    return decorator


@no_graph
def force_no_graph() -> None:
    r"""force_no_graph() -> None

    Insert a break without eager work, e.g. to isolate a failing part of a
    capture. Outside a capture, it is called like any :func:`no_graph` function.

    .. warning::
        This API is in prototype and may change in future releases.
    """


class _SegmentGraph(_graph):
    # Capture only records, so segments after a break skip the device-wide
    # sync and cache flush that the first segment ran.
    def _free_memory(self) -> None:
        pass


class _EagerSegment:
    r"""Eager replay step: a ``no_graph`` function and its recorded arguments,
    with ``replay()``/``reset()`` like :class:`torch.cuda.CUDAGraph`.
    """

    __slots__ = ("fn", "leaves", "spec")

    def __init__(
        self, fn: Callable[..., Any], leaves: list[Any], spec: TreeSpec
    ) -> None:
        self.fn = fn
        self.leaves = leaves
        self.spec = spec

    def replay(self) -> None:
        args, kwargs = torch.utils._pytree.tree_unflatten(
            [x.get() if isinstance(x, _ReplayTensor) else x for x in self.leaves],
            self.spec,
        )
        _call_returning_none(self.fn, args, kwargs)

    def reset(self) -> None:
        # Nothing to free; the graph drops the segment and its arguments.
        pass


class BreakableCUDAGraph:
    r"""BreakableCUDAGraph()

    Replayable result of a :class:`~torch.cuda.breakable_graph` capture. Like
    :class:`torch.cuda.CUDAGraph`, holds at most one capture; call :meth:`reset`
    before capturing again.

    .. warning::
        This API is in prototype and may change in future releases.
    """

    def __init__(self) -> None:
        self._segments: list[torch.cuda.CUDAGraph | _EagerSegment] = []
        self._pool: _GraphPool | None = None
        self._device: int | None = None
        self._captured = False
        self._capturing = False

    def pool(self) -> _POOL_HANDLE:
        r"""Return the capture's memory pool, e.g. to pass as ``pool=``.

        Requires a successful capture that was not reset.
        """
        if not self._captured:
            raise RuntimeError(
                "Called BreakableCUDAGraph.pool() without a preceding successful "
                "capture."
            )
        pool_id = torch.cuda.graphs._get_pool_id(self._pool)
        if pool_id is None:
            raise AssertionError("expected the captured sequence to have a pool")
        return pool_id

    def pools(self) -> list[_POOL_HANDLE]:
        r"""Return all memory pools retained by the captured segments.

        Requires a successful capture that was not reset.
        """
        if not self._captured:
            raise RuntimeError(
                "Called BreakableCUDAGraph.pools() without a preceding successful "
                "capture."
            )
        pools: dict[_POOL_HANDLE, None] = {}
        for segment in self._segments:
            if isinstance(segment, torch.cuda.CUDAGraph):
                pools.update(dict.fromkeys(segment.pools()))
        return list(pools)

    def replay(self) -> None:
        r"""Replay the captured sequence.

        Requires a successful capture that was not reset.
        """
        if not self._captured:
            raise RuntimeError(
                "Called BreakableCUDAGraph.replay() without a preceding successful "
                "capture."
            )
        # Like CUDAGraph.replay, check liveness before launching anything.
        # Each segment checks again, for inputs freed by earlier eager steps.
        for segment in self._segments:
            if (
                isinstance(segment, torch.cuda.CUDAGraph)
                and segment._tracker is not None
            ):
                segment._tracker.check_alive(segment.pools())
        # Graph segments replay on the capture device; run eager ones there too.
        with torch.cuda.device(self._device):
            for segment in self._segments:
                segment.replay()

    def reset(self) -> None:
        r"""Release the captured sequence, also after a failed capture."""
        if self._capturing:
            raise RuntimeError("Called BreakableCUDAGraph.reset() during capture.")
        for segment in self._segments:
            segment.reset()
        self._segments.clear()
        self._pool = None
        self._device = None
        self._captured = False


class breakable_graph:
    r"""breakable_graph(cuda_graph, /, *, pool=None, stream=None, capture_error_mode="global", enable_annotations=False, annotation_config=None, check_input_liveness=False)

    Like :class:`torch.cuda.graph`, but calls to :func:`no_graph` functions split
    the capture into graph segments with eager steps between them.

    Capture only records: neither segments nor eager functions run until
    :meth:`BreakableCUDAGraph.replay`. Without breaks, this is equivalent to
    :class:`torch.cuda.graph`. The capture stream stays current throughout.

    * Join side streams back into the capture stream before each break and
      before exit, e.g. ``torch.cuda.current_stream().wait_stream(side)``. No
      host synchronization is needed.
    * Call :func:`no_graph` functions on the capture stream.
    * Call breaks from the thread that entered the capture; for backward
      through breaks, use ``torch.autograd.set_multithreading_enabled(False)``.
    * Captures cannot be nested or overlap across threads.
    * Capturing again, also after a failure past the first break, requires
      :meth:`BreakableCUDAGraph.reset`. A break rejected before its segment
      ends, e.g. for its arguments, leaves the capture valid. A failure while
      switching segments or in ``on_capture`` fails the capture: if its
      exception is caught inside the context, the rest of the body runs
      eagerly, later breaks raise, and exit raises.

    ``TORCH_LOGS="breakable_cuda_graphs"`` logs capture steps and names unjoined
    streams forked from the capture stream in errors. It enables GPU tracing, which slows CUDA event and
    allocator calls for the rest of the process.

    Args:
        cuda_graph: Graph that receives the captured sequence.
        pool (optional): Memory pool for all segments, as in
            :class:`torch.cuda.graph`, e.g. ``other.pool()``. Defaults to a new
            pool.
        stream (optional): Capture stream, as in :class:`torch.cuda.graph`.
        capture_error_mode, enable_annotations, annotation_config, check_input_liveness (optional):
            As in :class:`torch.cuda.graph`, applied to each segment.
            With ``enable_annotations``, annotation scopes must not span
            breaks; with ``check_input_liveness``, dispatch modes entered
            inside the capture must not span breaks.

    Examples::
        >>> # xdoctest: +REQUIRES(env:TORCH_DOCTEST_CUDA)
        >>> @torch.cuda.no_graph
        ... def copy_to_buffer(dst: torch.Tensor, src: torch.Tensor) -> None:
        ...     dst.copy_(src)
        ...
        >>> graph = torch.cuda.BreakableCUDAGraph()
        >>> static_input = torch.ones(5, device="cuda")
        >>> static_output = torch.empty_like(static_input)
        >>> s = torch.cuda.Stream()
        >>> s.wait_stream(torch.cuda.current_stream())
        >>> with torch.cuda.stream(s):
        ...     copy_to_buffer(static_output, static_input)
        >>> torch.cuda.current_stream().wait_stream(s)
        >>> with torch.cuda.breakable_graph(graph):
        ...     static_input.mul_(2)
        ...     copy_to_buffer(static_output, static_input)
        ...     static_output.add_(1)
        >>> graph.replay()

    .. warning::
        This API is in prototype and may change in future releases.
    """

    def __init__(
        self,
        cuda_graph: BreakableCUDAGraph,
        /,
        *,
        pool: _GraphPool | None = None,
        stream: torch.Stream | None = None,
        capture_error_mode: str = "global",
        enable_annotations: bool = False,
        annotation_config: dict[str, Any] | None = None,
        check_input_liveness: bool = False,
    ) -> None:
        if not isinstance(cuda_graph, BreakableCUDAGraph):
            raise TypeError(
                "breakable_graph needs a BreakableCUDAGraph, got "
                f"{type(cuda_graph).__name__}."
            )
        self._cuda_graph = cuda_graph
        self._graph_kwargs: dict[str, Any] = {
            "capture_error_mode": capture_error_mode,
            "enable_annotations": enable_annotations,
            "annotation_config": annotation_config,
            "check_input_liveness": check_input_liveness,
        }
        self._pool = pool
        self._stream = stream
        self._owner_thread: int | None = None
        self._capture_pool: _GraphPool | None = None
        self._capture_stream: torch.cuda.Stream | None = None
        self._capture_stream_id: int | None = None
        self._stream_ctx: torch.cuda.StreamContext | None = None
        self._graph_ctx: torch.cuda.graph | None = None
        self._current_graph: torch.cuda.CUDAGraph | None = None
        self._failure: BaseException | None = None
        self._token: contextvars.Token[breakable_graph | None] | None = None
        self._debug_log: logging.Logger | None = None
        self._forked_stream_ids: set[int] = set()
        self._event_stream_ids: dict[int, set[int]] = {}
        self._joined_into: dict[int, set[int]] = {}
        self._liveness_outputs: set[int] = set()
        self._had_break = False

    def _is_capturing_stream_id(self, stream_id: int) -> bool:
        return stream_id == self._capture_stream_id

    def _insert_eager(
        self, fn: Callable[..., Any], leaves: list[Any], spec: TreeSpec
    ) -> None:
        if self._graph_ctx is not None:
            raise AssertionError("cannot insert eager work during a graph segment")
        self._cuda_graph._segments.append(_EagerSegment(fn, leaves, spec))

    def _begin_segment(self) -> None:
        g = torch.cuda.CUDAGraph()
        graph_cls = _SegmentGraph if self._had_break else torch.cuda.graph
        graph_ctx = graph_cls(
            g,
            pool=self._capture_pool,
            stream=self._capture_stream,
            **self._graph_kwargs,
        )
        try:
            graph_ctx.__enter__()
        except BaseException:
            g._release_python_resources()
            raise
        if g._tracker is not None:
            # With check_input_liveness, tensors from earlier segments are
            # internal to the capture, not inputs of this segment.
            g._tracker._internal_outputs.update(self._liveness_outputs)
        self._graph_ctx = graph_ctx
        self._current_graph = g

    def _end_segment(self) -> None:
        graph_ctx, g = self._graph_ctx, self._current_graph
        self._graph_ctx = None
        self._current_graph = None
        try:
            if graph_ctx is None or g is None:
                raise AssertionError("expected an active CUDA graph segment")
            self._exit_graph_ctx(graph_ctx, g, None, None, None)
            # The capture ended, so every fork was joined.
            self._forked_stream_ids.clear()
            if g._tracker is not None:
                self._liveness_outputs.update(g._tracker._internal_outputs)
            # The pool actually used: cudaMallocAsync ignores user-created pools.
            self._capture_pool = g.pool()
        except torch.AcceleratorError as e:
            if getattr(e, "error_code", None) != _STREAM_CAPTURE_UNJOINED_ERROR:
                raise
            # A note keeps the error's type and code, as with torch.cuda.graph.
            msg = (
                "A side stream was not joined back to the capture stream before "
                "a break or the end of breakable_graph."
            )
            if self._debug_log is not None and self._forked_stream_ids:
                msg += (
                    f" Unjoined side-stream id(s): {sorted(self._forked_stream_ids)}."
                )
            e.add_note(msg)
            raise
        finally:
            self._event_stream_ids.clear()
            self._joined_into.clear()
        # Only successfully captured segments join the sequence.
        self._cuda_graph._segments.append(g)

    def _exit_graph_ctx(
        self,
        graph_ctx: torch.cuda.graph,
        g: torch.cuda.CUDAGraph,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        # Segments next to a break may be empty. Without breaks, warn like
        # torch.cuda.graph. Swapping the process-wide filters is not
        # thread-safe; accepted until CUDAGraph can skip this warning.
        with warnings.catch_warnings() if self._had_break else contextlib.nullcontext():
            if self._had_break:
                warnings.filterwarnings(
                    "ignore", "The CUDA Graph is empty", UserWarning
                )
            try:
                graph_ctx.__exit__(exc_type, exc_val, exc_tb)
            except BaseException:
                # A failed capture end leaves the liveness tracker pushed, and
                # reset() cannot reach a segment that never joined the graph.
                g._release_python_resources()
                raise

    def _default_capture_stream(self) -> torch.cuda.Stream:
        # Same stream torch.cuda.graph uses when none is given.
        if torch.cuda.graph.default_capture_stream is None:
            torch.cuda.graph.default_capture_stream = torch.cuda.Stream()
        return torch.cuda.graph.default_capture_stream

    def __enter__(self) -> None:
        if _active_ctx() is not None:
            raise RuntimeError("nested breakable_graph captures are not supported")
        if self._cuda_graph._captured or self._cuda_graph._segments:
            raise RuntimeError(
                "BreakableCUDAGraph already owns a captured sequence; call reset() "
                "first."
            )
        with _active_captures_lock:
            if _active_captures:
                raise RuntimeError(
                    "another breakable_graph capture is in progress; captures "
                    "cannot overlap"
                )
            _active_captures.add(self)
        self._cuda_graph._capturing = True
        # __exit__ does not run if __enter__ raises; undo setup here.
        stream_ctx = None
        try:
            capture_stream = (
                self._stream
                if self._stream is not None
                else self._default_capture_stream()
            )
            if capture_stream.device.type != "cuda":
                raise ValueError(
                    f"breakable_graph needs a CUDA stream, got {capture_stream}."
                )
            if not isinstance(capture_stream, torch.cuda.Stream):
                capture_stream = torch.cuda.Stream(
                    stream_id=capture_stream.stream_id,
                    device_index=capture_stream.device_index,
                    device_type=capture_stream.device_type,
                )
            # Without pool=, the first segment creates the pool.
            self._capture_pool = self._pool
            self._capture_stream = capture_stream
            self._owner_thread = threading.get_ident()
            self._debug_log = _debug_logger()
            if self._debug_log is not None:
                _ensure_gpu_trace()
            ctx = torch.cuda.stream(capture_stream)
            ctx.__enter__()
            stream_ctx = ctx
            self._begin_segment()
            self._capture_stream_id = capture_stream.cuda_stream
        except BaseException:
            if stream_ctx is not None:
                stream_ctx.__exit__(None, None, None)
            self._release_capture_state()
            self._unregister()
            raise
        self._stream_ctx = stream_ctx
        self._token = _current_breakable_graph_ctx.set(self)

    def _unregister(self) -> None:
        self._cuda_graph._capturing = False
        with _active_captures_lock:
            _active_captures.discard(self)

    def _release_capture_state(self) -> None:
        self._graph_ctx = None
        self._current_graph = None
        self._owner_thread = None
        self._capture_pool = None
        self._capture_stream = None
        self._failure = None
        self._event_stream_ids.clear()
        self._joined_into.clear()
        self._forked_stream_ids.clear()
        self._liveness_outputs = set()
        self._had_break = False
        self._debug_log = None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        try:
            graph_ctx, g = self._graph_ctx, self._current_graph
            if exc_type is not None or self._failure is not None:
                # Close best-effort; never mask an unwinding exception with an
                # Exception from cleanup. A note, unlike a warning, cannot be
                # turned into an exception by the warnings filter.
                if graph_ctx is not None and g is not None:
                    try:
                        self._exit_graph_ctx(graph_ctx, g, exc_type, exc_val, exc_tb)
                    except Exception as e:
                        if exc_val is None:
                            raise
                        exc_val.add_note(f"breakable_graph cleanup also failed: {e!r}")
                if exc_type is None:
                    raise RuntimeError(
                        "breakable_graph capture failed; an exception was caught "
                        "inside the capture context."
                    ) from self._failure
            elif graph_ctx is not None:
                self._end_segment()
                self._cuda_graph._pool = self._capture_pool
                # The capture stream's context made its device current.
                self._cuda_graph._device = torch.cuda.current_device()
                self._cuda_graph._captured = True
                if self._debug_log is not None:
                    self._debug_log.debug(
                        "captured %d segments", len(self._cuda_graph._segments)
                    )
        finally:
            try:
                stream_ctx, self._stream_ctx = self._stream_ctx, None
                if stream_ctx is not None:
                    stream_ctx.__exit__(exc_type, exc_val, exc_tb)
            finally:
                self._unregister()
                self._capture_stream_id = None
                self._release_capture_state()
                if self._token is not None:
                    _current_breakable_graph_ctx.reset(self._token)
                    self._token = None
