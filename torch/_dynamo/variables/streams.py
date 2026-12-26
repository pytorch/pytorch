import collections
import functools
import logging
from collections.abc import Callable
from typing import Any, Optional

import torch
from torch._dynamo.variables.dicts import ConstDictVariable
from torch._dynamo.variables.lists import TupleVariable
from torch.fx import has_side_effect, Proxy

from .. import graph_break_hints
from ..bytecode_transformation import create_call_function
from ..exc import TYPE_CHECKING, unimplemented
from ..graph_bytecode_inputs import (
    CURRENT_STREAM_INDEX,
    get_external_object_by_index,
    mark_current_stream_used,
    register_current_stream,
    register_graph_created_object,
)
from ..source import CurrentStreamSource
from .base import GetSet, Method, readonly_setter, VariableTracker
from .constant import ConstantVariable
from .ctx_manager import FxTracebackAnnotateVariable
from .lazy import LazyVariableTracker


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

    from ..codegen import PyCodegen
    from .tensor import CurrentDeviceVariable

from torch._library.custom_ops import custom_op


log = logging.getLogger(__name__)

Tensor = torch.Tensor


def device_stream_context_type(device_type: str) -> type | None:
    """Derive ``torch.<device type>.StreamContext``, or None if it has none.

    Fallback used when an interface leaves its ``StreamContext`` slot at the
    base sentinel. Keyed by the same device type the handler resolves, so both
    lookups agree.
    """
    try:
        device_module = torch.get_device_module(device_type)
    except (RuntimeError, ValueError):
        # torch.device() rejects unregistered type strings, and a registered
        # ``torch.<device_type>`` may still be missing; fall back to the plain
        # attribute lookup the tests use for stubbed device modules.
        device_module = getattr(torch, device_type, None)
    if device_module is None:
        return None
    ctx = getattr(device_module, "StreamContext", None)
    return ctx if isinstance(ctx, type) else None


def interface_stream_context_type(
    device_interface: type, device_type: str
) -> type | None:
    """The StreamContext class ``device_interface`` owns, slot first.

    The slot wins; an unfilled slot falls back to the device module's class.
    ``device_type`` may carry a per-index suffix ("npu:0"); it is stripped.
    """
    from ..device_interface import DeviceInterface

    slot = device_interface.StreamContext
    if slot is not DeviceInterface.StreamContext:
        return slot
    return device_stream_context_type(device_type.split(":")[0])


@functools.cache
def _stream_context_types(
    registry: tuple[tuple[str, type], ...],
) -> dict[type, str]:
    """type -> device type for every stream-capable registered device.

    VariableBuilder consults this for every value it wraps, so it is cached;
    keying on the registry snapshot makes the cache self-invalidating when a
    backend (or a test) registers or replaces an interface.

    A backend may register one interface under several keys (torch_npu uses
    "npu" plus "npu:<i>"), so duplicates resolve to the plain device type.
    torch.cpu also exposes a StreamContext, but no interface registers a
    ``stream()`` for it, so it is excluded: nothing enters a CPU stream context
    in Dynamo, and treating one as a traced stream context would change
    behaviour for no benefit.
    """
    from ..device_interface import DeviceInterface

    result: dict[type, str] = {}
    for device, interface in registry:
        if interface.stream is DeviceInterface.stream:
            continue
        ctx = interface_stream_context_type(interface, device)
        if ctx is not None:
            # First key wins; per-index duplicate keys resolve to the base type.
            result.setdefault(ctx, device.split(":")[0])
    return result


def stream_context_device_type(value: Any) -> str | None:
    """The registered device type whose StreamContext class ``value`` is, if any.

    Used by the VariableBuilder path to recognise a stream context coming in as
    a global/closure value without hardcoding CUDA.
    """
    from ..device_interface import get_registered_device_interfaces

    registry = tuple(get_registered_device_interfaces())
    types_to_device = _stream_context_types(registry)
    # Fast path: an exact type match needs no isinstance walk, keeping the
    # common "not a stream context" case to a single hash lookup.
    exact = types_to_device.get(type(value))
    if exact is not None:
        return exact
    for ctx, device in types_to_device.items():
        if isinstance(value, ctx):
            return device
    return None


@functools.cache
def _log_missing_stream_context(device_type: str) -> None:
    # Debug level, emitted once per device type: the default log level is
    # WARNING, so this stays out of end users' stderr and surfaces only under
    # TORCH_LOGS=dynamo. The actionable audience is backend authors.
    log.debug(
        "StreamContextVariable: device %r exposes no StreamContext class; "
        "isinstance/type() on the context is traced against "
        "torch.cuda.StreamContext, which differs from eager. A backend fixes "
        "this by making torch.%s.StreamContext the class its stream() returns.",
        device_type,
        device_type,
    )


def new_event(*args: Any, **kwargs: Any) -> int:
    event = torch.Event(*args, **kwargs)
    return register_graph_created_object(
        event,
        EventVariable.make_construct_in_graph_event_fn(
            TupleVariable([]), ConstDictVariable({})
        ),
    )


def new_stream(*args: tuple[Any], **kwargs: Any) -> int:
    stream = torch.Stream(*args, **kwargs)  # type: ignore[no-matching-overload,call-overload]
    return register_graph_created_object(
        stream,
        StreamVariable.make_construct_in_graph_stream_fn(
            TupleVariable([]), ConstDictVariable({})
        ),
    )


def _codegen_current_stream(device: torch.device, cg: "PyCodegen") -> None:
    cg.add_push_null(
        lambda: cg.load_import_from(
            torch._dynamo.graph_bytecode_inputs.__name__,  # type: ignore[implicit-imports]
            "stash_graph_created_object",
        )
    )
    cg(CurrentStreamSource(device))
    cg.extend_output(create_call_function(1, False))


def get_current_stream(device: torch.device) -> int:
    stream = torch.accelerator.current_stream(device)
    return register_graph_created_object(
        stream, lambda _, cg: _codegen_current_stream(device, cg)
    )


def _get_stream_by_index(index: int) -> torch.Stream:
    stream = get_external_object_by_index(index)
    if not isinstance(stream, torch.Stream):
        raise AssertionError(
            f"Fork/join stream expected a stream object at index {index}"
        )
    return stream


def _get_event_by_index(index: int) -> torch.Event:
    event = get_external_object_by_index(index)
    if not isinstance(event, torch.Event):
        raise AssertionError(
            f"Record/wait event expected an event object at index {index}"
        )
    return event


@custom_op("streams::fork", mutates_args=())
def fork_stream(
    from_index: int,  # kept to make stream transitions clearer
    to_index: int,
) -> None:
    torch.accelerator.set_stream(_get_stream_by_index(to_index))


@fork_stream.register_fake
def _(
    from_index: int,  # kept to make stream transitions clearer
    to_index: int,
) -> None:
    pass


has_side_effect(torch.ops.streams.fork.default)


@custom_op("streams::join", mutates_args=())
def join_stream(from_index: int, to_index: int) -> None:
    torch.accelerator.set_stream(_get_stream_by_index(to_index))


@join_stream.register_fake
def _(
    from_index: int,
    to_index: int,
) -> None:
    pass


has_side_effect(torch.ops.streams.join.default)


@custom_op("streams::record_event", mutates_args=())
def record_event(event_index: int, stream_index: int) -> None:
    event = _get_event_by_index(event_index)
    stream = _get_stream_by_index(stream_index)
    event.record(stream)


@record_event.register_fake
def _(
    event_index: int,
    stream_index: int,
) -> None:
    pass


has_side_effect(torch.ops.streams.record_event.default)


@custom_op("streams::wait_event", mutates_args=())
def wait_event(event_index: int, stream_index: int) -> None:
    event = _get_event_by_index(event_index)
    stream = _get_stream_by_index(stream_index)
    event.wait(stream)


@wait_event.register_fake
def _(
    event_index: int,
    stream_index: int,
) -> None:
    pass


has_side_effect(torch.ops.streams.wait_event.default)


@custom_op("streams::synchronize_event", mutates_args=())
def synchronize_event(event_index: int) -> None:
    event = _get_event_by_index(event_index)
    event.synchronize()


@synchronize_event.register_fake
def _(event_index: int) -> None:
    pass


has_side_effect(torch.ops.streams.synchronize_event.default)


@custom_op("streams::synchronize_device", mutates_args=())
def synchronize_device(device_type: str, device_index: int | None) -> None:
    device = (
        torch.device(device_type)
        if device_index is None
        else torch.device(device_type, device_index)
    )
    torch.accelerator.synchronize(device)


@synchronize_device.register_fake
def _(device_type: str, device_index: int | None) -> None:
    pass


has_side_effect(torch.ops.streams.synchronize_device.default)


@custom_op("streams::synchronize_stream", mutates_args=())
def synchronize_stream(stream_index: int) -> None:
    stream = _get_stream_by_index(stream_index)
    stream.synchronize()


@synchronize_stream.register_fake
def _(stream_index: int) -> None:
    pass


has_side_effect(torch.ops.streams.synchronize_stream.default)


@custom_op("streams::wait_stream", mutates_args=())
def wait_stream(waiting_stream_index: int, waited_on_stream_index: int) -> None:
    waiting = _get_stream_by_index(waiting_stream_index)
    waited_on = _get_stream_by_index(waited_on_stream_index)
    waiting.wait_stream(waited_on)


@wait_stream.register_fake
def _(
    event_index: int,
    stream_index: int,
) -> None:
    pass


has_side_effect(torch.ops.streams.wait_stream.default)


@custom_op("streams::sync_dealloc", mutates_args=())
def sync_dealloc(
    wait_event_index: int, src_stream_index: int, to_dealloc: torch.Tensor
) -> None:
    """An op which waits on an event and moves the last usage of to_dealloc
    after the wait, so that after the sync occurs, the deallocation or
    subsequent reuse of the tensor's memory will be guaranteed to happen
    after a side stream is finished using it.
    See https://docs.pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html#torch.Tensor.record_stream
    for more details"""
    torch.ops.streams.wait_event.default(wait_event_index, src_stream_index)


@sync_dealloc.register_fake
def _(
    wait_event_index: int,
    src_stream_index: int,
    to_dealloc: torch.Tensor,
) -> None:
    pass


has_side_effect(torch.ops.streams.sync_dealloc.default)


@custom_op("streams::record_stream", mutates_args=())
def record_stream(tensor: torch.Tensor, stream_index: int) -> None:
    tensor.record_stream(_get_stream_by_index(stream_index))


@record_stream.register_fake
def _(
    tensor: torch.Tensor,
    stream_index: int,
) -> None:
    pass


has_side_effect(torch.ops.streams.record_stream.default)


class SymbolicStreamState:
    """Track the currently entered stream if any"""

    def __init__(self) -> None:
        from ..source import CurrentStreamSource

        cur_stack: list[StreamVariable] = []
        self.current_stream_source: CurrentStreamSource | None = None
        self._query_counter: int = 0
        if torch.accelerator.is_available():
            from torch.fx.experimental.proxy_tensor import _coor_device_index_is_current

            stream = torch.accelerator.current_stream()
            device = stream.device
            if _coor_device_index_is_current(device):
                # Reconstruct the stream relative to each rank's current device.
                device = torch.device(device.type)
            source = CurrentStreamSource(device)
            self.current_stream_source = source
            # Register the current stream so it gets index 0 (each OutputGraph
            # starts with an empty registry).  The inductor wrapper updates this
            # entry at runtime so cudagraph capture uses the capture stream
            # instead of this stale trace-time stream.
            register_current_stream(stream, source)
            stream_var = LazyVariableTracker.create(stream, source=source)
            # Set user_object_index as an instance attribute so accessing it
            # does NOT trigger LazyVariableTracker realization.
            stream_var.user_object_index = CURRENT_STREAM_INDEX  # type: ignore[union-attr]
            cur_stack = [stream_var]  # type: ignore[list-item]

        self.cur_stream_stack: collections.deque[StreamVariable] = collections.deque(
            cur_stack
        )

    def enter_stream(self, stream: "StreamVariable") -> None:
        self.cur_stream_stack.append(stream)

    def exit_stream(self) -> None:
        self.cur_stream_stack.pop()

    def cur_stream(
        self,
        device: torch.device | None = None,
        *,
        tx: "InstructionTranslatorBase",
    ) -> "StreamVariable":
        if device is not None:
            if device.index is None:
                # An indexless device means the tracked device's current stream.
                mark_current_stream_used()
                return self.cur_stream_stack[-1]
            # Peek so the lazy seed is not realized.
            for stream in reversed(self.cur_stream_stack):
                if isinstance(stream, LazyVariableTracker) and not stream.is_realized():
                    value = stream.peek_value()
                else:
                    value = stream.value
                if value.device == device:
                    mark_current_stream_used()
                    return stream
            from torch.fx.experimental.proxy_tensor import _coor_enabled

            if _coor_enabled():
                # As with explicit-index Stream constructors, the index
                # names a GPU that is wrong on every other rank.
                from ..exc import CompileOnOneRankUnsupported

                raise CompileOnOneRankUnsupported(
                    "current_stream with an explicit device index under "
                    "compile_on_one_rank: the index names a specific GPU, "
                    "but the compiled artifact runs on every rank."
                )
            from .builder import VariableBuilder

            # Eager returns a fresh stream object per query.
            source = CurrentStreamSource(device, query_id=self._query_counter)
            self._query_counter += 1
            stream = VariableBuilder(tx, source)(
                torch.accelerator.current_stream(device)
            )
            return stream  # pyrefly: ignore[bad-return]
        mark_current_stream_used()
        return self.cur_stream_stack[-1]

    def tracked_device_type(self) -> str | None:
        """Device type of the tracked current stream, or None if no stream is
        tracked.  Peeks the value so LazyVariableTrackers on the stack are not
        realized (same pattern as cur_stream_id)."""
        if not self.cur_stream_stack:
            return None
        stream = self.cur_stream_stack[-1]
        if isinstance(stream, LazyVariableTracker) and not stream.is_realized():
            return stream.peek_value().device.type
        return stream.value.device.type

    def in_stream_context(self) -> bool:
        return len(self.cur_stream_stack) > 0

    def cur_stream_id(self) -> int:
        """Get a Python object id for the current stream without realizing lazy variables."""
        stream = self.cur_stream_stack[-1]
        if isinstance(stream, LazyVariableTracker) and not stream.is_realized():
            return id(stream.peek_value())
        return id(stream.value)


class StreamContextVariable(FxTracebackAnnotateVariable):
    """Represents a device StreamContext (e.g. torch.cuda.StreamContext)."""

    # Re-entering only the stream annotation would not restore the stream.
    _reenter_after_graph_break = False

    @staticmethod
    # pyrefly: ignore [bad-override]
    def create(
        tx: "InstructionTranslatorBase",
        stream_to_enter: "StreamVariable",
        **kwargs: Any,
    ) -> "StreamContextVariable":
        return StreamContextVariable(
            stream_to_enter,
            **kwargs,
        )

    def __init__(
        self,
        stream: Optional["StreamVariable"],
        stream_context_type: type | None = None,
        **kwargs: Any,
    ) -> None:
        self.stream = stream
        self.stream_context_type = stream_context_type
        super().__init__(
            annotation={"stream": self.get_stream().user_object_index},
            initial_values=None,
            **kwargs,
        )

    def enter(
        self, tx: "InstructionTranslatorBase", *args: VariableTracker
    ) -> VariableTracker:
        # to stream, from stream is the order of the arguments
        # we are entering the target, and leaving the initial stream
        tx.symbolic_stream_state.enter_stream(self.get_stream())
        return super().enter(tx)

    def exit(
        self, tx: "InstructionTranslatorBase", *args: VariableTracker
    ) -> VariableTracker:
        # to stream, from stream is the order of the arguments
        # we are leaving the target, and entering the initial stream
        tx.symbolic_stream_state.exit_stream()
        return super().exit(tx, *args)

    def python_type(self) -> type:
        if self.stream_context_type is not None:
            return self.stream_context_type
        # No type was threaded through: consult the stream's own interface,
        # the same key the stream handler uses, so a filled slot still wins.
        from ..device_interface import get_interface_for_device

        device_type = self.get_stream().device.type
        try:
            interface = get_interface_for_device(device_type)
        except (NotImplementedError, RuntimeError):
            interface = None
        ctx = (
            interface_stream_context_type(interface, device_type)
            if interface is not None
            else device_stream_context_type(device_type)
        )
        if ctx is not None:
            return ctx
        _log_missing_stream_context(device_type)
        return torch.cuda.StreamContext

    def supports_graph_breaks(self) -> bool:
        return True

    def get_stream(self) -> "StreamVariable":
        if not self.stream:
            raise AssertionError("Stream context should have a separate stream")
        return self.stream


class StreamVariable(StreamContextVariable):
    """Represents the device-agnostic torch.Stream class"""

    _cpython_type: type = torch.Stream  # pyrefly: ignore [bad-override]
    # Subclasses set this to the device-specific handle attribute name
    # (e.g. "cuda_stream", "sycl_queue").  None means no special handling.
    _device_handle_attr: str | None = None

    def __init__(
        self,
        proxy: Proxy,
        value: torch.Stream,
        user_object_index: int | None = None,
        current_device: "CurrentDeviceVariable | None" = None,
        **kwargs: Any,
    ) -> None:
        # Index into the user object table
        # used to pass arbitrary objects to the graph
        if proxy is not None and "example_value" in proxy.node.meta:
            if proxy.node.meta["example_value"] != value:
                raise AssertionError(
                    f"proxy example_value {proxy.node.meta['example_value']} != {value}"
                )

        self.proxy = proxy
        self.value = value
        self.device = value.device
        source = kwargs.get("source")
        if (
            current_device is None
            and isinstance(source, CurrentStreamSource)
            and source.device.index is None
        ):
            from .tensor import CurrentDeviceVariable

            current_device = CurrentDeviceVariable.create(
                torch.device(self.device.type)
            )
        self.current_device = current_device

        self.user_object_index = user_object_index
        super().__init__(None, **kwargs)

    def python_type(self) -> type:
        # A current stream's example value is a plain torch.Stream; any other value
        # keeps its own, possibly more derived, type (e.g. a user subclass).
        value_type = type(self.value)
        if issubclass(value_type, self._cpython_type):
            return value_type
        return self._cpython_type

    def _stream_device_get(
        self, tx: "InstructionTranslatorBase"
    ) -> "VariableTracker | None":
        return self.current_device

    def _stream_device_index_get(
        self, tx: "InstructionTranslatorBase"
    ) -> "VariableTracker | None":
        if self.current_device is None:
            return None
        return self.current_device.tp_getattro_impl(tx, "index")

    def _is_current_stream(self) -> bool:
        return (
            isinstance(self.source, CurrentStreamSource)
            and self.source.device.index is None
        )

    tp_getset = {
        "device": GetSet(_stream_device_get, readonly_setter),
        "device_index": GetSet(_stream_device_index_get, readonly_setter),
    }

    def _stream_device_handle_get(
        self: "StreamVariable", tx: "InstructionTranslatorBase"
    ) -> "VariableTracker | None":
        from ..guards import GuardBuilder, install_guard

        name = self._device_handle_attr
        if name is None:
            raise AssertionError(
                "StreamVariable subclass must define _device_handle_attr"
            )
        if self.source:
            install_guard(self.source.make_guard(GuardBuilder.EQUALS_MATCH))
        if hasattr(self.value, name):
            return ConstantVariable.create(getattr(self.value, name))
        if hasattr(self.value, "native_handle"):
            return ConstantVariable.create(self.value.native_handle)
        return None

    def get_real_python_backed_value(self) -> object:
        return self.value

    def wait_event(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        event_arg = args[0]
        if not isinstance(event_arg, EventVariable):
            raise AssertionError(f"Expected EventVariable, got {type(event_arg)}")
        tx.output.note_stream_waited_on_event(
            self.value, event_arg.value, self.source is not None
        )
        tx.output.create_proxy(
            "call_function",
            torch.ops.streams.wait_event,
            (event_arg.user_object_index, self.user_object_index),
            {},
        )
        return ConstantVariable.create(None)

    def wait_stream(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        other_stream = args[0]
        if not isinstance(other_stream, StreamVariable):
            raise AssertionError(f"Expected StreamVariable, got {type(other_stream)}")
        tx.output.note_stream_waited_on_stream(
            self.value, other_stream.value, self.source is not None
        )
        tx.output.create_proxy(
            "call_function",
            torch.ops.streams.wait_stream,
            (self.user_object_index, other_stream.user_object_index),
            {},
        )
        return ConstantVariable.create(None)

    def synchronize(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        tx.output.create_proxy(
            "call_function",
            torch.ops.streams.synchronize_stream,
            (self.user_object_index,),
            {},
        )
        return ConstantVariable.create(None)

    def query(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from ..utils import proxy_args_kwargs
        from .builder import wrap_fx_proxy_cls

        return wrap_fx_proxy_cls(
            target_cls=ConstantVariable,
            tx=tx,
            proxy=tx.output.create_proxy(
                "call_method", "query", *proxy_args_kwargs([self] + args, kwargs)
            ),
        )

    def record_event(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy

        if args and isinstance(args[0], EventVariable):
            event_var = args[0]
            event = event_var.value
            event_index = event_var.user_object_index
            tx.output.check_event_record_after_input_mutation(
                self.value,
                event_value=event,
                event_has_source=event_var.source is not None,
            )
            tx.output.note_event_recorded_on_stream(
                event, self.value, event_var.source is not None
            )
        else:
            # The real record_event() runs first because we need the
            # event object to exist before we can register it. Safe to run
            # ahead of both checks below: each is passed a literal False for
            # its has-source argument, and that argument is the only thing
            # gating their immediate raises (otherwise they just record the
            # deferred violation and return) -- so neither can raise before
            # record_event() has already run.
            event = self.value.record_event()
            event_index = register_graph_created_object(
                event,
                EventVariable.make_construct_in_graph_event_fn(
                    TupleVariable([]), ConstDictVariable({})
                ),
            )
            tx.output.check_event_record_after_input_mutation(
                self.value, event_value=event, event_has_source=False
            )
            tx.output.note_event_recorded_on_stream(event, self.value, False)
        tx.output.create_proxy(
            "call_function",
            torch.ops.streams.record_event,
            (event_index, self.user_object_index),
            {},
        )
        return wrap_fx_proxy(
            tx=tx,
            proxy=tx.output.create_proxy(
                "call_function",
                get_external_object_by_index,
                (event_index,),
                {},
            ),
        )

    tp_methods = {
        "wait_event": Method(wait_event),
        "wait_stream": Method(wait_stream),
        "synchronize": Method(synchronize),
        "query": Method(query),
        "record_event": Method(record_event),
    }

    def tp_richcompare_impl(self, tx, other, op):
        from ..guards import GuardBuilder, install_guard
        from ..utils import cmp_name_to_op_mapping
        from .constant import ConstantVariable

        if op not in ("__eq__", "__ne__"):
            # THPStream_richcompare only implements == and !=.
            return ConstantVariable.create(NotImplemented)
        if not isinstance(other, StreamVariable):
            # Stream's tp_richcompare (THPStream_richcompare) compares
            # stream_id/device and never returns NotImplemented.
            return ConstantVariable.create(op == "__ne__")
        self_is_current = self._is_current_stream()
        other_is_current = other._is_current_stream()
        if self_is_current != other_is_current:
            stream = other if self_is_current else self
            if stream.source:
                install_guard(
                    stream.source.make_guard(GuardBuilder.CURRENT_STREAM_MATCH)
                )
        elif not self_is_current:
            if self.source:
                install_guard(self.source.make_guard(GuardBuilder.EQUALS_MATCH))
            if other.source:
                install_guard(other.source.make_guard(GuardBuilder.EQUALS_MATCH))

        def eager_value(var: StreamVariable, is_current: bool) -> torch.Stream:
            # A current stream is traced as a plain torch.Stream; give it the type
            # its API returns so the comparison dispatches as it does in eager.
            value, cls = var.value, var.python_type()
            if not is_current or type(value) is cls:
                return value
            return cls(
                stream_id=value.stream_id,
                device_index=value.device_index,
                device_type=value.device_type,
            )

        lhs = eager_value(self, self_is_current)
        rhs = eager_value(other, other_is_current)
        return VariableTracker.build(tx, cmp_name_to_op_mapping[op](lhs, rhs))

    def as_proxy(self) -> Proxy:
        return self.proxy

    def module_name(self) -> str:
        return "torch._C"

    def fn_name(self) -> str:
        return "Stream"

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # If we got here, this stream is fully subsumed by the graph - this means it is
        # not an input or global
        if self.source:
            raise AssertionError("Stream should not have a source during reconstruct")
        if self.user_object_index is not None:
            codegen.add_push_null(
                lambda: codegen.load_import_from(
                    torch._dynamo.graph_bytecode_inputs.__name__,
                    "get_external_object_by_index",
                )
            )
            codegen.append_output(codegen.create_load_const(self.user_object_index))
            codegen.extend_output(create_call_function(1, False))
        else:
            # This will support the legacy behavior
            prefix = f"_stream_{self.device}"
            name = codegen.tx.output.install_global_by_id(prefix, self.value)
            codegen.append_output(codegen.create_load_global(name, add=True))

    def get_stream(self) -> "StreamVariable":
        return self

    @staticmethod
    def make_construct_in_graph_stream_fn(
        args: TupleVariable,
        kwargs: ConstDictVariable,
        stream_cls: type[torch.Stream] = torch.Stream,
    ) -> Callable[[int, "PyCodegen"], None]:
        def fn(index: int, codegen: "PyCodegen") -> None:
            codegen.add_push_null(
                lambda: codegen.load_import_from(
                    torch._dynamo.graph_bytecode_inputs.__name__,  # type: ignore[implicit-imports]
                    "stash_graph_created_object",
                )
            )
            codegen.add_push_null(
                lambda: codegen.load_import_from(
                    torch._dynamo.utils.__name__, "build_stream"
                )
            )
            codegen(args)
            codegen(kwargs)
            codegen.append_output(codegen.create_load_const(stream_cls))
            codegen.extend_output(create_call_function(3, False))
            codegen.extend_output(create_call_function(1, False))

        return fn


class CudaStreamVariable(StreamVariable):
    """Represents torch.cuda.Stream, preserving device-specific type and attributes."""

    _cpython_type = torch.cuda.Stream
    _device_handle_attr = "cuda_stream"

    tp_getset = {
        "cuda_stream": GetSet(
            StreamVariable._stream_device_handle_get, readonly_setter
        ),
    }


class XpuStreamVariable(StreamVariable):
    """Represents torch.xpu.Stream, preserving device-specific type and attributes."""

    _cpython_type = torch.xpu.Stream
    _device_handle_attr = "sycl_queue"

    tp_getset = {
        "sycl_queue": GetSet(StreamVariable._stream_device_handle_get, readonly_setter),
    }


_stream_fn_to_variable_cls: dict[object, type[StreamVariable]] = {
    torch.cuda.current_stream: CudaStreamVariable,
    torch.xpu.current_stream: XpuStreamVariable,
}


def _get_stream_variable_cls(stream_fn: object) -> type[StreamVariable] | None:
    return _stream_fn_to_variable_cls.get(stream_fn)


class EventVariable(VariableTracker):
    def __init__(
        self,
        proxy: Proxy,
        value: torch.Event,
        user_object_index: int | None,
        **kwargs: Any,
    ) -> None:
        if proxy is not None and "example_value" in proxy.node.meta:
            if proxy.node.meta["example_value"] != value:
                raise AssertionError(
                    f"proxy example_value {proxy.node.meta['example_value']} != {value}"
                )
        super().__init__(**kwargs)
        self.proxy = proxy
        self.value = value
        self.user_object_index = user_object_index

    def python_type(self) -> type:
        return type(self.value)

    def get_real_python_backed_value(self) -> object:
        return self.value

    def wait(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        stream_arg, stream_index = EventVariable._get_stream_arg(tx, args, kwargs)
        # A no-arg wait() resolves to the ambient current stream, which
        # SymbolicStreamState deliberately keeps as an unrealized
        # LazyVariableTracker; reading .value would realize it and install a
        # guard.  Only the object identity is needed here, and peek_value()
        # returns the same object -- same trick as cur_stream_id().
        if isinstance(stream_arg, LazyVariableTracker) and not stream_arg.is_realized():
            stream_value = stream_arg.peek_value()
        else:
            stream_value = stream_arg.value
        tx.output.note_stream_waited_on_event(
            stream_value, self.value, stream_arg.source is not None
        )
        tx.output.create_proxy(
            "call_function",
            torch.ops.streams.wait_event,
            (
                self.user_object_index,
                stream_index,
            ),
            {},
        )
        return ConstantVariable.create(None)

    def record(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        stream_arg, stream_index = EventVariable._get_stream_arg(tx, args, kwargs)
        tx.output.check_event_record_after_input_mutation(
            stream_arg.value,
            event_value=self.value,
            event_has_source=self.source is not None,
        )
        tx.output.note_event_recorded_on_stream(
            self.value, stream_arg.value, self.source is not None
        )
        tx.output.create_proxy(
            "call_function",
            torch.ops.streams.record_event,
            (
                self.user_object_index,
                stream_index,
            ),
            {},
        )
        return ConstantVariable.create(None)

    def synchronize(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        tx.output.create_proxy(
            "call_function",
            torch.ops.streams.synchronize_event,
            (self.user_object_index,),
            {},
        )
        return ConstantVariable.create(None)

    def query(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from ..utils import proxy_args_kwargs
        from .builder import wrap_fx_proxy_cls

        return wrap_fx_proxy_cls(
            target_cls=ConstantVariable,
            tx=tx,
            proxy=tx.output.create_proxy(
                "call_method", "query", *proxy_args_kwargs([self] + args, kwargs)
            ),
        )

    tp_methods = {
        "wait": Method(wait),
        "record": Method(record),
        "synchronize": Method(synchronize),
        "query": Method(query),
    }

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Event supports only the tp_methods above; every other name (including
        # dunders) graph-breaks with an event-specific message rather than the
        # generic "Unsupported method call".
        if name in self.tp_methods:
            return super().call_method(tx, name, args, kwargs)
        method_name = (
            f"{type(self.value).__module__}.{type(self.value).__qualname__}.{name}"
        )
        unimplemented(
            gb_type="Unsupported event method",
            context=str(name),
            explanation=f"Dynamo doesn't support tracing the {method_name} method. "
            f"We currently support wait, record, synchronize, and query.",
            hints=[
                *graph_break_hints.SUPPORTABLE,
            ],
        )

    def as_proxy(self) -> Proxy:
        return self.proxy

    @staticmethod
    def _get_stream_arg(
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> tuple["StreamVariable", int]:
        """Returns (stream_variable, stream_index_for_op).

        The ambient current stream is registered at index 0 in the external
        object registry.  The inductor wrapper updates index 0 at runtime so
        that cudagraph capture sees the capture stream, not the stale
        trace-time default stream.
        """
        stream_arg = None
        if args:
            stream_arg = args[0]
        elif kwargs:
            stream_arg = kwargs.get("stream")

        if not stream_arg:
            stream_var = tx.symbolic_stream_state.cur_stream(tx=tx)
            return stream_var, stream_var.user_object_index  # type: ignore[return-value]

        return stream_arg, stream_arg.user_object_index  # type: ignore[return-value]

    @staticmethod
    def make_construct_in_graph_event_fn(
        args: TupleVariable,
        kwargs: ConstDictVariable,
        event_cls: type[torch.Event] = torch.Event,
    ) -> Callable[[int, "PyCodegen"], None]:
        def fn(index: int, codegen: "PyCodegen") -> None:
            codegen.add_push_null(
                lambda: codegen.load_import_from(
                    torch._dynamo.graph_bytecode_inputs.__name__,  # type: ignore[implicit-imports]
                    "stash_graph_created_object",
                )
            )
            codegen.add_push_null(
                lambda: codegen.load_import_from(
                    torch._dynamo.utils.__name__, "build_event"
                )
            )
            codegen(args)
            codegen(kwargs)
            codegen.append_output(codegen.create_load_const(event_cls))
            codegen.extend_output(create_call_function(3, False))
            codegen.extend_output(create_call_function(1, False))

        return fn

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # If we got here, this event is fully subsumed by the graph - this means it is
        # not an input or global
        if self.source:
            raise AssertionError("Event should not have a source during reconstruct")
        if self.user_object_index is not None:
            codegen.add_push_null(
                lambda: codegen.load_import_from(
                    torch._dynamo.graph_bytecode_inputs.__name__,
                    "get_external_object_by_index",
                )
            )
            codegen.append_output(codegen.create_load_const(self.user_object_index))
            codegen.extend_output(create_call_function(1, False))
        else:
            prefix = "_event"
            name = codegen.tx.output.install_global_by_id(prefix, self.value)
            codegen.append_output(codegen.create_load_global(name, add=True))
