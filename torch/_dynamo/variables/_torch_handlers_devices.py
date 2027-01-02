"""
Handlers for the current device, streams, synchronization and what the device
libraries support.
"""

from collections.abc import Callable
from typing import Any, TYPE_CHECKING

import torch
from torch._dynamo.variables.streams import StreamVariable

from .. import graph_break_hints
from ..device_interface import (
    DeviceInterface,
    get_device_type_for_current_stream,
    get_registered_device_interfaces,
)
from ..exc import (
    CompileOnOneRankUnsupported,
    raise_type_error,
    unimplemented,
    Unsupported,
)
from ..guards import GuardBuilder, install_guard
from ..source import AttrSource, CallFunctionNoArgsSource, ImportSource
from . import ConstantVariable, StreamContextVariable
from ._torch_handlers_registry import TorchHandlerRegistry
from .base import VariableTracker
from .torch_function import TorchFunctionModeStackVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

registry = TorchHandlerRegistry()
register = registry.register


def as_python_device(device: VariableTracker, /) -> Any:
    """Preserve CooR's indexless device when unwrapping device arguments."""
    from .tensor import CurrentDeviceVariable

    if isinstance(device, CurrentDeviceVariable):
        return device.value
    return device.as_python_constant()


def handle_device_interface_stream(
    self, tx: "InstructionTranslatorBase", stream: "StreamVariable"
) -> StreamContextVariable:
    return StreamContextVariable.create(tx, stream)


@register(torch.backends.cudnn.is_acceptable)
def handle_cudnn_is_acceptable(
    self, tx: "InstructionTranslatorBase", tensor: Any, *extra: Any
) -> ConstantVariable:
    # is_acceptable(tensor) returns true if
    #   (a) tensor dtype/device are supported by cudnn
    #   (b) cudnn is available
    #   (c) some initialization has completed
    # technically, it depends on some global state from (c) (torch.backends.cudnn.__cudnn_version)
    if extra:
        raise AssertionError("Expect 1 input to cudnn.is_acceptable")
    if not tensor.is_tensor():
        raise AssertionError("Expect input to cudnn.is_acceptable to be a tensor")
    tensor_inp = torch.tensor(0, dtype=tensor.dtype, device=tensor.device)
    return VariableTracker.build(tx, torch.backends.cudnn.is_acceptable(tensor_inp))


@register(torch.get_device_module.__wrapped__)
def handle_get_device_module(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    if len(args) + len(kwargs) > 1 or (kwargs and "device" not in kwargs):
        unimplemented(
            gb_type="improper torch.get_device_module arguments",
            context=f"args={args}, kwargs={kwargs}",
            explanation="torch.get_device_module accepts 1 optional argument `device`",
            hints=[
                *graph_break_hints.USER_ERROR,
            ],
        )
    try:
        if kwargs:
            device = as_python_device(kwargs["device"])
        elif args:
            device = as_python_device(args[0])
        else:
            device = None
        module = torch.get_device_module(device)
    except Exception as e:
        unimplemented(
            gb_type="bad device argument to torch.get_device_module",
            context=f"args={args}, kwargs={kwargs}",
            explanation="Expected valid string/torch.device argument ('cpu', 'cuda', etc.)",
            hints=[*graph_break_hints.USER_ERROR],
            from_exc=e,
        )

    # need to guard only on no-arg get_device_module
    if device is None:
        source = CallFunctionNoArgsSource(self.source)
        install_guard(source.make_guard(GuardBuilder.ID_MATCH))
    # assumes `module` is in the form `torch.xyz`
    torch_source = ImportSource("torch")
    install_guard(torch_source.make_guard(GuardBuilder.ID_MATCH))
    new_source = AttrSource(
        torch_source,
        module.__name__.rsplit(".", maxsplit=1)[-1],
    )
    return VariableTracker.build(tx, module, new_source)


@register(
    torch.accelerator.current_stream,
    torch.cuda.current_stream,
    torch.mtia.current_stream,
    torch.xpu.current_stream,
)
def handle_current_stream(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> StreamVariable:
    from .streams import _get_stream_variable_cls

    if len(args) + len(kwargs) > 1 or (kwargs and "device" not in kwargs):
        unimplemented(
            gb_type="unsupported arguments to torch.accelerator.current_stream",
            context=f"args={args}, kwargs={kwargs}",
            explanation="torch.accelerator.current_stream accepts one optional argument `device`",
            hints=[
                *graph_break_hints.USER_ERROR,
            ],
        )

    # `except Unsupported` passes the mismatch check below through
    # rather than re-wrapping it as a bad-argument break. The check is
    # best-effort: reverse lookup by function identity misses wrapper
    # implementations (None -> skipped rather than false-break).
    try:
        if kwargs:
            arg = as_python_device(kwargs["device"])
        elif args:
            arg = as_python_device(args[0])
        else:
            arg = None
        device = torch.device(arg) if arg is not None else None

        # Fail loudly rather than silently return the tracked stream
        # of a different device. The check compares against the top
        # of the tracked stack only: a cross-device call breaks even
        # when an explicit device argument could still be resolved
        # deeper in the stack (cur_stream searches all entries);
        # erroring on the type mismatch is the chosen, conservative
        # trade-off.
        if isinstance(arg, (str, torch.device)):
            requested_type = torch.device(arg).type
        elif self.value is torch.accelerator.current_stream:
            # torch.accelerator dispatches dynamically; the reverse
            # lookup cannot resolve it.
            acc = torch.accelerator.current_accelerator()
            requested_type = acc.type if acc is not None else None
        else:
            # no-arg call or int device index: the device type of the
            # module whose current_stream was called
            requested_type = get_device_type_for_current_stream(self.value)
            if requested_type is None:
                # A PrivateUse1 backend may expose current_stream as a
                # module-level function on torch.<name> (e.g.
                # torch.openreg.current_stream) that wraps
                # torch.accelerator.current_stream rather than as a
                # DeviceInterface method, so the reverse lookup above
                # misses it. Fall back to the privateuse1 backend name
                # when this function is the backend's registered
                # current_stream.
                from ..trace_rules import _get_privateuse1_backend_fns

                backend_fns = _get_privateuse1_backend_fns()
                if backend_fns.get("current_stream") is self.value:
                    requested_type = torch._C._get_privateuse1_backend_name()
        tracked_type = tx.symbolic_stream_state.tracked_device_type()
        if requested_type and tracked_type and requested_type != tracked_type:
            unimplemented(
                gb_type="current_stream device mismatch",
                context=f"requested={requested_type}, tracking={tracked_type}",
                explanation=(
                    f"Dynamo stream mismatch: Requested '{requested_type}' stream, "
                    f"but SymbolicStreamState is tracking '{tracked_type}'. "
                    "Dynamo only tracks streams of the default accelerator "
                    "(plus stream contexts entered during tracing). "
                    "Please ensure you are using the default accelerator."
                ),
                hints=[*graph_break_hints.SUPPORTABLE],
            )

        stream_var = tx.symbolic_stream_state.cur_stream(device, tx=tx)
        stream_variable_cls = _get_stream_variable_cls(self.value)
        if stream_variable_cls is not None and not isinstance(
            stream_var, stream_variable_cls
        ):
            stream_var = stream_variable_cls(
                stream_var.proxy,
                stream_var.value,
                stream_var.user_object_index,
                current_device=stream_var.current_device,
                source=stream_var.source,
            )
        return stream_var
    except (CompileOnOneRankUnsupported, Unsupported):
        raise
    except Exception as e:
        unimplemented(
            gb_type="bad device argument to torch.accelerator.current_stream",
            context=f"args={args}, kwargs={kwargs}",
            explanation="Expected valid string/torch.device argument ('cpu', 'cuda', etc.)",
            hints=[*graph_break_hints.USER_ERROR],
            from_exc=e,
        )


_synchronize_fn_to_device_type = {
    torch.cuda.synchronize: "cuda",
    torch.mtia.synchronize: "mtia",
    torch.xpu.synchronize: "xpu",
    torch.mps.synchronize: "mps",
    torch.cpu.synchronize: "cpu",
}


@register(
    torch.accelerator.synchronize,
    torch.cuda.synchronize,
    torch.mtia.synchronize,
    torch.xpu.synchronize,
    torch.mps.synchronize,
    torch.cpu.synchronize,
)
def handle_synchronize(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    device_arg = None
    if kwargs and "device" in kwargs:
        device_arg = as_python_device(kwargs["device"])
    elif args:
        device_arg = as_python_device(args[0])
    # An explicit None means "current device", same as no argument.
    device = None if device_arg is None else torch.device(device_arg)

    if device is None:
        device_type = _synchronize_fn_to_device_type.get(self.value)
        if device_type is None:
            # torch.accelerator.synchronize with no args
            accelerator = torch.accelerator.current_accelerator()
            if accelerator is None:
                raise AssertionError(
                    "No accelerator available for torch.accelerator.synchronize"
                )
            device_type = accelerator.type
        device = torch.device(device_type)

    # CPU synchronize is a no-op, skip emitting the op
    if device.type == "cpu":
        return ConstantVariable.create(None)

    device_index = device.index
    if device_index is None:
        from torch.fx.experimental.proxy_tensor import _coor_enabled

        # Under compile-on-one-rank the index must stay None so the runtime
        # resolves it per rank and one artifact serves them all.
        if not _coor_enabled():
            # Everywhere else it has to be resolved here, at trace time, and
            # guarded. Inductor wraps the call in
            # `with torch.cuda._DeviceGuard(<graph device>):`, so an index
            # deferred to run time would resolve against the graph's device
            # rather than the caller's -- synchronizing whichever device the
            # graph happens to be laid out for.
            torch_source = ImportSource("torch")
            install_guard(torch_source.make_guard(GuardBuilder.ID_MATCH))
            current_device_source = CallFunctionNoArgsSource(
                AttrSource(
                    AttrSource(torch_source, "accelerator"),
                    "current_device_index",
                )
            )
            install_guard(current_device_source.make_guard(GuardBuilder.EQUALS_MATCH))
            try:
                device_index = torch.accelerator.current_device_index()
            except RuntimeError as e:
                # No visible accelerator. Break rather than surface this as
                # an InternalTorchDynamoError telling the user to file a bug;
                # running the call eagerly reproduces the same error eager
                # would have raised.
                unimplemented(
                    gb_type="synchronize with no accelerator available",
                    context=f"device={device}",
                    explanation=(
                        "torch.accelerator.current_device_index() failed while "
                        "resolving an index-less device for synchronize, so the "
                        "index cannot be baked into the graph."
                    ),
                    hints=[
                        "Pass an explicit device index to synchronize.",
                        "Make an accelerator visible to the process.",
                    ],
                    from_exc=e,
                )

    tx.output.create_proxy(
        "call_function",
        torch.ops.streams.synchronize_device,
        (device.type, device_index),
        {},
    )
    return ConstantVariable.create(None)


@register(torch.set_default_device)
def handle_set_default_device(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    # Today this is inserted in the graph, once TF mode
    # handling is complete, we can trace the device context
    # like any other TF mode and remove this special handling
    # Insert the TF mode representing the device context at
    # the bottom of the stack to match the eager semantics
    # Running the graph will ensure that the DeviceContext mode is
    # at the correct position in the stack
    TorchFunctionModeStackVariable.register_mutation(tx)
    if args[0].is_constant_none():
        TorchFunctionModeStackVariable.clear_default_device(tx)
    else:
        TorchFunctionModeStackVariable.register_device_context_insertion(tx)

    return ConstantVariable.create(None)


def exchange_device_helper(
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
    fn: Callable[[int], int | None],
    device_type: str = "cuda",
) -> VariableTracker:
    if len(args) != 1 or kwargs:
        raise_type_error(
            tx,
            f"{fn.__name__} takes exactly one argument ({len(args)} given)",
        )
    torch_source = ImportSource("torch")
    install_guard(torch_source.make_guard(GuardBuilder.ID_MATCH))
    current_device_source = CallFunctionNoArgsSource(
        AttrSource(AttrSource(torch_source, device_type), "current_device")
    )
    install_guard(current_device_source.make_guard(GuardBuilder.EQUALS_MATCH))
    arg = args[0].as_python_constant()
    device_module = torch.get_device_module(device_type)
    prior_device = device_module.current_device()
    prev = fn(arg)
    tx.output.create_node(
        "call_function",
        fn,
        (arg,),
        {},
    )
    tx.output.add_cleanup_hook(
        lambda: device_module._maybe_exchange_device(prior_device)
    )
    return VariableTracker.build(tx, prev)


@register(torch.cuda._exchange_device)
def handle_exchange_device(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    return exchange_device_helper(tx, list(args), kwargs, torch.cuda._exchange_device)


@register(torch.cuda._maybe_exchange_device)
def handle_maybe_exchange_device(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    return exchange_device_helper(
        tx, list(args), kwargs, torch.cuda._maybe_exchange_device
    )


@register(torch.xpu._exchange_device)
def handle_xpu_exchange_device(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    return exchange_device_helper(
        tx, list(args), kwargs, torch.xpu._exchange_device, "xpu"
    )


@register(torch.xpu._maybe_exchange_device)
def handle_xpu_maybe_exchange_device(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    return exchange_device_helper(
        tx, list(args), kwargs, torch.xpu._maybe_exchange_device, "xpu"
    )


def register_device_interface_handlers(combined: TorchHandlerRegistry) -> None:
    """Add the functions of the registered device interfaces to the combined table.

    They depend on the backends that are registered when the table is built, so they
    can't be registered when this module is imported.
    """
    combined.register(
        *dict.fromkeys(  # remove duplicates
            device_interface.stream
            for _, device_interface in get_registered_device_interfaces()
        )
    )(handle_device_interface_stream)

    # Register current_stream for third-party PrivateUse1 backends (e.g.
    # torch_npu) that register a DeviceInterface at import time. Runs last
    # so the explicit @register entries always win. _get_handlers is
    # @functools.cache'd (register before the first torch.compile(); only
    # _get_handlers.cache_clear() clears it), and backends must also route
    # their current_stream to TorchInGraphFunctionVariable via trace rules
    # or Dynamo inlines it and this handler is bypassed.
    for _, device_interface in get_registered_device_interfaces():
        # Skip undefined current_stream, the abstract base stub, and
        # backends already covered by an explicit @register.
        current_stream_fn = getattr(device_interface, "current_stream", None)
        if (
            current_stream_fn is not None
            and current_stream_fn is not DeviceInterface.current_stream
            and current_stream_fn not in combined.handlers
        ):
            combined.handlers[current_stream_fn] = handle_current_stream

    # Register synchronize and exchange_device for third-party PrivateUse1
    # backends (e.g. torch_npu) that expose a device module on torch.<name>.
    # The explicit @register entries above always win; this probe runs last
    # so a backend function that aliases an already-registered function is
    # skipped (the alias shares that handler, and register() would raise on
    # the duplicate).
    from ..trace_rules import _get_privateuse1_backend_fns

    privateuse1_backend_fns = _get_privateuse1_backend_fns()
    privateuse1_backend_name = torch._C._get_privateuse1_backend_name()

    # current_stream: a backend may expose current_stream as a module-level
    # function on torch.<name> (e.g. torch.openreg.current_stream) that wraps
    # torch.accelerator.current_stream rather than as a DeviceInterface method.
    # The DeviceInterface probe above only catches the method form; register
    # the module-level function here so Dynamo traces it through
    # handle_current_stream instead of graph-breaking on its non-Tensor return.
    backend_current_stream = privateuse1_backend_fns.get("current_stream")
    if (
        backend_current_stream is not None
        and backend_current_stream not in combined.handlers
    ):
        combined.register(backend_current_stream)(handle_current_stream)

    # synchronize: add the backend's synchronize to the dispatch table used
    # by handle_synchronize, and register the handler if not already present.
    backend_synchronize = privateuse1_backend_fns.get("synchronize")
    if (
        backend_synchronize is not None
        and backend_synchronize is not torch.accelerator.synchronize
        and backend_synchronize not in _synchronize_fn_to_device_type
        and backend_synchronize not in combined.handlers
    ):
        _synchronize_fn_to_device_type[backend_synchronize] = privateuse1_backend_name
        combined.register(backend_synchronize)(handle_synchronize)

    # _exchange_device / _maybe_exchange_device: dedupe a backend that
    # aliases one to the other (register() would raise on the duplicate),
    # and require the backend to provide current_device / set_device (the
    # guard source and cleanup hook in exchange_device_helper).
    privateuse1_exchange_fns = list(
        dict.fromkeys(
            privateuse1_backend_fns[name]
            for name in ("_exchange_device", "_maybe_exchange_device")
            if name in privateuse1_backend_fns
            and privateuse1_backend_fns[name] not in combined.handlers
        )
    )
    if privateuse1_exchange_fns:
        device_mod = torch.get_device_module(privateuse1_backend_name)

        def _handle_backend_exchange_device(
            self,
            tx: "InstructionTranslatorBase",
            *args: VariableTracker,
            **kwargs: VariableTracker,
        ) -> VariableTracker:
            # Check the contract before tracing: a missing method would
            # otherwise surface as an AttributeError from the cleanup hook
            # (set_device) or at guard-build time (current_device), leaving
            # the process on the switched device.
            for required in ("current_device", "set_device"):
                if not hasattr(device_mod, required):
                    unimplemented(
                        gb_type="privateuse1 backend missing current_device/set_device",
                        context=(
                            f"torch.{privateuse1_backend_name}.{required}() is "
                            f"missing; {self.value.__name__} requires it"
                        ),
                        explanation=(
                            f"torch.{privateuse1_backend_name} defines "
                            f"{self.value.__name__} but not {required}(). "
                            "The Dynamo exchange contract (see the "
                            "Note(Dynamo) section of "
                            "torch.utils.rename_privateuse1_backend's "
                            "docstring) requires both current_device() and "
                            "set_device()"
                        ),
                        hints=[*graph_break_hints.USER_ERROR],
                    )
            return exchange_device_helper(
                tx, list(args), kwargs, self.value, privateuse1_backend_name
            )

        combined.register(*privateuse1_exchange_fns)(_handle_backend_exchange_device)
