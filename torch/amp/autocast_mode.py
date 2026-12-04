# mypy: allow-untyped-defs
import collections
import contextlib
import functools
import warnings
from collections.abc import Callable, Iterator
from functools import cache, partial
from typing import Any

import torch
from torch.types import _dtype


try:
    import numpy as np

    HAS_NUMPY = True
except ModuleNotFoundError:
    HAS_NUMPY = False
    np = None  # type: ignore[assignment]

__all__ = [
    "autocast_decorator",
    "autocast",
    "is_autocast_available",
    "custom_fwd",
    "custom_setup_context",
    "custom_bwd",
]


def is_autocast_available(device_type: str) -> bool:
    r"""
    Return a bool indicating if autocast is available on :attr:`device_type`.

    Args:
        device_type(str):  Device type to use. Possible values are: 'cuda', 'cpu', 'mtia', 'maia', 'xpu', and so on.
            The type is the same as the `type` attribute of a :class:`torch.device`.
            Thus, you may obtain the device type of a tensor using `Tensor.device.type`.
    """
    return torch._C._is_autocast_available(device_type)


def _get_autocast_nesting() -> int:
    # There is no direct getter for the autocast nesting counter, only
    # autocast_increment_nesting()/autocast_decrement_nesting(), so read it
    # via a no-net-effect increment+decrement pair.
    nesting = torch.autocast_increment_nesting()
    torch.autocast_decrement_nesting()
    return nesting - 1


def _set_autocast_nesting(target: int) -> None:
    delta = _get_autocast_nesting() - target
    for _ in range(delta):
        # Match autocast.__exit__: clear the cast cache when leaving nesting 0.
        if torch.autocast_decrement_nesting() == 0:
            torch.clear_autocast_cache()
    for _ in range(-delta):
        torch.autocast_increment_nesting()


@contextlib.contextmanager
def _preserve_autocast_nesting() -> Iterator[None]:
    prior = _get_autocast_nesting()
    try:
        yield
    finally:
        _set_autocast_nesting(prior)


def _get_autocast_dtypes() -> dict[str, torch.dtype]:
    # Per-device autocast dtype TLS for every _autocast_supported_devices() entry.
    return {
        device_type: torch.get_autocast_dtype(device_type)
        for device_type in torch._C._autocast_supported_devices()
    }


@contextlib.contextmanager
def _preserve_autocast_dtypes() -> Iterator[dict[str, torch.dtype]]:
    prior = _get_autocast_dtypes()
    try:
        yield prior
    finally:
        for device_type, dtype in prior.items():
            torch.set_autocast_dtype(device_type, dtype)


def _get_autocast_enabled() -> dict[str, bool]:
    # Per-device autocast enabled TLS for every _autocast_supported_devices() entry.
    # Enabled is the Autocast* dispatch-key excluded bit; ExcludeDispatchKeyGuard
    # restores the full local excluded set on exit, so callers that only need
    # restore can snapshot with this getter and rely on that guard.
    return {
        device_type: torch.is_autocast_enabled(device_type)
        for device_type in torch._C._autocast_supported_devices()
    }


def _autocast_dtype_enabled_mismatches(
    prior_dtypes: dict[str, torch.dtype],
    prior_enabled: dict[str, bool],
) -> list[str]:
    # Report every per-device dtype/enabled mismatch in one list.
    current_dtypes = _get_autocast_dtypes()
    current_enabled = _get_autocast_enabled()
    mismatches: list[str] = []
    for device_type, prior_enabled_state in prior_enabled.items():
        cur_enabled = current_enabled[device_type]
        if prior_enabled_state != cur_enabled:
            mismatches.append(
                f"  {device_type} autocast enabled: was {prior_enabled_state!r}, became {cur_enabled!r}"
            )
    for device_type, prior_dtype in prior_dtypes.items():
        cur_dtype = current_dtypes[device_type]
        if prior_dtype != cur_dtype:
            mismatches.append(
                f"  {device_type} autocast dtype: was {prior_dtype!r}, became {cur_dtype!r}"
            )
    return mismatches


def _check_autocast_dtype_enabled_balanced(
    prior_dtypes: dict[str, torch.dtype],
    prior_enabled: dict[str, bool],
) -> None:
    mismatches = _autocast_dtype_enabled_mismatches(prior_dtypes, prior_enabled)
    if not mismatches:
        return
    raise RuntimeError(
        "AOTAutograd detected that the traced graph left autocast state changed:\n"
        + "\n".join(mismatches)
        + "\nPrefer `with torch.autocast(...)` so dtype and enabled are restored before "
        "the graph exits, or avoid calling torch.set_autocast_dtype / "
        "torch.set_autocast_enabled / unmanaged _enter_autocast inside the compiled "
        "region. If you hit this under torch.compile while using an autocast context "
        "manager, please file a bug."
    )


_AutocastStateSpec = tuple[str, Callable[[], Any], Callable[[Any], None]]
_AutocastState = tuple[Any, ...]


@cache
def _autocast_state_specs() -> tuple[_AutocastStateSpec, ...]:
    # Enabled state and dtype are per-device; cache and nesting are shared.
    device_specs = tuple(
        spec
        for device in torch._C._autocast_supported_devices()
        for spec in (
            (
                f"{device} autocast enabled state",
                partial(torch.is_autocast_enabled, device),
                partial(torch.set_autocast_enabled, device),
            ),
            (
                f"{device} autocast dtype",
                partial(torch.get_autocast_dtype, device),
                partial(torch.set_autocast_dtype, device),
            ),
        )
    )
    return device_specs + (
        (
            "autocast cache enabled state",
            torch.is_autocast_cache_enabled,
            torch.set_autocast_cache_enabled,
        ),
        ("autocast nesting depth", _get_autocast_nesting, _set_autocast_nesting),
    )


def _snapshot_autocast_state() -> _AutocastState:
    return tuple(get() for _, get, _ in _autocast_state_specs())


def _restore_autocast_state(snapshot: _AutocastState) -> None:
    for (_, _, set_), value in zip(_autocast_state_specs(), snapshot):
        set_(value)


# Names used by Dynamo invoke_subgraph / existing call sites on main.
_autocast_nesting = _get_autocast_nesting
_restore_autocast_nesting = _set_autocast_nesting


def _autocast_state() -> tuple[tuple[bool, _dtype], ...]:
    return tuple(
        (torch.is_autocast_enabled(device), torch.get_autocast_dtype(device))
        for device in torch._C._autocast_supported_devices()
    )


@contextlib.contextmanager
def _preserve_autocast_state() -> Iterator[None]:
    state = _autocast_state()
    depth = _autocast_nesting()
    try:
        yield
    finally:
        for device, (enabled, dtype) in zip(
            torch._C._autocast_supported_devices(), state
        ):
            torch.set_autocast_enabled(device, enabled)
            torch.set_autocast_dtype(device, dtype)
        _restore_autocast_nesting(depth)


def autocast_decorator(autocast_instance, func):
    @functools.wraps(func)
    def decorate_autocast(*args, **kwargs):
        with autocast_instance:
            return func(*args, **kwargs)

    decorate_autocast.__script_unsupported = (  # type: ignore[attr-defined]
        "@autocast() decorator is not supported in script mode"
    )
    return decorate_autocast


class autocast:
    r"""
    Instances of :class:`autocast` serve as context managers or decorators that
    allow regions of your script to run in mixed precision.

    In these regions, ops run in an op-specific dtype chosen by autocast
    to improve performance while maintaining accuracy.
    See the :ref:`Autocast Op Reference<autocast-op-reference>` for details.

    When entering an autocast-enabled region, Tensors may be any type.
    You should not call ``half()`` or ``bfloat16()`` on your model(s) or inputs when using autocasting.

    :class:`autocast` should wrap only the forward pass(es) of your network, including the loss
    computation(s).  Backward passes under autocast are not recommended.
    Backward ops run in the same type that autocast used for corresponding forward ops.

    Example for CUDA Devices::

        # Creates model and optimizer in default precision
        model = Net().cuda()
        optimizer = optim.SGD(model.parameters(), ...)

        for input, target in data:
            optimizer.zero_grad()

            # Enables autocasting for the forward pass (model + loss)
            with torch.autocast(device_type="cuda"):
                output = model(input)
                loss = loss_fn(output, target)

            # Exits the context manager before backward()
            loss.backward()
            optimizer.step()

    See the :ref:`Automatic Mixed Precision examples<amp-examples>` for usage (along with gradient scaling)
    in more complex scenarios (e.g., gradient penalty, multiple models/losses, custom autograd functions).

    :class:`autocast` can also be used as a decorator, e.g., on the ``forward`` method of your model::

        class AutocastModel(nn.Module):
            ...

            @torch.autocast(device_type="cuda")
            def forward(self, input): ...

    Floating-point Tensors produced in an autocast-enabled region may be ``float16``.
    After returning to an autocast-disabled region, using them with floating-point
    Tensors of different dtypes may cause type mismatch errors.  If so, cast the Tensor(s)
    produced in the autocast region back to ``float32`` (or other dtype if desired).
    If a Tensor from the autocast region is already ``float32``, the cast is a no-op,
    and incurs no additional overhead.
    CUDA Example::

        # Creates some tensors in default dtype (here assumed to be float32)
        a_float32 = torch.rand((8, 8), device="cuda")
        b_float32 = torch.rand((8, 8), device="cuda")
        c_float32 = torch.rand((8, 8), device="cuda")
        d_float32 = torch.rand((8, 8), device="cuda")

        with torch.autocast(device_type="cuda"):
            # torch.mm is on autocast's list of ops that should run in float16.
            # Inputs are float32, but the op runs in float16 and produces float16 output.
            # No manual casts are required.
            e_float16 = torch.mm(a_float32, b_float32)
            # Also handles mixed input types
            f_float16 = torch.mm(d_float32, e_float16)

        # After exiting autocast, calls f_float16.float() to use with d_float32
        g_float32 = torch.mm(d_float32, f_float16.float())

    CPU Training Example::

        # Creates model and optimizer in default precision
        model = Net()
        optimizer = optim.SGD(model.parameters(), ...)

        for epoch in epochs:
            for input, target in data:
                optimizer.zero_grad()

                # Runs the forward pass with autocasting.
                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    output = model(input)
                    loss = loss_fn(output, target)

                loss.backward()
                optimizer.step()


    CPU Inference Example::

        # Creates model in default precision
        model = Net().eval()

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            for input in data:
                # Runs the forward pass with autocasting.
                output = model(input)

    CPU Inference Example with Jit Trace::

        class TestModel(nn.Module):
            def __init__(self, input_size, num_classes):
                super().__init__()
                self.fc1 = nn.Linear(input_size, num_classes)

            def forward(self, x):
                return self.fc1(x)


        input_size = 2
        num_classes = 2
        model = TestModel(input_size, num_classes).eval()

        # For now, we suggest to disable the Jit Autocast Pass,
        # As the issue: https://github.com/pytorch/pytorch/issues/75956
        torch._C._jit_set_autocast_mode(False)

        with torch.cpu.amp.autocast(cache_enabled=False):
            model = torch.jit.trace(model, torch.randn(1, input_size))
        model = torch.jit.freeze(model)
        # Models Run
        for _ in range(3):
            model(torch.randn(1, input_size))

    Type mismatch errors *in* an autocast-enabled region are a bug; if this is what you observe,
    please file an issue.

    ``autocast(enabled=False)`` subregions can be nested in autocast-enabled regions.
    Locally disabling autocast can be useful, for example, if you want to force a subregion
    to run in a particular ``dtype``.  Disabling autocast gives you explicit control over
    the execution type.  In the subregion, inputs from the surrounding region
    should be cast to ``dtype`` before use::

        # Creates some tensors in default dtype (here assumed to be float32)
        a_float32 = torch.rand((8, 8), device="cuda")
        b_float32 = torch.rand((8, 8), device="cuda")
        c_float32 = torch.rand((8, 8), device="cuda")
        d_float32 = torch.rand((8, 8), device="cuda")

        with torch.autocast(device_type="cuda"):
            e_float16 = torch.mm(a_float32, b_float32)
            with torch.autocast(device_type="cuda", enabled=False):
                # Calls e_float16.float() to ensure float32 execution
                # (necessary because e_float16 was created in an autocasted region)
                f_float32 = torch.mm(c_float32, e_float16.float())

            # No manual casts are required when re-entering the autocast-enabled region.
            # torch.mm again runs in float16 and produces float16 output, regardless of input types.
            g_float16 = torch.mm(d_float32, f_float32)

    The autocast state is thread-local.  If you want it enabled in a new thread, the context manager or decorator
    must be invoked in that thread.  This affects :class:`torch.nn.DataParallel` and
    :class:`torch.nn.parallel.DistributedDataParallel` when used with more than one GPU per process
    (see :ref:`Working with Multiple GPUs<amp-multigpu>`).

    Args:
        device_type(str, required):  Device type to use. Possible values are: 'cuda', 'cpu', 'mtia', 'maia', 'xpu', and 'hpu'.
                                     The type is the same as the `type` attribute of a :class:`torch.device`.
                                     Thus, you may obtain the device type of a tensor using `Tensor.device.type`.
        enabled(bool, optional):  Whether autocasting should be enabled in the region.
            Default: ``True``
        dtype(torch_dtype, optional):  Data type for ops run in autocast. It uses the default value
            (``torch.float16`` for CUDA and ``torch.bfloat16`` for CPU), given by
            :func:`~torch.get_autocast_dtype`, if :attr:`dtype` is ``None``.
            Default: ``None``
        cache_enabled(bool, optional):  Whether the weight cache inside autocast should be enabled.
            Default: ``True``
    """

    def __init__(
        self,
        device_type: str,
        dtype: _dtype | None = None,
        enabled: bool = True,
        cache_enabled: bool | None = None,
    ):
        if not isinstance(device_type, str):
            raise ValueError(
                f"Expected `device_type` of type `str`, got: `{type(device_type)}`"
            )
        self.fast_dtype = (
            torch.get_autocast_dtype(device_type) if dtype is None else dtype
        )
        if torch._jit_internal.is_scripting():
            self._enabled = enabled
            self.device = device_type
            if self.fast_dtype is None:
                raise AssertionError("fast_dtype must not be None in scripting mode")
            return
        self.device = device_type
        if not is_autocast_available(self.device):
            raise RuntimeError(
                f"User specified an unsupported autocast device_type '{self.device}'"
            )

        device_supported_dtypes = [torch.bfloat16, torch.float16]

        self.custom_backend_name = torch._C._get_privateuse1_backend_name()
        if self.device == self.custom_backend_name:
            necessary_funcs = [
                "get_amp_supported_dtype",
            ]
            message = f"Tried to use AMP with the `{self.custom_backend_name}` backend, but the backend has not "
            message += "registered a module or the module misses some necessary funcs. The backend should register "
            message += "a module by `torch._register_device_module`, and the module must have these funcs: \n"
            message += "`get_amp_supported_dtype() -> List[torch.dtype]`. \n"

            if not hasattr(torch, self.custom_backend_name):
                raise AssertionError(message)
            self.custom_device_mod = getattr(torch, self.custom_backend_name)
            for func in necessary_funcs:
                if not hasattr(self.custom_device_mod, func):
                    raise AssertionError(
                        message + f"But the func `{func}` is missing. \n"
                    )
            device_supported_dtypes = self.custom_device_mod.get_amp_supported_dtype()

        self._cache_enabled = (
            torch.is_autocast_cache_enabled()
            if cache_enabled is None
            else cache_enabled
        )

        device_name = (
            self.device
            if self.device == self.custom_backend_name
            else self.device.upper()
        )
        if enabled:
            # Special case for CUDA AMP and bfloat16 support
            if self.device == "cuda":
                if torch.cuda.amp.common.amp_definitely_not_available():
                    warnings.warn(
                        "CUDA is not available or torch_xla is imported. Disabling autocast.",
                        stacklevel=2,
                    )
                    enabled = False
                elif (
                    self.fast_dtype == torch.bfloat16
                    and not torch.cuda.is_bf16_supported()
                ):
                    raise RuntimeError(
                        "Current CUDA Device does not support bfloat16. Please switch dtype to float16."
                    )
            elif self.fast_dtype not in device_supported_dtypes:
                error_message = (
                    f"In {device_name} autocast, but the target dtype is not supported. Disabling autocast.\n"
                    f"{device_name} Autocast only supports dtypes of "
                    + ", ".join(map(str, device_supported_dtypes))
                    + " currently."
                )
                warnings.warn(error_message, stacklevel=2)
                enabled = False
        self._enabled = enabled

    def __enter__(self):
        if torch._jit_internal.is_scripting():
            if self.fast_dtype is None:
                raise AssertionError("fast_dtype must not be None in scripting mode")
            return self

        self.prev_cache_enabled = torch.is_autocast_cache_enabled()
        self.prev = torch.is_autocast_enabled(self.device)
        self.prev_fastdtype = torch.get_autocast_dtype(self.device)
        torch.set_autocast_enabled(self.device, self._enabled)
        torch.set_autocast_dtype(self.device, self.fast_dtype)  # type: ignore[arg-type]
        torch.autocast_increment_nesting()
        torch.set_autocast_cache_enabled(self._cache_enabled)

        # only dispatch to PreDispatchTorchFunctionMode to avoid exposing this
        # API to other functional modes. We only expose to PreDispatchTorchFunctionMode
        # for preserving autocast in torch.export.export.
        if torch._C._is_torch_function_mode_enabled():
            stacks = torch.overrides._get_current_function_mode_stack()
            # Innermost first, so a make_fx(pre_dispatch=True) nested in another
            # pre-dispatch trace records the block in its own graph.
            for mode in reversed(stacks):
                if isinstance(
                    mode,
                    torch.fx.experimental.proxy_tensor.PreDispatchTorchFunctionMode,
                ):
                    if isinstance(self, _UnmanagedAutocast):
                        args = self._args
                    else:
                        args = (
                            self.device,
                            self.fast_dtype,
                            self._enabled,
                            self._cache_enabled,
                        )
                    mode.__torch_function__(torch.amp._enter_autocast, (), args)
                    mode.entered_autocasts.append(self)
                    return self

        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any):  # type: ignore[override]
        if torch._jit_internal.is_scripting():
            return

        # Drop the cache when we exit to a nesting level that's outside any instance of autocast.
        if torch.autocast_decrement_nesting() == 0:
            torch.clear_autocast_cache()
        torch.set_autocast_enabled(self.device, self.prev)
        torch.set_autocast_dtype(self.device, self.prev_fastdtype)
        torch.set_autocast_cache_enabled(self.prev_cache_enabled)

        # only dispatch to PreDispatchTorchFunctionMode to avoid exposing this
        # API to other functional modes. We only expose to PreDispatchTorchFunctionMode
        # for preserving autocast in torch.export.export.
        if torch._C._is_torch_function_mode_enabled():
            stacks = torch.overrides._get_current_function_mode_stack()
            # Must find the same mode as __enter__, so this exit pairs with its enter.
            for mode in reversed(stacks):
                if isinstance(
                    mode,
                    torch.fx.experimental.proxy_tensor.PreDispatchTorchFunctionMode,
                ):
                    entered = mode.entered_autocasts
                    if entered and entered[-1] is self:
                        entered.pop()
                    elif exc_type is None:
                        # During an error, autocasts entered by _enter_autocast
                        # can still be open. Let that error propagate instead.
                        raise RuntimeError(
                            "Only the latest open autocast can exit while "
                            "tracing with pre-dispatch (torch.export or "
                            "make_fx(pre_dispatch=True)). This autocast "
                            f"({self.device}, {self.fast_dtype}) is not the "
                            "latest open one, or it was already exited."
                        )
                    mode.__torch_function__(torch.amp._exit_autocast, (), ())
                    # This is very important because the above line actually doesn't
                    # run exit code so it end up swallowing exceptions.
                    return False
        return False

    def __call__(self, func):
        if torch._jit_internal.is_scripting():
            return func
        if not callable(func):
            raise TypeError(
                f"autocast()(func) requires a callable, but got {type(func).__name__}. "
                f"Did you mean to use autocast as a context manager? For example:\n"
                f"    with torch.autocast(device_type=...):\n"
                f"        output = model(input)"
            )
        return autocast_decorator(self, func)


# Subclass to distinguish autocast variables created by _enter_autocast (and not managed by a with statement)
class _UnmanagedAutocast(autocast):
    def __init__(self, *args):
        super().__init__(*args)
        # Pre-dispatch tracing records the arguments as given, like the graph
        # that called _enter_autocast. An omitted dtype resolves when it runs.
        self._args = args


def _top_pre_dispatch_mode():
    # Act only when the pre-dispatch mode is on top. Modes pushed after it, such
    # as the one that records torch_fn metadata, see the call first and call it
    # again with themselves popped.
    if not torch._C._is_torch_function_mode_enabled():
        return None
    mode = torch.overrides._get_current_function_mode()
    if isinstance(
        mode, torch.fx.experimental.proxy_tensor.PreDispatchTorchFunctionMode
    ):
        return mode
    return None


# These functions aren't meant for public usage.
# They are what we trace into a graph during pre_dispatch tracing
# when we encounter an autocast context manager.
def _enter_autocast(*vals):
    # A graph traced in pre-dispatch mode, such as a Dynamo graph in strict
    # export or in a control flow branch, replays these calls. Enter the
    # autocast then too, so that the traced ops see it. __enter__ records it.
    pre_dispatch = _top_pre_dispatch_mode() is not None
    if not pre_dispatch and torch._C._is_torch_function_mode_enabled():
        return torch.overrides.handle_torch_function(
            torch.amp._enter_autocast, [], *vals
        )
    mode = _UnmanagedAutocast(*vals)
    mode.__enter__()
    if pre_dispatch:
        # Trace with the cast cache off: a cast cached while tracing would be
        # reused as a constant by a later trace.
        torch.set_autocast_cache_enabled(False)
    return mode


def _exit_autocast(mode):
    if _top_pre_dispatch_mode() is None and torch._C._is_torch_function_mode_enabled():
        return torch.overrides.handle_torch_function(torch.amp._exit_autocast, [], mode)
    mode.__exit__(None, None, None)


# Casts Tensors and containers of Tensors.  Special-cases passthroughs for strings and np.ndarrays, which
# may be falsely detected as "Iterables."
def _cast(value, device_type: str, dtype: _dtype):
    if isinstance(value, torch.Tensor):
        is_eligible = (
            value.is_floating_point()
            and value.device.type == device_type
            and (value.dtype is not torch.float64)
        )
        return value.to(dtype) if is_eligible else value
    elif isinstance(value, (str, bytes)):
        return value
    elif HAS_NUMPY and isinstance(
        value,
        # pyrefly: ignore [missing-attribute]
        np.ndarray,
    ):
        return value
    elif isinstance(value, collections.abc.Mapping):
        return {
            _cast(k, device_type, dtype): _cast(v, device_type, dtype)
            for k, v in value.items()
        }
    elif isinstance(value, collections.abc.Iterable):
        iterable = (_cast(v, device_type, dtype) for v in value)
        if isinstance(value, (list, tuple)):
            return type(value)(iterable)
        else:
            return iterable
    else:
        return value


def _stash_fwd_autocast_state(
    ctx: Any, device_type: str, cast_inputs: _dtype | None
) -> None:
    # ``custom_bwd`` reads these back so that ``backward`` runs under the same
    # autocast state that ``forward`` ran under. When ``cast_inputs`` is given,
    # ``custom_fwd`` casts the inputs and runs ``forward`` with autocast
    # disabled, so ``backward`` must run with autocast disabled too.
    ctx._dtype = torch.get_autocast_dtype(device_type)
    ctx._fwd_used_autocast = (
        torch.is_autocast_enabled(device_type) if cast_inputs is None else False
    )


def custom_fwd(
    fwd=None,
    *,
    device_type: str,
    cast_inputs: _dtype | None = None,
):
    """
    Create a helper decorator for ``forward`` methods of custom autograd functions.

    Autograd functions are subclasses of :class:`torch.autograd.Function`.
    See the :ref:`example page<amp-custom-examples>` for more detail.

    Args:
        device_type(str):  Device type to use. 'cuda', 'cpu', 'mtia', 'maia', 'xpu' and so on.
            The type is the same as the `type` attribute of a :class:`torch.device`.
            Thus, you may obtain the device type of a tensor using `Tensor.device.type`.
        cast_inputs (:class:`torch.dtype` or None, optional, default=None):  If not ``None``,
            when ``forward`` runs in an autocast-enabled region, casts incoming
            floating-point Tensors to the target dtype (non-floating-point Tensors are not affected),
            then executes ``forward`` with autocast disabled.
            If ``None``, ``forward``'s internal ops execute with the current autocast state.

    .. note::
        If the decorated ``forward`` is called outside an autocast-enabled region,
        :func:`custom_fwd<custom_fwd>` is a no-op and ``cast_inputs`` has no effect.

    .. note::
        If your autograd function defines ``setup_context`` separately from
        ``forward``, then ``forward`` does not receive ``ctx`` and this decorator
        cannot record the autocast state on it. In that case also decorate
        ``setup_context`` with :func:`custom_setup_context<custom_setup_context>`.
    """
    if not isinstance(device_type, str):
        raise ValueError(
            f"Expected `device_type` of type `str`, got: `{type(device_type)}`"
        )
    if fwd is None:
        return functools.partial(
            custom_fwd, device_type=device_type, cast_inputs=cast_inputs
        )

    @functools.wraps(fwd)
    def decorate_fwd(*args, **kwargs):
        # ``forward`` only receives ``ctx`` when ``setup_context`` is not defined
        # separately. Writing the autocast bookkeeping unconditionally would set
        # private attributes on whatever the first argument happens to be, which
        # for the separate-``setup_context`` flavor is a user input.
        if args and isinstance(args[0], torch.autograd.function.FunctionCtx):
            _stash_fwd_autocast_state(args[0], device_type, cast_inputs)
        if cast_inputs is None:
            return fwd(*args, **kwargs)  # pyrefly: ignore [not-callable]
        else:
            autocast_context = torch.is_autocast_enabled(device_type)
            if autocast_context:
                with autocast(device_type=device_type, enabled=False):
                    return fwd(  # pyrefly: ignore  # not-callable
                        *_cast(args, device_type, cast_inputs),
                        **_cast(kwargs, device_type, cast_inputs),
                    )
            else:
                return fwd(*args, **kwargs)  # pyrefly: ignore [not-callable]

    return decorate_fwd


def custom_setup_context(
    setup_context_fn=None,
    *,
    device_type: str,
    cast_inputs: _dtype | None = None,
):
    """
    Create a helper decorator for ``setup_context`` methods of custom autograd functions.

    Autograd functions are subclasses of :class:`torch.autograd.Function`. An autograd
    function may define ``setup_context`` separately from ``forward``, in which case
    ``forward`` does not receive ``ctx`` and :func:`custom_fwd<custom_fwd>` alone cannot
    record the autocast state that :func:`custom_bwd<custom_bwd>` needs. Applying this
    decorator to ``setup_context`` records that state on ``ctx``.

    Pass the same ``device_type`` and ``cast_inputs`` that were passed to
    :func:`custom_fwd<custom_fwd>`, so that ``backward`` runs under the autocast state
    ``forward`` actually ran under.

    Args:
        device_type(str):  Device type to use. 'cuda', 'cpu', 'mtia', 'maia', 'xpu' and so on.
            The type is the same as the `type` attribute of a :class:`torch.device`.
            Thus, you may obtain the device type of a tensor using `Tensor.device.type`.
        cast_inputs (:class:`torch.dtype` or None, optional, default=None):  Must match the
            ``cast_inputs`` passed to :func:`custom_fwd<custom_fwd>`. When it is not ``None``,
            ``forward`` runs with autocast disabled, so ``backward`` is run with autocast
            disabled as well.

    Examples::

        >>> class MyMM(torch.autograd.Function):
        ...     @staticmethod
        ...     @torch.amp.custom_fwd(device_type="cuda", cast_inputs=torch.float32)
        ...     def forward(a, b):
        ...         return a.mm(b)
        ...
        ...     @staticmethod
        ...     @torch.amp.custom_setup_context(
        ...         device_type="cuda", cast_inputs=torch.float32
        ...     )
        ...     def setup_context(ctx, inputs, output):
        ...         a, b = inputs
        ...         ctx.save_for_backward(a, b)
        ...
        ...     @staticmethod
        ...     @torch.amp.custom_bwd(device_type="cuda")
        ...     def backward(ctx, grad):
        ...         a, b = ctx.saved_tensors
        ...         return grad.mm(b.t()), a.t().mm(grad)
    """
    if not isinstance(device_type, str):
        raise ValueError(
            f"Expected `device_type` of type `str`, got: `{type(device_type)}`"
        )
    if setup_context_fn is None:
        return functools.partial(
            custom_setup_context, device_type=device_type, cast_inputs=cast_inputs
        )

    @functools.wraps(setup_context_fn)
    def decorate_setup_context(ctx, *args, **kwargs):
        _stash_fwd_autocast_state(ctx, device_type, cast_inputs)
        return setup_context_fn(ctx, *args, **kwargs)  # pyrefly: ignore [not-callable]

    return decorate_setup_context


# Autograd ensures incoming gradients are the same type as forward outputs.  Allowing a separate
# cast_inputs argument on custom_bwd is unnecessary and could cause errors if it doesn't match
# cast_inputs supplied to custom_fwd.
def custom_bwd(bwd=None, *, device_type: str):
    """Create a helper decorator for backward methods of custom autograd functions.

    Autograd functions are subclasses of :class:`torch.autograd.Function`.
    Ensures that ``backward`` executes with the same autocast state as ``forward``.
    See the :ref:`example page<amp-custom-examples>` for more detail.

    Args:
        device_type(str):  Device type to use. 'cuda', 'cpu', 'mtia', 'maia', 'xpu' and so on.
            The type is the same as the `type` attribute of a :class:`torch.device`.
            Thus, you may obtain the device type of a tensor using `Tensor.device.type`.
    """

    if not isinstance(device_type, str):
        raise ValueError(
            f"Expected `device_type` of type `str`, got: `{type(device_type)}`"
        )
    if bwd is None:
        return functools.partial(custom_bwd, device_type=device_type)

    @functools.wraps(bwd)
    def decorate_bwd(*args, **kwargs):
        ctx = args[0]
        try:
            fwd_used_autocast = ctx._fwd_used_autocast
            fwd_dtype = ctx._dtype
        except AttributeError as exc:
            raise RuntimeError(
                "custom_bwd could not find the autocast state that custom_fwd records "
                "on ctx. If this autograd function defines setup_context separately "
                "from forward, then forward does not receive ctx, so setup_context must "
                "also be decorated with torch.amp.custom_setup_context(device_type=...) "
                "using the same device_type and cast_inputs as custom_fwd."
            ) from exc
        with autocast(
            device_type=device_type,
            enabled=fwd_used_autocast,
            dtype=fwd_dtype,
        ):
            return bwd(*args, **kwargs)  # pyrefly: ignore [not-callable]

    return decorate_bwd
