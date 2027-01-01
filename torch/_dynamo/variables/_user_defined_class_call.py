"""What calling a class does in Dynamo, for the classes that
UserDefinedClassVariable.call_function treats specially.

call_function keeps the ordered list of checks on the class; each function here
is the body of one of them. Those that use the class take its
UserDefinedClassVariable as `self`.
"""

import contextlib
import functools
import inspect
from collections.abc import Iterable
from typing import Any, TYPE_CHECKING

import torch
from torch.utils._pytree import is_structseq_class

from .. import config, graph_break_hints, polyfills, variables
from ..create_parameter_op import do_not_convert_to_tracable_parameter
from ..exc import (
    CompileOnOneRankUnsupported,
    raise_observed_exception,
    raise_type_error,
    unimplemented,
)
from ..graph_bytecode_inputs import get_external_object_by_index
from ..guards import GuardBuilder, install_guard, strip_local_scope
from ..utils import (
    deque_rev_iterator,
    proxy_args_kwargs,
    raise_args_mismatch,
    tensortype_to_dtype,
    unpack_iterable,
)
from .base import ValueMutationNew, VariableTracker
from .dicts import ConstDictVariable
from .tuples import TupleVariable


try:
    import numpy as np
except ModuleNotFoundError:
    np = None  # type: ignore[assignment]


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

    from .ctx_manager import GenericDeviceVariable
    from .user_defined import UserDefinedClassVariable


def construct_p2p_op(
    self: "UserDefinedClassVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    from .builder import SourcelessBuilder

    if not config.enable_p2p_compilation:
        unimplemented(
            gb_type="P2P compilation disabled for P2POp construction",
            context="torch.distributed.P2POp",
            explanation="P2P compilation is disabled.",
            hints=[
                "Set TORCHDYNAMO_ENABLE_P2P_COMPILATION=1 to enable.",
            ],
        )
    var = tx.output.side_effects.track_new_user_defined_object(
        SourcelessBuilder.create(tx, object),
        self,
        [],
        tx=tx,
    )
    var.call_method(tx, "__init__", list(args), kwargs)  # type: ignore[arg-type]
    return var


def construct_device(
    self: "UserDefinedClassVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker | None:
    """None if the call is left to the checks after this one."""
    from .tensor import CurrentDeviceVariable
    from .torch_function import can_dispatch_torch_function, dispatch_torch_function

    # The torch.device constructor consults torch function modes.
    if can_dispatch_torch_function(tx, args, kwargs):
        return dispatch_torch_function(tx, self, args, kwargs)
    device_arg = None
    if len(args) == 1 and not kwargs:
        device_arg = args[0]
    elif not args and set(kwargs) == {"device"}:
        device_arg = kwargs["device"]
    if isinstance(device_arg, CurrentDeviceVariable):
        # torch.device(d) copies d -- equal to it, but a distinct object, so
        # `torch.device(d) is d` is False. Hand back a fresh variable rather
        # than device_arg itself to keep that true. The rank-relative device
        # is not a constant, so without this branch the call falls through to
        # device.__new__, which Dynamo skips.
        return CurrentDeviceVariable.create(device_arg.value)
    return None


def construct_tensor_like(
    self: "UserDefinedClassVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    from .builder import wrap_fx_proxy

    # torch.LongTensor cannot accept a list of FakeTensors.
    # So we stack the list of FakeTensors instead.
    from .lists import ListVariable
    from .tuples import SizeVariable

    if (
        self.value is torch.Tensor
        and len(args) == 1
        and isinstance(args[0], SizeVariable)
        and "size" not in kwargs
    ):
        # FX normalizes torch.Size to tuple; keep the size overload explicit.
        kwargs = {**kwargs, "size": args[0]}
        args = []

    if (
        np
        and (
            self.value in tensortype_to_dtype
            or self._is_privateuse1_tensor_class(self.value)
        )
        and len(args) == 1
        and isinstance(args[0], ListVariable)
        and len(args[0].items) > 1
        and all(x.is_tensor() for x in args[0].items)
    ):
        # Stack FakeTensor
        stacked = wrap_fx_proxy(
            tx=tx,
            proxy=tx.output.create_proxy(
                "call_function",
                torch.stack,
                *proxy_args_kwargs(args, kwargs),
            ),
        )
        args = [stacked]

    if issubclass(self.value, torch.Stream):
        tensor_variable = construct_stream(self, tx, args, kwargs)
    elif issubclass(self.value, torch.Event):
        tensor_variable = construct_event(self, tx, args, kwargs)
    else:
        tensor_variable = wrap_fx_proxy(
            tx=tx,
            proxy=tx.output.create_proxy(
                "call_function",
                self.value,
                *proxy_args_kwargs(args, kwargs),
            ),
        )

    return tensor_variable


def construct_stream(
    self: "UserDefinedClassVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    from torch.fx.experimental.proxy_tensor import _coor_enabled

    from .builder import wrap_fx_proxy
    from .tensor import CurrentDeviceVariable

    # The caller checked this; it tells the type checker what self.value is.
    if not issubclass(self.value, torch.Stream):
        raise AssertionError(f"expected a torch.Stream subclass, got {self.value}")

    if _coor_enabled():
        # As with device contexts, an explicit index names a GPU that
        # is wrong on every other rank.
        device_arg = args[0] if args else kwargs.get("device")
        index = None
        if device_arg is not None and device_arg.is_python_constant():
            dev = device_arg.as_python_constant()
            dev = torch.device(dev) if isinstance(dev, str) else dev
            index = dev.index if isinstance(dev, torch.device) else dev
        if index is not None or "device_index" in kwargs:
            name = f"{self.value.__module__}.{self.value.__qualname__}"
            raise CompileOnOneRankUnsupported(
                f"Cannot construct {name} with an explicit device index "
                "under compile_on_one_rank: the index names a specific "
                "GPU, but the compiled artifact runs on every rank.\n"
                "Next steps: pass a tensor's `.device` or an index-less "
                "device to follow the current device, or turn off "
                "compile_on_one_rank for this region."
            )

    example_args: list[Any] = [
        arg.value
        if isinstance(arg, CurrentDeviceVariable)
        else arg.as_python_constant()
        for arg in args
    ]
    example_kwargs: dict[str, Any] = {
        key: (
            value.value
            if isinstance(value, CurrentDeviceVariable)
            else value.as_python_constant()
        )
        for key, value in kwargs.items()
    }
    stream = self.value(
        *example_args,
        **example_kwargs,
    )
    current_device = next(
        (
            arg
            for arg in (*args, *kwargs.values())
            if isinstance(arg, CurrentDeviceVariable)
        ),
        None,
    )
    has_public_device_arg = len(args) < 3 and "device_index" not in kwargs
    if current_device is None and has_public_device_arg:
        from torch.fx.experimental.proxy_tensor import _coor_device_index_is_current

        device_arg = args[0] if args else kwargs.get("device")
        device_value = None if device_arg is None else device_arg.as_python_constant()
        uses_current_device = device_value is None or (
            isinstance(device_value, (str, torch.device))
            and torch.device(device_value).index is None
        )
        if uses_current_device and _coor_device_index_is_current(stream.device):
            current_device = CurrentDeviceVariable.create(
                torch.device(stream.device.type)
            )
    reconstruct_args = list(args)
    reconstruct_kwargs = dict(kwargs)
    if current_device is not None and has_public_device_arg:
        if args:
            reconstruct_args[0] = current_device
        elif "device" in kwargs:
            reconstruct_kwargs["device"] = current_device
    var_args = TupleVariable(reconstruct_args)
    var_kwargs = ConstDictVariable(
        {
            VariableTracker.build(tx, key): value
            for key, value in reconstruct_kwargs.items()
        }
    )
    from ..graph_bytecode_inputs import register_graph_created_object
    from .streams import StreamVariable

    ind = register_graph_created_object(
        stream,
        StreamVariable.make_construct_in_graph_stream_fn(
            var_args, var_kwargs, self.value
        ),
    )
    tensor_variable = wrap_fx_proxy(
        tx=tx,
        proxy=tx.output.create_proxy(
            "call_function", get_external_object_by_index, (ind,), {}
        ),
        current_device=current_device,
    )
    return tensor_variable


def construct_event(
    self: "UserDefinedClassVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    from .builder import wrap_fx_proxy

    # The caller checked this; it tells the type checker what self.value is.
    if not issubclass(self.value, torch.Event):
        raise AssertionError(f"expected a torch.Event subclass, got {self.value}")

    # Register newly created event for reconstruction
    var_kwargs = ConstDictVariable(
        {VariableTracker.build(tx, k): v for k, v in kwargs.items()}
    )
    var_args = TupleVariable(list(args))
    event = self.value(
        *(var_args.as_python_constant()),
        **(var_kwargs.as_python_constant()),
    )
    from ..graph_bytecode_inputs import register_graph_created_object
    from .streams import EventVariable

    ind = register_graph_created_object(
        event,
        EventVariable.make_construct_in_graph_event_fn(
            var_args, var_kwargs, self.value
        ),
    )
    tensor_variable = wrap_fx_proxy(
        tx=tx,
        proxy=tx.output.create_proxy(
            "call_function", get_external_object_by_index, (ind,), {}
        ),
    )
    return tensor_variable


def constant_fold_constructor(
    self: "UserDefinedClassVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    from .builtin import constant_fold

    # Constant-folded constructors can consume mapping insertion order.
    for arg in [*args, *kwargs.values()]:
        if isinstance(arg, variables.ConstDictVariable):
            name = strip_local_scope(arg.source.name) if arg.source else "dict"
            arg.install_dict_order_guard(
                tx,
                recompile_hint=(
                    f"`Dynamo specialized on the result of the "
                    f"`{self.value.__qualname__}(...)` call evaluated with `{name}`. "
                    f"`{name}` must keep the same keys in the same order for that "
                    "specialization to apply."
                ),
            )
    # constant_fold raises a failing call such as Color(3) as an
    # observed exception the traced code can catch.
    return constant_fold(self.value, tx, args, kwargs)


def construct_namedtuple(
    self: "UserDefinedClassVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    if is_structseq_class(self.value):
        if kwargs or len(args) != 1:
            raise_args_mismatch(
                tx,
                "torch.return_types",
                "1 args and 0 kwargs",
                f"{len(args)} args and {len(kwargs)} kwargs",
            )
        # Structseq tp_new is a C function, so we can't trace into
        # it like namedtuples. Use track_new_user_defined_object
        # directly with self as both base_cls_vt and cls_vt.
        return tx.output.side_effects.track_new_user_defined_object(
            self,
            self,
            list(args),
            tx=tx,
        )
    else:
        # Namedtuple __new__ is a Python function that calls
        # tuple.__new__(cls, (field_values,)). Let Dynamo trace
        # into it so default values and kwargs are handled by
        # the generated __new__ itself.
        return tx.inline_user_function_return(
            VariableTracker.build(tx, polyfills.instantiate_user_defined_class_object),
            [self, *args],
            kwargs,
        )


def construct_typevar(
    self: "UserDefinedClassVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    try:
        type_var = self.value(
            *[x.as_python_constant() for x in args],
            **{k: v.as_python_constant() for k, v in kwargs.items()},
        )
    except Exception as e:
        raise_observed_exception(type(e), tx, args=list(e.args))
    # CPython's typevar_new sets __module__ from the calling function;
    # at trace time that would be Dynamo's frame, not the user's.
    module: Any = tx.f_globals.get("__name__")
    type_var.__module__ = module
    return VariableTracker.build(tx, type_var)


def instantiate_user_class(
    self: "UserDefinedClassVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    if self.value.__new__ is object.__new__:
        # Graph-break before inlining the class-instantiation polyfill
        # for extension types where object.__new__ cannot allocate an
        # example object. SideEffects keeps a matching backstop for
        # direct construction paths. This allocates one temporary
        # instance for classes that pass the check.
        try:
            object.__new__(self.value)
        except TypeError as exc:
            unimplemented(
                gb_type="Unsupported object.__new__ user-defined class construction",
                context=f"class={self.value}, error={exc}",
                explanation=(
                    "Dynamo could not construct an example object for "
                    "side-effect replay using object.__new__."
                ),
                hints=[*graph_break_hints.SUPPORTABLE],
            )
    with do_not_convert_to_tracable_parameter():
        result = tx.inline_user_function_return(
            VariableTracker.build(tx, polyfills.instantiate_user_defined_class_object),
            [self, *args],
            kwargs,
        )
        return result


def construct_defaultdict(
    self: "UserDefinedClassVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    # defaultdict construction — use track_new_user_defined_object
    # which creates DefaultDictVariable. __init__ handler extracts
    # default_factory and populates items.
    from .builder import SourcelessBuilder

    result = tx.output.side_effects.track_new_user_defined_object(
        SourcelessBuilder.create(tx, dict),
        self,
        [],
        tx=tx,
    )
    result.call_method(tx, "__init__", list(args), kwargs)
    return result


def construct_typeddict(
    self: "UserDefinedClassVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    if self.value.__optional_keys__:  # type: ignore[attr-defined]
        unimplemented(
            gb_type="TypedDict with optional keys",
            context=str(self.value),
            explanation="Dynamo does not support tracing TypedDict with optional keys",
            hints=[
                "Avoid using TypedDict with optional keys",
                *graph_break_hints.SUPPORTABLE,
            ],
        )
    return variables.DictBuiltinVariable.call_custom_dict(tx, dict, *args, **kwargs)


def construct_deque(
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    maxlen = variables.ConstantVariable.create(None)

    def deque_signature(
        iterable: Iterable[Any] | None = None, maxlen: int | None = None
    ) -> Any:
        pass

    bound_args = None
    try:
        bound_args = inspect.signature(deque_signature).bind(*args, **kwargs)
    except TypeError as e:
        raise_observed_exception(TypeError, tx, args=list(e.args))
    if bound_args is None:
        raise AssertionError("bound_args is None after signature binding")
    if "iterable" in bound_args.arguments:
        items = unpack_iterable(tx, bound_args.arguments["iterable"])
    else:
        # pyrefly: ignore [implicit-any]
        items = []

    if "maxlen" in bound_args.arguments:
        maxlen = bound_args.arguments["maxlen"]

    maxlen = variables.deques.DequeVariable.validate_maxlen(tx, maxlen)
    return variables.deques.DequeVariable(
        items, maxlen=maxlen, mutation_type=ValueMutationNew()
    )


def construct_deque_iterator(
    self: "UserDefinedClassVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    # _deque_iterator(deque[, index]) / _deque_reverse_iterator(deque[, index])
    # ref: dequeiter_new in Modules/_collectionsmodule.c
    name = self.value.__name__

    def deque_iterator_sig(deque: Any, index: Any = 0, /) -> tuple[Any, Any]:
        return deque, index

    try:
        deque_arg, index = deque_iterator_sig(*args, **kwargs)
    except TypeError:
        raise_args_mismatch(tx, name)
    if not isinstance(deque_arg, variables.deques.DequeVariable):
        raise_type_error(
            tx,
            f"{name}() argument 1 must be collections.deque, "
            f"not {deque_arg.python_type_name()}",
        )
    if not isinstance(index, int):
        index = index.as_python_constant()
    if self.value is deque_rev_iterator:
        cls = variables.deques.DequeReverseIteratorVariable
        snapshot = list(reversed(deque_arg.items))
    else:
        cls = variables.deques.DequeIteratorVariable
        snapshot = list(deque_arg.items)
    return cls(
        snapshot,
        deque_arg,
        deque_arg.state,
        index=index,
        mutation_type=ValueMutationNew(),
    )


def construct_partial(
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    from .user_defined import UserDefinedObjectVariable

    if not args:
        unimplemented(
            gb_type="missing args to functools.partial",
            context="",
            explanation="functools.partial requires at least one argument",
            hints=[
                "Fix the functools.partial call.",
                *graph_break_hints.USER_ERROR,
            ],
        )
    # The first arg, a callable (the ctor below will assert on types)
    fn = args[0]
    if torch._has_frozendict and isinstance(fn, variables.FrozenDictBuiltinVariable):
        variables.FrozenDictVariable.unsupported("functools.partial(frozendict)")
    rest_args = args[1:]
    if isinstance(fn, variables.functions.FunctoolsPartialVariable):
        inner_func, inner_args, inner_keywords = fn.native_fields or (
            fn.func,
            fn.args,
            fn.keywords,
        )
        if fn.dict_state_source is not None:
            # Guard the flatten decision both ways: the dict state is
            # None while the instance dict is unset, a dict once set.
            tx.output.current_tracer.traced_sources.add(fn.dict_state_source)
            install_guard(fn.dict_state_source.make_guard(GuardBuilder.TYPE_MATCH))
        # CPython fills an inner partial's functools.Placeholder slots
        # (3.14+) with the outer args. Dynamo does not model that, so
        # such partials are left wrapped.
        placeholder = getattr(functools, "Placeholder", None)
        if (
            fn.flattenable
            and not tx.output.side_effects.is_attribute_mutation(fn)
            and not (
                placeholder is not None
                and any(
                    isinstance(v := arg.realize(), UserDefinedObjectVariable)
                    and v.value is placeholder
                    for arg in inner_args
                )
            )
        ):
            # Like CPython's partial_new, merge a nested partial into
            # the new one instead of wrapping it.
            rest_args = inner_args + rest_args
            kwargs = {**inner_keywords, **kwargs}
            fn = inner_func
    # guards for the produced FunctoolsPartialVariable are installed in FunctoolsPartialVariable ctor from the
    # args and keywords
    # A partial created while tracing has no instance dict unless
    # setattr is traced on it, which the is_attribute_mutation check
    # above sees, so it is not flattened.
    return variables.functions.FunctoolsPartialVariable(  # noqa: RVT001
        fn, args=rest_args, keywords=kwargs, flattenable=True
    )


def construct_device_context_manager(
    self: "UserDefinedClassVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    variable_cls: "type[GenericDeviceVariable]",
) -> VariableTracker:
    from torch.fx.experimental.proxy_tensor import (
        _coor_current_accelerator,
        _coor_enabled,
    )

    from .ctx_manager import CurrentDeviceContextVariable
    from .tensor import CurrentDeviceVariable

    name = f"{self.value.__module__}.{self.value.__qualname__}"
    if variable_cls._accepts_device_object and isinstance(
        args[0], CurrentDeviceVariable
    ):
        # Validation only: raises when the device type does not match the
        # context manager, as eager does. The index it returns is the
        # compiling rank's, so it must not be captured.
        variable_cls._get_device_index_fn(args[0].value, optional=True)
        return CurrentDeviceContextVariable.create(args[0].value.type, self.value)
    if not args[0].is_python_constant():
        raise_type_error(tx, f"{name} requires a constant argument")
    arg = args[0].as_python_constant()
    if _coor_enabled():
        # The artifact runs on every rank, so an explicit index -- even the
        # compiling rank's own -- names a GPU that is wrong on other ranks.
        # Only an index-less device, which means the current one, may be
        # entered.
        dev = torch.device(arg) if isinstance(arg, str) else arg
        index = dev.index if isinstance(dev, torch.device) else dev
        if index is not None:
            raise CompileOnOneRankUnsupported(
                f"Cannot enter {name}({arg}) under compile_on_one_rank: an "
                "explicit device index names a specific GPU, but the compiled "
                "artifact runs on every rank.\n"
                "Next steps: pass a tensor's `.device` or an index-less device "
                "to follow the current device, or turn off "
                "compile_on_one_rank for this region."
            )
        cur = _coor_current_accelerator()
        if (
            cur is not None
            and variable_cls._accepts_device_object
            and getattr(torch.get_device_module(cur.type), "device", None) is self.value
        ):
            # Validation only, as in the CurrentDeviceVariable case above.
            variable_cls._get_device_index_fn(arg, optional=True)
            # Keep it rank-relative rather than resolving cur.index into the
            # graph. Dynamo's own reconstruct at a graph break re-enters
            # through here, so this is what stops a resumed frame from
            # pinning the compiling rank.
            return CurrentDeviceContextVariable.create(cur.type, self.value)
    return variable_cls.create(tx, arg)


def construct_context_manager(
    self: "UserDefinedClassVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    from . import TorchCtxManagerClassVariable
    from .functions import (
        BaseUserFunctionVariable,
        FunctionDecoratedByContextlibContextManagerVariable,
    )

    # graph break on any contextlib.* that it is not contextlib.contextmanager
    # Some of the APIs below are not supported because they rely on features
    # that Dynamo doesn't play well with today (i.e. contextlib.suppress)
    if self.value in (
        contextlib._AsyncGeneratorContextManager,
        contextlib.redirect_stdout,
        contextlib.redirect_stderr,
        contextlib.AsyncExitStack,
    ):
        # We are not changing the behavior of Dynamo as these function were
        # already ignored on trace_rules.py before #136033 landed
        unimplemented(
            gb_type="unsupported contextlib.* API",
            context=f"{self.value}",
            explanation=f"{self.value} not supported. This may be due to its use of "
            "context-specific operations that are not supported in "
            "Dynamo yet (i.e. Exception handling)",
            hints=[
                *graph_break_hints.SUPPORTABLE,
            ],
        )
    arg_new = args
    if self.value is contextlib._GeneratorContextManager and isinstance(
        args[0], (BaseUserFunctionVariable, TorchCtxManagerClassVariable)
    ):
        if not torch._dynamo.config.enable_trace_contextlib:
            unimplemented(
                gb_type="attempted to trace contextlib.contextmanager",
                context=f"args={args}",
                explanation="Tracing contextlib.contextmanager is disabled.",
                hints=[
                    "Set torch._dynamo.config.enable_trace_contextlib = True",
                ],
            )

        # Special treatments for certain context managers created via
        # contextlib, because
        # 1. we (pytorch) own their impls
        # 2. it's tedious to trace through them, so we effectively
        #    "allow in graph" them without sacrificing soundness.
        #
        # We would typically reach here via either
        # 1. the instance construction in `with ctx_manager(...):`:
        #    https://github.com/python/cpython/blob/3.12/Lib/contextlib.py#L301
        # 2. calling a function decorated with a context manager:
        #    https://github.com/python/cpython/blob/3.12/Lib/contextlib.py#L122
        #
        # So we basically trace through the surface part of the
        # contextlib code, and then special case the shared remaining
        # logic (the actual context manager instance construction and
        # usage later on).
        if isinstance(args[0], TorchCtxManagerClassVariable):
            fn_var = args[0]
            args_list = args[1].items  # type: ignore[union-attr,attr-defined]
            kwargs_dict = args[2].keys_as_python_constant()  # type: ignore[union-attr,attr-defined]
            return fn_var.call_function(tx, args_list, kwargs_dict)

        # Wrap UserFunctionVariable in FunctionDecoratedByContextlibContextManagerVariable
        # if the function is annotated with @contextlib.contextmanager
        # This shouldn't be necessary once generator functions are fully
        # supported in dynamo
        # pyrefly: ignore[unsupported-operation]
        arg_new = [
            FunctionDecoratedByContextlibContextManagerVariable.create(
                args[0], source=args[0].source
            )
        ] + args[1:]

    return tx.inline_user_function_return(
        VariableTracker.build(tx, polyfills.instantiate_user_defined_class_object),
        [self, *arg_new],
        kwargs,
    )
