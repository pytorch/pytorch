"""
Variables for a user's torch.autograd.Function: AutogradFunctionVariable for the
class and its instances, and AutogradFunctionContextVariable for its ctx. When
apply() needs gradients, it is traced as the higher-order op in
_hop_autograd_function.py.
"""

import dataclasses
import functools
import inspect
import types
from typing import Any, cast, NoReturn, TYPE_CHECKING

import torch
from torch._guards import Source

from .. import graph_break_hints, trace_rules, variables
from ..exc import raise_type_error, unimplemented
from ..guards import _has_tangent, GuardBuilder, install_guard
from ..source import AttrSource, GlobalStateSource
from ..utils import extract_fake_example_value, no_keywords, proxy_args_kwargs
from .base import GetSet, load_pending_mutation, Method, NO_SUCH_SUBOBJ, VariableTracker
from .constant import ConstantVariable
from .misc import (
    CallMethodVariable,
    GetAttrVariable,
    LambdaVariable,
    produce_trampoline_autograd_apply,
)
from .object_protocol import mro_attr_source
from .tuples import TupleVariable
from .user_defined import UserDefinedObjectVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


def _forward_ad_active(tx: "InstructionTranslatorBase", value: Any) -> bool:
    """Whether a forward-AD tangent can reach an `apply` on `value`.

    A dual made inside the frame (`dual_level()`, `enter_dual_level()`,
    `torch.func.jvp`) shows on the fake value. The global `_current_level` is no
    use for that: Dynamo inlines `enter_dual_level()`, so the global stays -1
    while tracing, and a live level says nothing about whether this input
    carries a tangent. Level 0 is the only one there can be, since forward AD
    does not support nesting.

    A dual graph input breaks when it is wrapped only if no functorch transform
    is active. Under one, as in jvp(vmap(compile(f))), its fake value drops the
    tangent, so when a dual level was live at frame entry, check the real value
    of every graph input, since any of them may flow into `apply`.
    """
    has_dual = False

    def visit(vt: VariableTracker) -> None:
        nonlocal has_dual
        if vt.is_tensor() and not has_dual:
            has_dual = _has_tangent(vt.as_proxy().node.meta.get("example_value"))

    VariableTracker.visit(visit, value)
    if has_dual or tx.output.dual_level < 0:
        return has_dual
    for var in tx.output.input_source_to_var.values():
        if var.is_tensor():
            grapharg = var.as_proxy().node.meta.get("grapharg")
            if grapharg is not None and _has_tangent(grapharg.example):
                return True
    return False


class AutogradFunctionVariable(VariableTracker):
    """represents a torch.autograd.Function subclass or constructed instance"""

    _nonvar_fields = {
        "fn_cls",
        "fn_cls_source",
        "represents_instance",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        fn_cls: Any,
        fn_cls_source: Source | None = None,
        represents_instance: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.fn_cls = fn_cls
        self.fn_cls_source = fn_cls_source if fn_cls_source is not None else self.source
        self.represents_instance = represents_instance

    def python_type(self) -> type:
        return type

    def get_real_python_backed_value(self) -> Any:
        if self.represents_instance:
            return NO_SUCH_SUBOBJ
        return self.fn_cls

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        if self.represents_instance:
            if inspect.getattr_static(self.fn_cls, "__hash__") is not object.__hash__:
                self._unsupported_method("__hash__")
            try:
                hash_source = self._get_raw_attribute_source(tx, "__hash__")
                if hash_source is None:
                    self._unsupported_method("__hash__")
                install_guard(hash_source.make_guard(GuardBuilder.BUILTIN_MATCH))
            except NotImplementedError:
                self._unsupported_method("__hash__")
            return super().tp_hash_impl(tx)
        if self.fn_cls_source is not None:
            try:
                install_guard(self.fn_cls_source.make_guard(GuardBuilder.CLASS_MATCH))
                return hash(self.fn_cls), False
            except NotImplementedError:
                pass
        return hash(self.fn_cls), True

    def call_obj_hasattr(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> "ConstantVariable":
        if self.fn_cls_source is None:
            return super().call_obj_hasattr(tx, name)
        install_guard(
            self.fn_cls_source.make_guard(
                functools.partial(GuardBuilder.HASATTR, attr=name)
            )
        )
        return variables.ConstantVariable.create(hasattr(self.fn_cls, name))

    def _resolve_kwargs(
        self,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
        is_setup_ctx_defined: bool,
    ) -> list[VariableTracker] | None:
        """Resolve kwargs to positional args using forward().__code__.

        Uses co_varnames/co_argcount directly to match the C++
        resolve_kwargs_to_positional in python_function.cpp.
        Keyword-only args are not resolved; callers should graph break.
        """
        fn = self.fn_cls.forward
        code = fn.__code__
        has_ctx = not is_setup_ctx_defined
        param_offset = 1 if has_ctx else 0
        param_names = list(code.co_varnames[param_offset : code.co_argcount])

        for name in kwargs:
            if name not in param_names:
                return None
            if param_names.index(name) < len(args):
                raise TypeError(f"forward() got multiple values for argument '{name}'")

        max_idx = max(
            (param_names.index(name) for name in kwargs),
            default=len(args) - 1,
        )

        result: list[VariableTracker] = list(args)
        for i in range(len(args), max_idx + 1):
            name = param_names[i]
            if name in kwargs:
                result.append(kwargs[name])
            else:
                raise TypeError(
                    f"forward() missing required argument: '{name}' (position {i})"
                )
        return result

    _inherited_setup_context_guard = staticmethod(
        functools.partial(
            GuardBuilder.ID_MATCH,
            recompile_hint=(
                "This torch.autograd.Function.apply call uses the inherited "
                "setup_context, so forward receives ctx (a "
                "torch.autograd.function.FunctionCtx). Dynamo guards the exact "
                "setup_context method because a custom method would change how "
                "forward is called. This check also runs under torch.no_grad()."
            ),
        ),
    )
    _overridden_setup_context_guard = staticmethod(
        functools.partial(
            GuardBuilder.ID_MATCH,
            recompile_hint=(
                "This torch.autograd.Function.apply call uses a custom "
                "setup_context, so forward receives no ctx. When this call tracks "
                "gradients, setup_context prepares ctx (a "
                "torch.autograd.function.FunctionCtx) for backward. Dynamo guards "
                "the exact setup_context function because replacing it could "
                "change the forward or backward path. This check also runs under "
                "torch.no_grad(), even if the replacement is another custom method."
            ),
        ),
    )

    def call_apply(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from torch.autograd.function import _bind_default_args

        from .builder import VariableBuilder

        setup_context, is_setup_ctx_defined = self._guard_setup_context()
        self._check_vmap_rule()

        # Use the same signature binding as eager Function.apply, including
        # bound methods and decorators exposing the original signature.
        if is_setup_ctx_defined:
            source = self.fn_cls_source and AttrSource(self.fn_cls_source, "forward")
            fn_vt = VariableTracker.build(
                tx, self.fn_cls.forward, source=source, realize=True
            )
            kw_vt = variables.ConstDictVariable(
                {ConstantVariable.create(k): v for k, v in kwargs.items()}
            )
            bind = VariableBuilder.create_internal_user_function(_bind_default_args)
            bound = bind.call_function(tx, [fn_vt, TupleVariable(args), kw_vt], {})
            positional, keywords = bound.unpack_var_sequence(tx)
            args = positional.unpack_var_sequence(tx)
            kwargs = cast(
                variables.ConstDictVariable, keywords
            ).keys_as_python_constant()

        if kwargs:
            resolved = self._resolve_kwargs(args, kwargs, is_setup_ctx_defined)
            if resolved is None:
                unimplemented(
                    gb_type="autograd_function_kwonly_args",
                    context=f"forward() has keyword-only args: {set(kwargs) - set(self.fn_cls.forward.__code__.co_varnames)}",
                    explanation="autograd.Function.apply does not support keyword-only arguments in forward().",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )
            args = resolved
            kwargs = {}

        requires_grad = self._requires_grad(tx, args, kwargs)
        self._check_custom_jvp(tx, args, kwargs, requires_grad)
        if requires_grad and torch.is_grad_enabled():
            return self._call_autograd_function_apply(
                tx, args, kwargs, setup_context, is_setup_ctx_defined
            )
        return self._inline_forward(
            tx, args, kwargs, setup_context, is_setup_ctx_defined
        )

    def _guard_setup_context(self) -> tuple[Any, bool]:
        from torch.autograd.function import _SingleLevelFunction

        setup_ctx_src = (
            AttrSource(self.fn_cls_source, "setup_context")
            if self.fn_cls_source is not None
            else None
        )
        setup_context = self.fn_cls.setup_context
        is_setup_ctx_defined = setup_context is not _SingleLevelFunction.setup_context
        if setup_ctx_src is not None:
            # Function.apply changes calling conventions based on whether
            # setup_context is the exact inherited implementation.
            guard_fn = (
                self._overridden_setup_context_guard
                if is_setup_ctx_defined
                else self._inherited_setup_context_guard
            )
            install_guard(setup_ctx_src.make_guard(guard_fn))
        return setup_context, is_setup_ctx_defined

    def _check_vmap_rule(self) -> None:
        if torch._C._are_functorch_transforms_active():
            from torch._C._functorch import TransformType
            from torch._functorch.autograd_function import has_overridden_vmap_rule
            from torch._functorch.pyfunctorch import (
                retrieve_current_functorch_interpreter,
            )

            # Under vmap, Function.apply goes through custom_function_call_vmap.
            # Inlining forward matches it only for generate_vmap_rule=True; a
            # vmap staticmethod (and its output checks) is not traced.
            interpreter = retrieve_current_functorch_interpreter()
            if interpreter.key() == TransformType.Vmap and (
                not self.fn_cls.generate_vmap_rule
                or has_overridden_vmap_rule(self.fn_cls)
            ):
                unimplemented(
                    gb_type="autograd.Function without a generated vmap rule under vmap",
                    context=f"call_apply {self}",
                    explanation=f"vmap over {self.fn_cls.__name__} runs custom_function_call_vmap, which Dynamo only models for generate_vmap_rule=True without a vmap staticmethod.",
                    hints=[
                        "Use generate_vmap_rule=True if the generated rule is enough.",
                        *graph_break_hints.SUPPORTABLE,
                    ],
                )

    def _requires_grad(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> bool:
        requires_grad = False

        def visit(vt: VariableTracker) -> None:
            nonlocal requires_grad
            if vt.is_tensor():
                # type: ignore[attr-defined]
                if vt.requires_grad is not False:
                    requires_grad = True
            if isinstance(vt, variables.NNModuleVariable):
                if vt.is_training(tx):
                    requires_grad = True

        VariableTracker.visit(visit, (args, kwargs))
        return requires_grad

    def _check_custom_jvp(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
        requires_grad: bool,
    ) -> None:
        # Forward-mode duals carry requires_grad=False, so the branch below is
        # not taken under forward AD. Check the custom jvp here instead, or
        # tracing forward() inline would silently swap it for the default
        # forward-AD rules of the primitives it decomposes into.
        jvp_fn = self.fn_cls.jvp  # type: ignore[attr-defined]
        if jvp_fn is not torch.autograd.Function.jvp:
            reverse_ad = requires_grad and torch.is_grad_enabled()
            if reverse_ad or _forward_ad_active(tx, (args, kwargs)):
                unimplemented(
                    gb_type="Unsupported custom jvp",
                    context=f"call_apply {self} {args} {kwargs}",
                    explanation="Dynamo does not support tracing "
                    "`torch.autograd.Function` subclasses that define "
                    "a custom `jvp` method.",
                    hints=[
                        "Remove the custom `jvp` method if possible.",
                        *graph_break_hints.SUPPORTABLE,
                    ],
                )
            # Not breaking relied on no graph input carrying a tangent, which
            # nothing guards by default. Pin the dual level, and if one is
            # already live, that every input is still not dual, so a later dual
            # input recompiles instead of reusing a graph that inlined forward()
            # and dropped the jvp.
            install_guard(GlobalStateSource().make_guard(GuardBuilder.DUAL_LEVEL))
            if tx.output.dual_level >= 0:
                for source, var in tx.output.input_source_to_var.items():
                    if var.is_tensor():
                        install_guard(source.make_guard(GuardBuilder.NO_TANGENT_MATCH))

    def _call_autograd_function_apply(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
        setup_context: Any,
        is_setup_ctx_defined: bool,
    ) -> VariableTracker:
        source = self.fn_cls_source

        from torch._functorch.autograd_function import (
            autograd_function_forward_rewritten,
        )

        forward_fn = self.fn_cls.forward

        if is_setup_ctx_defined:
            # If setup_context is defined, we generate a new forward function which includes
            # the original forward and setup_context function, and trace the new forward function.
            forward_fn = autograd_function_forward_rewritten(
                self.fn_cls.forward, setup_context
            )
            # The forward points to a new function now, so we can't use the
            # old source. Later on, we guard specifically on
            # is_setup_ctx_defined
            source = None

        vjp_fn = self.fn_cls.vjp  # type: ignore[attr-defined]
        if vjp_fn is not torch.autograd.Function.vjp:
            unimplemented(
                gb_type="Unsupported custom vjp",
                context=f"call_apply {self} {args} {kwargs}",
                explanation="Dynamo does not support tracing "
                "`torch.autograd.Function` subclasses that define "
                "a custom `vjp` method.",
                hints=[
                    "Remove the custom `vjp` method if possible.",
                    "Use standard `backward` instead if applicable.",
                    *graph_break_hints.SUPPORTABLE,
                ],
            )

        from ._hop_autograd_function import AutogradFunctionApplyVariable

        if source is None and not is_setup_ctx_defined:
            source = AttrSource(
                tx.import_source(self.fn_cls.__module__), self.fn_cls.__name__
            )
        apply_source = source and AttrSource(source, member="apply")
        val = AutogradFunctionApplyVariable(  # noqa: RVT001
            forward_fn,
            self.fn_cls.backward,
            source,
            source=apply_source,
        ).call_function(tx, args, kwargs)
        if self.fn_cls_source and is_setup_ctx_defined:
            fwd_src = AttrSource(self.fn_cls_source, "forward")
            install_guard(fwd_src.make_guard(GuardBuilder.CLOSURE_MATCH))
            setup_ctx_src = AttrSource(self.fn_cls_source, "setup_context")
            install_guard(setup_ctx_src.make_guard(GuardBuilder.CLOSURE_MATCH))

        return val

    def _inline_forward(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
        setup_context: Any,
        is_setup_ctx_defined: bool,
    ) -> VariableTracker:
        from .builder import VariableBuilder

        if self.fn_cls_source:
            source = AttrSource(self.fn_cls_source, "forward")
        else:
            source = None

        fn = self.fn_cls.forward
        ctx = AutogradFunctionContextVariable.create(tx, args, kwargs)
        if not is_setup_ctx_defined:
            args = [ctx, *args]
        if isinstance(fn, types.FunctionType):
            fn_vt = VariableTracker.build(tx, fn, source=source, realize=True)
            result = fn_vt.call_function(tx, args, kwargs)
        elif isinstance(fn, types.MethodType):
            result = variables.UserMethodVariable(
                VariableBuilder.create_internal_user_function(
                    fn.__func__, source=source and AttrSource(source, "__func__")
                ),
                VariableTracker.build(tx, self.fn_cls),
                source=source,
            ).call_function(tx, args, kwargs)
        else:
            unimplemented(
                gb_type="Non-function or method in subclass of torch.autograd.Function",
                context=f"call_apply {self} {args} {kwargs}",
                explanation="Dynamo requires the `forward` attribute of a "
                "`torch.autograd.Function` subclass to be a standard Python "
                f"function or method. Found type `{type(fn).__name__}` instead.",
                hints=[
                    "Ensure the `forward` method is defined as a regular "
                    "function or instance method."
                ],
            )

        if is_setup_ctx_defined:
            # setup_context can mark returned inputs dirty even without a backward.
            setup_ctx_src = self.fn_cls_source and AttrSource(
                self.fn_cls_source, "setup_context"
            )
            setup_vt = VariableTracker.build(
                tx, setup_context, source=setup_ctx_src, realize=True
            )
            setup_vt.call_function(tx, [ctx, TupleVariable(args), result], {})

        def tensor_id(arg: VariableTracker) -> int | None:
            # Match Dynamo's "is" comparison. In-place operations can produce a
            # different proxy for the same tensor. NumPy trackers aren't tensors.
            if arg.is_tensor() and issubclass(arg.python_type(), torch.Tensor):
                return id(extract_fake_example_value(arg.as_proxy().node))
            return None

        inputs = {tensor_id(arg) for arg in args}
        dirty = set()
        if isinstance(ctx, AutogradFunctionContextVariable) and ctx.dirty_tensors:
            dirty = {tensor_id(arg) for arg in ctx.dirty_tensors}

        def wrap_input(output: VariableTracker) -> VariableTracker:
            # See _process_backward_mode_ad in torch/csrc/autograd/custom_function.cpp.
            key = tensor_id(output)
            if key is None or key not in inputs:
                return output
            if isinstance(output, variables.TensorVariable) and output.requires_grad:
                return output.call_method(tx, "detach", [], {})
            if key in dirty:
                return output
            from .higher_order_ops import dynamo_enable_grad

            with dynamo_enable_grad(tx, False):
                return output.call_method(tx, "view_as", [output], {})

        if isinstance(result, TupleVariable):
            return TupleVariable([wrap_input(item) for item in result.items])
        return wrap_input(result)

    def call_backward(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        fn = self.fn_cls.backward
        if (
            type(args[0].value)  # type: ignore[attr-defined]
            is not torch._dynamo.external_utils.FakeBackwardCFunction
        ):
            raise AssertionError(
                f"Expected FakeBackwardCFunction, got {type(args[0].value)}"
            )
        if not isinstance(fn, types.FunctionType):
            raise AssertionError(f"Expected FunctionType, got {type(fn)}")
        if self.source is None:
            raise AssertionError("AutogradFunctionVariable requires a source")
        fn_source = AttrSource(self.source, "backward")
        fn_vt = VariableTracker.build(tx, fn, source=fn_source, realize=True)
        return fn_vt.call_function(tx, args, kwargs)

    def apply(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builder import wrap_fx_proxy

        if trace_rules.is_callable_allowed(self.fn_cls):
            trampoline_autograd_apply = produce_trampoline_autograd_apply(self.fn_cls)
            return wrap_fx_proxy(
                tx=tx,
                proxy=tx.output.create_proxy(
                    "call_function",
                    trampoline_autograd_apply,
                    *proxy_args_kwargs(args, kwargs),
                ),
            )
        return self.call_apply(tx, args, kwargs)

    def backward(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self.call_backward(tx, args, kwargs)

    tp_methods = {
        "apply": Method(apply),
        "backward": Method(backward),
    }

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> "AutogradFunctionVariable":
        return cast(
            AutogradFunctionVariable,
            self.clone(
                source=None,
                source_location=None,
                mutation_type=None,
                dict_vt=None,
                represents_instance=True,
            ),
        )

    def _resolve_staticmethod(
        self,
        obj: Any,
        source: Source | None,
        descriptor_source: Source | None,
        name: str,
    ) -> VariableTracker:
        func = obj.__get__(self.fn_cls)
        traced = trace_rules.lookup(func)
        if traced is None:
            unimplemented(
                gb_type="Unsupported callable in torch.autograd.Function staticmethod",
                context=f"{self.fn_cls.__qualname__}.{name}",
                explanation="Dynamo could not determine how to trace a staticmethod "
                "on a torch.autograd.Function subclass.",
                hints=["Use a standard function or another supported callable."],
            )
        if source is None or descriptor_source is None:
            return traced(func)  # type: ignore[misc]

        # create_with_source can guard the function's code, but callers also
        # observe function identity (for example, setup_context comparisons).
        func_source = AttrSource(descriptor_source, "__func__")
        install_guard(source.make_guard(GuardBuilder.ID_MATCH))
        install_guard(func_source.make_guard(GuardBuilder.ID_MATCH))
        return traced.create_with_source(  # type: ignore[attr-defined]
            func, source=func_source
        )

    def _get_raw_attribute_source(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> Source | None:
        if self.fn_cls_source is None:
            return None

        source = mro_attr_source(tx, self.fn_cls, self.fn_cls_source, name)
        if source is not None:
            install_guard(source.make_guard(GuardBuilder.TYPE_MATCH))
        return source

    def _unsupported_method(self, name: str) -> NoReturn:
        unimplemented(
            gb_type="Unsupported autograd.Function method",
            context=f"call_method {self} {name}",
            explanation="Dynamo does not support calling the method "
            f"`{name}` directly on the `torch.autograd.Function` "
            "instance. Supported methods include `apply`, `backward`, "
            "static methods, and class methods.",
            hints=[
                "Ensure the method is decorated with `@staticmethod` "
                "or `@classmethod` if it's meant to be called on the class.",
            ],
        )

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        source = AttrSource(self.source, name) if self.source is not None else None

        if name == "apply":
            return CallMethodVariable(self, name, source=source)

        if source is None:
            return GetAttrVariable(self, name)

        try:
            obj = inspect.getattr_static(self.fn_cls, name)
        except AttributeError:
            unimplemented(
                gb_type="Missing attribute on torch.autograd.Function subclass",
                context=f"{self.fn_cls.__qualname__}.{name}",
                explanation="Dynamo could not statically resolve an attribute "
                "access on a torch.autograd.Function subclass.",
                hints=[
                    "Define the missing autograd.Function attribute before compiling."
                ],
            )

        if type(obj) is staticmethod:
            descriptor_source = self._get_raw_attribute_source(tx, name)
            if descriptor_source is None:
                self._unsupported_method(name)
            return self._resolve_staticmethod(obj, source, descriptor_source, name)
        elif type(obj) is classmethod:
            return GetAttrVariable(self, name, py_type=types.MethodType, source=source)

        return super().tp_getattro_impl(tx, name)

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # apply is a C method and backward is a @staticmethod, so they would
        # not reach the Method handlers through the branches below.
        if name in self.tp_methods:
            return super().call_method(tx, name, args, kwargs)

        source = (
            AttrSource(self.fn_cls_source, name)
            if self.fn_cls_source is not None
            else None
        )
        try:
            obj = inspect.getattr_static(self.fn_cls, name)
        except AttributeError:
            obj = None

        if type(obj) is staticmethod:
            descriptor_source = self._get_raw_attribute_source(tx, name)
            if descriptor_source is not None:
                return self._resolve_staticmethod(
                    obj, source, descriptor_source, name
                ).call_function(tx, args, kwargs)
        elif type(obj) is classmethod:
            descriptor_source = self._get_raw_attribute_source(tx, name)
            if descriptor_source is not None:
                func_source = AttrSource(descriptor_source, "__func__")
                install_guard(func_source.make_guard(GuardBuilder.ID_MATCH))
                return variables.UserMethodVariable(
                    variables.UserFunctionVariable.create_with_source(
                        obj.__func__, func_source
                    ),
                    self,
                    source=source,
                ).call_function(tx, args, kwargs)

        self._unsupported_method(name)


@dataclasses.dataclass
class SavedTensorBox:
    tensors: list[VariableTracker] = dataclasses.field(default_factory=list)


class AutogradFunctionContextVariable(UserDefinedObjectVariable):
    """
    Tracks an autograd.Function() context using mutation tracking in side_effects.py
    """

    _nonvar_fields = {
        "proxy",
        "inference",
        "saved_tensors",
        "output_grad_dtypes",
        *UserDefinedObjectVariable._nonvar_fields,
    }

    def __init__(
        self,
        value: Any,
        value_type: type | None = None,
        inference: bool = False,
        saved_tensors: Any | None = None,
        non_differentiable: Any | None = None,
        dirty_tensors: list[VariableTracker] | None = None,
        output_grad_dtypes: tuple[torch.dtype | None, ...] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(value=value, value_type=value_type, **kwargs)
        self.inference = inference
        self.saved_tensors = saved_tensors
        self.non_differentiable = non_differentiable
        self.dirty_tensors = dirty_tensors
        self.output_grad_dtypes = output_grad_dtypes

    # _FunctionBase.needs_input_grad is a writable getset. apply() seeds it as an
    # instance-dict entry, so user writes go there too and reads see them;
    # without a pending entry the read falls through to tp_getattro_impl.
    def _get_needs_input_grad(
        self, tx: "InstructionTranslatorBase"
    ) -> VariableTracker | None:
        return load_pending_mutation(tx, self, "needs_input_grad")

    def _set_needs_input_grad(
        self, tx: "InstructionTranslatorBase", value: VariableTracker | None
    ) -> VariableTracker:
        # setNeedsInputGrad stores NULL for del, which the getter reads as None.
        if value is None:
            value = ConstantVariable.create(None)
        se = tx.output.side_effects
        se.store_instance_dict_attr(self, "needs_input_grad", value)
        return ConstantVariable.create(None)

    tp_getset = {
        "needs_input_grad": GetSet(_get_needs_input_grad, _set_needs_input_grad)
    }

    @staticmethod
    def create(
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker] | None = None,
        kwargs: dict[str, VariableTracker] | None = None,
    ) -> VariableTracker:
        out = tx.output.side_effects.track_object_new(
            None,
            torch.autograd.function.FunctionCtx,
            functools.partial(
                AutogradFunctionContextVariable,
                inference=True,
                saved_tensors=SavedTensorBox(),
            ),
            {},
        )
        if args and not kwargs:
            # The real apply() populates ctx.needs_input_grad; mirror it as a
            # regular attribute store so reads and user writes both flow
            # through the generic side_effects machinery.
            # pyrefly: ignore [missing-attribute]
            needs_input_grad = tuple(x.is_tensor() and x.requires_grad for x in args)
            tx.output.side_effects.store_instance_dict_attr(
                out, "needs_input_grad", ConstantVariable.create(needs_input_grad)
            )
        return out

    def as_proxy(self) -> Any:
        # type: ignore[attr-defined]
        if self.proxy is None:
            unimplemented(
                gb_type="proxy not set",
                context=f"as_proxy {self}",
                explanation="Dynamo requires the autograd.Function context "
                "to be initialized with a proxy.",
                hints=[*graph_break_hints.DYNAMO_BUG],
            )
        # type: ignore[attr-defined]
        return self.proxy

    def mark_non_differentiable(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        no_keywords(tx, "mark_non_differentiable", kwargs)
        self.non_differentiable = proxy_args_kwargs(args, {})[0]
        return variables.ConstantVariable.create(None)

    def mark_dirty(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        no_keywords(tx, "mark_dirty", kwargs)
        if not self.inference:
            unimplemented(
                gb_type="Unsupported autograd.Function context `mark_dirty`",
                context=f"call_method {self} mark_dirty",
                explanation="Dynamo only supports tracing ctx.mark_dirty "
                "inside autograd.Function.apply.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        self.dirty_tensors = args
        return variables.ConstantVariable.create(None)

    def set_output_grad_dtype(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        no_keywords(tx, "set_output_grad_dtype", kwargs)
        dtypes = (
            tuple(arg.as_python_constant() for arg in args)
            if all(arg.is_python_constant() for arg in args)
            else None
        )
        if (
            getattr(self, "proxy", None) is None
            or self.output_grad_dtypes is not None
            or dtypes is None
            or not all(d is None or isinstance(d, torch.dtype) for d in dtypes)
        ):
            unimplemented(
                gb_type="Unsupported autograd.Function context `set_output_grad_dtype`",
                context=f"call_method {self} set_output_grad_dtype {args}",
                explanation="Dynamo only supports tracing a single "
                "ctx.set_output_grad_dtype call with constant torch.dtype or "
                "None arguments inside autograd.Function.apply.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        self.output_grad_dtypes = dtypes
        return variables.ConstantVariable.create(None)

    def save_for_backward(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if self.saved_tensors is None:
            unimplemented(
                gb_type="Unsupported autograd.Function context `save_for_backward`",
                context=f"call_method {self} save_for_backward",
                explanation="Dynamo requires the `saved_tensors` attribute "
                "to be initialized on the `autograd.Function` context object.",
                hints=[
                    "Ensure that the `saved_tensors` attribute is properly "
                    "initialized before calling `save_for_backward`. "
                    "`save_for_backward` only supported on a newly constructed `torch.autograd.function.FunctionCtx`.",
                ],
            )
        if self.saved_tensors is None:
            raise AssertionError(
                "saved_tensors must be initialized before save_for_backward"
            )
        if not self.inference:
            if kwargs or not self.source:
                raise_type_error(
                    tx, "save_for_backward() requires a source and no keyword arguments"
                )
            tx.output.side_effects.track_save_for_backward(self, args)

        # In eager mode, multiple calls to .save_for_backward() will overwrite previous calls.
        if len(self.saved_tensors.tensors) > 0:
            # pyrefly: ignore [implicit-any]
            self.saved_tensors.tensors = []
        for arg in args:
            self.saved_tensors.tensors.append(arg)
        return variables.ConstantVariable.create(None)

    tp_methods = {
        "mark_non_differentiable": Method(mark_non_differentiable),
        "mark_dirty": Method(mark_dirty),
        "save_for_backward": Method(save_for_backward),
        "set_output_grad_dtype": Method(set_output_grad_dtype),
    }

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        if name in [
            "save_for_backward",
            "mark_dirty",
            "mark_non_differentiable",
            "set_output_grad_dtype",
        ]:
            return LambdaVariable(
                lambda *args, **kwargs: self.call_method(tx, name, list(args), kwargs)
            )
        if name == "dirty_tensors":
            if self.dirty_tensors is None:
                return variables.ConstantVariable.create(None)
            return variables.TupleVariable(list(self.dirty_tensors))
        if name == "saved_tensors" and self.saved_tensors is not None:
            return variables.TupleVariable(list(self.saved_tensors.tensors))

        return super().tp_getattro_impl(tx, name)
