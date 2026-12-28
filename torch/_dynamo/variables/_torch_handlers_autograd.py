"""
Handlers for ``torch.autograd.grad`` and the other functions that work on the
autograd graph.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

from .. import graph_break_hints, polyfills, variables
from ..exc import unimplemented
from ..guards import GuardBuilder, install_guard
from ..utils import proxy_args_kwargs
from . import ConstantVariable
from ._autograd_grad_args import (
    _check_for_gradient_edge,
    _collect_all_grad_fns,
    _collect_placeholder_nodes,
    _collect_tensors_with_sources,
)
from ._torch_handlers_registry import TorchHandlerRegistry
from .base import VariableTracker
from .builder import wrap_fx_proxy
from .lists import TupleVariable
from .torch import _create_internal_torch_function


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

registry = TorchHandlerRegistry()
register = registry.register


@register(torch.ops.inductor.accumulate_grad_.default)
def handle_accumulate_grad_(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    if len(args) == 2 and not kwargs:
        variable, new_grad = args
        if isinstance(variable, variables.LazyVariableTracker):
            variable = variable.realize()
        if not variable.is_tensor():
            raise AssertionError(
                "Expected first argument to accumulate_grad_ to be a tensor"
            )
        variable_grad = variable.tp_getattro_impl(tx, "grad")
        updated_grad = tx.inline_user_function_return(
            VariableTracker.build(tx, polyfills.accumulate_grad),
            [variable, variable_grad, new_grad],
            kwargs,
        )
        updated_grad = updated_grad.clone(source=None, mutation_type=None)
        tx.output.side_effects.store_attr(variable, "grad", updated_grad)
        return ConstantVariable.create(None)
    if len(args) == 3 and not kwargs:
        variable, variable_grad, new_grad = args
        if isinstance(variable, variables.LazyVariableTracker):
            variable = variable.realize()
        if not variable.is_tensor():
            raise AssertionError(
                "Expected first argument to accumulate_grad_ to be a tensor"
            )
        updated_grad = tx.inline_user_function_return(
            VariableTracker.build(tx, polyfills.accumulate_grad_no_alias),
            [variable, variable_grad, new_grad],
            kwargs,
        )
        tx.output.side_effects.store_attr(
            variable,
            "grad",
            updated_grad.clone(source=None, mutation_type=None),
        )
        return updated_grad
    return tx.inline_user_function_return(
        VariableTracker.build(tx, polyfills.accumulate_grad_no_alias),
        list(args),
        kwargs,
    )


@register(torch.utils.hooks.BackwardHook)
def handle_backward_hook(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    return variables.BackwardHookVariable.create(tx, *args, **kwargs)


@register(torch._C._autograd._unsafe_set_version_counter)
def handle_unsafe_set_version_counter(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker:
    from ..tensor_version_op import _unsafe_set_version_counter

    return _create_internal_torch_function(_unsafe_set_version_counter).call_function(
        tx, [*args], kwargs
    )


@register(torch.autograd.grad)
def handle_autograd_grad(self, tx: "InstructionTranslatorBase", *args, **kwargs):
    """
    Handle torch.autograd.grad() calls within compiled regions.

    NOTE [Tracing autograd.grad in dynamo]

    We validate two things:

    1. External grad_fns cannot be consumed: The grad_fn on external inputs
       could change at runtime, so we would need to guard on it if we wanted
       to trace through it. For now, we reject this case.
       We compute "consumed" grad_fns (reachable from outputs, excluding
       autograd.grad inputs parameter) and verify no graph input's grad_fn is in this set.

    2. Returned tensors cannot have consumed grad_fns: If autograd.grad
       consumes a grad_fn and we return a tensor connected to it, the user
       would get "backward through graph a second time" error. We track
       consumed grad_fns and check at output time. If violated, we retry
       with a graph break at autograd.grad.

    Safe vs Unsafe Cases:

    Case 1 - Safe (external tensor is autograd.grad input):
        x = torch.randn(4, requires_grad=True)
        external = x * 2  # has external grad_fn

        @torch.compile
        def fn(external_input):
            loss = external_input.sum()
            return torch.autograd.grad(loss, external_input)

        Safe because autograd.grad stops at external_input, never consuming
        its external grad_fn.

    Case 2 - Unsafe (external grad_fn in path):
        @torch.compile
        def fn(external_input):
            loss = mod(external_input).sum()
            return torch.autograd.grad(loss, mod.weight)

        Unsafe because autograd.grad must traverse through external_input's
        grad_fn to reach mod.weight. The external grad_fn could change at
        runtime, so we would need to guard on it (like AOTAutograd does).
        For now, we reject this case.

    Case 3 - Unsafe (returning tensor with consumed grad_fn):
        @torch.compile
        def fn(x):
            y = x * 2
            grad = torch.autograd.grad(y.sum(), x)
            return y, grad  # y's grad_fn was consumed!

        Unsafe because y's grad_fn was consumed by autograd.grad. Trying to
        backward through y later would error.
    """
    from .. import compiled_autograd, config
    from .builder import wrap_fx_proxy
    from .constant import ConstantVariable
    from .dicts import ConstDictVariable, OrderedDictVariable
    from .lists import BaseListVariable
    from .tensor import _contains_graph_intermediate, TensorVariable

    if not config.trace_autograd_ops:
        inputs = args[1] if len(args) >= 2 else kwargs.get("inputs")
        skip_frame = (
            _contains_graph_intermediate(inputs) or tx.has_live_graph_intermediate()
        )
        # AOTAutograd does not preserve relationships between outputs of
        # a compiled prefix. Skip this invocation if eager grad targets an
        # intermediate or another differentiable intermediate stays live.
        unimplemented(
            gb_type="using `torch.autograd.grad` with `torch._dynamo.config.trace_autograd_ops=False`",
            context=f"trace_autograd_ops={config.trace_autograd_ops}",
            explanation=(
                "Attempted to call `torch.autograd.grad` with config "
                "`torch._dynamo.config.trace_autograd_ops` set to `False`."
            ),
            hints=[
                "Change `torch._dynamo.config.trace_autograd_ops` to `True`.",
            ],
            skip_frame=skip_frame,
            preserve_skip_frame_after_inline=skip_frame,
            apply_to_code=not skip_frame,
        )

    # Graph break if we detected on a previous attempt that autograd.grad
    # consumed grad_fns of returned tensors. This gives better compile
    # coverage than failing the entire compile.
    if tx.speculation_log.graph_break_on_autograd_grad:
        leaked = tx.speculation_log.autograd_grad_leaked_tensors
        leaked_str = ", ".join(leaked) if leaked else "unknown"
        unimplemented(
            gb_type="autograd.grad consumed returned tensor's grad_fn",
            context=f"Leaked output tensors: {leaked_str}",
            explanation=(
                "torch.autograd.grad() consumes grad_fns that are needed by tensors "
                "returned from this compiled function. This would cause 'backward "
                "through graph a second time' errors.\n"
                f"  The following returned tensors have consumed grad_fns: {leaked_str}"
            ),
            hints=[
                f"Detach the problematic tensor(s) before returning: e.g. `{leaked[0]}.detach()`"
                if leaked
                else "Call .detach() on the tensor before returning.",
                "If you need to backward through the returned tensor, use retain_graph=True in autograd.grad().",
            ],
        )

    # Graph break if compiled_autograd is enabled.
    # Compiled autograd has limitations (e.g., view_fn in CopySlices)
    # that would cause errors during fake tensor execution.
    if compiled_autograd.compiled_autograd_enabled:
        unimplemented(
            gb_type="autograd.grad with compiled autograd",
            context="compiled_autograd is currently enabled",
            explanation=(
                "torch.autograd.grad() inside torch.compile is not supported when "
                "compiled autograd is enabled. These two features have conflicting "
                "requirements for how the autograd graph is traced."
            ),
            hints=[
                "Disable compiled autograd by removing the compiled_autograd context manager.",
                "Or move the autograd.grad() call outside the torch.compile region.",
                "Or restructure your code so autograd.grad() and compiled_autograd don't overlap.",
            ],
        )

    inputs_var = args[1] if len(args) >= 2 else kwargs.get("inputs")
    inputs_mapping_keys = None
    result_type = (
        OrderedDictVariable
        if isinstance(inputs_var, OrderedDictVariable)
        else ConstDictVariable
    )
    if isinstance(inputs_var, variables.MappingProxyVariable) and inputs_var.source:
        unimplemented(
            gb_type="autograd inputs from an external mapping proxy",
            context="",
            explanation="Dynamo cannot identify the underlying mapping or its items/values overrides.",
            hints=["Construct the mapping proxy inside the compiled region."],
            skip_frame=True,
            preserve_skip_frame_after_inline=True,
        )
    if inputs_var is not None and issubclass(inputs_var.python_type(), Mapping):
        if isinstance(inputs_var, OrderedDictVariable) and inputs_var.source:
            install_guard(
                inputs_var.source.make_guard(GuardBuilder.ORDERED_DICT_KEYS_MATCH)
            )
        keys_and_values = tx.inline_user_function_return(
            VariableTracker.build(tx, polyfills.unpack_mapping_keys_and_values),
            [inputs_var],
            {},
        )
        keys, inputs_as_tuple = keys_and_values.unpack_var_sequence(tx)
        inputs_mapping_keys = keys.unpack_var_sequence(tx)  # key VTs for `zip`
        if len(args) >= 2:
            args = (args[0], inputs_as_tuple, *args[2:])
        else:
            kwargs = {**kwargs, "inputs": inputs_as_tuple}

    # Check for external GradientEdge objects in outputs and inputs args
    # if there is it will be a graph break
    if len(args) >= 1:
        _check_for_gradient_edge(args[0], "outputs")
    if len(args) >= 2:
        _check_for_gradient_edge(args[1], "inputs")

    # Collect external grad_fn objects from graph inputs, along with their sources.
    # We need to collect ALL grad_fns associated with each input tensor:
    # - Direct grad_fn, base tensor's grad_fn (for views)
    # - Inner tensors (for subclasses)
    external_grad_fns: set[torch.autograd.graph.Node] = set()
    # Map grad_fn -> source name for better error messages
    grad_fn_to_source: dict[torch.autograd.graph.Node, str] = {}
    for var in tx.output.input_source_to_var.values():
        if isinstance(var, TensorVariable):
            fake_tensor = var.as_proxy().node.meta.get("example_value")
            if not isinstance(fake_tensor, torch.Tensor):
                raise AssertionError(
                    f"Expected fake_tensor to be a torch.Tensor, got {type(fake_tensor)}"
                )
            tensor_grad_fns = _collect_all_grad_fns(fake_tensor)
            external_grad_fns.update(tensor_grad_fns)
            # Track source name for error messages
            if var.source is not None:
                for gf in tensor_grad_fns:
                    grad_fn_to_source[gf] = var.source.name

    # Collect tensors from outputs and inputs args
    from ..output_graph import collect_reachable_grad_fns

    outputs_with_sources = (
        _collect_tensors_with_sources(args[0]) if len(args) >= 1 else []
    )
    inputs_with_sources = (
        _collect_tensors_with_sources(args[1]) if len(args) >= 2 else []
    )

    # Collect grad_fns from the autograd.grad inputs tensors to use as stop points.
    # For non-leaf tensors: we stop at their grad_fn
    # For leaf tensors (requires_grad=True, grad_fn=None): we don't add anything here,
    # but this is fine because their AccumulateGrad is created during fake tensor
    # tracing and is not in external_grad_fns, so it won't trigger a false positive.
    inputs_grad_fns: set[torch.autograd.graph.Node] = set()
    for tensor, _ in inputs_with_sources:
        if isinstance(tensor, torch.Tensor) and tensor.grad_fn is not None:
            inputs_grad_fns.add(tensor.grad_fn)

    # Collect all consumed grad_fns that are reachable from outputs, stopping at inputs.
    #
    # Note: Do not try to "optimize" by only checking inputs in the `inputs` arg.
    # Without guarding on the autograd graph, we can't distinguish:
    #   Case 1: x, y are independent leaves -> OK, y's path not consumed
    #   Case 2: y = x * 2 (y.grad_fn external) -> BAD, we hit external grad_fn
    # Since the same compiled code could be called with either, we must check
    # ALL graph inputs for external grad_fns.
    consumed_grad_fns = collect_reachable_grad_fns(
        outputs_with_sources, stop_at=inputs_grad_fns
    )

    # Check if any graph input's grad_fn is in the consumed set.
    # If so, autograd.grad would need to traverse through external autograd nodes,
    # which we cannot trace. (If a graph input is also an autograd.grad input,
    # its grad_fn is already excluded from consumed_grad_fns via stop_at.)
    external_in_consumed = consumed_grad_fns & external_grad_fns

    if external_in_consumed:
        sources = [
            grad_fn_to_source[gf]
            for gf in external_in_consumed
            if gf in grad_fn_to_source
        ]
        context = f"inputs with external grad_fn: {sources}" if sources else ""
        unimplemented(
            gb_type="autograd.grad with external grad_fn",
            context=context,
            explanation=(
                "torch.autograd.grad() cannot trace through the autograd graph because "
                "it's output depends on a tensor that was created outside "
                "the compiled region and has a grad_fn attached. The autograd graph "
                "extends beyond the compiled region boundary, which Dynamo cannot trace."
            ),
            hints=[
                "If you don't need gradients to flow back to the original tensor outside "
                "the compiled region, detach the input: `tensor.detach().requires_grad_(True)`.",
                "Otherwise, move the autograd.grad() call outside the compiled region.",
                *graph_break_hints.SUPPORTABLE,
            ],
        )

    # Track consumed grad_fns for later validation
    # (to detect returning tensors whose grad_fn was consumed by autograd.grad)
    # Skip if retain_graph=True or create_graph=True since the graph is not
    # consumed in those cases and can be traversed again.
    retain_graph = kwargs.get("retain_graph")
    create_graph = kwargs.get("create_graph")
    graph_preserved = (
        isinstance(retain_graph, ConstantVariable) and retain_graph.value is True
    ) or (isinstance(create_graph, ConstantVariable) and create_graph.value is True)
    if not graph_preserved:
        # Filter out AccumulateGrad nodes - they're never actually "consumed"
        # by autograd. They just accumulate gradients into leaf.grad and can
        # be traversed multiple times without issues.
        non_leaf_consumed = {
            gf for gf in consumed_grad_fns if type(gf).__name__ != "AccumulateGrad"
        }

        # Check for double-consumption: if any grad_fn was already consumed
        # by a previous autograd.grad, that's an error.
        already_consumed = tx.output.autograd_grad_consumed_grad_fns
        double_consumed = non_leaf_consumed & already_consumed
        if double_consumed:
            unimplemented(
                gb_type="autograd.grad with already consumed grad_fn",
                context=f"double consumed grad_fns: {len(double_consumed)}",
                explanation=(
                    "torch.autograd.grad() is trying to consume grad_fns that were "
                    "already consumed by a previous autograd.grad() call. This would "
                    "cause 'backward through graph a second time' errors at runtime."
                ),
                hints=[
                    "Use retain_graph=True in the first autograd.grad() call if you "
                    "need to compute gradients through the same graph multiple times.",
                ],
            )
        tx.output.autograd_grad_consumed_grad_fns.update(non_leaf_consumed)

    with (
        torch.fx.traceback.preserve_node_meta(),
        torch.fx.traceback._set_autograd_backward(),
    ):
        proxy = tx.output.create_proxy(
            "call_function",
            torch.autograd.grad,
            *proxy_args_kwargs(args, kwargs),
        )
    result = wrap_fx_proxy(tx=tx, proxy=proxy)

    if inputs_mapping_keys is not None:
        if not isinstance(result, (BaseListVariable, TupleVariable)):
            raise AssertionError(
                f"Expected a list or tuple variable from autograd.grad with dict inputs, "
                f"got {type(result)}"
            )
        items = dict(zip(inputs_mapping_keys, result.items, strict=True))
        return result_type(items)
    return result


@register(torch._functorch.eager_transforms._set_tensor_requires_grad)
def handle_set_tensor_requires_grad(
    self, tx: "InstructionTranslatorBase", x: VariableTracker
) -> VariableTracker:
    # _create_differentiable flips requires_grad in place on the tensor
    # functorch wrapped for grad/vjp, so re-read x's metadata from the
    # fake tensor rather than leaving the stale requires_grad=False.
    result = wrap_fx_proxy(
        tx=tx,
        proxy=tx.output.create_proxy(
            "call_function",
            torch._functorch.eager_transforms._set_tensor_requires_grad,
            (x.as_proxy(),),
            {},
        ),
    )
    # pyrefly: ignore [missing-attribute]
    x.synchronize_attributes(tx)
    return result


@register(torch._functorch.eager_transforms._autograd_grad)
def handle_functorch_autograd_grad(
    self,
    tx: "InstructionTranslatorBase",
    *args: VariableTracker,
    **kwargs: VariableTracker,
) -> VariableTracker | None:
    """Graph-break when closure-captured tensors lose their grad_fn.

    NOTE [Detecting lost autograd linkage in closure-captured tensors]

    Functorch transforms (vjp, grad, jacrev) return closures that capture
    tensors with grad_fn. When such a closure is compiled separately, those
    tensors become graph placeholders whose FakeTensors lose grad_fn,
    causing _autograd_grad to silently return zeros.

    _collect_placeholder_nodes gathers placeholder nodes from the
    outputs/inputs args. For each, we compare grapharg.example (the real
    tensor, retains grad_fn) against example_value (FakeTensor, grad_fn
    is None). A mismatch means autograd linkage was lost, so we
    graph-break.

    This is a pre-check only: kwargs (retain_graph, create_graph,
    grad_outputs) don't affect linkage detection and are handled by
    the default proxy path when this returns None.
    """
    outputs_var = args[0] if len(args) >= 1 else None
    inputs_var = args[1] if len(args) >= 2 else None

    if outputs_var is None or inputs_var is None:
        return None

    output_placeholder_nodes = _collect_placeholder_nodes(outputs_var)
    input_placeholder_nodes = _collect_placeholder_nodes(inputs_var)

    if output_placeholder_nodes and input_placeholder_nodes:
        for node in output_placeholder_nodes:
            fake = node.meta.get("example_value")
            grapharg = node.meta.get("grapharg")
            if (
                grapharg is not None
                and isinstance(fake, torch.Tensor)
                and fake.grad_fn is None
            ):
                real = grapharg.example
                if isinstance(real, torch.Tensor) and real.grad_fn is not None:
                    unimplemented(
                        gb_type="_autograd_grad with lost grad_fn linkage",
                        context="outputs lost autograd linkage during tracing",
                        explanation=(
                            "_autograd_grad() received tensors whose grad_fn "
                            "was lost during tracing - this silently produces "
                            "zero gradients."
                        ),
                        hints=[
                            "Compile the full transform instead of the returned "
                            "closure: torch.compile(lambda x: torch.func.vjp(f, x))",
                            *graph_break_hints.SUPPORTABLE,
                        ],
                    )
    return None
