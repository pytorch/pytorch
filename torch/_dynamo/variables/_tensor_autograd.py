"""Tracing of the autograd methods of a tensor: backward(), register_hook(),
register_post_accumulate_grad_hook(), requires_grad_() and assignments to .data.

TensorVariable calls these functions from its methods and its tp_getset. Each takes the
TensorVariable as `self`, the name under which graph_break_registry.json records the
contexts of their graph breaks."""

import functools
from collections.abc import Iterable, Mapping
from itertools import chain
from typing import TYPE_CHECKING

import torch
import torch.fx
from torch._dynamo import compiled_autograd
from torch._subclasses.fake_tensor import is_fake_tensor, maybe_get_fake_mode
from torch.fx.experimental.symbolic_shapes import statically_known_true, sym_eq

from .. import graph_break_hints, variables
from .._trace_wrapped_higher_order_op import trace_wrapped
from ..exc import raise_observed_exception, unimplemented
from ..external_utils import call_hook_from_backward_state
from ..utils import get_fake_value, proxy_args_kwargs, unpack_iterable
from .base import VariableTracker
from .constant import ConstantVariable


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

    from .tensor import TensorVariable


def collect_backward_inputs(
    vars_iter: Iterable[VariableTracker], error_on_non_leaf: bool = False
) -> list[VariableTracker] | None:
    """
    Collect unique leaf tensors from vars_iter for backward.

    Only collects leaf tensors (no grad_fn). Non-leaf tensors are skipped
    (or error if error_on_non_leaf=True) because when auto-detecting inputs,
    we must not stop gradients at non-leafs - they are intermediates, and the
    real leaf tensors (parameters) are further up the autograd graph.

    Deduplicates by proxy.node.
    Returns list of unique leaf tensor variables.
    """
    from ..source import SyntheticLocalSource
    from .tensor import TensorVariable

    result = []
    seen_nodes: set[torch.fx.Node] = set()
    for var in vars_iter:
        if isinstance(var, TensorVariable) and var.requires_grad:
            # Non-leaf tensors (has_grad_fn=True) must be skipped because:
            # 1. Semantically: they're intermediates, not the leaves we want gradients for
            # 2. Implementation: the backward rewrite can't handle .grad on non-leafs
            #    (Dynamo creates GetAttrVariable instead of TensorVariable)
            #
            # In-graph created tensors without proper source also can't be handled
            # when user explicitly passes them as inputs, because
            # subguards_allowed() returns False for SyntheticLocalSource.
            # However, in auto-detect mode (error_on_non_leaf=False), source-less
            # leaves are valid backward targets — they gained requires_grad via
            # requires_grad_() and accumulate_grad_ writes to .grad directly.
            if var.has_grad_fn:
                if error_on_non_leaf:
                    unimplemented(
                        gb_type="backward() with non-leaf tensor",
                        context=f"backward(inputs=[...]) with non-leaf tensor: {var}",
                        explanation="backward(inputs=[...]) with non-leaf tensors is not yet supported.",
                        hints=[
                            "Only pass leaf tensors (parameters, graph inputs) to backward(inputs=...)",
                        ],
                    )
            elif error_on_non_leaf and (
                not var.source or isinstance(var.source, SyntheticLocalSource)
            ):
                unimplemented(
                    gb_type="backward() with in-graph created tensor",
                    context=f"backward(inputs=[...]) with in-graph created tensor: {var}",
                    explanation="backward(inputs=[...]) with tensors created inside the "
                    "compiled function is not yet supported.",
                    hints=[
                        "Only pass tensors that are inputs to the compiled function or captured from outside",
                    ],
                )
            else:
                node = var.proxy.node
                if node not in seen_nodes:
                    seen_nodes.add(node)
                    result.append(var)
    # pyrefly: ignore [bad-return]
    return result


def trace_backward(
    self: "TensorVariable",
    tx: "InstructionTranslatorBase",
    gradient: VariableTracker | None,
    retain_graph: VariableTracker | None,
    create_graph: VariableTracker | None,
    inputs: VariableTracker | None,
) -> VariableTracker:
    """
    Trace tensor.backward() by rewriting as autograd.grad() + accumulate_grad.

    Implementation:
    1. Collect leaf tensors to compute gradients for
    2. Call autograd.grad(loss, inputs) to compute gradients
    3. For each leaf tensor, call accumulate_grad to update .grad

    Non-leaf tensor handling:
    - Auto-detect (inputs=None): Non-leaf tensors are silently skipped.
      This matches eager where only leaves get .grad.
    - User-provided (inputs=[...]): Errors if any non-leaf tensor is found.
      While eager backward(inputs=[non_leaf]) works, Dynamo cannot trace it
      because the backward rewrite accesses .grad, and Dynamo creates
      a generic GetAttrVariable for .grad on non-leaf tensors (instead of a
      TensorVariable), which cannot be used in tensor operations.

    TODO: Support non-leaf tensors by fixing .grad access on non-leaf in Dynamo.
    """
    # Step 1: Collect leaf tensors to compute gradients for
    #
    # Note: We rely on the autograd.grad handler to validate that the generated
    # autograd.grad call is legal (i.e., doesn't traverse external grad_fns).
    # If the loss depends on leaves we don't know about, the autograd.grad
    # handler will catch it via the external_grad_fns check.
    auto_detect = inputs is None
    if auto_detect:
        # Sources can be either user inputs (params are included here)
        # or parameters that are created in forward.
        all_vars = chain(
            tx.output.leaf_var_creation_order,
            tx.output.input_source_to_var.values(),
        )
        input_vars = collect_backward_inputs(all_vars)
        if not input_vars:
            # No leaf tensors found - nothing to accumulate gradients into.
            # This matches eager behavior where backward() is a no-op if there
            # are no leaves requiring grad.
            return ConstantVariable.create(None)
    else:
        if isinstance(inputs, variables.MappingProxyVariable) and inputs.source:
            unimplemented(
                gb_type="autograd inputs from an external mapping proxy",
                context="",
                explanation="Dynamo cannot identify the underlying mapping or its items/values overrides.",
                hints=["Construct the mapping proxy inside the compiled region."],
                skip_frame=True,
                preserve_skip_frame_after_inline=True,
            )
        if issubclass(inputs.python_type(), Mapping):
            values = inputs.call_method(tx, "values", [], {})
            iterator = VariableTracker.build(tx, iter).call_function(tx, [values], {})
            provided_vars = unpack_iterable(tx, iterator)
        elif isinstance(inputs, (variables.ListVariable, variables.TupleVariable)):
            provided_vars = inputs.items
        else:
            provided_vars = [inputs]
        input_vars = collect_backward_inputs(provided_vars, error_on_non_leaf=True)
        if not input_vars:
            # User explicitly provided inputs but none were valid leaf tensors.
            # This would cause "grad requires non-empty inputs" error at runtime.
            unimplemented(
                gb_type="backward() with empty inputs",
                context="backward(inputs=[...]) resulted in no valid leaf tensors",
                explanation="backward(inputs=[...]) requires at least one valid leaf tensor.",
                hints=[
                    "Ensure at least one tensor in inputs is a leaf (requires_grad=True, no grad_fn)",
                ],
            )

    # Build autograd.grad call
    grad_kwargs = {"allow_unused": VariableTracker.build(tx, auto_detect)}
    if retain_graph is not None:
        grad_kwargs["retain_graph"] = retain_graph
    if create_graph is not None:
        grad_kwargs["create_graph"] = create_graph

    inputs_var = VariableTracker.build(tx, input_vars)
    grad_args = [self, inputs_var]
    if gradient is not None:
        grad_args.append(gradient)

    autograd_grad_fn = VariableTracker.build(tx, torch.autograd.grad)
    grads_var = autograd_grad_fn.call_function(tx, grad_args, grad_kwargs)

    # Accumulate gradients for unique leaf tensors under no_grad context
    # to replicate eager autograd engine.
    from .ctx_manager import GradModeVariable

    grad_mode_var = GradModeVariable.create(tx, False, initialized=True)
    grad_mode_var.enter(tx)

    accumulate_grad_fn = VariableTracker.build(
        tx, torch.ops.inductor.accumulate_grad_.default
    )
    if input_vars is None:
        raise AssertionError("input_vars must not be None")
    for idx, input_var in enumerate(input_vars):
        grad_i = grads_var.call_method(
            tx, "__getitem__", [VariableTracker.build(tx, idx)], {}
        )
        accumulate_grad_fn.call_function(tx, [input_var, grad_i], {})

    grad_mode_var.exit(tx)

    return ConstantVariable.create(None)


def trace_register_hook(
    self: "TensorVariable",
    tx: "InstructionTranslatorBase",
    name: str,
    hook: VariableTracker,
) -> VariableTracker:
    # Note - do not arbitrarily add hooks here - make sure they match the same contract
    # see [On tensor.register_hook]

    if not self.source:
        # For intermediate tensors (those without a source), we have two approaches:
        # 1. When compiled autograd is enabled: use BackwardState to defer hook execution
        # 2. When compiled autograd is NOT enabled: use a custom autograd function
        if compiled_autograd.compiled_autograd_enabled:
            # Use the BackwardState approach for compiled autograd
            hook_name, bw_state_proxy = tx.output.add_backward_state_hook(hook)

            def _register_hook_trampoline(
                tensor: torch.Tensor, bw_state: compiled_autograd.BackwardState
            ) -> None:
                register_hook = getattr(tensor, name)
                register_hook(
                    functools.partial(
                        trace_wrapped,
                        fn=call_hook_from_backward_state,
                        bw_state=bw_state,
                        hook_name=hook_name,
                    )
                )
                # TODO(jansel): returning None here is wrong, it should be
                # RemovableHandle, but we need some extra work to support
                # this properly.
                return None

            from .builder import wrap_fx_proxy

            self_proxy = self.as_proxy()
            self_proxy.node.meta["has_backward_hook"] = True

            return wrap_fx_proxy(
                tx,
                tx.output.create_proxy(
                    "call_function",
                    _register_hook_trampoline,
                    (self_proxy, bw_state_proxy),
                    {},
                ),
            )

        if name == "register_post_accumulate_grad_hook":
            unimplemented(
                gb_type="register_post_accumulate_grad_hook on an intermediate tensor",
                context=str(self),
                explanation="Dynamo cannot preserve post-accumulate hook semantics "
                "for an intermediate tensor without compiled autograd.",
                hints=[
                    "Move the hook registration outside the compiled region.",
                    "Use compiled autograd if the hook must be registered inside it.",
                ],
            )

        # Register the hook via a trampoline in the graph where the
        # tensor's proxy lives. During AOTAutograd's make_fx, the
        # trampoline calls tensor.register_hook(hook_fn). The hook
        # fires on the accumulated gradient during backward
        # tracing, matching eager semantics. When inside a subgraph
        # (e.g. checkpoint), the node is created in the parent
        # graph so the hook is not confined to the HOP scope.
        from torch._higher_order_ops.register_hook import register_hook_op

        from .higher_order_ops import speculate_subgraph

        tensor_proxy = self.as_proxy()
        target_tracer = tensor_proxy.tracer

        # Trace the hook body with strict mode so stride-dependent
        # operations (e.g. is_contiguous()) graph break instead of
        # silently specializing on the FakeTensor's strides.
        try:
            with tx.strict_translation_mode(lambda v: v.is_tensor()):
                (body_r, _), hook_graph, hook_freevars = speculate_subgraph(
                    tx,
                    hook,
                    [self],
                    {},
                    "register_hook",
                    source_target=register_hook_op,
                    enable_grad=None,
                    set_subgraph_inputs="automatic_with_forced_inputs",
                    restore_side_effects=True,
                    # register_hook may return the incoming gradient unchanged,
                    # but its contract forbids modifying that gradient in place.
                    supports_input_mutation=False,
                    supports_aliasing=True,
                )
        except torch._dynamo.exc.UnknownPropertiesDuringBackwardTrace:
            unimplemented(
                gb_type="register_hook with stride-dependent code",
                context="Hook accesses grad metadata (e.g. is_contiguous)",
                explanation="register_hook callbacks that branch on "
                "gradient metadata are not supported because grad "
                "properties are unknown at trace time.",
                hints=[],
            )

        hook_nn_modules = tx.output.tracing_context.module_context.copy_graphstate()
        hook_name = tx.output.install_subgraph(
            "hook_body",
            torch.fx.GraphModule(hook_nn_modules.nn_modules, hook_graph),
        )
        hook_node = target_tracer.create_proxy("get_attr", hook_name, (), {})

        p_args = (tensor_proxy, hook_node, *list(hook_freevars.keys()))
        hooked_proxy = target_tracer.create_proxy(
            "call_function",
            register_hook_op,
            tuple(p_args),
            {},
        )
        hooked_proxy.node.meta["example_value"] = tensor_proxy.node.meta[
            "example_value"
        ]
        self.proxy = hooked_proxy
        self.synchronize_attributes(tx)
        return variables.RemovableHandleVariable.create()

    handle_variable = variables.RemovableHandleVariable.create()
    tx.output.side_effects.register_hook(self, hook, handle_variable, name)
    return handle_variable


def trace_requires_grad_(
    self: "TensorVariable",
    tx: "InstructionTranslatorBase",
    requires_grad: bool | VariableTracker,
) -> VariableTracker:
    if requires_grad is not True:
        requires_grad = requires_grad.as_python_constant()  # type: ignore[attr-defined]

    node = self.as_proxy().node
    example_value = node.meta["example_value"]
    if example_value.requires_grad != requires_grad:
        # For graph inputs (tensors with source), requires_grad_() is a
        # metadata mutation that we can't trace — graph break as before.
        if self.source:
            unimplemented(
                gb_type="Unsupported Tensor.requires_grad_() call",
                context=f"call_method {self} requires_grad_",
                explanation="Dynamo does not support changes to a Tensor's "
                "`requires_grad` through calling `requires_grad_()`.",
                hints=[],
            )
        # On a previous attempt, we traced through requires_grad_() but
        # discovered at compile time that the tainted intermediate leaked
        # as a graph output. Graph break here to preserve partial
        # acceleration for code before requires_grad_().
        if tx.speculation_log.graph_break_on_requires_grad_:
            unimplemented(
                gb_type="requires_grad_() intermediate leaked as output",
                context=f"call_method {self} requires_grad_",
                explanation="An intermediate tensor with requires_grad_() called "
                "on it (or a tensor derived from it) is returned from the "
                "compiled region. Graph breaking here to preserve partial "
                "acceleration.",
                hints=[
                    "Call .detach() before returning if you only need values.",
                    "Consume the gradient inside the compiled function "
                    "(call backward() and use .grad), "
                    "or move requires_grad_() outside torch.compile.",
                ],
            )
        # AOTAutograd re-traces the FX graph under functorch transforms
        # (functionalization). Functorch's checkSupportsInplaceRequiresGrad()
        # rejects requires_grad_() when the dynamic layer stack is non-empty.
        # We wrap the call with set_inplace_requires_grad_allowed(True) to
        # bypass this check, matching GradInplaceRequiresGradCtxManagerVariable
        # in ctx_manager.py (which handles the explicit context manager case).
        #
        # Lines below do two things in parallel:
        # 1. Mutate trace-time state so example_value.requires_grad_() works
        # 2. Emit FX nodes so the same toggle happens during AOTAutograd re-trace
        prev_state = torch._C._functorch.get_inplace_requires_grad_allowed()
        torch._C._functorch.set_inplace_requires_grad_allowed(True)
        try:
            tx.output.create_node(
                "call_function",
                torch._C._functorch.set_inplace_requires_grad_allowed,
                (True,),
                {},
            )
            tx.output.create_proxy(
                "call_method",
                "requires_grad_",
                (self.as_proxy(),),
                {},
            )
            tx.output.create_node(
                "call_function",
                torch._C._functorch.set_inplace_requires_grad_allowed,
                (prev_state,),
                {},
            )
        finally:
            torch._C._functorch.set_inplace_requires_grad_allowed(prev_state)
        example_value.requires_grad_(requires_grad)
        self.requires_grad = requires_grad
        if requires_grad:
            tx.output.leaf_var_creation_order.append(self)
            # For source-less intermediates, initialize .grad = None in
            # side effects so the backward rewrite can read/write
            # .grad naturally. Graph inputs don't need this — they handle
            # .grad through their source.
            if not self.source and tx.output.side_effects.is_attribute_mutation(self):
                tx.output.side_effects.store_attr(
                    self, "grad", variables.ConstantVariable.create(None)
                )
    return self


def trace_set_data(
    self: "TensorVariable",
    tx: "InstructionTranslatorBase",
    value: VariableTracker | None,
) -> VariableTracker:
    from .builder import wrap_fx_proxy
    from .builtin import dynamo_disable_grad
    from .tensor import TensorVariable

    # THPVariable_set_data
    if value is None:
        raise_observed_exception(
            RuntimeError,
            tx,
            args=["Deleting tensor data is not allowed. Delete tensor instead!"],
        )

    # [Note: set_data_on_scoped_tensor]
    if isinstance(value, TensorVariable) and self.requires_grad:
        obj_fake = get_fake_value(self.as_proxy().node, tx)
        val_fake = get_fake_value(value.as_proxy().node, tx)
        if not statically_known_true(sym_eq(obj_fake.shape, val_fake.shape)):
            unimplemented(
                gb_type="setattr() on Tensor.data with different shape",
                context=f"setattr({self}, data, {value})",
                explanation="Dynamo does not trace shape-changing "
                "`.data` mutations on differentiable tensors. "
                "AOTAutograd assumes graph input metadata is stable "
                "while building the backward graph.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
    if self.source is None:
        unimplemented(
            gb_type="Failed to mutate tensor data attribute",
            context=f"setattr({self}, data, {value})",
            explanation="Dynamo only supports mutating `.data`"
            " of tensor created outside `torch.compile` region",
            hints=[
                "Don't mutate `.data` on this tensor, or move "
                "the mutation out of `torch.compile` region",
            ],
        )
    elif self.dtype != value.dtype:  # type: ignore[union-attr]
        unimplemented(
            gb_type="Failed to mutate tensor data attribute to different dtype",
            context=f"setattr({self}, data, {value})",
            explanation="Dynamo only supports mutating `.data`"
            " of tensor to a new one with the same dtype",
            hints=[
                "Don't mutate `.data` on this tensor, or move "
                "the mutation out of `torch.compile` region",
            ],
        )
    elif self.device != value.device:  # type: ignore[union-attr]
        obj_fake = get_fake_value(self.as_proxy().node, tx)
        val_fake = get_fake_value(value.as_proxy().node, tx)  # type: ignore[union-attr]
        if (
            obj_fake.dtype != val_fake.dtype
            or obj_fake.shape != val_fake.shape
            or obj_fake.stride() != val_fake.stride()
        ):
            unimplemented(
                gb_type="Failed to mutate tensor data attribute across devices with different shape/strides",
                context=f"setattr({self}, data, {value})",
                explanation="Dynamo only supports cross-device `.data`"
                " mutation when shape and strides match",
                hints=[
                    "Don't mutate `.data` on this tensor, or move "
                    "the mutation out of `torch.compile` region",
                ],
            )

    if tx.output.side_effects.is_reconstructing_generator():
        tx.output.side_effects.check_allowed_side_effect(self)

    # Remove the old reference in tracked fakes - if we don't do this,
    # .data value size/shape differences cause tracked fakes to produce
    # incorrect guards. Sound because the TensorVariable from
    # shallow_copy_data_ below is new and gets installed in tracked fakes.
    to_remove = [tf for tf in tx.output.tracked_fakes if tf.source == self.source]
    for tf in to_remove:
        tx.output.tracked_fakes.remove(tf)

    # Snapshot the placeholder before shallow_copy_data_ mutates it. Record
    # the node and snapshot so compile_and_call_fx_graph can restore the
    # correct metadata before passing the graph to the backend.
    input_node = self.as_proxy().node
    if input_node.op == "placeholder":
        ev = input_node.meta.get("example_value")
        if is_fake_tensor(ev):
            from torch._subclasses.fake_impls import fast_detach

            snapshot = fast_detach(maybe_get_fake_mode(ev), ev)
            tx.output._shallow_copy_placeholder_snapshots.setdefault(
                input_node, snapshot
            )

    with dynamo_disable_grad(tx), torch.no_grad():
        return wrap_fx_proxy(
            tx,
            tx.output.create_proxy(
                "call_function",
                torch.ops.aten.shallow_copy_data_,
                *proxy_args_kwargs([self, value], {}),
            ),
        )
