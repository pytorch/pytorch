# mypy: allow-untyped-defs
"""
Effect ordering pass for inductor.

This pass adds ordering dependencies to FX graphs using the control_deps HOP
for precise control over scheduling constraints. When you need exact ordering between
operations (e.g., collective_start -> mm -> wait), this pass wraps operations
with control_deps to make dependencies explicit.
"""

import inspect
from operator import attrgetter
from typing import cast

import torch.fx as fx
import torch.fx.traceback as fx_traceback
import torch.utils._pytree as pytree
from torch._C import DispatchKey
from torch._higher_order_ops.utils import (
    _maybe_run_with_interpreter,
    check_input_alias_and_mutation_return_outputs,
    materialize_as_graph,
    reenter_make_fx,
    register_fake,
)
from torch._ops import HigherOrderOperator
from torch.fx._lazy_graph_module import _LazyGraphModule
from torch.fx.experimental.proxy_tensor import ProxyTorchDispatchMode, track_tensor_tree
from torch.utils._ordered_set import OrderedSet


class ControlDeps(HigherOrderOperator):
    """
    Higher-order operator that enforces ordering by making dependencies explicit.

    Schema: control_deps(additional_deps, subgraph, *args, **kwargs) -> result
    where:
    - additional_deps: tuple of tensors that must be computed before this op
      (ordering-only, not a real data use)
    - subgraph: GraphModule or callable containing the operation(s) to execute
    - *args, **kwargs: arguments forwarded to the subgraph; proxy retracing
      flattens their leaves into positional HOP operands
    - grad-requiring tensors used by the subgraph must be passed explicitly
      through *args or **kwargs
    - dispatch modes without a registered control_deps rule must handle the HOP
      or raise

    Semantics:
    - All tensors in additional_deps are computed before the subgraph executes.
    - Pass-through args (inputs returned unchanged by the subgraph) are
      versioned: future readers are ordered after all subgraph operations
      via a rename chain (OrderingOutput).  This ensures that consumers of
      a pass-through value cannot be scheduled before the subgraph's sync
      ops (e.g. wait_event) complete.
    """

    def __init__(self) -> None:
        super().__init__("control_deps")

    def __call__(self, additional_deps, subgraph, *args, **kwargs):
        """Call the operator with dependencies and subgraph.

        Args:
            additional_deps: Tuple or list of tensors that must be computed first
            subgraph: GraphModule or callable containing the operation(s) to execute
            *args, **kwargs: Arguments to pass to the subgraph
        """
        if not isinstance(additional_deps, (tuple, list)):
            raise TypeError(
                f"additional_deps must be tuple/list, got {type(additional_deps).__name__}"
            )
        if not (isinstance(subgraph, fx.GraphModule) or callable(subgraph)):
            raise TypeError(
                f"subgraph must be GraphModule or callable, got {type(subgraph).__name__}"
            )
        # pyrefly: ignore [missing-attribute]
        return super().__call__(additional_deps, subgraph, *args, **kwargs)


control_deps = ControlDeps()

# control_deps wraps side-effecting ops (e.g. record_event, wait_event)
# and must not be eliminated by DCE even when its outputs are unused.
from torch.fx.node import has_side_effect


has_side_effect(control_deps)


def _run_subgraph(subgraph, *args, **kwargs):
    if not kwargs:
        return _maybe_run_with_interpreter(subgraph)(*args)
    if not isinstance(subgraph, fx.GraphModule):
        return subgraph(*args, **kwargs)
    with fx_traceback.preserve_node_meta():
        return fx.Interpreter(subgraph).run(
            *_ordered_subgraph_inputs(subgraph, args, kwargs)
        )


def _ordered_subgraph_inputs(subgraph, args, kwargs):
    if not kwargs or not isinstance(subgraph, fx.GraphModule):
        return tuple(pytree.tree_leaves(args))
    bound = inspect.signature(subgraph.forward).bind(*args, **kwargs)
    bound.apply_defaults()
    placeholders = [
        node.target for node in subgraph.graph.nodes if node.op == "placeholder"
    ]
    return tuple(bound.arguments[name] for name in placeholders)


# Register fake implementation for tracing
@register_fake(control_deps)
def _(additional_deps, subgraph, *args, **kwargs):
    """Fake tensor implementation - execute the subgraph."""
    return subgraph(*args, **kwargs)


# Register eager execution implementation
@control_deps.py_impl(DispatchKey.CompositeExplicitAutograd)
def control_deps_eager(additional_deps, subgraph, *args, **kwargs):
    """Eager implementation - just execute the subgraph."""
    return subgraph(*args, **kwargs)


# Autograd impl needed because additional_deps tensors may have autograd state,
# causing dispatch through AutogradCUDA even in post-autograd graphs. The
# Autograd key outranks the Python mode key for real and fake tensors, so keep
# the direct subgraph fallback for grad-requiring inputs and let
# py_autograd_impl redispatch all other calls through the normal mode stack.
@control_deps.py_autograd_impl
def control_deps_autograd(additional_deps, subgraph, *args, **kwargs):
    return subgraph(*args, **kwargs)


@control_deps.py_functionalize_impl
def control_deps_functionalize(ctx, additional_deps, subgraph, *args, **kwargs):
    unwrapped_additional_deps = ctx.unwrap_tensors(additional_deps)
    unwrapped_args = ctx.unwrap_tensors(args)
    unwrapped_kwargs = ctx.unwrap_tensors(kwargs)

    if isinstance(subgraph, fx.GraphModule):
        subgraph_gm = subgraph
    else:
        args_spec = pytree.tree_structure(unwrapped_args)

        def bound_subgraph(*flat_args):
            return subgraph(
                *pytree.tree_unflatten(flat_args, args_spec), **unwrapped_kwargs
            )

        subgraph_gm = materialize_as_graph(bound_subgraph, unwrapped_args)

    _, inp_out_alias_map, out_out_alias_map, mutated_inputs, _ = (
        check_input_alias_and_mutation_return_outputs(subgraph_gm)
    )
    mutated_inputs = tuple(dict.fromkeys(mutated_inputs))

    def run_subgraph(*subgraph_args, **subgraph_kwargs):
        out = _run_subgraph(subgraph, *subgraph_args, **subgraph_kwargs)
        if not mutated_inputs:
            return out
        inputs = _ordered_subgraph_inputs(subgraph, subgraph_args, subgraph_kwargs)
        return (out, *(inputs[idx] for idx in mutated_inputs))

    functionalized_subgraph = ctx.functionalize(run_subgraph)
    with ctx.redispatch_to_next():
        result = control_deps(
            unwrapped_additional_deps,
            functionalized_subgraph,
            *unwrapped_args,
            **unwrapped_kwargs,
        )

    input_leaves = _ordered_subgraph_inputs(subgraph, args, kwargs)
    if mutated_inputs:
        out, *updated_inputs = result
        for input_idx, updated_input in zip(
            mutated_inputs, updated_inputs, strict=True
        ):
            input_tensor = input_leaves[input_idx]
            ctx.replace(input_tensor, updated_input)
            ctx.commit_update(input_tensor)
            ctx.sync(input_tensor)
    else:
        out = result

    wrapped_out = ctx.wrap_tensors(out)

    flat_out, out_spec = pytree.tree_flatten(wrapped_out)
    for input_idx, output_idx in inp_out_alias_map.items():
        flat_out[output_idx] = input_leaves[input_idx]
    for output_idx, alias_idx in out_out_alias_map.items():
        flat_out[output_idx] = flat_out[alias_idx]
    return pytree.tree_unflatten(flat_out, out_spec)


# Needed when a pass retraces a graph that already contains control_deps, e.g.
# decompose_scan_to_while_loop retracing a combine subgraph that post_grad_passes
# already processed.
@control_deps.py_impl(ProxyTorchDispatchMode)
def control_deps_proxy(proxy_mode, additional_deps, subgraph, *args, **kwargs):
    # Flatten args/kwargs into positional inputs so tensor/SymInt kwargs stay
    # dynamic in both the retraced subgraph and the outer HOP node.
    flat_args_kwargs, spec = pytree.tree_flatten((args, kwargs))
    out = None

    def call_subgraph(*flat):
        nonlocal out
        a, kw = pytree.tree_unflatten(flat, spec)
        out = _run_subgraph(subgraph, *a, **kw)
        return out

    # The subgraph holds post-grad ops chosen by earlier passes (e.g. fallback
    # kernels); trace with no decompositions so they are preserved exactly.
    # Capture the output from this single execution; re-running the subgraph
    # would double-apply mutations and advance RNG twice.
    traced_graph = reenter_make_fx(call_subgraph, subgraph_decomp_table={})(
        *flat_args_kwargs
    )
    qualname = proxy_mode.tracer.get_fresh_qualname("subgraph")
    proxy_mode.tracer.root.register_module(qualname, traced_graph)
    for leaf in flat_args_kwargs:
        if isinstance(leaf, fx.GraphModule):
            arg_qualname = proxy_mode.tracer.get_fresh_qualname("subgraph_arg")
            proxy_mode.tracer.root.register_module(arg_qualname, leaf)

    node_args = (tuple(additional_deps), traced_graph, *flat_args_kwargs)
    proxy_args = pytree.tree_map(proxy_mode.tracer.unwrap_proxy, node_args)
    out_proxy = proxy_mode.tracer.create_proxy(
        "call_function", control_deps, proxy_args, {}
    )

    # None outputs keep no proxy, so the node survives DCE but cannot carry an
    # ordering edge to a later control_deps through its None value.
    return track_tensor_tree(out, out_proxy, constant=None, tracer=proxy_mode.tracer)


def _run_subgraph_under_mode(mode, additional_deps, subgraph, *args, **kwargs):
    with mode:
        return subgraph(*args, **kwargs)


def _register_mode_handlers():
    from torch._higher_order_ops.utils import redirect_to_mode
    from torch._subclasses.fake_utils import CrossRefFakeMode
    from torch.utils._debug_mode import DebugMode
    from torch.utils.checkpoint import (
        _CachedTorchDispatchMode,
        _CachingTorchDispatchMode,
    )
    from torch.utils.flop_counter import _FlopCounterMode

    redirect_to_mode(control_deps, _CachingTorchDispatchMode)
    redirect_to_mode(control_deps, _CachedTorchDispatchMode)
    for mode in (CrossRefFakeMode, DebugMode, _FlopCounterMode):
        control_deps.py_impl(mode)(_run_subgraph_under_mode)


_register_mode_handlers()


def get_subgraph_name(gm: fx.GraphModule, name):
    name = f"subgraph_{name}"

    if not hasattr(gm, name):
        return name

    i = 0
    while hasattr(gm, f"{name}_{i}"):
        i += 1

    return f"{name}_{i}"


def _extract_unique_nodes(
    args: tuple[fx.node.Argument, ...], kwargs: dict[str, fx.node.Argument]
) -> tuple[list[fx.Node], list[fx.node.Argument], pytree.TreeSpec]:
    """Extract unique fx.Node instances from args/kwargs using pytree.

    Args:
        args: The positional arguments (may contain nested structures with fx.Node)
        kwargs: The keyword arguments (may contain nested structures with fx.Node)

    Returns:
        - Ordered list of unique fx.Node instances (preserves first occurrence order)
        - Flattened list of all items from args/kwargs
        - The pytree spec for reconstructing the original structure
    """
    flat_args_kwargs, spec = pytree.tree_flatten((args, kwargs))
    flat_args_kwargs = cast(list[fx.node.Argument], flat_args_kwargs)
    unique_nodes: list[fx.Node] = []
    seen: OrderedSet[fx.Node] = OrderedSet()
    for item in flat_args_kwargs:
        if isinstance(item, fx.Node) and item not in seen:
            unique_nodes.append(item)
            seen.add(item)
    return unique_nodes, flat_args_kwargs, spec


def preserve_node_ordering(
    graph: fx.Graph,
    additional_deps_map: dict[fx.Node, OrderedSet[fx.Node]],
    verbose: bool = False,
) -> None:
    """
    Preserve node ordering using control_deps HOP with subgraph.

    This function wraps operations with control_deps that:
    1. Makes additional dependencies explicit (first argument)
    2. Creates a subgraph internally to preserve the exact original operation
    3. Preserves the original node names

    Args:
        graph: The FX graph to modify
        additional_deps_map: Mapping from dependent nodes to their dependencies
        verbose: If True, print debug information
    """
    if not additional_deps_map:
        return

    # Track replacements so we can update dependencies
    replacements: dict[fx.Node, fx.Node] = {}

    # Process each node that needs additional dependencies
    for dependent_node, dep_nodes in additional_deps_map.items():
        if dependent_node.op != "call_function":
            raise AssertionError(dependent_node.op)

        original_name = dependent_node.name
        original_args = dependent_node.args
        original_kwargs = dependent_node.kwargs
        original_meta = dependent_node.meta.copy()

        updated_dep_nodes = [replacements.get(dep, dep) for dep in dep_nodes]

        # Create a subgraph that preserves the exact original operation
        subgraph_module = _create_subgraph_for_node(graph, dependent_node)

        owning_mod = graph.owning_module
        if owning_mod is None:
            raise AssertionError("expected graph to have an owning_module")
        subgraph_attr_name = get_subgraph_name(owning_mod, original_name)
        setattr(graph.owning_module, subgraph_attr_name, subgraph_module)

        # Create control_deps call with:
        # 1. Additional dependencies as first arg (explicit)
        # 2. Subgraph via get_attr (like b2b gemm pass)
        # 3. Original arguments (only fx.Node args and kwargs are passed)
        with graph.inserting_before(dependent_node):
            # Create get_attr node for the subgraph
            get_subgraph = graph.get_attr(subgraph_attr_name)

            # Extract unique nodes from nested args/kwargs
            node_args, _, _ = _extract_unique_nodes(original_args, original_kwargs)

            # Create with temporary name first
            ordered_node = graph.call_function(
                control_deps,
                args=(
                    tuple(updated_dep_nodes),  # additional_deps
                    get_subgraph,  # subgraph via get_attr (like b2b gemm)
                    *node_args,  # original node arguments (from both args and kwargs)
                ),
                kwargs={},
                name=f"__temp_{original_name}",  # Temporary name to avoid conflict
            )

        # Copy metadata from original node
        ordered_node.meta = original_meta
        # this will be constrained on the target node in subgraph if it exists
        ordered_node.meta.pop("eager_input_vals", None)
        # The wrapped operation retains its fallback metadata in the subgraph.
        # The control_deps HOP itself must use its dedicated lowering because
        # FallbackKernel cannot handle its Subgraph argument.
        ordered_node.meta.pop("should_fallback", None)
        custom_meta = ordered_node.meta.get("custom")
        if isinstance(custom_meta, dict) and "fallback_to_eager" in custom_meta:
            ordered_node.meta["custom"] = custom_meta.copy()
            ordered_node.meta["custom"].pop("fallback_to_eager")

        # Replace all uses of the original node with the ordered version
        dependent_node.replace_all_uses_with(ordered_node)

        # Remove the original node from the graph
        graph.erase_node(dependent_node)

        # Now rename the ordered node to the original name
        ordered_node.name = original_name  # PRESERVE ORIGINAL NAME

        # Track the replacement for future dependencies
        replacements[dependent_node] = ordered_node


def _create_subgraph_for_node(
    graph: fx.Graph, node: fx.Node, additional_deps=None
) -> fx.GraphModule:
    """
    Create a subgraph that exactly recreates a node's operation optionally passing through additional dependencies.

    The subgraph takes only the fx.Node arguments and recreates the operation
    with the exact target, args structure, and kwargs.

    Args:
        graph: The parent graph
        node: The node to wrap in a subgraph
        additional_deps: Additional dependencies to pass through the subgraph

    Returns:
        A GraphModule containing the subgraph
    """
    # Get the owning module
    owning_module = graph.owning_module
    if owning_module is None:
        raise AssertionError("graph.owning_module must not be None")

    # Create a new graph for the subgraph
    subgraph = fx.Graph(owning_module)

    # Extract unique nodes and get flattened structure + spec
    unique_nodes, flat_args_kwargs, spec = _extract_unique_nodes(node.args, node.kwargs)

    # Create placeholders for each unique node
    node_to_placeholder: dict[fx.Node, fx.Node] = {}
    for idx, orig_node in enumerate(unique_nodes):
        placeholder = subgraph.placeholder(f"arg_{idx}")
        if "val" in orig_node.meta:
            placeholder.meta.update(orig_node.meta)
        elif orig_node.op == "get_attr" and isinstance(orig_node.target, str):
            placeholder.meta["val"] = attrgetter(orig_node.target)(owning_module)
        node_to_placeholder[orig_node] = placeholder

    # Replace fx.Node instances with their placeholders
    def replace_nodes(item: fx.node.Argument) -> fx.node.Argument:
        if isinstance(item, fx.Node):
            return node_to_placeholder[item]
        return item

    additional_deps_placeholders = []
    for idx, dep in enumerate(additional_deps or ()):
        placeholder = subgraph.placeholder(f"dep_{idx}")
        if "val" in dep.meta:
            placeholder.meta.update(dep.meta)
        additional_deps_placeholders.append(placeholder)

    new_flat = [replace_nodes(item) for item in flat_args_kwargs]
    new_args, new_kwargs = cast(
        tuple[tuple[fx.node.Argument, ...], dict[str, fx.node.Argument]],
        pytree.tree_unflatten(new_flat, spec),
    )

    # Recreate the exact original operation in the subgraph
    if not callable(node.target):
        raise AssertionError(f"expected node.target to be callable, got {node.target}")
    result = subgraph.call_function(
        node.target,
        tuple(new_args),
        new_kwargs,
    )

    # Copy metadata from the original node
    result.meta.update(node.meta)

    if additional_deps_placeholders:
        outputs = tuple([result] + additional_deps_placeholders)
        out = subgraph.output(outputs)
        out.meta["val"] = tuple(output.meta.get("val") for output in outputs)
    else:
        out = subgraph.output(result)
        if "val" in result.meta:
            out.meta["val"] = result.meta["val"]

    return _LazyGraphModule(owning_module, subgraph)
