import re
import types
from collections.abc import Callable
from typing import Any

import torch.fx
from torch.fx.node import _side_effectful_need_to_be_preserved_pre_dispatch, map_arg
from torch.fx.passes.split_module import split_module


__all__ = [
    "FoldedGraphModule",
    "get_unique_attr_name_in_module",
    "split_const_subgraphs",
]


class FoldedGraphModule(torch.fx.GraphModule):
    """
    FoldedGraphModule is a GraphModule which also contains another
    `const_subgraph_module` representing a subgraph which has all const attr
    inputs and which can be run once before running the main standard
    `graph`. The `const_output_names` are the ordered list names of attrs which
    represent what each respective output from the const_subgraph should be set
    on which attrs.
    """

    def __init__(
        self,
        root: torch.nn.Module,
        graph: torch.fx.Graph,
        const_subgraph: torch.fx.Graph | None = None,
        fx_const_folded_attrs_name: str | None = None,
        device_for_folded_attrs: str = "cuda",
    ) -> None:
        super().__init__(root, graph)
        self.const_subgraph_module = (
            None
            if const_subgraph is None
            else torch.fx.GraphModule(root, const_subgraph)
        )
        self.has_folding_been_run = False
        self.fx_const_folded_attrs_name = fx_const_folded_attrs_name
        self.device_for_folded_attrs = device_for_folded_attrs

    def __call__(self, *args: object, **kwargs: object) -> Any:
        if not self.has_folding_been_run:
            self.run_folding()
        return super().__call__(*args)

    def run_folding(self) -> None:
        # If there's no const subgraph module or attr output names to use, return
        # early as there is no const folding to perform.
        if (
            self.const_subgraph_module is None
            or self.fx_const_folded_attrs_name is None
        ):
            return

        if self.has_folding_been_run:
            raise AssertionError("Folding has already been run")
        self.has_folding_been_run = True

        # Actually run const folding subgraph. Note that single attr const fold
        # subgraphs output a single Tensor while multiple outputs are returned as
        # Tuple[Tensor,].
        folded_attrs = self.const_subgraph_module()

        def _create_param(i: torch.Tensor | int) -> torch.nn.Parameter:
            return torch.nn.Parameter(
                i.detach().clone()
                if not isinstance(i, int)
                else torch.Tensor([i]).to(device=self.device_for_folded_attrs),
                requires_grad=i.requires_grad if isinstance(i, torch.Tensor) else False,
            )

        params = (
            torch.nn.ParameterList([_create_param(i) for i in folded_attrs])
            if isinstance(folded_attrs, tuple)
            else _create_param(folded_attrs)
        )
        setattr(self, self.fx_const_folded_attrs_name, params)


def _inline_module(
    gm: torch.fx.GraphModule,
    inline_mod_name: str,
    run_dce: bool = True,
    is_impure_node: Callable[[torch.fx.Node], bool] | None = None,
) -> dict[torch.fx.Node, torch.fx.Node]:
    """
    Given `gm` and some graph module which is called with target name `inline_mod_name`,
    this helper will inline all of the nodes from that called graph module into `gm`.

    Returns a mapping from subgraph nodes to the newly created/mapped nodes in gm.
    """
    # Fetch the inner graph module that we want to inline inside `gm`.
    inline_mod = dict(gm.named_modules())[inline_mod_name]
    if not isinstance(inline_mod, torch.fx.GraphModule):
        raise AssertionError(f"Expected GraphModule, got {type(inline_mod)}")
    call_mod_node_to_replace = None
    for node in gm.graph.nodes:
        if node.op == "call_module" and node.target == inline_mod_name:
            call_mod_node_to_replace = node
            break
    if call_mod_node_to_replace is None:
        raise AssertionError(f"Could not find call_module node for {inline_mod_name}")

    # Now actually do the swap. Note that we have to keep track of new nodes that are
    # copied into `gm` -- we do this via replacement_mapping.
    call_mod_args = call_mod_node_to_replace.args
    call_mod_kwargs = call_mod_node_to_replace.kwargs

    replacement_mapping: dict[torch.fx.Node, torch.fx.Node] = {}
    ph_count = 0

    def replacement_fn(node: torch.fx.Node) -> torch.fx.Node:
        new_node = replacement_mapping[node]
        new_node.meta = node.meta.copy()
        return new_node

    for inline_node in inline_mod.graph.nodes:
        if inline_node.op == "placeholder":
            replacement_mapping[inline_node] = (
                call_mod_kwargs[inline_node.name]
                if inline_node.name in call_mod_kwargs
                else call_mod_args[ph_count]
            )

            ph_count += 1
            continue

        if inline_node.op == "output":
            outputs = inline_node.args[0]
            output_replacements = map_arg(outputs, replacement_fn)

            # If output is a tuple, we need to handle getitem users specially.
            # Capture users before replace_all_uses_with modifies them.
            getitem_users: list[torch.fx.Node] = []
            if isinstance(output_replacements, (list, tuple)):
                import operator

                getitem_users = [
                    user
                    for user in call_mod_node_to_replace.users
                    if user.op == "call_function"
                    and user.target is operator.getitem
                    and isinstance(user.args[1], int)
                ]

            call_mod_node_to_replace.replace_all_uses_with(output_replacements)

            # Inline getitem nodes that now index into the tuple literal
            for user in getitem_users:
                idx = user.args[1]
                if not isinstance(idx, int):
                    raise AssertionError(f"Expected int index, got {type(idx)}")
                user.replace_all_uses_with(output_replacements[idx])
                gm.graph.erase_node(user)
                replacement_mapping[user] = output_replacements[idx]

            continue

        with gm.graph.inserting_before(call_mod_node_to_replace):
            new_node = gm.graph.node_copy(inline_node, replacement_fn)
        replacement_mapping[inline_node] = new_node

    # Explicitly remove the module that was just inlined,
    # this module may contain impure ops so cannot be dead code eliminated,
    # this module is unneeded as it's just inlined back to main graph.
    gm.graph.erase_node(call_mod_node_to_replace)
    if run_dce:
        gm.graph.eliminate_dead_code(is_impure_node=is_impure_node)

    return replacement_mapping


def get_unique_attr_name_in_module(mod_traced: torch.fx.GraphModule, name: str) -> str:
    """
    Make sure the name is unique (in a module) and can represents an attr.
    """
    # Delete all characters that are illegal in a Python identifier.
    name = re.sub("[^0-9a-zA-Z_]+", "_", name)
    if name[0].isdigit():
        name = f"_{name}"
    # Now make sure it is in fact unique to the module by incrementing suffix value.
    while hasattr(mod_traced, name):
        match = re.match(r"(.*)_(\d+)$", name)
        if match is None:
            name = name + "_1"
        else:
            base, num = match.group(1, 2)
            name = f"{base}_{int(num) + 1}"

    return name


def split_const_subgraphs(
    module: torch.nn.Module | torch.fx.GraphModule,
    skip_folding_node_fn: Callable[[torch.fx.Node], bool] | None = None,
    device_for_folded_attrs: str = "cpu",
    is_impure_node: Callable[[torch.fx.Node], bool] | None = None,
) -> FoldedGraphModule:
    """
    Looks through `module` for any nodes that have all constant attribute inputs
    and separates them out into their own constant subgraph, and returns a
    FoldedGraphModule which runs that constant subgraph on the first run to set
    attributes on the module prior to running the non-constant portion of the
    graph.

    `skip_folding_node_fn`, if provided, may be invoked on nodes owned by nested
    `call_module` subgraphs, not just top-level nodes: a `call_module` node is
    folded atomically, so it is skipped if any node inside its subgraph is
    skipped. Predicates must therefore be node-local; one that needs to resolve a
    node's `target` to a submodule must use `node.graph.owning_module` rather than
    a captured top-level module.

    `is_impure_node`, if provided, is forwarded to `eliminate_dead_code` so DCE
    preserves nodes the caller considers impure beyond the default
    `Node.is_impure()` check (e.g. out-variant ops that write a pre-allocated
    buffer via an `out=` kwarg not declared mutable in their schema).

    If `module` sets grad mode or autocast (`torch._C._set_grad_enabled`,
    `torch.amp._enter_autocast`), `split_module` needs every folded node to come
    before every other node, so a copy of the graph with them moved first is
    split; `module` itself is not changed. Folding runs on the first call, under
    the caller's grad and autocast mode rather than the graph's, so these are
    not folded: nodes inside an autocast region; after a grad-mode change, nodes
    whose result may require grad; and tensors that a `Tensor.requires_grad_`
    method call changes in place, with everything computed from them. Nothing is
    folded if an autocast region is not exited in the graph. For these graphs,
    `is_impure_node` (or DCE's default check, if it is None) is wrapped so that
    DCE also keeps the grad-mode and autocast calls, the `requires_grad_` method
    calls and the `set_inplace_requires_grad_allowed` calls Dynamo puts around
    them.
    """

    import sympy

    if not isinstance(module, torch.fx.GraphModule):
        mod_traced = torch.fx.symbolic_trace(module)
    else:
        mod_traced = module

    def _subgraph_has_impure_ops(module: torch.fx.GraphModule) -> bool:
        """
        Return True if a GraphModule type subgraph contains any impure op, else False.
        """
        if not isinstance(module, torch.fx.GraphModule):
            raise AssertionError(
                "caller should only pass GraphModule to subgraph_has_impure_ops check"
            )
        for node in module.graph.nodes:
            if node.op == "call_function" and node.is_impure():
                return True
            if (
                node.op == "call_module"
                # pyrefly: ignore [not-callable]
                and (submodule := module.get_submodule(node.target))
                and isinstance(submodule, torch.fx.GraphModule)
            ):
                return _subgraph_has_impure_ops(submodule)
        return False

    def _subgraph_has_skipped_node(
        module: torch.fx.GraphModule,
        skip_fn: Callable[[torch.fx.Node], bool],
    ) -> bool:
        """
        Return True if a GraphModule type subgraph contains any node that
        `skip_fn` says to skip, recursing into nested submodules.
        """
        for node in module.graph.nodes:
            if node.op in {"placeholder", "output"}:
                continue
            if skip_fn(node):
                return True
            if (
                node.op == "call_module"
                # pyrefly: ignore [not-callable]
                and (submodule := module.get_submodule(node.target))
                and isinstance(submodule, torch.fx.GraphModule)
                and _subgraph_has_skipped_node(submodule, skip_fn)
            ):
                return True
        return False

    # Build up a list of const_nodes, defined as nodes that are themselves
    # get_attrs, or have all get_attr or other constant node inputs.
    const_nodes: set[torch.fx.Node] = set()
    found_const_folding = False
    graph = mod_traced.graph
    has_global_state = any(
        graph.find_nodes(op="call_function", target=fn)
        for fn in _side_effectful_need_to_be_preserved_pre_dispatch
    )
    open_autocasts: set[torch.fx.Node] = set()
    grad_mode_changed = False
    may_require_grad: set[torch.fx.Node] = set()
    # `requires_grad_()` changes its input at run time, after folding. Dynamo
    # wraps it in `set_inplace_requires_grad_allowed` calls.
    set_inplace_allowed = torch._C._functorch.set_inplace_requires_grad_allowed
    unfoldable: set[torch.fx.Node] = set()
    if has_global_state:
        calls = graph.find_nodes(op="call_method", target="requires_grad_")
        inputs = [n.args[0] for n in calls if isinstance(n.args[0], torch.fx.Node)]
        # Every read of an attribute that is changed in place.
        attrs = {n.target for n in inputs if n.op == "get_attr"}
        reads = [n for n in graph.find_nodes(op="get_attr") if n.target in attrs]
        toggles = graph.find_nodes(op="call_function", target=set_inplace_allowed)
        unfoldable = {*calls, *inputs, *reads, *toggles}
    for node in graph.nodes:
        target = node.target
        if target is torch.amp._enter_autocast:
            open_autocasts.add(node)
        elif target is torch.amp._exit_autocast:
            open_autocasts.discard(node.args[0])
        elif target is torch._C._set_grad_enabled:
            grad_mode_changed = True

        # Skip over placeholders/outputs because they can't be const folded and
        # we don't want to add tags to them.
        if node.op in {"placeholder", "output"} or node in unfoldable:
            continue

        # If the node itself is constant, or all of its inputs are constant,
        # then tag it as constant.
        if node.op == "get_attr":
            # Only fold get_attr nodes that resolve to tensors (parameters,
            # buffers). Module references and unresolvable paths must be
            # excluded -- split_module handles get_attr nodes outside the
            # normal partition callback, so tagging alone is not enough.
            try:
                parts = node.target.split(".")
                obj = mod_traced
                for part in parts:
                    obj = getattr(obj, part)
            except AttributeError:
                continue
            if isinstance(obj, (torch.nn.Module, types.ModuleType)):
                continue
            if isinstance(obj, torch.Tensor) and obj.requires_grad:
                may_require_grad.add(node)
        elif not set(node.all_input_nodes).issubset(const_nodes):
            continue
        elif open_autocasts:
            # Autocast would change the dtype this node computes in.
            continue
        elif (
            node.op == "call_module"
            or node.target is torch.nn.Parameter
            or node.kwargs.get("requires_grad")
            or getattr(
                node.meta.get("val", node.meta.get("example_value")),
                "requires_grad",
                False,
            )
            or not may_require_grad.isdisjoint(node.all_input_nodes)
        ):
            # Whether a folded result requires grad depends on the caller's grad
            # mode when folding runs, not on the graph's.
            may_require_grad.add(node)
            if grad_mode_changed:
                continue

        # If provided skip folding function says to skip, then skip. Also skip a
        # call_module node whose subgraph contains a node that should be skipped,
        # since a call_module node can only be folded as a whole.
        if skip_folding_node_fn is not None:
            if skip_folding_node_fn(node):
                continue
            if (
                node.op == "call_module"
                # pyrefly: ignore [not-callable]
                and (target_mod := mod_traced.get_submodule(node.target))
                and isinstance(target_mod, torch.fx.GraphModule)
                and _subgraph_has_skipped_node(target_mod, skip_folding_node_fn)
            ):
                continue

        # Skip folding side-effectful functions
        if node.is_impure():
            continue

        # Skip folding nodes that have symbolic fill_value
        if isinstance(node.kwargs.get("fill_value", None), sympy.Expr):
            continue

        # Skip folding submodules that have impure ops
        if (
            node.op == "call_module"
            # pyrefly: ignore [not-callable]
            and (target_mod := mod_traced.get_submodule(node.target))
            and isinstance(target_mod, torch.fx.GraphModule)
            and _subgraph_has_impure_ops(target_mod)
        ):
            continue

        # Must be a constant foldable node at this point.
        const_nodes.add(node)
        if node.op != "get_attr":
            found_const_folding = True

    # If we did not find any const folding then return early without a const fold
    # subgraph. split_module rejects an autocast region that is not exited.
    if not found_const_folding or open_autocasts:
        return FoldedGraphModule(mod_traced, mod_traced.graph)

    if has_global_state:
        # Split a copy with the constant nodes first, keeping the caller's module.
        def position(n: torch.fx.Node) -> int:
            return 0 if n.op == "placeholder" else 1 if n in const_nodes else 2

        reordered = torch.fx.Graph()
        env: dict[torch.fx.Node, torch.fx.Node] = {}
        for node in sorted(graph.nodes, key=position):
            env[node] = reordered.node_copy(node, env.__getitem__)
        const_nodes = {env[n] for n in const_nodes}
        mod_traced = torch.fx.GraphModule(mod_traced, reordered)

        # DCE must keep these calls, whose results are unused, whatever the
        # caller's check says. Otherwise use the caller's check, or the one
        # `eliminate_dead_code` uses by default.
        caller_is_impure = is_impure_node
        impure_random = True
        if torch._guards.TracingContext.try_get():
            impure_random = torch._inductor.config.fallback_random
        kept_functions = (
            *_side_effectful_need_to_be_preserved_pre_dispatch,
            set_inplace_allowed,
        )

        def keep_global_state_calls(n: torch.fx.Node) -> bool:
            if n.op == "call_function" and n.target in kept_functions:
                return True
            if n.op == "call_method" and n.target == "requires_grad_":
                return True
            if caller_is_impure is not None:
                return caller_is_impure(n)
            return n.is_impure(impure_random)

        is_impure_node = keep_global_state_calls

    # Partition the module into two: submod_0 for constant folding subgraph, and
    # submod_1 for the rest.
    def mod_partition(node: torch.fx.Node) -> int:
        return 0 if node in const_nodes else 1

    split = split_module(mod_traced, module, mod_partition)

    const_mod_name, non_const_mod_name = "submod_0", "submod_1"
    # Safely get submod_1 in case there are no non-const nodes
    const_gm = getattr(split, const_mod_name)
    if not isinstance(const_gm, torch.fx.GraphModule):
        raise AssertionError(
            f"Expected GraphModule for {const_mod_name}, got {type(const_gm)}"
        )
    non_const_mod = getattr(split, non_const_mod_name, None)
    non_const_gm: torch.fx.GraphModule | None = None
    if non_const_mod is not None:
        if not isinstance(non_const_mod, torch.fx.GraphModule):
            raise AssertionError(
                f"Expected GraphModule for {non_const_mod_name}, got {type(non_const_mod)}"
            )
        non_const_gm = non_const_mod

    # The module that a call_module node refers to gets copied to submodules during split.
    # The path to the module also gets inlined, i.e. mod.a.b -> mod_a_b. Here we need to
    # attach inlined modules to `split` as it's the owning module now.
    if non_const_gm is not None:
        for node in non_const_gm.graph.nodes:
            if node.op == "call_module":
                setattr(split, node.target, getattr(non_const_gm, node.target))
    for node in const_gm.graph.nodes:
        if node.op == "call_module":
            setattr(split, node.target, getattr(const_gm, node.target))

    # split_module currently does not use get_attrs for attrs. Instead it passes
    # them in as args from the parent module, which used get_attrs. Here we set
    # them as get_attrs inside const_gm, allowing for running folding without
    # somehow a priori knowing the attrs that should be passed as args. We can
    # unconditionally do this for all placeholders because we know all
    # placeholders to const_gm must be constants accessible via get_attr.
    call_const_gm_args = None
    for node in split.graph.nodes:
        if node.op == "call_module":
            if node.target == const_mod_name:
                call_const_gm_args = node.args
                break
    if call_const_gm_args is None:
        raise AssertionError("Could not find call_module node for const_gm")

    # Here we do the actual replacement of placeholders to get_attrs. Note that here we
    # set the const_gm.graph into a new root_const_gm with split as the root module,
    # because we are fetching attributes directly from the root module, instead of
    # fetching them from const_gm. Example: The const_gm must have some format like:
    # graph():
    #    %inp : [num_users=1] = placeholder[target=const_inp]
    #    %add : [num_users=1] = call_function[target=operator.add](args = (%inp, %inp), kwargs = {})
    #    return add
    # We replace that with the following, which does not have any placeholders:
    # graph():
    #    %inp_1 : [num_users=1] = get_attr[target=const_inp]
    #    %add : [num_users=1] = call_function[target=operator.add](args = (%inp_1, %inp_1), kwargs = {})
    #    return add
    root_const_gm = torch.fx.GraphModule(split, const_gm.graph)

    # The order of placeholders in the const_gm graph should match the order of
    # args in the outer module, so we can simply use an index for the
    # placeholder mapping
    ph_idx = 0
    for node in root_const_gm.graph.nodes:
        if node.op == "output":
            multiple_outputs = isinstance(node.args[0], tuple)
            continue
        if node.op != "placeholder":
            continue
        if ph_idx >= len(call_const_gm_args):
            raise AssertionError(
                f"Placeholder index {ph_idx} out of range for args "
                f"(len={len(call_const_gm_args)})"
            )
        in_node = call_const_gm_args[ph_idx]
        ph_idx += 1
        if in_node.op != "get_attr":
            raise AssertionError(f"Expected get_attr, got {in_node.op}")
        with root_const_gm.graph.inserting_before(node):
            new_node = root_const_gm.graph.get_attr(in_node.target)
        new_node.meta = node.meta.copy()
        node.replace_all_uses_with(new_node)
        root_const_gm.graph.erase_node(node)
    if "multiple_outputs" not in locals():
        raise AssertionError("multiple_outputs not set in loop")

    # Now find the call to const_gm inside split, and replace it with a getattr to the
    # folded tensor(s) that result from constant folding. Note that we don't need to
    # worry about whether this is one or more tensors because the original graph
    # correctly uses getitem to extract individual tensors if there are multiple folded.
    fx_const_folded_attrs_name = get_unique_attr_name_in_module(
        mod_traced, "_FX_CONST_FOLDED_ATTRS"
    )
    setattr(
        split,
        fx_const_folded_attrs_name,
        torch.nn.ParameterList() if multiple_outputs else torch.nn.Parameter(),  # type: ignore[possibly-undefined]
    )
    for node in split.graph.nodes:
        if node.op == "call_module" and node.target == const_mod_name:
            with node.graph.inserting_before(node):
                folded_attrs = node.graph.get_attr(fx_const_folded_attrs_name)
            folded_attrs.meta = node.meta.copy()
            node.replace_all_uses_with(folded_attrs)
            break

    # Finally, inline the non-constant submod (if it exists) into the split submod.
    # This is so that the original caller who may have passed in a graph module will
    # get back out a graph module whose graph is traced to the same granularity.
    if hasattr(split, non_const_mod_name):
        _inline_module(split, non_const_mod_name, is_impure_node=is_impure_node)

    split.graph.eliminate_dead_code(is_impure_node=is_impure_node)

    return FoldedGraphModule(
        split,
        split.graph,
        root_const_gm.graph,
        fx_const_folded_attrs_name,
        device_for_folded_attrs,
    )
