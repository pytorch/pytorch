"""
Partitioning of the joint graphs of invoke_subgraph regions inside a joint graph.
See run_joint_graph_passes_on_hops.
"""

import contextlib
import copy
import dataclasses
import functools
import itertools
import operator
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import torch
from torch._dispatch.python import enable_python_dispatcher
from torch._guards import detect_fake_mode
from torch._inductor.fx_passes.control_dependencies import control_deps
from torch.fx.experimental.proxy_tensor import is_sym_node
from torch.utils._ordered_set import OrderedSet

from .schemas import AOTConfig


@dataclasses.dataclass(frozen=True)
class InvokeSubgraphHopGraphs:
    """
    The `new_fw_hop_gm` and `new_bw_hop_gm` that partitioning the `joint_hop_gm`
    of a region gives, and what is needed to restitch them into the bigger
    `joint_gm`.
    """

    old_num_fw_outputs: int
    old_num_fw_inputs: int

    new_fw_hop_gm: torch.fx.GraphModule
    new_bw_hop_gm: torch.fx.GraphModule
    new_num_sym_nodes: int
    new_num_saved_nodes: int

    # See _unalias_outputs
    rebuild_fw_outputs: torch.fx.Graph | None
    rebuild_bw_outputs: torch.fx.Graph | None


def prepare_for_partitioner(
    mod: torch.fx.GraphModule, num_primals: int, num_fw_outputs: int
) -> torch.fx.GraphModule:
    # min-cut partitioner requires the placeholders to have primals and
    # tangents string in the node.name. The signature of the joint graph is
    # (*primals, *tangents)

    # We also have to update the output signature which is right now
    # (*grads, *fw_outs) and we have to change to (*fw_outs, *grads) for the
    # partitioner to work.
    new_graph = torch.fx.Graph()
    env = {}

    primals_counter = itertools.count(0)
    tangents_counter = itertools.count(0)

    for idx, node in enumerate(mod.graph.nodes):
        if node.op == "placeholder":
            if idx < num_primals:
                env[node] = new_graph.placeholder(f"primals_{next(primals_counter)}")
            else:
                env[node] = new_graph.placeholder(f"tangents_{next(tangents_counter)}")
            env[node].meta = copy.copy(node.meta)
        elif node.op == "output":
            # Reverse the (*grads, *fw_outs) to (*fw_outs, *grads)
            # The reason for having the reversed signature in the first
            # place is to simplify step 3.
            old_outputs = node.args[0]
            new_outputs = (
                *old_outputs[-num_fw_outputs:],
                *old_outputs[:-num_fw_outputs],
            )
            new_outputs = [env[n] if n else None for n in new_outputs]
            new_graph.output(tuple(new_outputs))
        else:
            env[node] = new_graph.node_copy(node, lambda n: env[n])
            env[node].meta = copy.copy(node.meta)

    new_graph.lint()

    out = torch.fx.GraphModule(mod, new_graph)
    return out


def _get_partition_fn(
    fw_hop_node: torch.fx.Node,
    aot_config: AOTConfig,
    default_partition_fn: Callable[
        ..., tuple[torch.fx.GraphModule, torch.fx.GraphModule]
    ]
    | None,
) -> tuple[bool, Callable[..., tuple[torch.fx.GraphModule, torch.fx.GraphModule]]]:
    """
    Return either `default_partition_fn` or a HOP specific partition function.

    If a HOP specific partition function is returned, used_hop_custom_partition is True.

    See Note [InvokeSubgraphHOP Partitioner]
    """
    used_hop_custom_partition = False

    # Check for HOP-specific partition function first. This is needed because
    # run_joint_graph_passes_on_hops can be called without an outer stage-2
    # partition function (e.g., in aot_stage1_graph_capture before the remat
    # pass).
    if (
        fw_hop_node.target == torch._higher_order_ops.invoke_subgraph
        and "custom" in fw_hop_node.meta
        and "nested_region_config" in fw_hop_node.meta["custom"]
    ):
        hop_partition_fn = fw_hop_node.meta["custom"][
            "nested_region_config"
        ].partitioner
        if hop_partition_fn is not None:
            if callable(hop_partition_fn):
                raw_partitioner = hop_partition_fn
            elif not isinstance(hop_partition_fn, str):
                raise AssertionError(
                    f"expected hop_partition_fn to be str, got {type(hop_partition_fn)}"
                )
            else:
                match hop_partition_fn:
                    case "default_partition":
                        raw_partitioner = (
                            torch._functorch.partitioners.default_partition
                        )
                    case "min_cut_rematerialization_partition":
                        raw_partitioner = torch._functorch.partitioners.min_cut_rematerialization_partition
                    case _:
                        raise ValueError(
                            f"Unknown HOP partitioner config: {hop_partition_fn}"
                        )

            # Route through Inductor's `partition_fn` so joint-graph passes
            # (e.g. scatter_upon_const_tensor) run on the HOP subgraph before
            # the user-selected raw partitioner.
            from torch._inductor.compile_fx import (
                partition_fn as _inductor_partition_fn,
            )

            return True, functools.partial(
                _inductor_partition_fn, partitioner_fn_override=raw_partitioner
            )

    # Fall back to the parent partitioner from aot_config. When the outer
    # compile is Inductor this is already `compile_fx.partition_fn` so
    # joint-graph passes run there too.
    if default_partition_fn is None:
        raise AssertionError("default_partition_fn must not be None")
    return used_hop_custom_partition, default_partition_fn


def _has_invoke_subgraph_node(gm: torch.fx.GraphModule):
    from torch._higher_order_ops import invoke_subgraph

    for node in gm.graph.nodes:
        if node.op == "call_function" and node.target is invoke_subgraph:
            return True
    return False


def _find_hop_nodes(
    joint_gm: torch.fx.GraphModule,
) -> tuple[list[Any], list[Any]]:
    """
    The fw and bw invoke_subgraph HOP nodes of `joint_gm`, in graph order. The
    args of these nodes are untyped: args[0] is the get_attr node of the
    subgraph and args[1] is its identifier, a str.
    """
    from torch._higher_order_ops import invoke_subgraph

    fw_hop_nodes: list[Any] = []
    bw_hop_nodes: list[Any] = []
    for node in joint_gm.graph.nodes:
        if (
            node.op == "call_function"
            and node.target is invoke_subgraph
            and isinstance(node.args[1], str)
        ):
            if node.args[1].startswith("fw"):
                fw_hop_nodes.append(node)
            elif node.args[1].startswith("bw"):
                bw_hop_nodes.append(node)
    return fw_hop_nodes, bw_hop_nodes


def _pair_by_call_id(
    fw_hop_nodes: list[Any], bw_hop_nodes: list[Any]
) -> dict[torch.fx.Node, torch.fx.Node]:
    """
    Maps each bw HOP node to the fw HOP node of the same call.

    The fw and bw HOP counts are not necessarily equal. A fw HOP can have no
    corresponding bw HOP when autograd never runs backward through that call
    -- e.g. the user does `x_d = x.detach().requires_grad_()` between two
    regions, or some outputs are not used in the loss. Likewise, multiple fw
    calls in the same compile region can share a single bw if autograd dedups
    or DCEs intermediate bws.

    Pair fw and bw HOPs by `call_id` -- a per-call counter stamped by
    InvokeSubgraphAutogradOp's fw/bw on each FX node. This is unambiguous
    regardless of how autograd dispatched the backward (single outer
    `.backward()`, per-iter `.backward()` in a loop, interleaved regions).
    """
    fws_by_call_id: dict[int, torch.fx.Node] = {}
    for fw in fw_hop_nodes:
        cid = fw.meta.get("custom", {}).get("call_id")
        if cid is None:
            continue
        if cid in fws_by_call_id:
            raise AssertionError(
                f"duplicate call_id={cid} on fw HOPs "
                f"{fws_by_call_id[cid].name!r} and {fw.name!r}"
            )
        fws_by_call_id[cid] = fw

    bw_to_fw_hop_node: dict[torch.fx.Node, torch.fx.Node] = {}
    for bw in bw_hop_nodes:
        cid = bw.meta.get("custom", {}).get("call_id")
        if cid is None:
            raise AssertionError(
                f"bw HOP {bw.args[1]!r} has no call_id in meta['custom']"
            )
        fw = fws_by_call_id.get(cid)
        if fw is None:
            raise AssertionError(
                f"could not find matching fw HOP for bw {bw.args[1]!r} "
                f"with call_id={cid} (fw call_ids: {sorted(fws_by_call_id)})"
            )
        bw_to_fw_hop_node[bw] = fw
    return bw_to_fw_hop_node


def _find_extra_fws(
    fw_hop_nodes: list[Any],
    bw_to_fw_hop_node: dict[torch.fx.Node, torch.fx.Node],
) -> dict[str, list[torch.fx.Node]]:
    """
    Extra fws share a compile region with a paired bw but have no bw of
    their own (autograd may dedup or DCE the bw). They still must be
    rewritten to call the new partitioned fw subgraph, otherwise the output
    signatures diverge from the rewritten paired fws. Key by the bw
    identifier so the key matches the partitioned graphs of the region.
    """
    paired_fws = OrderedSet(bw_to_fw_hop_node.values())
    fw_args_to_bw_identifier: dict[str, str] = {}
    for bw, fw in bw_to_fw_hop_node.items():
        fw_arg = fw.args[1]
        bw_arg = bw.args[1]
        if not (isinstance(fw_arg, str) and isinstance(bw_arg, str)):
            raise AssertionError(
                f"expected fw/bw invoke_subgraph HOP args[1] to be str identifiers, "
                f"got fw={type(fw_arg)}, bw={type(bw_arg)}"
            )
        fw_args_to_bw_identifier.setdefault(fw_arg, bw_arg.removeprefix("bw"))
    extra_fws_by_id: dict[str, list[torch.fx.Node]] = defaultdict(list)
    for fw in fw_hop_nodes:
        if fw in paired_fws:
            continue
        bw_ident_key = fw_args_to_bw_identifier.get(fw.args[1])
        if bw_ident_key is None:
            continue
        extra_fws_by_id[bw_ident_key].append(fw)
    return extra_fws_by_id


# These return a view of their first argument, but their schemas do not say so.
_UNSAFE_VIEW_OPS = (
    torch.ops.aten._unsafe_view,
    torch.ops.aten.unsafe_split,
    torch.ops.aten.unsafe_split_with_sizes,
)


def _view_source(node: torch.fx.Node) -> torch.fx.Node | None:
    """The tensor that `node` is a view of, or None if it is not a view."""
    if node.target is operator.getitem:
        # `node` can be an output of a multi-output view such as split
        node = node.all_input_nodes[0]
    target = node.target
    if isinstance(target, torch._ops.OpOverload) and (
        target.is_view or target.overloadpacket in _UNSAFE_VIEW_OPS
    ):
        return node.all_input_nodes[0]
    return None


def _unalias_outputs(gm: torch.fx.GraphModule) -> torch.fx.Graph | None:
    """
    invoke_subgraph assumes that the outputs of its subgraph alias neither the
    inputs nor each other. The partitioner breaks that: the forward returns
    saved tensors that are primals, views of primals or a forward output, and
    the backward can return one tensor, or views of one tensor, as several
    gradients.

    Rewrite `gm` to return each storage once, and nothing that the caller can
    get from the inputs: no storage of an input, and no size computed from the
    inputs. If that changes the outputs, return a graph that takes the new
    outputs of `gm` followed by its inputs, and rebuilds the old outputs by
    replaying the views. The caller inlines it after each call of `gm`.
    """
    graph = gm.graph
    output_node = graph.output_node()
    old_outputs: Any = output_node.args[0]
    inputs = graph.find_nodes(op="placeholder")

    bases: dict[torch.fx.Node, torch.fx.Node] = {}
    num_outputs_of_base: dict[torch.fx.Node, int] = defaultdict(int)
    for out in old_outputs:
        if out is not None and isinstance(out.meta["val"], torch.Tensor):
            base = out
            while (source := _view_source(base)) is not None:
                base = source
            bases[out] = base
            num_outputs_of_base[base] += 1
    # A view that is the only output of its storage can stay
    bases = {
        out: base if base.op == "placeholder" or num_outputs_of_base[base] > 1 else out
        for out, base in bases.items()
    }

    # What the caller can compute. Sizes that `gm` returns are not included:
    # Inductor does not support using them in the graph that calls `gm`.
    replayable = OrderedSet([*inputs, *bases.values()])
    for node in graph.nodes:
        if (
            node.op == "call_function"
            and (is_sym_node(node) or _view_source(node) is not None)
            and all(arg in replayable for arg in node.all_input_nodes)
        ):
            replayable.add(node)

    new_outputs: list[torch.fx.Node | None] = []
    copies: dict[torch.fx.Node, torch.fx.Node] = {}
    for out in old_outputs:
        if out is None:
            new_outputs.append(None)
            continue
        if out not in replayable and out in bases and out not in copies:
            # This view needs a size that only `gm` has
            with graph.inserting_before(output_node):
                copies[out] = graph.call_function(torch.ops.aten.clone.default, (out,))
            copies[out].meta = {**out.meta, "val": out.meta["val"].clone()}
            new_outputs.append(copies[out])
        if out in bases:
            returned = bases[out]
        elif out in replayable:
            continue
        else:
            returned = out
        if returned not in new_outputs and returned.op != "placeholder":
            new_outputs.append(returned)
    if new_outputs == list(old_outputs):
        return None

    rebuild = torch.fx.Graph()
    env: dict[torch.fx.Node, torch.fx.Node] = {}
    for idx, out in enumerate(new_outputs):
        new_output = rebuild.placeholder(f"output_{idx}")
        if out is not None:
            env[out] = new_output
    for node in inputs:
        env[node] = rebuild.placeholder(node.name)
    for node in graph.nodes:
        if node in replayable and node not in env:
            env[node] = rebuild.node_copy(node, env.__getitem__)
    rebuild.output(
        tuple(out if out is None else env[copies.get(out, out)] for out in old_outputs)
    )
    rebuild.eliminate_dead_code()
    rebuild.lint()

    if "desc" in output_node.meta:
        descs = {
            copies.get(out, bases.get(out, out)): desc
            for out, desc in zip(old_outputs, output_node.meta["desc"])
        }
        output_node.meta["desc"] = [descs.get(out) for out in new_outputs]
    output_node.args = (tuple(new_outputs),)
    graph.eliminate_dead_code()
    graph.lint()
    gm.recompile()
    return rebuild


def _partition_hop(
    joint_gm: torch.fx.GraphModule,
    bw_hop_node: Any,
    fw_hop_node: torch.fx.Node,
    aot_config: AOTConfig,
    default_partition_fn: Callable[
        ..., tuple[torch.fx.GraphModule, torch.fx.GraphModule]
    ]
    | None,
) -> InvokeSubgraphHopGraphs:
    """Steps 1) and 2) for the region of `bw_hop_node`."""

    def num_outputs(mod: torch.fx.GraphModule) -> int:
        return len(mod.graph.find_nodes(op="output")[0].args[0])

    def num_inputs(mod: torch.fx.GraphModule) -> int:
        return len(mod.graph.find_nodes(op="placeholder"))

    # Collect some information from the forward hop graph
    fw_subgraph_attr = fw_hop_node.args[0]
    if not isinstance(fw_subgraph_attr, torch.fx.Node):
        raise AssertionError(
            f"expected fw invoke_subgraph HOP args[0] to be torch.fx.Node, "
            f"got {type(fw_subgraph_attr)}"
        )
    fw_subgraph_attr_target = fw_subgraph_attr.target
    if not isinstance(fw_subgraph_attr_target, str):
        raise AssertionError(
            f"expected fw invoke_subgraph HOP args[0].target to be str, "
            f"got {type(fw_subgraph_attr_target)}"
        )
    fw_hop_gm = getattr(joint_gm, fw_subgraph_attr_target)
    if not isinstance(fw_hop_gm, torch.fx.GraphModule):
        raise AssertionError(
            f"expected fw_hop_gm to be GraphModule, got {type(fw_hop_gm)}"
        )
    num_fw_inputs = num_inputs(fw_hop_gm)
    num_fw_outputs = num_outputs(fw_hop_gm)

    # Step 1) - Get the `joint_hop_gm`. During the Autograd dispatch key
    # tracing, we have put the joint_hop_graph in the backward hop graph
    # itself, so the backward graph is the joint graph.
    joint_hop_gm = getattr(joint_gm, bw_hop_node.args[0].target)
    if not isinstance(joint_hop_gm, torch.fx.GraphModule):
        raise AssertionError(
            f"expected joint_hop_gm to be GraphModule, got {type(joint_hop_gm)}"
        )

    # Prepare the graph for the partitioner
    joint_hop_gm = prepare_for_partitioner(joint_hop_gm, num_fw_inputs, num_fw_outputs)

    # TODO: invoke_subgraph should track which of its inputs static indices
    # so it can propagate them to the partitioner (and use in cudagraphs)
    static_lifetime_input_indices: list[int] = []

    used_hop_custom_partition, partition_fn = _get_partition_fn(
        fw_hop_node, aot_config, default_partition_fn
    )

    # Step 2) - Run joint graph passes and partitioner
    try:
        new_fw_hop_gm, new_bw_hop_gm = partition_fn(
            joint_hop_gm,
            [],
            num_fwd_outputs=num_fw_outputs,
            static_lifetime_input_indices=static_lifetime_input_indices,
        )
    except Exception as e:
        if used_hop_custom_partition:
            raise RuntimeError(
                f"Error in custom partition function for invoke_subgraph node {fw_hop_node.name}: {e}"
            ) from e
        else:
            raise

    # The number of symints and saved tensors
    new_fw_out_nodes = new_fw_hop_gm.graph.find_nodes(op="output")[0].args[0]
    extra_outputs = new_fw_out_nodes[num_fw_outputs:]
    symint_outputs = [n for n in extra_outputs if is_sym_node(n)]

    return InvokeSubgraphHopGraphs(
        old_num_fw_outputs=num_fw_outputs,
        old_num_fw_inputs=num_fw_inputs,
        new_fw_hop_gm=new_fw_hop_gm,
        new_bw_hop_gm=new_bw_hop_gm,
        new_num_sym_nodes=len(symint_outputs),
        new_num_saved_nodes=len(extra_outputs) - len(symint_outputs),
        rebuild_fw_outputs=_unalias_outputs(new_fw_hop_gm),
        rebuild_bw_outputs=_unalias_outputs(new_bw_hop_gm),
    )


def _propagate_meta_info(
    new_hop_gm: torch.fx.GraphModule,
    new_call_function_node: torch.fx.Node,
    old_call_function_node: torch.fx.Node,
) -> None:
    # Copy all the fields from the old call_function node. And then override
    # the `val` meta field with the outputs of new_hop_gm.
    new_call_function_node.meta = copy.copy(old_call_function_node.meta)

    output = new_hop_gm.graph.find_nodes(op="output")[0]
    out_example_vals = [n.meta["val"] if n else None for n in output.args[0]]
    new_call_function_node.meta["val"] = tuple(out_example_vals)


class _HopStitcher:
    """
    Step 3) Restitch the new fw and bw graphs back into the main graph.

    This is a very mechanical process. There are a quite a few pieces that we
    need to connect together to make it work. Lets try to understand the
    problem statement first.

    For the forward graph, the signature of the old_fw_hop_gm is
      inputs - (*primals)
      outputs - (*fw_outs)
    Now the signature of the new_fw_hop_gm is
      inputs - (*primals)     -- This is same
      outputs - (*fw_outs, *saved_tensors)    - This is different
    At a high level, this is an easy transformation, in the new graph we just
    have to replace the old_fw_hop_gm with the new_fw_hop_gm. Everything else
    falls into place, because the input signature (i.e. args) is same. And
    even though output signature is different, fw_outs are still at the same
    indexes as before. So the forward of the `joint_gm` works nicely.

    Now, lets look at the backward hop graph. Old signature
      inputs - (*primals, *tangents)
      outputs - (*grad_outs, *fw_outs)
    New signature
      inputs - (*saved_tensors, *tangents) -- Different
      outputs - (*grad_outs)  -- Different
    Here both input and output signature change. The output signature handling
    is quite easy because the grads_out are sitting at the right place, so we
    don't have to do anything.

    For the input signature, we have to collect the saved tensors from the
    corresponding forward graph output. Each bw node is rewritten together
    with the fw node that has the same `call_id`, so the saved tensors of a fw
    call go to the bw of that call, whatever the order of the nodes in the
    graph.

    The signatures above are the ones before _unalias_outputs, which removes
    the outputs that alias an input or another output. _get_outputs gives the
    old outputs back at each call.
    """

    def __init__(self, joint_gm: torch.fx.GraphModule) -> None:
        self.joint_gm = joint_gm
        self.already_added_new_hop_mods: OrderedSet[str] = OrderedSet()

    def add_new_hop_gm(self, new_subgraph_mod: torch.fx.GraphModule, name: str) -> str:
        new_subgraph_attr_name = f"partitioned_{name}"
        if new_subgraph_attr_name in self.already_added_new_hop_mods:
            return new_subgraph_attr_name

        self.joint_gm.register_module(new_subgraph_attr_name, new_subgraph_mod)
        self.already_added_new_hop_mods.add(new_subgraph_attr_name)
        return new_subgraph_attr_name

    def _get_outputs(
        self,
        new_node: torch.fx.Node,
        rebuild_outputs: torch.fx.Graph | None,
        wanted: range,
    ) -> Any:
        """
        Nodes for the outputs that the subgraph of `new_node` had before
        _unalias_outputs, indexable by `wanted`.
        """
        graph = self.joint_gm.graph

        def get_output(idx: int) -> torch.fx.Node:
            output = graph.call_function(operator.getitem, args=(new_node, idx))
            output.meta = copy.copy(new_node.meta)
            output.meta["val"] = new_node.meta["val"][idx]
            return output

        if rebuild_outputs is None:
            with graph.inserting_after(new_node):
                return {idx: get_output(idx) for idx in wanted}

        with graph.inserting_before(new_node.next):
            placeholders = rebuild_outputs.find_nodes(op="placeholder")
            num_outputs = len(new_node.meta["val"])
            # The operands can be fewer: thread_graphsafe_rng_from_hops passes
            # the RNG states later.
            env: dict[torch.fx.Node, Any] = dict(
                zip(placeholders[num_outputs:], new_node.args[2:])
            )
            for idx, node in enumerate(placeholders[:num_outputs]):
                if node.users:
                    env[node] = get_output(idx)
            for node in rebuild_outputs.nodes:
                if node.op != "call_function":
                    continue
                replayed = graph.node_copy(node, env.__getitem__)
                replayed.meta = copy.copy(new_node.meta)
                # Not the `val` of `node`: the view has to share the storage of
                # the operand or output of this call.
                args, kwargs = torch.fx.map_arg(
                    (replayed.args, replayed.kwargs), lambda n: n.meta["val"]
                )
                with (
                    detect_fake_mode((args, kwargs)) or contextlib.nullcontext(),
                    enable_python_dispatcher(),
                ):
                    replayed.meta["val"] = replayed.target(*args, **kwargs)  # type: ignore[operator]
                env[node] = replayed
            return torch.fx.map_arg(
                rebuild_outputs.output_node().args[0], env.__getitem__
            )

    def _replace_hop_node(
        self,
        old_node: torch.fx.Node,
        new_node: torch.fx.Node,
        rebuild_outputs: torch.fx.Graph | None,
        wanted: range,
    ) -> list[torch.fx.Node]:
        """
        Replace `old_node` by `new_node`, whose outputs before _unalias_outputs
        start with those of `old_node`. Return the ones at the `wanted` indices.
        """
        outputs = self._get_outputs(new_node, rebuild_outputs, wanted)
        if rebuild_outputs is None:
            old_node.replace_all_uses_with(new_node)
        else:
            for user in list(old_node.users):
                if user.target is operator.getitem:
                    user.replace_all_uses_with(outputs[user.args[1]])
                    self.joint_gm.graph.erase_node(user)
                elif user.target is control_deps and old_node not in user.args[1:]:
                    # Only orders the call, does not read its outputs
                    user.replace_input_with(old_node, new_node)
                else:
                    raise AssertionError(f"unexpected use of {old_node}: {user}")
        self.joint_gm.graph.erase_node(old_node)
        return [outputs[idx] for idx in wanted]

    def rewrite_fw_node(
        self,
        fw_node: torch.fx.Node,
        identifier: str,
        hop_graphs: InvokeSubgraphHopGraphs,
        saved_output_indices: range,
    ) -> list[torch.fx.Node]:
        """
        Replace `fw_node` by a call of the new_fw_hop_gm, which has the same
        inputs and, before _unalias_outputs, returns
        (*fw_outs, *saved_tensors, *sym_nodes). Return the nodes of the outputs
        at `saved_output_indices`.
        """
        from torch._higher_order_ops import invoke_subgraph

        graph = self.joint_gm.graph
        fw_subgraph_attr = fw_node.args[0]
        if not isinstance(fw_subgraph_attr, torch.fx.Node):
            raise AssertionError(
                f"expected fw invoke_subgraph HOP args[0] to be torch.fx.Node, "
                f"got {type(fw_subgraph_attr)}"
            )
        new_fw_hop_gm = hop_graphs.new_fw_hop_gm
        with graph.inserting_after(fw_node):
            new_fw_mod_attr_name = self.add_new_hop_gm(new_fw_hop_gm, f"fw{identifier}")
            new_fw_mod_attr = graph.get_attr(new_fw_mod_attr_name)
            new_fw_mod_attr.meta = copy.copy(fw_subgraph_attr.meta)

        with graph.inserting_after(new_fw_mod_attr):
            new_fw_node = graph.call_function(
                the_function=invoke_subgraph,
                args=(
                    new_fw_mod_attr,
                    new_fw_mod_attr_name,
                    *fw_node.args[2:],
                ),
            )
            _propagate_meta_info(new_fw_hop_gm, new_fw_node, fw_node)

        return self._replace_hop_node(
            fw_node, new_fw_node, hop_graphs.rebuild_fw_outputs, saved_output_indices
        )

    def rewrite_bw_node(
        self,
        bw_node: Any,
        fw_node: torch.fx.Node,
        hop_graphs: InvokeSubgraphHopGraphs,
        extra_fw_outputs: list[torch.fx.Node],
    ) -> None:
        """
        Replace `bw_node` by a call of the new_bw_hop_gm.

        Old bw graph signature : (*primals, *tangents)
        New signature will be : (*sym_nodes, *saved_tensors, *tangents)
        `extra_fw_outputs` are the saved tensors that the rewritten fw node of
        the same call returns, in the order (*saved_nodes, *sym_nodes).
        Partitioner has this quirk where the backward wants sym_nodes first.
        """
        from torch._higher_order_ops import invoke_subgraph
        from torch._higher_order_ops.invoke_subgraph import (
            get_backward_nested_region_config,
        )

        graph = self.joint_gm.graph
        new_bw_hop_gm = hop_graphs.new_bw_hop_gm
        saved_tensor_nodes = extra_fw_outputs[: hop_graphs.new_num_saved_nodes]
        sym_nodes = extra_fw_outputs[hop_graphs.new_num_saved_nodes :]
        tangents = list(bw_node.args[2 + hop_graphs.old_num_fw_inputs :])
        operands = sym_nodes + saved_tensor_nodes + tangents

        # Insert the new_bw_hop_gm into the joint_gm
        with graph.inserting_after(bw_node):
            new_bw_mod_attr_name = self.add_new_hop_gm(new_bw_hop_gm, bw_node.args[1])
            new_bw_mod_attr = graph.get_attr(new_bw_mod_attr_name)
            new_bw_mod_attr.meta = copy.copy(bw_node.args[0].meta)

        with graph.inserting_after(new_bw_mod_attr):
            new_bw_node = graph.call_function(
                the_function=invoke_subgraph,
                args=(
                    new_bw_mod_attr,
                    new_bw_mod_attr_name,
                    *operands,
                ),
            )
            _propagate_meta_info(new_bw_hop_gm, new_bw_node, bw_node)
            # Since the partitioner is run after the graph passes, we have lost
            # the eager information and cannot faithfully extract the eager
            # inputs for the new partitioned backward graph. For the forward
            # graph, it was fine because the input signature remains same.
            new_bw_node.meta.pop("eager_input_vals", None)

            # When the region sets backward-specific inductor config, compile the
            # partitioned backward under it; the forward keeps its own config.
            fw_region_config = fw_node.meta.get("custom", {}).get(
                "nested_region_config"
            )
            # get_backward_nested_region_config returns fw_config unchanged when
            # the region has no distinct backward config, so identity tells us
            # whether to stamp.
            bw_region_config = get_backward_nested_region_config(fw_region_config)
            if bw_region_config is not fw_region_config:
                # Re-stamp on the fresh backward node's meta["custom"] (the source
                # of truth: unlike a GraphModule's meta it survives FX transforms).
                # Lowering picks it up via the subgraph-module mirror (_propagate_*)
                # or the ir.py node fallback.
                new_bw_node.meta["custom"] = {
                    **new_bw_node.meta.get("custom", {}),
                    "nested_region_config": bw_region_config,
                }

        self._replace_hop_node(
            bw_node, new_bw_node, hop_graphs.rebuild_bw_outputs, range(0)
        )


def run_joint_graph_passes_on_hops(
    joint_gm: torch.fx.GraphModule,
    joint_inputs: Any,
    aot_config: AOTConfig,
    *,
    default_partition_fn: Callable[
        ..., tuple[torch.fx.GraphModule, torch.fx.GraphModule]
    ]
    | None = None,
) -> torch.fx.GraphModule:
    """
    This pass runs the joint graph passes on the HOP graph. In torch.compile, we
    typically have many passes which work on the joint graph and then end with a
    partitioner.


    The partitioner part is quite mechanical to handle. HOP have their own
    forward and backward graph. The process can be broken into following steps

    1) Get a `joint_hop_gm` from the `fw_hop_gm` and `bw_hop_gm`
    2) Run joint graph passes on the `joint_hop_gm` to get `new_fw_hop_gm` and `new_bw_hop_gm`
    3) Stitch the `new_fw_hop_gm` and `new_bw_hop_gm` back into the `joint_gm`.

    The terminology used in the code is
    `joint_graph/joint_gm` : Refers to the main graph. This may contain many HOPs which have their own `hop_graph`
    `fw_hop_graph/fw_hop_gm` : Refers to the forward graph associated with a HOP.
    `bw_hop_graph/bw_hop_gm` : Refers to the backward graph associated with a HOP.
    `joint_hop_graph/joint_hop_gm` : Refers to the subgraph associated with the HOP like invoke_subgraph.
    `new_fw_hop_graph/new_fw_hop_gm` : Refers to the forward graph after partitioning is applied to `joint_hop_gm`.
    `new_bw_hop_graph/new_bw_hop_gm` : Refers to the backward graph after partitioning is applied to `joint_hop_gm`.

    NB: This pass works for invoke_subgraph today because we took extra care in
    the Autograd.Dispatch key of invoke_subgraph to vastly simplify Step 1.

    NB: This pass only matches **top-level** invoke_subgraph HOP nodes in
    `joint_gm`. It does not recurse into subgraph modules, so when one
    `nested_compile_region` is invoked from inside another, the inner
    invoke_subgraph HOPs live inside the outer's subgraph module and are not
    paired here. Top-level HOPs are still paired correctly via `call_id`;
    recursive partitioning of nested regions is left to downstream passes.
    """
    fw_hop_nodes, bw_hop_nodes = _find_hop_nodes(joint_gm)
    if not bw_hop_nodes:
        return joint_gm

    bw_to_fw_hop_node = _pair_by_call_id(fw_hop_nodes, bw_hop_nodes)
    extra_fws_by_id = _find_extra_fws(fw_hop_nodes, bw_to_fw_hop_node)

    # Steps 1) and 2), once per region. This saves redundant joint graph
    # passes for same subgraphs.
    new_hop_graphs: dict[str, InvokeSubgraphHopGraphs] = {}
    for bw_node in bw_hop_nodes:
        identifier = bw_node.args[1].removeprefix("bw")
        if identifier not in new_hop_graphs:
            new_hop_graphs[identifier] = _partition_hop(
                joint_gm,
                bw_node,
                bw_to_fw_hop_node[bw_node],
                aot_config,
                default_partition_fn,
            )

    # Step 3). Make changes to the corresponding fw and bw node pair
    # simultaneously. This removes the need of any bookkeeping.
    stitcher = _HopStitcher(joint_gm)
    for bw_node in reversed(bw_hop_nodes):
        identifier = bw_node.args[1].removeprefix("bw")
        hop_graphs = new_hop_graphs[identifier]
        fw_node = bw_to_fw_hop_node[bw_node]
        num_fw_outs = hop_graphs.old_num_fw_outputs
        num_extra_outs = hop_graphs.new_num_saved_nodes + hop_graphs.new_num_sym_nodes
        extra_fw_outputs = stitcher.rewrite_fw_node(
            fw_node,
            identifier,
            hop_graphs,
            range(num_fw_outs, num_fw_outs + num_extra_outs),
        )
        stitcher.rewrite_bw_node(bw_node, fw_node, hop_graphs, extra_fw_outputs)

    # Rewrite extra (unpaired) fws to call the new partitioned fw subgraph.
    # Their additional saved-tensor outputs become dead and are pruned by
    # eliminate_dead_code.
    for identifier, extras in extra_fws_by_id.items():
        for fw_node in extras:
            stitcher.rewrite_fw_node(
                fw_node, identifier, new_hop_graphs[identifier], range(0)
            )

    joint_gm.graph.eliminate_dead_code()
    joint_gm.graph.lint()
    joint_gm.recompile()
    return joint_gm
