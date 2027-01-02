"""The partitioner's passes that decide, before the cut, which values must be saved."""

from __future__ import annotations

import logging
import operator

import torch
import torch.fx as fx
from torch._logging import warning_once
from torch.utils._ordered_set import OrderedSet
from torch.utils.checkpoint import CheckpointPolicy

from ._partitioner_utils import (
    _has_tag_is_backward,
    _has_tag_must_be_in_backward,
    _has_tag_must_be_in_forward,
    _is_tuple_producer,
    must_recompute,
)
from .descriptors import (
    AOTInput,
    AOTOutput,
    InputMutationAOTOutput,
    SubclassGetAttrAOTInput,
    SubclassGetAttrAOTOutput,
)
from .utils import is_with_effects


# The partitioner's passes all log under its name.
log: logging.Logger = logging.getLogger("torch._functorch.partitioners")

aten = torch.ops.aten


def has_recomputable_ops(fx_g: fx.GraphModule) -> bool:
    for node in fx_g.graph.nodes:
        if must_recompute(node):
            return True
    return False


def _tensor_results(node: fx.Node) -> list[fx.Node]:
    # A tuple-producing op cannot be saved itself, so return it with every getitem
    # below it: min-cut never bans a getitem, and nested outputs such as Tensor[]
    # add levels that checkpoint tags individually.
    if not _is_tuple_producer(node):
        return [node]
    getitems = [user for user in node.users if user.target is operator.getitem]
    return [node, *(r for getitem in getitems for r in _tensor_results(getitem))]


def _leaf_results(node: fx.Node) -> list[fx.Node]:
    # The results of node that can be saved: the getitem leaves that hold tensors.
    leaves = [n for n in _tensor_results(node) if not _is_tuple_producer(n)]
    return [n for n in leaves if not isinstance(n.meta.get("val"), (tuple, list))]


def force_save_collectives(joint_module: fx.GraphModule) -> None:
    """
    By default, the partitioner is not allowed to recompute collectives
    unless they come from a user-annotated AC region.
    See Note [Recomputing collectives in the partitioner]
    """

    for node in joint_module.graph.nodes:
        if (
            isinstance(node.target, torch._ops.OpOverload)
            and node.target.namespace == "_c10d_functional"
            and not must_recompute(node)
        ):
            for leaf in _leaf_results(node):
                leaf.meta["recompute"] = CheckpointPolicy.MUST_SAVE


def force_save_effectful_ops(joint_module: fx.GraphModule) -> None:
    """
    Force save outputs from with_effects nodes wrapping effectful ops.

    Effectful ops (registered via _register_effectful_op) should not be recomputed
    because they may have arbitrary global side effects (I/O, RNG state, collectives,
    etc.). We mark the tensor outputs of with_effects as MUST_SAVE to prevent
    recomputation of the effectful op.

    The with_effects node returns a tuple (token, result). We mark the
    with_effects node itself and all getitem outputs extracted from it as
    MUST_SAVE so neither min-cut rematerialization (which checks recompute
    policy on tuple producers) nor checkpointing recomputes the effectful op
    in backward; default_partition already skips tuple producers before
    checking MUST_SAVE.

    AOTAutograd cannot rematerialize a forward effect because the backward token
    chain is established before partitioning. Reject an explicit MUST_RECOMPUTE
    policy instead of emitting an invalid saved-token calling convention.
    """

    for node in joint_module.graph.nodes:
        if not is_with_effects(node) or _has_tag_is_backward(node):
            continue
        if node.meta.get("recompute") == CheckpointPolicy.MUST_RECOMPUTE:
            raise RuntimeError(
                "AOTAutograd does not support MUST_RECOMPUTE for effectful "
                "operations because forward effects cannot join the backward "
                "effect-token chain."
            )
        for result in _tensor_results(node):
            result.meta["recompute"] = CheckpointPolicy.MUST_SAVE


def force_save_bw_mutation_src(joint_module: fx.GraphModule) -> None:
    # If we have mutations of the same primal in forward and backward,
    # We must not recompute the source of mutation to not apply twice.
    has_mutation_in_bw: OrderedSet[torch.fx.Node] = OrderedSet()
    for node in reversed(joint_module.graph.nodes):
        if node.op == "output":
            continue

        is_copy_ = node.target is torch.ops.aten.copy_.default
        if is_copy_:
            if _has_tag_must_be_in_backward(node):
                has_mutation_in_bw.add(node.args[0])

            if _has_tag_must_be_in_forward(node) and node.args[0] in has_mutation_in_bw:
                node.args[1].meta["recompute"] = CheckpointPolicy.MUST_SAVE
        else:
            # We use invariant of aotdispatch joint graph,
            # That we emit copy_ only in the end of it.
            # We do not want to iterate through all the joint graph,
            # so break at the first non-output, non-copy_ node.
            break


# Ops whose only tensor argument is read for its metadata, not its values.
_METADATA_ONLY_OPS = OrderedSet(
    [
        aten.empty_like.default,
        aten.zeros_like.default,
        aten.ones_like.default,
        aten.full_like.default,
        aten.new_empty.default,
        aten.new_empty_strided.default,
        aten.new_zeros.default,
        aten.new_ones.default,
        aten.new_full.default,
        aten.sym_size.int,
        aten.sym_stride.int,
        aten.sym_numel.default,
        aten.sym_storage_offset.default,
    ]
)


def _mutated_input_desc(desc: AOTOutput | None) -> AOTInput | None:
    match desc:
        case InputMutationAOTOutput(mutated_input=inp):
            return inp
        case SubclassGetAttrAOTOutput(base=base, attr=attr):
            inp = _mutated_input_desc(base)
            return None if inp is None else SubclassGetAttrAOTInput(inp, attr)
    return None


def force_save_fw_mutated_input_readers(joint_module: fx.GraphModule) -> None:
    # Recomputing a read of an input the forward mutates is not equivalent to
    # saving that read. Example, where x requires grad and buf does not:
    #
    #   def f(x, buf):
    #       y = (x * (buf.view(-1) * 2)).sum()
    #       buf.add_(1)
    #       return y
    #
    # Simplified joint graph after functionalization:
    #
    #   x, buf, tangent = placeholders
    #   view = aten.view(buf, [-1])
    #   scale = aten.mul(view, 2)
    #   loss = aten.sum(aten.mul(x, scale))
    #   updated_buf = aten.add(buf, 1)
    #   grad_x = aten.mul(aten.expand(tangent, x.shape), scale)
    #   aten.copy_(buf, updated_buf)  # forward mutation kept in the graph
    #   return loss, grad_x
    #
    # An incorrect partition saves buf and recomputes scale:
    #
    #   forward(x, buf):
    #       scale = aten.mul(aten.view(buf, [-1]), 2)
    #       loss = aten.sum(aten.mul(x, scale))
    #       aten.copy_(buf, aten.add(buf, 1))
    #       return loss, buf
    #
    #   backward(saved_buf, tangent):
    #       scale = aten.mul(aten.view(saved_buf, [-1]), 2)
    #       return aten.mul(aten.expand(tangent, scale.shape), scale)
    #
    # saved_buf aliases the updated buffer, so recomputation reads buf_old + 1.
    # With tangent = 1, this computes 2 * (buf_old + 1) instead of 2 * buf_old
    # (or raises a saved-tensor version-counter error).
    #
    # Starting from buf, this pass follows view because it shares buf's storage.
    # Saving view would have the same aliasing problem. scale has independent
    # storage, so we mark it MUST_SAVE and stop walking that path.
    #
    # A correct partition saves scale:
    #
    #   forward(x, buf):
    #       scale = aten.mul(aten.view(buf, [-1]), 2)
    #       loss = aten.sum(aten.mul(x, scale))
    #       aten.copy_(buf, aten.add(buf, 1))
    #       return loss, scale
    #
    #   backward(saved_scale, tangent):
    #       return aten.mul(aten.expand(tangent, saved_scale.shape), saved_scale)
    #
    # saved_scale still contains 2 * buf_old after the mutation. Backward no
    # longer needs buf or any view of it. At budget zero, scale is explicitly
    # included in the saved-value candidates to preserve this behavior.
    #
    # updated_buf is also a materializing read and gets marked MUST_SAVE, but
    # backward does not need it, so it does not become a saved activation.
    #
    # If the mutation is replayed outside the graph, forward returns updated_buf
    # for the runtime wrapper to copy into buf. The same protection is needed:
    # the copy still happens before backward.
    #
    # Mutations applied by the runtime epilogue (including metadata-only ones)
    # are forward outputs described by InputMutationAOTOutput; mutations kept in
    # the graph are trailing write-backs (copy_, set_, resize_storage_bytes_) tagged
    # must_be_in_forward, with the mutated input as args[0].
    placeholders = joint_module.graph.find_nodes(op="placeholder")
    by_desc = {p.meta["desc"]: p for p in placeholders if "desc" in p.meta}
    output = joint_module.graph.output_node()
    runtime = [
        p
        for d in output.meta.get("desc", [])
        if (p := by_desc.get(_mutated_input_desc(d))) is not None
    ]
    in_graph = [
        inp
        for n in joint_module.graph.nodes
        if _has_tag_must_be_in_forward(n) and isinstance(inp := n.args[0], fx.Node)
    ]
    mutated_inputs = OrderedSet((*runtime, *in_graph))
    if not mutated_inputs:
        return

    # Saving a view of a mutated input does not snapshot it. Walk through aliasing
    # ops and pin the first forward reads of its data. Aliasing is decided by
    # storage, not op schema, since the getitems of split/chunk/unbind have none.
    from torch._inductor.fx_utils import get_node_storage

    tainted_storages = OrderedSet(
        st for st in map(get_node_storage, mutated_inputs) if st is not None
    )

    def _aliases_mutated_input(node: fx.Node) -> bool:
        # Via the tensor results, so a tuple-producing view op like split is seen
        # as aliasing even though its own meta holds a list rather than a tensor.
        return any(
            st in tainted_storages
            for st in map(get_node_storage, _tensor_results(node))
        )

    tainted = OrderedSet(mutated_inputs)
    stack = list(mutated_inputs)
    honored: list[fx.Node] = []
    while stack:
        for user in stack.pop().users:
            if (
                user.op != "call_function"
                or user.target in _METADATA_ONLY_OPS
                or _has_tag_is_backward(user)
                or _has_tag_must_be_in_backward(user)
                or _has_tag_must_be_in_forward(user)
            ):
                continue
            if _aliases_mutated_input(user):
                if user not in tainted:
                    tainted.add(user)
                    stack.append(user)
            else:
                results = _tensor_results(user)
                if any(
                    n.meta.get("recompute") == CheckpointPolicy.MUST_RECOMPUTE
                    for n in results
                ):
                    honored.append(user)
                    continue
                for pinned in results:
                    pinned.meta["recompute"] = CheckpointPolicy.MUST_SAVE
                    pinned.meta["reads_fw_mutated_input"] = True
    if honored:
        warning_once(
            log,
            "Honoring MUST_RECOMPUTE on reads of inputs the forward mutates; the "
            "recompute sees the post-mutation value, so gradients may be wrong. "
            "To use the pre-mutation value, do not mark these ops MUST_RECOMPUTE, "
            "or clone the input before mutating it. Set "
            "TORCH_LOGS=+torch._functorch.partitioners to see the nodes.",
        )
        log.debug(
            "MUST_RECOMPUTE reads of forward-mutated inputs: %s",
            [n.name for n in honored],
        )


def is_getitem_of_multi_output(node: fx.Node) -> bool:
    if node.target != operator.getitem:
        return False
    parent = node.args[0]
    if type(parent) is not fx.Node:
        raise AssertionError(f"expected parent to be fx.Node, got {type(parent)}")
    return "tensor_meta" not in parent.meta and node.op == "call_function"


def cleanup_recompute_tags(
    joint_module: fx.GraphModule, *, is_default_partition: bool
) -> fx.GraphModule:
    """
    If there are two consecutive checkpointed blocks with no operator in
    between, we would still want to stash the tensor at the boundary of
    checkpointed blocks. The following pass makes the last output node
    non-recomputable to allow for that. It also saves the results of DTensor
    random ops, which can't be replayed.
    """
    for node in joint_module.graph.nodes:
        if node.target is torch._prims.rng_prims.run_dtensor_rng_op:
            # A DTensor random op draws from the generator's current state, so
            # rerunning it in the backward would draw different values, and
            # functionalize_rng_ops doesn't wrap it (it has no
            # nondeterministic_seeded tag). Save its results instead.
            if node.meta.get("recompute") == CheckpointPolicy.MUST_RECOMPUTE:
                raise RuntimeError(
                    "Activation checkpointing does not support MUST_RECOMPUTE for "
                    "a random op on a DTensor: recomputing it would draw a "
                    "different result. Use PREFER_RECOMPUTE or MUST_SAVE for it."
                )
            # Both the op and its getitems: the default partitioner saves through
            # the getitems (it skips tuple-valued nodes), and min-cut bans
            # recomputing through the op (it ignores tags on getitems).
            for n in (node, *node.users):
                if must_recompute(n) and (n is node or n.target is operator.getitem):
                    n.meta["recompute"] = CheckpointPolicy.MUST_SAVE
        if must_recompute(node):
            for user in node.users:
                if (
                    must_recompute(user)
                    and "ac_graph_id" in user.meta
                    and "ac_graph_id" in node.meta
                    and user.meta["ac_graph_id"] > node.meta["ac_graph_id"]
                ):
                    node.meta["recompute"] = CheckpointPolicy.MUST_SAVE
            if node.meta.get("has_backward_hook", False) and not any(
                must_recompute(user) for user in node.users
            ):
                # If node is AC region output and has a backward hook on it, we intentionally choose to save it.
                # This is to work around circular dependencies with backward hooks + AC.
                # Example:
                # ```
                # out = fully_shard(utils.checkpoint(module))(x)
                # norm_out = layer_norm(out)
                # ```
                # Here there is a circular dependency:
                # 1. In backward, grad_input of layer_norm aka. `out_grad` is actually dependent on `out`.
                # 2. `out` depends on `out`'s backward hook created by FSDP2 (which does all-gather for `module` weights)
                #    in order to be recomputed.
                # 3. `out`'s backward hook, as is the case for all eager backward hooks, depends on `out_grad`
                #    -> circular dependency with (1)!
                #
                # Solution: check whether `out` has a backward hook, and if so, intentionally save `out`
                # in forward graph outputs. With this, we can break the above circular dependency.
                node.meta["recompute"] = CheckpointPolicy.MUST_SAVE
        elif (
            "ac_graph_id" not in node.meta
            and any(must_recompute(user) for user in node.users)
            and not (
                # Avoid saving getitem nodes which are not labeled with "ac_graph_id"
                is_getitem_of_multi_output(node) and "ac_graph_id" in node.args[0].meta
            )
            and is_default_partition
        ):
            # This node is not part of the AC region and a user is marked as recompute.
            # This means it's an input to the AC region and we should save it.
            # For ease of landing, gate this to default partitioner only, but we should think
            # about flipping the switch in general as well.
            node.meta["recompute"] = CheckpointPolicy.MUST_SAVE
    return joint_module
