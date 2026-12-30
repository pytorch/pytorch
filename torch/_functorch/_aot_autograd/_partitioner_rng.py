"""The partitioner's RNG handling: a recomputed random op draws the same values as in the forward."""

from __future__ import annotations

import copy
import itertools
import operator
from typing import cast, TYPE_CHECKING

import torch
import torch._inductor.config
import torch.fx as fx
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils._ordered_set import OrderedSet

from .. import config
from ._partitioner_utils import (
    _find_saved_tensors_vc_bw_insert_before,
    _find_saved_tensors_vc_fw_insert_idx,
    _splice_saved_vc_output_meta,
    must_recompute,
)
from .layouts import PARTITIONER_SAVED_COUNTS_META_KEY
from .utils import (
    _is_fwd_seed_offset,
    get_default_generator,
    get_device_rng_state,
    supports_graphsafe_rng,
)


if TYPE_CHECKING:
    from collections.abc import Sequence


def get_schema_arg_idx(target: object, arg_name: str) -> int | None:
    """Return the positional schema index for an operator argument name."""
    if not isinstance(target, torch._ops.OpOverload):
        return None
    for idx, arg in enumerate(target._schema.arguments):
        if arg.name == arg_name:
            return idx
    return None


def is_nonzero_dropout_sdpa(node: fx.Node) -> bool:
    """Return True unless SDPA-family dropout is statically known to be disabled."""
    target = node.target
    if not isinstance(target, torch._ops.OpOverload):
        return True

    dropout_arg_idx = get_schema_arg_idx(target, "dropout_p")
    if dropout_arg_idx is None:
        return True

    dropout_arg = target._schema.arguments[dropout_arg_idx]
    if len(node.args) > dropout_arg_idx:
        dropout_p = node.args[dropout_arg_idx]
    elif "dropout_p" in node.kwargs:
        dropout_p = node.kwargs["dropout_p"]
    elif dropout_arg.default_value is not None:
        dropout_p = dropout_arg.default_value
    else:
        return True

    return not statically_known_true(cast(bool | torch.SymBool, dropout_p == 0.0))


def is_rng_op(node: fx.Node) -> bool:
    """Return True when a node's seeded nondeterminism cannot be statically ruled out."""
    if not (
        hasattr(node.target, "tags")
        and torch.Tag.nondeterministic_seeded in node.target.tags
    ):
        return False

    if get_schema_arg_idx(node.target, "dropout_p") is not None:
        return is_nonzero_dropout_sdpa(node)

    return True


def has_recomputable_rng_ops(fx_g: fx.GraphModule) -> bool:
    for node in fx_g.graph.nodes:
        if must_recompute(node) and is_rng_op(node):
            return True
    return False


def _find_fw_graphsafe_rng_insert_after(
    placeholders: Sequence[fx.Node],
) -> fx.Node | None:
    """Return the last forward placeholder before fwd_seed/fwd_base_offset.

    Runtime forward wrappers append graphsafe RNG states before
    FunctionalizedRngRuntimeWrapper appends (seed, offset), so forward
    fwd_rng_state_* placeholders must sit before _is_fwd_seed_offset inputs.
    """
    last_before_seed: fx.Node | None = None
    for p in placeholders:
        if _is_fwd_seed_offset(p):
            break
        last_before_seed = p
    return last_before_seed


def apply_graphsafe_rng_functionalization(
    fw_module: torch.fx.GraphModule,
    bw_module: torch.fx.GraphModule,
    fw_node: torch.fx.Node,
    bw_node: torch.fx.Node,
    device: torch.device,
    rng_count: int,
    last_fwd_input: torch.fx.Node | None,
    last_bwd_input: torch.fx.Node,
) -> tuple[torch.fx.Node, torch.fx.Node]:
    """
    Note [CUDA Graph Safe RNG Functionalization]

    CUDA Graph capture doesn't work with get_rng_state and set_rng_state because these functions operate on CPU values,
    while CUDA Graph RNG capture uses on-device CUDA tensors. To solve this, we use graphsafe_set_state with a
    CUDA Generator registered to the CUDA Graph before capture begins. graphsafe_set_state updates the generator's pointer
    to reference a different GeneratorImpl, ensuring subsequent calls are correctly forwarded to the desired generator
    (and its cuda-tensor RNG state during graph capture).

    For each RNG operation's forward/backward pair:

    - We create two generators initialized with identical values
    - Each forward and backward call advances its respective generator equally
    - This keeps generators synchronized so forward and backward operations use matching RNG values

    When forward is called multiple times before backward (causing desynchronization):

    - We save the forward RNG state
    - We update the backward Generator's state before executing backward

    This function modifies both forward and backward computation graphs by:

    Creating RNG state placeholders for both passes
    Updating the forward node to use graph-safe RNG state
    Updating the backward node to use graph-safe RNG state

    For more details: https://github.com/pytorch/pytorch/issues/113541
    """
    device_idx = device.index
    if device_idx is None:
        raise AssertionError("device_idx must not be None")
    fw_graph = fw_module.graph
    bw_graph = bw_module.graph
    graphsafe_run_with_rng_state = torch._prims.rng_prims.graphsafe_run_with_rng_state

    # Handle forward pass

    # Note: [Generator arguments in AOTDispatcher]
    # Generator arguments in AOTDispatcher are added to support graphsafe rng
    # functionalization. See note above [CUDA Graph Safe RNG Functionalization]
    fw_insert_ctx = (
        fw_module.graph.inserting_after(last_fwd_input)
        if last_fwd_input is not None
        else fw_module.graph.inserting_before(next(iter(fw_module.graph.nodes)))
    )
    with fw_insert_ctx:
        fwd_rng_state = fw_module.graph.placeholder(f"fwd_rng_state_{rng_count}")
        fwd_rng_state.meta["val"] = get_default_generator(device).clone_state()
        last_fwd_input = fwd_rng_state

    # Handle backward pass
    with bw_module.graph.inserting_after(last_bwd_input):
        bwd_rng_state = bw_module.graph.placeholder(f"bwd_rng_state_{rng_count}")
        # as above, clone so that meta val generator will not contain tensors
        bwd_rng_state.meta["val"] = get_default_generator(device).clone_state()
        last_bwd_input = bwd_rng_state

    # Update forward node
    fw_kwargs = dict(fw_node.kwargs)
    fw_kwargs["rng_state"] = fwd_rng_state
    with fw_module.graph.inserting_after(fw_node):
        functional_fw_node = fw_graph.create_node(
            "call_function",
            graphsafe_run_with_rng_state,
            args=(fw_node.target, *fw_node.args),  # type: ignore[arg-type]
            kwargs=fw_kwargs,
        )
    fw_node.replace_all_uses_with(functional_fw_node)
    fw_graph.erase_node(fw_node)

    # Update backward node
    bwd_kwargs = dict(bw_node.kwargs)
    bwd_kwargs["rng_state"] = bwd_rng_state
    with bw_graph.inserting_before(bw_node):
        rng_output = bw_graph.create_node(
            "call_function",
            graphsafe_run_with_rng_state,
            args=(bw_node.target, *bw_node.args),  # type: ignore[arg-type]
            kwargs=bwd_kwargs,
        )
        bw_node.replace_all_uses_with(rng_output)
        bw_graph.erase_node(bw_node)

    return last_fwd_input, last_bwd_input


def functionalize_rng_ops(
    joint_module: fx.GraphModule,
    fw_module: fx.GraphModule,
    bw_module: fx.GraphModule,
    *,
    num_fwd_outputs: int,
) -> tuple[fx.GraphModule, fx.GraphModule]:
    # During user-driven activation checkpointing, we have to ensure that a rng
    # op in fwd yields the same output as the recomputed rng op in the bwd.  To
    # do this, we use functionalize wrappers to wrap the random ops and share
    # rng state between the fwd and bwd graphs.

    # There are 3 main steps to do this
    # Step 1 - Construct a mapping of rng node between the fwd and its counterpart in bwd.
    # Step 2 - Modify the fwd pass such that
    #   1) Replace rand with run_and_save_rng_state wrapper
    #   2) Replace the users of the original op with the output[1] of this op.
    #   3) Collect all the rng_state - output[0] of each op, and append them to
    #   the version-counter-checked saved tensors segment (before no_vc, opaque,
    #   and symint outputs, and never before num_fwd_outputs).
    # Step 3 - Modify the bwd pass such that
    #   1) Add the input nodes for the stashed rng states at the end of the
    #   version-counter-checked saved tensors segment (before no_vc, opaque,
    #   tangents, seed/offset, and BackwardState placeholders)
    #   2) Replace rand with run_with_save_rng_state wrappers
    #   3) Use the stashed states as inputs to these ops

    # Unique id to generate name
    uid = itertools.count()

    def get_rng_ops(gmod: fx.GraphModule) -> dict[str, fx.Node]:
        random_nodes: dict[str, fx.Node] = {}
        for node in gmod.graph.nodes:
            if node.op == "call_function" and is_rng_op(node):
                random_nodes[node.name] = node
        return random_nodes

    def get_device(node: fx.Node) -> torch.device | None:
        """
        Check the example value of the node outputs to find the device type.
        """
        if "val" not in node.meta:
            return None

        candidates = node.meta["val"]
        if not isinstance(candidates, tuple):
            candidates = (candidates,)

        tensor_devices = [c.device for c in candidates if isinstance(c, torch.Tensor)]
        for device in tensor_devices:
            if supports_graphsafe_rng(device):
                return device

        return tensor_devices[0] if tensor_devices else torch.device("cpu")

    def get_sample_rng_state(device: torch.device | None) -> torch.Tensor:
        from torch._guards import detect_fake_mode

        fake_mode = detect_fake_mode()
        if fake_mode is None:
            raise AssertionError("fake_mode must not be None")
        # Sample the RNG state of the op's own device, as run_and_save_rng_state
        # returns it; its size differs per device. The size is fixed, so keep it
        # static: a symbolic size could alias an input dim.
        with fake_mode:
            if device is None:
                rng_state = torch.get_rng_state()
            else:
                rng_state = get_device_rng_state(device)
            return fake_mode.from_tensor(rng_state, static_shapes=True)

    # Step 1 - Construct a mapping of rng node between the fwd and its counterpart in bwd.
    joint_graph_rng_ops = get_rng_ops(joint_module)
    fw_graph_rng_ops = get_rng_ops(fw_module)
    bw_graph_rng_ops = get_rng_ops(bw_module)
    recomputable_rng_ops_map = {}
    for node in joint_module.graph.nodes:
        if must_recompute(node) and is_rng_op(node):
            # Skip if the node doesn't exist in both forward and backward graphs.
            # This can happen when the RNG op's output is not needed for gradient
            # computation and gets eliminated by dead code elimination.
            if node.name not in fw_graph_rng_ops or node.name not in bw_graph_rng_ops:
                continue
            base_node = joint_graph_rng_ops[node.name]
            fw_node = fw_graph_rng_ops[node.name]
            bw_node = bw_graph_rng_ops[node.name]
            recomputable_rng_ops_map[base_node] = {"fwd": fw_node, "bwd": bw_node}

    run_and_save_rng = torch._prims.rng_prims.run_and_save_rng_state
    run_with_rng_state = torch._prims.rng_prims.run_with_rng_state

    bw_placeholders = list(bw_module.graph.find_nodes(op="placeholder"))
    bw_insert_before_node = _find_saved_tensors_vc_bw_insert_before(bw_placeholders)
    if bw_insert_before_node is None:
        bw_insert_before_node = (
            bw_placeholders[-1].next
            if bw_placeholders
            else next(iter(bw_module.graph.nodes))
        )

    fw_rng_state_outputs: list[fx.Node] = []

    fw_placeholders = list(fw_module.graph.find_nodes(op="placeholder"))
    last_fwd_input = _find_fw_graphsafe_rng_insert_after(fw_placeholders)
    last_bwd_input = next(reversed(bw_module.graph.find_nodes(op="placeholder")))

    devices = OrderedSet(
        get_device(node_pair["fwd"]) for node_pair in recomputable_rng_ops_map.values()
    )
    # Devices without graphsafe RNG, cpu included, don't count towards the check below.
    devices = OrderedSet(d for d in devices if d is None or supports_graphsafe_rng(d))
    # multiple graphsafe devices won't work with cudagraphs anyway,
    # fallback to non graphsafe rng checkpointing
    multi_graphsafe_devices = len(devices) > 1

    # this changes numerics, so if fallback_random is set we will not use it
    # pyrefly: ignore [unbound-name]
    ind_config = torch._inductor.config
    use_rng_graphsafe_rng_functionalization = (
        config.graphsafe_rng_functionalization
        and not multi_graphsafe_devices
        and (
            not ind_config.fallback_random
            or ind_config.test_configs.graphsafe_rng_func_ignores_fallback_random
        )
    )

    for rng_count, node_pair in enumerate(recomputable_rng_ops_map.values()):
        # Step 2 - Modify the fwd pass such that
        fw_node = node_pair["fwd"]
        bw_node = node_pair["bwd"]
        device = get_device(fw_node)

        fw_graph = fw_module.graph
        bw_graph = bw_module.graph

        if (
            use_rng_graphsafe_rng_functionalization
            and device is not None
            and supports_graphsafe_rng(device)
        ):
            last_fwd_input, last_bwd_input = apply_graphsafe_rng_functionalization(
                fw_module,
                bw_module,
                fw_node,
                bw_node,
                device,
                rng_count,
                last_fwd_input,
                last_bwd_input,
            )
        else:
            with fw_graph.inserting_before(fw_node):
                functional_fw_node = fw_graph.create_node(
                    "call_function",
                    run_and_save_rng,
                    # pyrefly: ignore [bad-argument-type]
                    args=(
                        fw_node.target,
                        *fw_node.args,
                    ),  # pyrefly: ignore[bad-argument-type]
                    kwargs=fw_node.kwargs,
                )
                state = fw_graph.create_node(
                    "call_function",
                    operator.getitem,
                    args=(functional_fw_node, 0),
                    kwargs={},
                )
                state.meta["val"] = get_sample_rng_state(device)

                rng_output = fw_graph.create_node(
                    "call_function",
                    operator.getitem,
                    args=(
                        functional_fw_node,
                        1,
                    ),
                    kwargs={},
                )
                # Copy the meta data from the original node
                rng_output.meta = copy.copy(fw_node.meta)

                fw_node.replace_all_uses_with(rng_output)
                fw_graph.erase_node(fw_node)
                fw_rng_state_outputs.append(state)

            # Step 3 - Modify the bwd pass such that
            with bw_graph.inserting_before(bw_insert_before_node):
                state_name = f"rng_state_output_{next(uid)}"
                bw_rng_state_node = bw_graph.placeholder(state_name)
                bw_rng_state_node.meta["val"] = get_sample_rng_state(device)

            with bw_graph.inserting_before(bw_node):
                rng_output = bw_graph.create_node(
                    "call_function",
                    run_with_rng_state,
                    # pyrefly: ignore [bad-argument-type]
                    args=(
                        bw_rng_state_node,
                        bw_node.target,
                        *bw_node.args,
                    ),  # pyrefly: ignore[bad-argument-type]
                    kwargs=bw_node.kwargs,
                )

                bw_node.replace_all_uses_with(rng_output)
                bw_graph.erase_node(bw_node)

    # Add the rng states at the end of the version-counter-checked saved tensors
    # segment (before no_vc, opaque, and symints, and never before num_fwd_outputs).
    if fw_rng_state_outputs:
        fw_output_node = next(iter(fw_module.graph.find_nodes(op="output")))
        fw_outputs = fw_output_node.args[0]
        insert_idx = _find_saved_tensors_vc_fw_insert_idx(fw_outputs, num_fwd_outputs)
        outputs = (
            fw_outputs[:insert_idx]
            + tuple(fw_rng_state_outputs)
            + fw_outputs[insert_idx:]
        )
        _splice_saved_vc_output_meta(
            fw_output_node, len(fw_outputs), insert_idx, len(fw_rng_state_outputs)
        )
        fw_output_node.update_arg(0, outputs)
        if (
            saved_counts := fw_module.meta.get(PARTITIONER_SAVED_COUNTS_META_KEY)
        ) is not None:
            num_vc, num_no_vc, num_opaque, num_symints = saved_counts
            fw_module.meta[PARTITIONER_SAVED_COUNTS_META_KEY] = (
                num_vc + len(fw_rng_state_outputs),
                num_no_vc,
                num_opaque,
                num_symints,
            )
    fw_module.recompile()
    bw_module.recompile()
    return fw_module, bw_module


def thread_graphsafe_rng_from_hops(
    module: fx.GraphModule, is_backward: bool
) -> fx.GraphModule:
    """
    Graph-safe RNG lets torch.compile use CUDA Graphs for graphs with RNG ops.
    For graphs without HOPs, the partitioner adds placeholder nodes
    fwd_rng_state_* and bw_rng_state_* to the forward and backward graphs. At
    runtime, the AOTDispatcher retrieves these RNG states and passes them to the
    compiled graphs.

    This works well for no-HOP graphs. With HOPs, the partitioner runs
    recursively: it first partitions the HOP (producing forward/backward HOP
    subgraphs) and then stitches them back into the outer joint graph. For HOPs
    that contain RNG ops, the outer joint graph now includes HOP subgraph
    modules with extra RNG placeholders. We must thread these placeholders
    through the outer module partitioned forward and backward graphs—this
    function does exactly that. It collects the RNG placeholder nodes from the
    HOPs and creates corresponding placeholders in the outer forward and
    backward graphs.

    There is a catch: for a short period, the joint graph is in a “bad” state.
    The HOP subgraphs expect additional inputs (because of the new
    placeholders), but the outer graph call sites don't yet provide them. We
    can't fix this in the joint graph because the joint graph's input signature
    is fixed (primals, tangents). As a compromise, we keep the joint graph in
    somewhat of a bad state for some time and, once the outer forward and
    backward graphs are partitioned, insert the corresponding RNG placeholders
    and wire up the calls.
    """

    rng_count = 0
    rng_string = "bwd_rng_state" if is_backward else "fwd_rng_state"
    placeholders = list(module.graph.find_nodes(op="placeholder"))
    if is_backward:
        last_input: fx.Node | None = placeholders[-1] if placeholders else None
    else:
        last_input = _find_fw_graphsafe_rng_insert_after(placeholders)
    for hop_node in module.graph.find_nodes(
        op="call_function", target=torch.ops.higher_order.invoke_subgraph
    ):
        subgraph = getattr(module, hop_node.args[0].target)
        if isinstance(subgraph, fx.GraphModule):
            new_rng_inputs: list[fx.Node] = []
            for placeholder_node in subgraph.graph.find_nodes(op="placeholder"):
                if rng_string in placeholder_node.name:
                    # Found a rng state placeholder in the hop graph, lets add
                    # the corresponding node in the outer graph
                    insert_ctx = (
                        module.graph.inserting_after(last_input)
                        if last_input is not None
                        else module.graph.inserting_before(
                            next(iter(module.graph.nodes))
                        )
                    )
                    with insert_ctx:
                        rng_state = module.graph.placeholder(
                            f"{rng_string}_{rng_count}"
                        )
                        rng_count += 1
                        rng_state.meta["val"] = placeholder_node.meta["val"]
                        last_input = rng_state
                        new_rng_inputs.append(rng_state)

            if new_rng_inputs:
                # Pass on the new args that include the new_rng_inputs
                with module.graph.inserting_after(hop_node):
                    new_hop_node_with_fixed_args = module.graph.create_node(
                        "call_function",
                        torch.ops.higher_order.invoke_subgraph,
                        (*hop_node.args, *new_rng_inputs),  # type: ignore[arg-type]
                        {},
                    )
                    hop_node.replace_all_uses_with(
                        new_hop_node_with_fixed_args, propagate_meta=True
                    )

                # Setup the eager_input_vals
                eager_vals = hop_node.meta.get("eager_input_vals")
                if eager_vals:
                    eager_args, eager_kwargs = eager_vals
                    new_eager_args = (
                        *eager_args,
                        *[inp.meta["val"] for inp in new_rng_inputs],
                    )
                    new_hop_node_with_fixed_args.meta["eager_input_vals"] = (
                        new_eager_args,
                        eager_kwargs,
                    )
                module.graph.erase_node(hop_node)

    return module
