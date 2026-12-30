"""
Checks on the graph of a higher order operator's body: does it write to one of its
inputs, and do any of its inputs and outputs share storage? They compare the example
values of the nodes, so they must run after the body has been traced.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.utils._pytree as pytree
from torch import fx


if TYPE_CHECKING:
    from torch.multiprocessing.reductions import StorageWeakRef


@dataclass(frozen=True)
class AliasingInfo:
    has_aliasing: bool
    msg: str


@dataclass(frozen=True)
class MutationInfo:
    has_mutation: bool
    msg: str
    mutated_input_indices: tuple[int, ...] = ()


def find_input_mutation(
    graph: fx.Graph, input_versions_at_beginning: list[int]
) -> MutationInfo:
    input_nodes = []
    tensor_placeholder_indices = []

    input_versions_at_end = []
    for placeholder_idx, node in enumerate(graph.nodes):
        if node.op == "placeholder":
            example_value = node.meta["example_value"]
            if isinstance(example_value, torch.Tensor):
                input_versions_at_end.append(example_value._version)
                input_nodes.append(node)
                tensor_placeholder_indices.append(placeholder_idx)
        else:
            break

    mutated_inputs = [
        i
        for i, (v1, v2) in enumerate(
            zip(input_versions_at_beginning, input_versions_at_end)
        )
        if v1 != v2
    ]

    if mutated_inputs:
        mutated_nodes = [input_nodes[i] for i in mutated_inputs]
        mutated_input_indices = tuple(
            tensor_placeholder_indices[i] for i in mutated_inputs
        )
        msg = f"Input mutation detected at {mutated_nodes}"
        return MutationInfo(True, msg, mutated_input_indices)

    return MutationInfo(False, "", ())


def find_aliased_input_mutation(
    graph: fx.Graph, input_versions_at_beginning: list[int]
) -> MutationInfo:
    from torch._dynamo.variables.higher_order_ops import get_tensor_storages
    from torch._higher_order_ops.utils import _collect_fake_inputs

    # Functionalization treats each subgraph input as an independent tensor,
    # so aliased inputs are only safe if none of them is written.
    placeholders = graph.find_nodes(op="placeholder")
    storages: dict[int, set[StorageWeakRef]] = {}
    storage_counts: collections.Counter[StorageWeakRef] = collections.Counter()
    for idx, node in enumerate(placeholders):
        example_value = _collect_fake_inputs([node])[0]
        if isinstance(example_value, torch.Tensor):
            storages[idx] = get_tensor_storages(example_value)
            storage_counts.update(storages[idx])

    mutated_indices = tuple(
        i
        for i in find_input_mutation(
            graph, input_versions_at_beginning
        ).mutated_input_indices
        if any(storage_counts[s] > 1 for s in storages[i])
    )
    if mutated_indices:
        mutated_nodes = [placeholders[i] for i in mutated_indices]
        msg = f"Mutation of aliased input detected at {mutated_nodes}"
        return MutationInfo(True, msg, mutated_indices)
    return MutationInfo(False, "", ())


def find_aliasing(
    graph: fx.Graph, *, allow_input_input_aliasing: bool = False
) -> AliasingInfo:
    from torch._dynamo.variables.higher_order_ops import get_tensor_storages
    from torch._higher_order_ops.utils import _collect_fake_inputs

    input_storages: dict[StorageWeakRef, torch.fx.Node] = dict()

    for node in graph.nodes:
        if node.op == "placeholder":
            example_value = _collect_fake_inputs([node])[0]
            if isinstance(example_value, torch.Tensor):
                for storage in get_tensor_storages(example_value):
                    if storage in input_storages:
                        # input-input aliasing
                        if not allow_input_input_aliasing:
                            msg = f"Input-to-input aliasing detected at nodes {input_storages[storage]} and {node}"
                            return AliasingInfo(True, msg)
                    else:
                        input_storages[storage] = node
        else:
            break

    output_storages: dict[StorageWeakRef, torch.fx.Node] = dict()
    out_nodes = graph.find_nodes(op="output")[0]
    for out_node in pytree.tree_leaves(out_nodes.args[0]):
        if out_node:
            example_value = _collect_fake_inputs([out_node])[0]
            if isinstance(example_value, list):
                raise AssertionError("example_value must not be a list")
            if isinstance(example_value, torch.Tensor):
                for storage in get_tensor_storages(example_value):
                    if storage in output_storages:
                        # output-output aliasing
                        msg = f"Output-to-output aliasing detected at nodes {output_storages[storage]} and {out_node}"
                        return AliasingInfo(True, msg)
                    output_storages[storage] = out_node

    intersected_storages = input_storages.keys() & output_storages.keys()
    if len(intersected_storages) > 0:
        # input-output aliasing
        aliased = [
            (input_storages[s], output_storages[s]) for s in intersected_storages
        ]
        aliased = ", ".join([f"{i} and {o}" for i, o in aliased])
        msg = f"Input-to-output aliasing detected at nodes {aliased}"
        return AliasingInfo(True, msg)

    return AliasingInfo(False, "")
