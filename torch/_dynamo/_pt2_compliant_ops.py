"""
PT2-compliance bookkeeping for custom ops: as SubgraphTracer creates each
call_function node, check_pt2_compliant_op records the op in the OutputGraph's
compliant_custom_ops or non_compliant_ops, resolving an OpOverloadPacket to the
overload its arguments select with resolve_op_overload, and graph breaks on a
non-compliant op when config.only_allow_pt2_compliant_ops is set.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import torch

from . import config
from .exc import unimplemented


if TYPE_CHECKING:
    from .output_graph import OutputGraph


err_epilogue = (
    "With the current config, we will graph break "
    "(and fall back to eager-mode PyTorch) on all ops "
    "that have do not have the 'pt2_compliant_tag'. "
    "Please see the following doc for how to mark this op as PT2 compliant "
    "https://pytorch.org/tutorials/advanced/custom_ops_landing_page.html"
)


def resolve_op_overload(
    output_graph: OutputGraph,
    target: torch._ops.OpOverloadPacket,
    args: Any,
    kwargs: Any,
) -> torch._ops.OpOverload:
    overloads = tuple(target.overloads())
    if len(overloads) == 1:
        return getattr(target, overloads[0])

    args, kwargs = torch.fx.node.map_aggregate(
        (args, kwargs),
        lambda arg: arg.node if isinstance(arg, torch.fx.Proxy) else arg,
    )
    args, kwargs = torch._dynamo.utils.get_fake_values_from_nodes(
        output_graph.current_tx, (args, kwargs), False
    )
    try:
        overload = torch._C._jit_resolve_packet(
            target._qualified_op_name, *args, **kwargs
        )
    except RuntimeError as e:
        unimplemented(
            gb_type="Error when attempting to resolve op packet",
            context="",
            explanation=str(e),
            hints=[],
        )
    return getattr(target, overload)


def check_pt2_compliant_op(
    output_graph: OutputGraph, kind: str, target: Any, args: Any, kwargs: Any
) -> None:
    if kind != "call_function":
        return

    def encountered_compliant_op(target: torch._ops.OpOverload) -> None:
        if target.namespace in {"prim", "prims", "aten"}:
            return
        output_graph.compliant_custom_ops.add(target)

    def encountered_non_compliant_op(target: torch._ops.OpOverload, msg: str) -> None:
        output_graph.non_compliant_ops.add(target)
        if config.only_allow_pt2_compliant_ops:
            unimplemented(
                gb_type="Encountered non-PT2-compliant op",
                context="",
                explanation=msg + " " + err_epilogue,
                hints=[],
            )

    if isinstance(target, torch._ops.OpOverload):
        if torch.Tag.pt2_compliant_tag in target.tags:
            encountered_compliant_op(target)
            return
        encountered_non_compliant_op(
            target,
            f"Encountered the torch.ops.OpOverload {target} that is not PT2 compliant.",
        )
        return

    if isinstance(target, torch._ops.OpOverloadPacket):
        overloads = tuple(target.overloads())
        op = resolve_op_overload(output_graph, target, args, kwargs)
        if len(overloads) == 1:
            if torch.Tag.pt2_compliant_tag in op.tags:
                encountered_compliant_op(op)
                return
            encountered_non_compliant_op(
                op,
                f"Encountered the non-overloaded "
                f"torch.ops.OpOverloadPacket {target} "
                f"that is not PT2 compliant. ",
            )
            return

        if torch.Tag.pt2_compliant_tag in op.tags:
            encountered_compliant_op(op)
        else:
            encountered_non_compliant_op(
                op,
                f"Encountered the torch.ops.OpOverloadPacket {target} "
                f"which resolves to the overload ({op._overloadname}) that is "
                f"not PT2 compliant.",
            )
