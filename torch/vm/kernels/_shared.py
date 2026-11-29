"""What the kernels of this package share: reading a graph's nodes, the
layout a kernel is handed, the rule about writes inside a replaced run."""

from typing import Any

import torch
import torch.fx
from torch.vm import _cudnn


# bfloat16 <-> float32 in a kernel's source: rounded to nearest, ties to
# even, as PyTorch's conversion does; a NaN stays one.
BF16 = r"""
typedef unsigned short u16;
__device__ __forceinline__ float bf2f(u16 v) { return __uint_as_float(((unsigned)v) << 16); }
__device__ __forceinline__ u16 f2bf(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    u += 0x7fffu + ((u >> 16) & 1u);
    return (u16)(u >> 16);
}
"""


def val(node: Any) -> Any:
    """What the graph knows of a node's tensor, where its sizes are ints."""
    found = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    static = isinstance(found, torch.Tensor) and all(
        type(s) is int for s in found.shape
    )
    return found if static else None


def calls(node: Any, *targets: Any) -> bool:
    return (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target in targets
    )


def laid_out(t: torch.Tensor) -> torch.Tensor:
    """``t`` row after row at a multiple of 16 bytes: itself where it is so."""
    if not t.is_contiguous() or _cudnn.address(t) % 16:
        t = t.contiguous()
        if _cudnn.address(t) % 16:
            t = t.clone()
    return t


def _writes(node: torch.fx.Node) -> bool:
    target = node.target if node.op == "call_function" else None
    return isinstance(target, torch._ops.OpOverload) and target._schema.is_mutable


def written_between(gm: torch.fx.GraphModule, nodes: list[torch.fx.Node]) -> str | None:
    """A kernel reads its tensors where the last of ``nodes`` is; the nodes
    read them from the first on. Which node of the graph writes in between
    (the kernel would read what the nodes did not), or None."""
    inside = False
    for n in gm.graph.nodes:
        inside = inside or n is nodes[0]
        if n is nodes[-1]:
            return None
        if inside and _writes(n):
            return f"{n.name} writes between {nodes[0].name} and {nodes[-1].name}"
    return None


def written(node: torch.fx.Node) -> bool:
    """Whether a node of the graph may write the tensor of ``node``:
    directly, or through a result that may be a view of it."""
    for user in node.users:
        target = user.target if user.op == "call_function" else None
        if not isinstance(target, torch._ops.OpOverload) or target._schema.is_mutable:
            return True
        aliases = any(r.alias_info is not None for r in target._schema.returns)
        if aliases and written(user):
            return True
    return False
