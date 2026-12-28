"""
Canonicalize ops that address a tensor's storage (as_strided, as_strided_scatter).

Their offsets are in eager's allocation coordinates, which only mean something for the
node that allocated the storage (its owner: a graph input, or the first node with that
storage). Inductor is free to lay out views of an intermediate differently, so an op
on a view is rewritten onto the owner's whole allocation:

    as_strided(view, size, stride, off)
        -> as_strided(as_flat_storage(owner, ...), size, stride, off)
    as_strided_scatter(view, src, size, stride, off)
        -> as_strided(as_strided_scatter(as_flat_storage(owner, ...), src, size, stride, off),
                      view's size, stride, storage_offset)

as_flat_storage carries the owner's eager layout, which GraphLowering then requires
where the owner is defined.
"""

import torch
from torch._prims_common import compute_required_storage_length

from .. import inductor_prims
from ..fx_utils import get_node_storage
from ..pattern_matcher import (
    CallFunctionVarArgs,
    Match,
    PatternMatcherPass,
    register_graph_pattern,
)


aten = torch.ops.aten
storage_ops_pass = PatternMatcherPass(pass_name="canonicalize_storage_ops")


def _flat_root(x: torch.fx.Node) -> bool:
    # already canonical: a (dtype view of an) as_flat_storage
    while x.target is aten.view.dtype:
        x = x.args[0]  # type: ignore[assignment]
    return x.target is inductor_prims.as_flat_storage


def _owner(x: torch.fx.Node, is_scatter: bool) -> torch.fx.Node | None:
    storage = get_node_storage(x)
    if storage is None or _flat_root(x):
        return None
    owner = next(n for n in x.graph.nodes if get_node_storage(n) == storage)
    # a scatter on an input is storage-relative too: the input may have an offset
    if owner is x and not (is_scatter and x.op == "placeholder"):
        return None
    ov, xv = owner.meta["val"], x.meta["val"]
    if owner.op != "placeholder" and ov.storage_offset() != 0:
        return None
    if is_scatter and (
        torch._debug_has_internal_overlap(xv) == 1
        or torch._debug_has_internal_overlap(ov) == 1
    ):
        return None
    if ov.element_size() != xv.element_size():
        n = compute_required_storage_length(ov.size(), ov.stride(), ov.storage_offset())
        if isinstance(n, int) and (n * ov.element_size()) % xv.element_size():
            return None
    return owner


def _flat(owner, dtype, need=None):
    n = compute_required_storage_length(
        owner.size(), owner.stride(), owner.storage_offset()
    )
    if need is not None:
        # need is in dtype elements, n in the owner's
        size = owner.element_size()
        n = torch.sym_max(n, (need * dtype.itemsize + size - 1) // size)
    flat = inductor_prims.as_flat_storage(
        owner, owner.size(), owner.stride(), owner.storage_offset(), n
    )
    return flat if dtype == owner.dtype else flat.view(dtype)


def _split(node: torch.fx.Node, first: int):
    args = list(node.args) + [None] * (first + 3 - len(node.args))
    size, stride, offset = args[first : first + 3]
    return size, stride, node.kwargs.get("storage_offset", offset)


@register_graph_pattern(
    CallFunctionVarArgs(aten.as_strided.default),
    pass_dict=storage_ops_pass,
    extra_check=lambda m: _owner(m.nodes[0].args[0], False) is not None,
)
def _as_strided(match: Match, *args, **kwargs):
    node = match.nodes[0]
    x = node.args[0]
    size, stride, offset = _split(node, 1)

    def repl(owner, x, size, stride, offset):
        offset = x.storage_offset() if offset is None else offset
        return aten.as_strided(_flat(owner, x.dtype), size, stride, offset)

    match.replace_by_example(
        repl, [_owner(x, False), x, size, stride, offset], run_functional_passes=False
    )


@register_graph_pattern(
    CallFunctionVarArgs(aten.as_strided_scatter.default),
    pass_dict=storage_ops_pass,
    extra_check=lambda m: _owner(m.nodes[0].args[0], True) is not None,
)
def _as_strided_scatter(match: Match, *args, **kwargs):
    node = match.nodes[0]
    x, src = node.args[0], node.args[1]
    size, stride, offset = _split(node, 2)

    def repl(owner, x, src, size, stride, offset):
        offset = x.storage_offset() if offset is None else offset
        need = compute_required_storage_length(size, stride, offset)
        flat = aten.as_strided_scatter(
            _flat(owner, x.dtype, need), src, size, stride, offset
        )
        return aten.as_strided(flat, x.size(), x.stride(), x.storage_offset())

    match.replace_by_example(
        repl,
        [_owner(x, True), x, src, size, stride, offset],
        run_functional_passes=False,
    )


def canonicalize_storage_ops(gm: torch.fx.GraphModule) -> None:
    storage_ops_pass.apply(gm)
