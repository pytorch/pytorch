"""Opt-in source-oriented reduction for wide dim-0 index_select gradients."""

import math
import operator

import torch
from torch._dynamo.utils import counters
from torch.fx import Node

from .. import config


aten = torch.ops.aten

# Shared consumers amortize the cost of building a reverse index.
# Require at least 128 MiB per side, or 192 MiB for an unshared index.
_MIN_ELEMENTS = 64 * 1024 * 1024


def _supported_device(device):
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 9


def _static(t):
    return (
        isinstance(t, torch.Tensor)
        and t.layout == torch.strided
        and all(type(n) is int for n in (*t.shape, *t.stride()))
        and not t.is_conj()
        and not t.is_neg()
    )


def _forward(node):
    original = node.meta.get("original_aten")
    if (
        node.target is not aten.index.Tensor
        or node.meta.get("partitioner_tag") != "is_forward"
        or not isinstance(original, torch._ops.OpOverload)
        or original._schema != aten.index_select.default._schema
        or len(node.args) != 2
        or node.kwargs
    ):
        return None
    x, indices = node.args
    if (
        not isinstance(x, Node)
        or not isinstance(indices, (list, tuple))
        or len(indices) != 1
        or not isinstance(indices[0], Node)
    ):
        return None
    index = indices[0]
    src, idx = x.meta.get("val"), index.meta.get("val")
    if (
        not _static(src)
        or src.ndim < 2
        or src.dtype != torch.bfloat16
        or not _static(idx)
        or idx.device != src.device
        or idx.dtype != torch.int64
        or idx.ndim != 1
        or not idx.is_contiguous()
        or not _supported_device(src.device)
    ):
        return None
    rows, count = src.size(0), idx.numel()
    width = math.prod(src.shape[1:])
    # Keep both dense offsets and the reverse-list offsets in int32.
    # Avoid narrow rows and high average contention.
    if (
        min(rows, count) == 0
        or min(rows, count) * width < _MIN_ELEMENTS
        or width < 1024
        or max(rows, count) * width >= 2**31
        or count > 2 * rows
    ):
        return None
    return index, src


def _gradient(node, index, src):
    if (
        node.meta.get("partitioner_tag") != "is_backward"
        or node.meta.get("is_gradient_acc")
        or len(node.args) != 4
        or node.kwargs
    ):
        return None
    if node.target is aten.index_add.default:
        zero, dim, order, grad = node.args
        if dim != 0 or order is not index:
            return None
    elif node.target is aten.index_put.default:
        zero, indices, grad, accumulate = node.args
        if (
            accumulate is not True
            or not isinstance(indices, (tuple, list))
            or tuple(indices) != (index,)
        ):
            return None
    else:
        return None
    if (
        not isinstance(grad, Node)
        or not isinstance(zero, Node)
        or zero.target is not aten.full.default
        or len(zero.args) != 2
        or not isinstance(zero.args[1], (float, int))
        or zero.args[1] != 0
        or any(
            k not in ("dtype", "layout", "device", "pin_memory") for k in zero.kwargs
        )
        or zero.kwargs.get("pin_memory", False)
    ):
        return None
    shape = (index.meta["val"].numel(), *src.shape[1:])
    for n, expected in ((grad, shape), (zero, src.shape), (node, src.shape)):
        val = n.meta.get("val")
        if not (
            _static(val)
            and val.dtype == src.dtype
            and val.device == src.device
            and val.shape == expected
            and val.is_contiguous()
        ):
            return None
    return grad


def _make_reverse(graph, index, rows):
    from ..kernel.index_select_backward import reverse_index, reverse_index_meta

    rev = graph.call_function(reverse_index, (index, rows))
    vals = reverse_index_meta(index.meta["val"], rows)
    rev.meta.update(val=vals, partitioner_tag="is_backward", autograd_backward=True)
    result = []
    for i, val in enumerate(vals):
        part = graph.call_function(operator.getitem, (rev, i))
        part.meta.update(rev.meta, val=val)
        result.append(part)
    return tuple(result)


def fuse_index_select_backward(graph):
    if (
        torch.version.hip is not None
        or torch.are_deterministic_algorithms_enabled()
        or config.deterministic
        or config.batch_invariant
        or not config.assert_indirect_indexing
    ):
        return 0

    from ..kernel.index_select_backward import gather_reduce

    # Pair each backward with its forward before partitioning. Advanced
    # indexing has different negative-index semantics, even when the
    # decomposed gradient is identical. Skip ambiguous sequence numbers.
    forwards = {}
    # A reverse index depends on the source row count, not the feature
    # shape. Reuse requires the same FX value within a side-effect-free
    # region. Even an unchanged node can refer to mutated storage.
    groups = {}
    epoch = 0
    hits = builds = 0
    for node in graph.nodes:
        if node.op != "call_function":
            continue
        if node.is_impure(impure_random=False):
            # A write through an alias may have changed the index.
            epoch += 1
            forwards.clear()
            continue
        seq = node.meta.get("seq_nr")
        if type(seq) is not int or seq < 0:
            continue
        if node.target is aten.index.Tensor:
            forwards[seq] = _forward(node) if seq not in forwards else None
            continue
        if node.target not in (aten.index_add.default, aten.index_put.default):
            continue
        pair = forwards.get(seq)
        if pair is None:
            continue
        index, src = pair
        grad = _gradient(node, index, src)
        if grad is None:
            continue
        groups.setdefault((epoch, index, src.size(0)), []).append(node)

    for (_, index, rows), nodes in groups.items():
        # Count only eligible consumers when applying the size threshold.
        if len(nodes) == 1:
            width = math.prod(nodes[0].meta["val"].shape[1:])
            if min(index.meta["val"].numel(), rows) * width < _MIN_ELEMENTS * 3 // 2:
                continue
        with graph.inserting_before(nodes[0]):
            table = _make_reverse(graph, index, rows)
            builds += 1
        for node in nodes:
            # Earlier rewrites can have updated the incoming gradient.
            grad = node.args[3 if node.target is aten.index_add.default else 2]
            with graph.inserting_before(node):
                result = graph.call_function(gather_reduce, (*table, grad))
                result.meta.update(node.meta)
            node.replace_all_uses_with(result)
            graph.erase_node(node)
            hits += 1
    if hits:
        graph.eliminate_dead_code()
        counters["inductor"]["index_select_reverse_builds"] += builds
        counters["inductor"]["index_select_reverse_reductions"] += hits
    return hits
