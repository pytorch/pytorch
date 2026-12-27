"""Opt-in fusion of a static three-stream QKV transform and its actual VJP.

Match a decomposed ATen graph, including the casts in the derivative. A match
of the three forward gathers alone is insufficient to replace their gradients.
"""

import functools
import operator
from typing import NamedTuple

import torch

from torch._dynamo.utils import counters
from torch._subclasses.fake_tensor import FakeTensorMode, unset_fake_temporarily
from torch.fx import Node
from torch.utils._ordered_set import OrderedSet

from .. import config
from ..pattern_matcher import fx_to_pattern, is_match, joint_fwd_bwd


aten = torch.ops.aten
_INPUTS = tuple(f"arg_{i}" for i in range(16))


class _Layout(NamedTuple):
    packing: str
    heads_first: bool
    copy_inputs: bool
    copy_before_cat: bool
    inferred_dim: int | None


def _reference(*inputs, layout, separate_tables, bc_first):
    def rotate(z, weight, table):
        x = z.float()
        inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        norm = (x * inv * weight.float()).bfloat16()
        a, b = norm.float().unflatten(-1, (-1, 2)).unbind(-1)
        if separate_tables:
            table = table.unsqueeze(1)
        c, s = table.unbind(-1)
        # Dynamo's canonical node ordering can evaluate b*c before b*s.
        # This reverses the two FP32 contributions to db in the VJP.
        if bc_first:
            bc = b * c
            real, imag = a * c - b * s, a * s + bc
        else:
            real, imag = a * c - b * s, a * s + b * c
        return torch.stack((real, imag), -1).flatten(-2).bfloat16()

    parts = []
    for i, x in enumerate(inputs[:3]):
        length, heads = x.size(0), x.size(1) // 384
        shape = [length, heads, 128]
        if layout.packing != "split":
            shape.insert(1, 3)
        if layout.inferred_dim is not None:
            shape[layout.inferred_dim] = -1
        if layout.packing == "split":
            values = [p.view(shape) for p in x.chunk(3, -1)]
        elif layout.packing == "unbind":
            values = x.view(shape).unbind(1)
        else:
            order = (1, 2, 0, 3) if layout.heads_first else (1, 0, 2, 3)
            values = x.view(shape).permute(order).unbind(0)
        if layout.heads_first and layout.packing != "permute":
            values = [p.transpose(0, 1) for p in values]
        if layout.copy_inputs:
            values = [p.contiguous() for p in values]
        q, k, v = values
        table = inputs[9 + i]
        if not layout.heads_first and not separate_tables:
            table = table.unsqueeze(1)
        triple = (rotate(q, inputs[3 + i], table), rotate(k, inputs[6 + i], table), v)
        if layout.heads_first:
            triple = tuple(t.transpose(0, 1) for t in triple)
        if layout.copy_before_cat:
            triple = tuple(t.contiguous() for t in triple)
        parts.append(triple)
    return tuple(
        torch.cat([p[j] for p in parts], dim=0).index_select(0, inputs[12])
        for j in range(3)
    )


def _spec(lengths, heads):
    return (
        *[((n, 384 * heads), torch.bfloat16) for n in lengths],
        *[((128,), torch.bfloat16)] * 6,
        *[((n, 64, 2), torch.float32) for n in lengths],
        ((sum(lengths),), torch.int64),
        *[((sum(lengths), heads, 128), torch.bfloat16)] * 3,
    )


@functools.lru_cache(maxsize=16)
def _pattern(lengths, heads, device, layout, separate_tables=False, bc_first=False):
    # Specialize only after the cheap shape filter. Keep every scalar literal,
    # including the slice offsets in backward. Never allocate the real tensors.
    with (
        torch._guards.tracing(None),
        unset_fake_temporarily(),
        FakeTensorMode(),
        torch.enable_grad(),
    ):
        args = [
            torch.empty(size, dtype=dtype, device=device, requires_grad=i < 9)
            for i, (size, dtype) in enumerate(_spec(lengths, heads)[:13])
        ]
        gm = joint_fwd_bwd(
            functools.partial(
                _reference,
                layout=layout,
                separate_tables=separate_tables,
                bc_first=bc_first,
            ),
            args,
        )
        # V still points to the packed projection after inverse permutes
        # cancel. Anchor there without changing the order of the tangents.
        out = next(n for n in gm.graph.nodes if n.op == "output")
        q, k, v, *rest = out.args[0]
        out.args = ([v, q, k, *rest],)
        # Gather gradients can lower to either index_add or index_put.
        # Bind their results here and validate the reductions in _check.
        placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
        if len(placeholders) != len(_INPUTS):
            return None
        for tangent in placeholders[13:]:
            if len(tangent.users) != 1:
                return None
            scatter = next(iter(tangent.users))
            if scatter.target not in (aten.index_put.default, aten.index_add.default):
                return None
            scatter.replace_all_uses_with(tangent)
        gm.graph.eliminate_dead_code()
        return fx_to_pattern(gm, argnames=_INPUTS)


def _static(x):
    return (
        isinstance(x, torch.Tensor)
        and x.layout == torch.strided
        and all(type(i) is int for i in (*x.shape, *x.stride()))
        and not x.is_conj()
        and not x.is_neg()
    )


def _supported_device(device):
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8


def _layout(v):
    # This is only a cheap selector for the reference graph. The match
    # below checks every axis, slice, copy and use in all three streams.
    copy_before_cat = v.target is aten.clone.default
    if copy_before_cat:
        v = v.args[0]
    if v.target is aten.permute.default:
        v = v.args[0]
    copy_inputs = v.target is aten.clone.default
    if copy_inputs:
        v = v.args[0]
        if v.target is aten.permute.default:
            v = v.args[0]
    split = v.target is aten.view.default
    item = v.args[0] if split else v
    if (
        not isinstance(item, Node)
        or item.target is not operator.getitem
        or item.args[1] != 2
    ):
        return None
    group = item.args[0]
    expected = aten.split.Tensor if split else aten.unbind.int
    if not isinstance(group, Node) or group.target is not expected:
        return None
    packed = group.args[0]
    packing = "split" if split else "unbind"
    if not split and packed.target is aten.permute.default:
        packing = "permute"
        heads_first = tuple(packed.args[1]) == (1, 2, 0, 3)
        packed = packed.args[0]
    else:
        # The two transposes on V can disappear. Q retains the transpose
        # before RMSNorm, distinguishing [H,T,D] from [T,H,D].
        q = next(
            (n for n in group.users if n.target is operator.getitem and n.args[1] == 0),
            None,
        )
        if q is None or len(q.users) != 1:
            return None
        if split:
            q = next(iter(q.users))
            if q.target is not aten.view.default:
                return None
        heads_first = any(n.target is aten.permute.default for n in q.users)
    view = v if split else packed
    if view.target is not aten.view.default:
        return None
    shape = view.args[1]
    if len(shape) != (3 if split else 4) or not all(type(d) is int for d in shape):
        return None
    inferred = shape.index(-1) if -1 in shape else None
    return _Layout(packing, heads_first, copy_inputs, copy_before_cat, inferred)


def _candidate(root):
    if root.target is not aten.index.Tensor or len(root.args) != 2:
        return None
    cat = root.args[0]
    if not isinstance(cat, Node) or cat.target is not aten.cat.default:
        return None
    parts = cat.args[0]
    if not isinstance(parts, (list, tuple)) or len(parts) != 3:
        return None
    if not all(isinstance(n, Node) for n in parts):
        return None
    val = root.meta.get("val")
    if not _static(val) or val.ndim != 3 or val.dtype != torch.bfloat16:
        return None
    total, heads, d = val.shape
    if (
        d != 128
        or heads < 8
        or heads % 8
        or total * heads * 384 >= 2**31
        or not _supported_device(val.device)
    ):
        return None
    values = [n.meta.get("val") for n in parts]
    if not all(
        _static(t) and t.ndim == 3 and t.shape[1:] == (heads, 128) for t in values
    ):
        return None
    lengths = tuple(t.size(0) for t in values)
    if min(lengths) < 1 or sum(lengths) != total:
        return None
    layout = _layout(parts[0])
    if layout is None:
        return None
    return lengths, heads, val.device, layout


def _scatter_input(scatter, order, shape, device):
    # Only accept the VJP of a dim-0 gather. The index must be the exact
    # original SSA value and the reduction must accumulate into BF16 zero.
    if not isinstance(scatter, Node) or len(scatter.args) != 4:
        return None
    if scatter.target is aten.index_put.default:
        zero, indices, dy, accumulate = scatter.args
        if (
            scatter.kwargs
            or accumulate is not True
            or not isinstance(indices, (tuple, list))
            or tuple(indices) != (order,)
        ):
            return None
    elif scatter.target is aten.index_add.default:
        zero, dim, index, dy = scatter.args
        if index is not order or dim != 0 or scatter.kwargs:
            return None
    else:
        return None
    if (
        not isinstance(zero, Node)
        or zero.target is not aten.full.default
        or len(zero.args) != 2
        or not isinstance(zero.args[0], (tuple, list))
        or not all(type(d) is int for d in zero.args[0])
        or tuple(zero.args[0]) != shape
        or not isinstance(zero.args[1], (float, int))
        or zero.args[1] != 0
        or OrderedSet(zero.kwargs)
        - OrderedSet(["dtype", "layout", "device", "pin_memory"])
        or zero.kwargs.get("dtype") != torch.bfloat16
        or zero.kwargs.get("layout", torch.strided) != torch.strided
        or zero.kwargs.get("pin_memory", False)
    ):
        return None
    for n in (zero, scatter):
        t = n.meta.get("val")
        if not (
            _static(t)
            and t.dtype == torch.bfloat16
            and t.device == device
            and t.shape == shape
            and t.is_contiguous()
        ):
            return None
    return dy, zero


def _check(m, lengths, heads, device, pos):
    inputs = tuple(m.kwargs[k] for k in _INPUTS)
    nodes = OrderedSet(m.nodes)
    tangents = []
    for scatter in inputs[13:]:
        pair = _scatter_input(scatter, inputs[12], (sum(lengths), heads, 128), device)
        if pair is None:
            return None
        dy, zero = pair
        tangents.append(dy)
        nodes.update((scatter, zero))
    inputs = (*inputs[:13], *tangents)
    if not all(isinstance(n, Node) for n in inputs) or len(OrderedSet(inputs)) != len(
        _INPUTS
    ):
        return None
    for n, (shape, dtype) in zip(inputs, _spec(lengths, heads), strict=True):
        t = n.meta.get("val")
        if not (
            _static(t)
            and t.device == device
            and t.dtype == dtype
            and t.shape == shape
            and t.is_contiguous()
        ):
            return None
    outputs = tuple(n for n in m.output_nodes() if n is not None)
    if len(outputs) != 12 or len(OrderedSet(outputs)) != 12:
        return None
    v, q, k, *rest = outputs
    outputs = (q, k, v, *rest)
    # On SM90+, index_select and advanced indexing can both decompose to
    # index + index_put. Only advanced indexing accepts negative indices.
    # Require the provenance of every gather, including K and V.
    # FX can shallow-copy the OpOverload in node metadata. Compare the
    # complete schema, including the overload, instead of object identity.
    for n in outputs[:3]:
        original = n.meta.get("original_aten")
        if not isinstance(original, torch._ops.OpOverload) or (
            original._schema != aten.index_select.default._schema
        ):
            return None
    for n, ref in zip(outputs, (*inputs[13:], *inputs[:9]), strict=True):
        t = n.meta.get("val")
        if not (
            _static(t)
            and t.device == device
            and t.dtype == torch.bfloat16
            and t.shape == ref.meta["val"].shape
            and t.is_contiguous()
        ):
            return None

    if nodes.intersection(inputs) or any(
        u not in nodes for n in nodes.difference(outputs) for u in n.users
    ):
        return None
    # The standard matcher permits extra keyword arguments (e.g. alpha=).
    # Reject those instead of silently changing arithmetic or accumulation.
    for n in nodes:
        if n.kwargs and not (
            (
                n.target is aten.clone.default
                and n.kwargs == {"memory_format": torch.contiguous_format}
            )
            or (
                n.target is aten.full.default
                and OrderedSet(n.kwargs)
                <= OrderedSet(["dtype", "layout", "device", "pin_memory"])
            )
        ):
            return None
    fw, bw = outputs[:3], outputs[3:]
    first_fw = min(pos[n] for n in fw)
    first_bw = min(pos[n] for n in bw)
    if any(pos[n] >= first_fw for n in inputs[:13]) or any(
        pos[n] >= first_bw for n in inputs[13:]
    ):
        return None
    # The two replacements stay on opposite sides of attention. Find the
    # full forward subgraph, including intermediates shared with backward.
    fw_nodes = OrderedSet(fw)
    stack = list(fw)
    while stack:
        for arg in stack.pop().all_input_nodes:
            if arg in nodes and arg not in fw_nodes:
                fw_nodes.add(arg)
                stack.append(arg)
    fw_end = max(pos[n] for n in fw)
    bw_start = min((pos[n] for n in nodes - fw_nodes), default=-1)
    if fw_end >= bw_start:
        return None

    # Neither replacement crosses RNG in the gap (e.g. dropout). Keep
    # writes, including through aliases, as barriers even there: backward
    # rereads the original inputs instead of saved intermediates.
    start = min(pos[n] for n in nodes)
    end = max(pos[n] for n in nodes)
    if any(
        n not in nodes
        and start < i < end
        and n.op == "call_function"
        and n.is_impure(impure_random=not (fw_end < i < bw_start))
        for n, i in pos.items()
    ):
        return None
    return inputs, fw, bw


def _replace(graph, inputs, fw, bw, pos):
    from ..kernel.multi_stream_qkv import backward, forward

    def emit(fn, args, refs, extra=()):
        values = (*(r.meta["val"] for r in refs), *extra)
        call = graph.call_function(fn, args)
        call.meta.update(refs[0].meta)
        call.meta.pop("tensor_meta", None)
        call.meta["val"] = values
        results = []
        for i, val in enumerate(values):
            item = graph.call_function(operator.getitem, (call, i))
            if i < len(refs):
                item.meta.update(refs[i].meta)
                refs[i].replace_all_uses_with(item)
            item.meta["val"] = val
            results.append(item)
        return results

    with graph.inserting_before(min(fw, key=pos.__getitem__)):
        q = fw[0].meta["val"]
        stat = q.new_empty((2, *q.shape[:2]), dtype=torch.float32)
        saved = emit(forward, inputs[:13], fw, (stat,))[-1]
    with graph.inserting_before(min(bw, key=pos.__getitem__)):
        emit(backward, (*inputs[:13], saved, *inputs[13:]), bw)


def _match(root, lengths, heads, device, layout):
    # Q and K can expand the same rotary table independently.
    for separate in (False,) if layout.heads_first else (False, True):
        for bc_first in (False, True):
            pattern = _pattern(lengths, heads, device, layout, separate, bc_first)
            if pattern is None:
                continue
            match = pattern.match(root)
            if is_match(match):
                return match
    return None


def fuse_multi_stream_qkv(graph):
    if (
        torch.version.hip is not None
        or torch.are_deterministic_algorithms_enabled()
        or config.deterministic
        or config.batch_invariant
        or not config.assert_indirect_indexing
    ):
        return 0
    pos = {n: i for i, n in enumerate(graph.nodes)}
    n_fused = 0
    for root in pos:
        shape = _candidate(root)
        if shape is None:
            continue
        lengths, heads, device, _ = shape
        match = _match(root, *shape)
        if match is None:
            continue
        args = _check(match, lengths, heads, device, pos)
        if args is not None:
            _replace(graph, *args, pos)
            n_fused += 1
    if n_fused:
        graph.eliminate_dead_code()
        counters["inductor"]["multi_stream_qkv"] += n_fused
    return n_fused
