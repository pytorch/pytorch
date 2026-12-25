"""Opt-in fusion of a static three-stream QKV transform and its actual VJP.

Match a decomposed ATen graph, including the casts in the derivative. A match
of the three forward gathers alone is insufficient to replace their gradients.
"""

import functools
import operator

import torch
from torch._dynamo.utils import counters
from torch._subclasses.fake_tensor import FakeTensorMode, unset_fake_temporarily
from torch.fx import Node

from .. import config
from ..pattern_matcher import fx_to_pattern, is_match, joint_fwd_bwd


aten = torch.ops.aten
_INPUTS = tuple(f"arg_{i}" for i in range(16))


def _reference(*inputs):
    def rotate(z, weight, table):
        x = z.float()
        inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        norm = (x * inv * weight.float()).bfloat16()
        a, b = norm.float().unflatten(-1, (-1, 2)).unbind(-1)
        c, s = table.unbind(-1)
        return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2).bfloat16()

    parts = []
    for i, x in enumerate(inputs[:3]):
        q, k, v = (
            p.unflatten(1, (x.size(1) // 384, 128)).transpose(0, 1)
            for p in x.chunk(3, -1)
        )
        table = inputs[9 + i]
        parts.append(
            (rotate(q, inputs[3 + i], table), rotate(k, inputs[6 + i], table), v)
        )
    return tuple(
        torch.cat([p[j].transpose(0, 1) for p in parts], dim=0).index_select(
            0, inputs[12]
        )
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
def _pattern(lengths, heads, device):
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
        gm = joint_fwd_bwd(_reference, args)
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


def _candidate(root):
    if root.target is not aten.index.Tensor or len(root.args) != 2:
        return None
    cat = root.args[0]
    if not isinstance(cat, Node) or cat.target is not aten.cat.default:
        return None
    parts = cat.args[0]
    if not isinstance(parts, (list, tuple)) or len(parts) != 3:
        return None
    if not all(isinstance(n, Node) and n.target is aten.permute.default for n in parts):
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
    return lengths, heads, val.device


def _check(m, lengths, heads, device, pos):
    inputs = tuple(m.kwargs[k] for k in _INPUTS)
    if not all(isinstance(n, Node) for n in inputs) or len(set(inputs)) != 16:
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
    if len(outputs) != 12 or len(set(outputs)) != 12:
        return None
    # On SM90+, index_select and advanced indexing can both decompose to
    # index + index_put. Only advanced indexing accepts negative indices.
    # Require the provenance of every gather, including K and V.
    if any(
        n.meta.get("original_aten") is not aten.index_select.default
        for n in outputs[:3]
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

    nodes = set(m.nodes)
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
                and set(n.kwargs) <= {"dtype", "layout", "device", "pin_memory"}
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
    if max(pos[n] for n in fw) >= first_bw:
        return None
    start = min(pos[n] for n in nodes)
    end = max(pos[n] for n in nodes)
    if any(
        n not in nodes and start < i < end and n.op == "call_function" and n.is_impure()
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
        match = _pattern(*shape).match(root)
        if not is_match(match):
            continue
        args = _check(match, *shape, pos)
        if args is not None:
            _replace(graph, *args, pos)
            n_fused += 1
    if n_fused:
        graph.eliminate_dead_code()
        counters["inductor"]["multi_stream_qkv"] += n_fused
    return n_fused
