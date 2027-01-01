# mypy: allow-untyped-defs
import functools
import inspect
import logging

import torch
from torch.utils._ordered_set import OrderedSet

from ..._dynamo.device_interface import DeviceInterface, get_interface_for_device
from ..._dynamo.utils import counters
from ..pattern_matcher import (
    filter_nodes,
    fwd_only,
    gen_register_replacement,
    joint_fwd_bwd,
)


log = logging.getLogger(__name__)
perf_hint_log = torch._logging.getArtifactLogger(__name__, "perf_hints")
aten = torch.ops.aten

_scaled_dot_product_attention = aten.scaled_dot_product_attention


def _attention_iface(device_type: str) -> type[DeviceInterface]:
    # Devices without a registered interface fall through to the base
    # DeviceInterface defaults, matching the pre-routing `== "cuda"` behavior
    # that silently skipped the CUDA-specific checks everywhere else.
    try:
        return get_interface_for_device(device_type)
    except NotImplementedError:
        return DeviceInterface


_INFERENCE_ONLY_SFDP_PATTERNS = frozenset(
    OrderedSet(
        [
            "_sfdp_pattern_13",
            "_sfdp_pattern_15",
            "_sfdp_pattern_17",
            "_sfdp_pattern_18",
            "_sfdp_pattern_19",
            "_sfdp_pattern_20",
            "_sfdp_pattern_21",
            "_sfdp_pattern_22",
            "_sfdp_pattern_23",
            "_sfdp_pattern_24",
            # only the inference graph was traced and validated
            "_sfdp_pattern_32",
        ]
    )
)


def _sfdp_pattern_1(query, key, value, inv_scale):
    return (
        torch.matmul(query, key.transpose(-2, -1))
        .div(inv_scale)
        .softmax(dim=-1)
        .matmul(value)
    )


def _sfdp_replacement_1(query, key, value, inv_scale):
    counters["inductor"]["fuse_attention"] += 1
    return _scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=1.0 / inv_scale,
    )


def _sfdp_pattern_2(query, key, value, scale_factor):
    return (
        torch.matmul(query, key.transpose(-2, -1))
        .mul(scale_factor)
        .softmax(dim=-1)
        .matmul(value)
    )


def _sfdp_replacement_2(query, key, value, scale_factor):
    counters["inductor"]["fuse_attention"] += 1
    return _scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=scale_factor,
    )


def _sfdp_pattern_3(query, key, value, inv_scale_factor, dropout_p):
    return torch.nn.functional.dropout(
        torch.matmul(query, key.transpose(-2, -1))
        .div(inv_scale_factor)
        .softmax(dim=-1),
        p=dropout_p,
    ).matmul(value)


def _sfdp_replacement_3(query, key, value, inv_scale_factor, dropout_p):
    counters["inductor"]["fuse_attention"] += 1
    return _scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=dropout_p,
        is_causal=False,
        scale=1.0 / inv_scale_factor,
    )


def _sfdp_pattern_4(query, key, value, scale_factor, dropout_p):
    return torch.nn.functional.dropout(
        torch.matmul(query, key.transpose(-2, -1)).mul(scale_factor).softmax(dim=-1),
        p=dropout_p,
    ).matmul(value)


def _sfdp_replacement_4(query, key, value, scale_factor, dropout_p):
    counters["inductor"]["fuse_attention"] += 1
    return _scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=dropout_p,
        is_causal=False,
        scale=scale_factor,
    )


def _sfdp_pattern_5(query, key, value, attn_mask, inv_scale):
    attn_weight = torch.softmax(
        (query @ key.transpose(-2, -1) / (inv_scale)) + attn_mask, dim=-1
    )
    # attn_weight = torch.dropout(attn_weight, dropout_p)
    return attn_weight @ value


def _sfdp_replacement_5(query, key, value, attn_mask, inv_scale):
    counters["inductor"]["fuse_attention"] += 1
    return _scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attn_mask.to(dtype=query.dtype),
        dropout_p=0.0,
        scale=1.0 / inv_scale,
        is_causal=False,
    )


def _sfdp_pattern_6(query, key, value, attn_mask, inv_scale, dropout_p):
    attn_weight = torch.softmax(
        (query @ key.transpose(-2, -1) / inv_scale) + attn_mask, dim=-1
    )
    attn_weight = torch.dropout(attn_weight, dropout_p, True)
    return attn_weight @ value


def _sfdp_replacement_6(query, key, value, attn_mask, inv_scale, dropout_p):
    counters["inductor"]["fuse_attention"] += 1
    return _scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attn_mask.to(dtype=query.dtype),
        dropout_p=dropout_p,
        scale=1.0 / inv_scale,
        is_causal=False,
    )


def _sfdp_pattern_7(query, key, value, inv_scale, dropout_p):
    # in real workloads inputs to matmul are permuted
    # causing matmul to expand to a series of expand and clone calls
    # we want the same to happen during pattern tracing
    q = query.permute(0, 2, 1, 3)
    k = key.permute(0, 2, 1, 3)
    v = value.permute(0, 2, 1, 3)
    div = q @ k.transpose(-2, -1) / inv_scale
    div = div.to(torch.float32)
    attn_weight = torch.softmax(div, dim=-1)
    attn_weight = torch.dropout(attn_weight, dropout_p, True)
    attn_weight = attn_weight.to(torch.float16)
    v = v.to(attn_weight.dtype)
    return attn_weight @ v


def _sfdp_replacement_7(query, key, value, inv_scale, dropout_p):
    # sdpa prefers inputs in permuted format
    # it makes a copy to put them in this format
    # if they aren't already
    # to make replacement efficient ensure that inputs to sdpa
    # are in required order
    counters["inductor"]["fuse_attention"] += 1
    q = query.permute(0, 2, 1, 3)
    k = key.permute(0, 2, 1, 3)
    v = value.permute(0, 2, 1, 3)
    return _scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=None,  # attn_mask,
        dropout_p=dropout_p,
        scale=1.0 / inv_scale,
        is_causal=False,
    )


def _sfdp_pattern_8(query, key, value, inv_scale):
    # no dropout version of pattern 7
    q = query.permute(0, 2, 1, 3)
    k = key.permute(0, 2, 1, 3)
    v = value.permute(0, 2, 1, 3)
    div = q @ k.transpose(-2, -1) / inv_scale
    div = div.to(torch.float32)
    attn_weight = torch.softmax(div, dim=-1)
    attn_weight = attn_weight.to(torch.float16)
    v = v.to(attn_weight.dtype)
    return attn_weight @ v


def _sfdp_replacement_8(query, key, value, inv_scale):
    counters["inductor"]["fuse_attention"] += 1
    q = query.permute(0, 2, 1, 3)
    k = key.permute(0, 2, 1, 3)
    v = value.permute(0, 2, 1, 3)
    return _scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=None,  # attn_mask,
        dropout_p=0.0,
        scale=1.0 / inv_scale,
        is_causal=False,
    )


def _sfdp_pattern_9(query, key, value, inv_scale, dropout_p):
    q = query.permute(0, 2, 1, 3)
    k = key.permute(0, 2, 1, 3)
    v = value.permute(0, 2, 1, 3)
    q = q / inv_scale
    div = q @ k.transpose(-2, -1)
    div = div.to(torch.float32)
    attn_weight = torch.softmax(div, dim=-1)
    attn_weight = torch.dropout(attn_weight, dropout_p, True)
    attn_weight = attn_weight.to(torch.float16)
    v = v.to(attn_weight.dtype)
    return attn_weight @ v


def _sfdp_replacement_9(query, key, value, inv_scale, dropout_p):
    counters["inductor"]["fuse_attention"] += 1
    q = query.permute(0, 2, 1, 3)
    k = key.permute(0, 2, 1, 3)
    v = value.permute(0, 2, 1, 3)
    return _scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=None,  # attn_mask,
        dropout_p=dropout_p,
        scale=1.0 / inv_scale,
        is_causal=False,
    )


def _sfdp_pattern_10(query, key, value, inv_scale):
    # no dropout version of 9
    q = query.permute(0, 2, 1, 3)
    k = key.permute(0, 2, 1, 3)
    v = value.permute(0, 2, 1, 3)
    q = q / inv_scale
    div = q @ k.transpose(-2, -1)
    div = div.to(torch.float32)
    attn_weight = torch.softmax(div, dim=-1)
    attn_weight = attn_weight.to(torch.float16)
    v = v.to(attn_weight.dtype)
    return attn_weight @ v


def _sfdp_replacement_10(query, key, value, inv_scale):
    counters["inductor"]["fuse_attention"] += 1
    q = query.permute(0, 2, 1, 3)
    k = key.permute(0, 2, 1, 3)
    v = value.permute(0, 2, 1, 3)
    return _scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=None,  # attn_mask,
        dropout_p=0.0,
        scale=1.0 / inv_scale,
        is_causal=False,
    )


def _sfdp_pattern_11(query, key, value, inv_scale):
    # Mainly for huggingface models
    q = query.permute(0, 2, 1, 3)
    k = key.permute(0, 2, 1, 3)
    v = value.permute(0, 2, 1, 3)
    return torch.matmul(q, k.transpose(-2, -1)).div(inv_scale).softmax(dim=-1).matmul(v)


def _sfdp_replacement_11(query, key, value, inv_scale):
    counters["inductor"]["fuse_attention"] += 1
    return _scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=1.0 / inv_scale,
    )


def _sfdp_pattern_12(query, key, value, inv_scale_factor, dropout_p):
    q = query.permute(0, 2, 1, 3)
    k = key.permute(0, 2, 1, 3)
    v = value.permute(0, 2, 1, 3)
    return torch.nn.functional.dropout(
        torch.matmul(q, k.transpose(-2, -1)).div(inv_scale_factor).softmax(dim=-1),
        p=dropout_p,
    ).matmul(v)


def _sfdp_replacement_12(query, key, value, inv_scale_factor, dropout_p):
    counters["inductor"]["fuse_attention"] += 1
    return _scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=None,
        dropout_p=dropout_p,
        is_causal=False,
        scale=1.0 / inv_scale_factor,
    )


def _sfdp_pattern_13(query, key, value, dropout_p):
    attn_weight = torch.bmm(query, key.transpose(1, 2)).softmax(dim=-1)
    attn_weight = torch.nn.functional.dropout(attn_weight, p=dropout_p)
    return torch.bmm(attn_weight, value)


def _sfdp_replacement_13(query, key, value, dropout_p):
    counters["inductor"]["fuse_attention"] += 1
    return _scaled_dot_product_attention(
        query.unsqueeze(0),
        key.unsqueeze(0),
        value.unsqueeze(0),
        dropout_p=dropout_p,
        scale=1.0,
    ).squeeze(0)


def _sfdp_pattern_14(query, key, value, attn_mask, inv_scale):
    # for BertLarge
    # Permutations are needed to create clones in graph.
    q = query.permute([0, 2, 1, 3])
    k = key.permute([0, 2, 1, 3])
    v = value.permute([0, 2, 1, 3])
    return (
        (torch.matmul(q, k.transpose(-2, -1)).div(inv_scale) + attn_mask)
        .softmax(dim=-1)
        .matmul(v)
    )


def _sfdp_replacement_14(query, key, value, attn_mask, inv_scale):
    counters["inductor"]["fuse_attention"] += 1
    return _scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=attn_mask.to(dtype=query.dtype),
        dropout_p=0.0,
        is_causal=False,
        scale=1.0 / inv_scale,
    )


def _sfdp_pattern_15_common(query, key, value, attn_mask, inv_scale, mask_fn):
    # for DistilBert
    # Permutations are needed to create clones in graph.
    # Ref: https://github.com/pytorch/pytorch/issues/119911
    q = query.permute([0, 2, 1, 3])
    k = key.permute([0, 2, 1, 3])
    v = value.permute([0, 2, 1, 3])
    bs = q.size(0)
    k_len = k.size(-2)
    scores = q @ k.transpose(-2, -1)
    scores = scores.div(inv_scale)
    fill_value = torch.full((), -float("inf"), dtype=query.dtype, device=query.device)
    attn_mask = mask_fn(attn_mask, bs, k_len, scores)
    return torch.softmax(scores.masked_fill(attn_mask, fill_value), dim=-1) @ v


def _sfdp_pattern_15(query, key, value, attn_mask, inv_scale):
    return _sfdp_pattern_15_common(
        query,
        key,
        value,
        attn_mask,
        inv_scale,
        lambda m, bs, k_len, scores: (m == 0).view((bs, 1, 1, k_len)).expand_as(scores),
    )


def _sfdp_pattern_15_unsqueeze(query, key, value, attn_mask, inv_scale):
    return _sfdp_pattern_15_common(
        query,
        key,
        value,
        attn_mask,
        inv_scale,
        lambda m, bs, k_len, scores: (m == 0)
        .unsqueeze(1)
        .unsqueeze(1)
        .expand_as(scores),
    )


def _sfdp_pattern_15_broadcast(query, key, value, attn_mask, inv_scale):
    return _sfdp_pattern_15_common(
        query,
        key,
        value,
        attn_mask,
        inv_scale,
        lambda m, bs, k_len, scores: (m == 0).view((bs, 1, 1, k_len)),
    )


def _sfdp_pattern_15_logical_not(query, key, value, attn_mask, inv_scale):
    return _sfdp_pattern_15_common(
        query,
        key,
        value,
        attn_mask,
        inv_scale,
        lambda m, bs, k_len, scores: torch.logical_not(m)
        .view((bs, 1, 1, k_len))
        .expand_as(scores),
    )


def _sfdp_pattern_15_unsqueeze_broadcast(query, key, value, attn_mask, inv_scale):
    return _sfdp_pattern_15_common(
        query,
        key,
        value,
        attn_mask,
        inv_scale,
        lambda m, bs, k_len, scores: (m == 0).unsqueeze(1).unsqueeze(1),
    )


def _sfdp_pattern_15_logical_not_unsqueeze(query, key, value, attn_mask, inv_scale):
    return _sfdp_pattern_15_common(
        query,
        key,
        value,
        attn_mask,
        inv_scale,
        lambda m, bs, k_len, scores: torch.logical_not(m)
        .unsqueeze(1)
        .unsqueeze(1)
        .expand_as(scores),
    )


def _sfdp_pattern_15_logical_not_broadcast(query, key, value, attn_mask, inv_scale):
    return _sfdp_pattern_15_common(
        query,
        key,
        value,
        attn_mask,
        inv_scale,
        lambda m, bs, k_len, scores: torch.logical_not(m).view((bs, 1, 1, k_len)),
    )


def _sfdp_pattern_15_logical_not_unsqueeze_broadcast(
    query, key, value, attn_mask, inv_scale
):
    return _sfdp_pattern_15_common(
        query,
        key,
        value,
        attn_mask,
        inv_scale,
        lambda m, bs, k_len, scores: torch.logical_not(m).unsqueeze(1).unsqueeze(1),
    )


def _sfdp_replacement_15(query, key, value, attn_mask, inv_scale):
    counters["inductor"]["fuse_attention"] += 1
    bs = query.size(0)
    n_head = query.size(2)
    q_len = query.size(1)
    k_len = key.size(1)
    # do attn_mask->logical_not() in _scaled_dot_product_attention
    attn_mask = (
        (attn_mask == 1).view((bs, 1, 1, k_len)).expand((bs, n_head, q_len, k_len))
    )
    return _scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=attn_mask.to(dtype=torch.bool),
        dropout_p=0.0,
        is_causal=False,
        scale=1.0 / inv_scale,
    )


def _sfdp_pattern_16(query, key, value, attn_mask, inv_scale, dropout_p):
    # for BertLarge with dropout
    q = query.permute([0, 2, 1, 3])
    k = key.permute([0, 2, 1, 3])
    v = value.permute([0, 2, 1, 3])
    return (
        torch.nn.functional.dropout(
            (torch.matmul(q, k.transpose(-2, -1)).div(inv_scale) + attn_mask).softmax(
                dim=-1
            ),
            dropout_p,
        )
        .to(dtype=query.dtype)
        .matmul(v)
    )


def _sfdp_replacement_16(query, key, value, attn_mask, inv_scale, dropout_p):
    counters["inductor"]["fuse_attention"] += 1
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)
    iface = _attention_iface(query.device.type)
    if iface.keep_attention_on_math_path():
        attn_weight = torch.matmul(query, key.transpose(-2, -1))
        attn_weight = attn_weight.div(inv_scale) + attn_mask
        attn_weight = attn_weight.softmax(dim=-1)
        if dropout_p != 0.0:
            attn_weight = torch.nn.functional.dropout(attn_weight, p=dropout_p)
        return attn_weight.to(dtype=query.dtype).matmul(value)
    attn_mask = attn_mask.to(dtype=query.dtype)
    return _scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=False,
        scale=1.0 / inv_scale,
    )


def _sfdp_pattern_17(query, key, value, attn_mask, inv_scale, dropout_p):
    # for DistilBert with dropout
    q = query.permute([0, 2, 1, 3])
    k = key.permute([0, 2, 1, 3])
    v = value.permute([0, 2, 1, 3])
    bs = q.size(0)
    k_len = k.size(-2)
    scores = q @ k.transpose(-2, -1)
    scores = scores.div(inv_scale)
    fill_value = torch.full((), -float("inf"), dtype=query.dtype, device=query.device)
    attn_mask = (attn_mask == 0).view((bs, 1, 1, k_len)).expand_as(scores)
    return (
        torch.nn.functional.dropout(
            torch.softmax(scores.masked_fill(attn_mask, fill_value), dim=-1), dropout_p
        )
        @ v
    )


def _sfdp_replacement_17(query, key, value, attn_mask, inv_scale, dropout_p):
    counters["inductor"]["fuse_attention"] += 1
    bs = query.size(0)
    n_head = query.size(2)
    q_len = query.size(1)
    k_len = key.size(1)
    # do attn_mask->logical_not() in _scaled_dot_product_attention
    attn_mask = (
        (attn_mask == 1).view((bs, 1, 1, k_len)).expand((bs, n_head, q_len, k_len))
    )
    return _scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=attn_mask.to(dtype=torch.bool),
        dropout_p=dropout_p,
        is_causal=False,
        scale=1.0 / inv_scale,
    )


def _sfdp_pattern_18(query, key, value, causal_mask, inv_scale, dropout_p):
    # for hf_GPT2 with dropout (introduces clone node) for inference
    # it also returns permuted key & value
    query = query.permute([0, 2, 1, 3])
    key = key.permute([0, 2, 1, 3])
    value = value.permute([0, 2, 1, 3])
    attn_weights = torch.matmul(query, key.permute(0, 1, 3, 2))
    inv_scale = torch.full(
        [],
        inv_scale,
        dtype=attn_weights.dtype,
        device=attn_weights.device,
    )
    attn_weights = attn_weights.div(inv_scale)
    causal_mask_value = torch.full(
        (), torch.finfo(query.dtype).min, dtype=query.dtype, device=query.device
    )
    attn_weights = torch.where(causal_mask, attn_weights, causal_mask_value)
    return (
        (
            torch.nn.functional.dropout(attn_weights.softmax(dim=-1), dropout_p).matmul(
                value
            )
        ),
        key,
        value,
    )


def _sfdp_replacement_18(query, key, value, causal_mask, inv_scale, dropout_p):
    counters["inductor"]["fuse_attention"] += 1
    permuted_key = key.transpose(1, 2)
    permuted_value = value.transpose(1, 2)
    return (
        _scaled_dot_product_attention(
            query.transpose(1, 2),
            permuted_key,
            permuted_value,
            attn_mask=causal_mask,
            dropout_p=dropout_p,
            is_causal=False,
            scale=1.0 / inv_scale,
        ),
        permuted_key,
        permuted_value,
    )


def _sfdp_pattern_19(query, key, value, causal_mask, attn_mask, inv_scale, dropout_p):
    # for token-classification+gpt2 / text-generation+gpt2
    attn_weights = torch.matmul(query, key.permute(0, 1, 3, 2))
    inv_scale = torch.full(
        [],
        inv_scale,
        dtype=attn_weights.dtype,
        device=attn_weights.device,
    )
    attn_weights = attn_weights.div(inv_scale)
    causal_mask_value = torch.full(
        (), torch.finfo(query.dtype).min, dtype=query.dtype, device=query.device
    )
    attn_weights = torch.where(causal_mask, attn_weights, causal_mask_value)
    attn_weights = attn_weights + attn_mask
    attn_weights = attn_weights.softmax(dim=-1).type(value.dtype)
    return torch.nn.functional.dropout(attn_weights, dropout_p).matmul(value)


def _sfdp_replacement_19(
    query, key, value, causal_mask, attn_mask, inv_scale, dropout_p
):
    counters["inductor"]["fuse_attention"] += 1
    fill_value = torch.full((), -float("inf"), dtype=query.dtype, device=query.device)
    attn_mask = torch.where(causal_mask, attn_mask, fill_value)
    return _scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=False,
        scale=1.0 / inv_scale,
    )


def _sfdp_pattern_20_common(query, key, value, attn_mask, inv_scale, dropout_p, mask_fn):
    # for DistilBert with dropout transformers==4.44.2
    q = query.permute([0, 2, 1, 3])
    k = key.permute([0, 2, 1, 3])
    v = value.permute([0, 2, 1, 3])
    bs = q.size(0)
    k_len = k.size(-2)
    q = q.div(inv_scale)
    scores = q @ k.transpose(-2, -1)
    fill_value = torch.full((), -float("inf"), dtype=query.dtype, device=query.device)
    attn_mask = mask_fn(attn_mask, bs, k_len, scores)
    return (
        torch.nn.functional.dropout(
            torch.softmax(scores.masked_fill(attn_mask, fill_value), dim=-1), dropout_p
        )
        @ v
    )


def _sfdp_pattern_20(query, key, value, attn_mask, inv_scale, dropout_p):
    return _sfdp_pattern_20_common(
        query,
        key,
        value,
        attn_mask,
        inv_scale,
        dropout_p,
        lambda m, bs, k_len, scores: (m == 0).view((bs, 1, 1, k_len)).expand_as(scores),
    )


def _sfdp_pattern_20_unsqueeze(query, key, value, attn_mask, inv_scale, dropout_p):
    return _sfdp_pattern_20_common(
        query,
        key,
        value,
        attn_mask,
        inv_scale,
        dropout_p,
        lambda m, bs, k_len, scores: (m == 0)
        .unsqueeze(1)
        .unsqueeze(1)
        .expand_as(scores),
    )


def _sfdp_pattern_20_broadcast(query, key, value, attn_mask, inv_scale, dropout_p):
    return _sfdp_pattern_20_common(
        query,
        key,
        value,
        attn_mask,
        inv_scale,
        dropout_p,
        lambda m, bs, k_len, scores: (m == 0).view((bs, 1, 1, k_len)),
    )


def _sfdp_pattern_20_logical_not(query, key, value, attn_mask, inv_scale, dropout_p):
    return _sfdp_pattern_20_common(
        query,
        key,
        value,
        attn_mask,
        inv_scale,
        dropout_p,
        lambda m, bs, k_len, scores: torch.logical_not(m)
        .view((bs, 1, 1, k_len))
        .expand_as(scores),
    )


def _sfdp_pattern_20_unsqueeze_broadcast(
    query, key, value, attn_mask, inv_scale, dropout_p
):
    return _sfdp_pattern_20_common(
        query,
        key,
        value,
        attn_mask,
        inv_scale,
        dropout_p,
        lambda m, bs, k_len, scores: (m == 0).unsqueeze(1).unsqueeze(1),
    )


def _sfdp_pattern_20_logical_not_unsqueeze(
    query, key, value, attn_mask, inv_scale, dropout_p
):
    return _sfdp_pattern_20_common(
        query,
        key,
        value,
        attn_mask,
        inv_scale,
        dropout_p,
        lambda m, bs, k_len, scores: torch.logical_not(m)
        .unsqueeze(1)
        .unsqueeze(1)
        .expand_as(scores),
    )


def _sfdp_pattern_20_logical_not_broadcast(
    query, key, value, attn_mask, inv_scale, dropout_p
):
    return _sfdp_pattern_20_common(
        query,
        key,
        value,
        attn_mask,
        inv_scale,
        dropout_p,
        lambda m, bs, k_len, scores: torch.logical_not(m).view((bs, 1, 1, k_len)),
    )


def _sfdp_pattern_20_logical_not_unsqueeze_broadcast(
    query, key, value, attn_mask, inv_scale, dropout_p
):
    return _sfdp_pattern_20_common(
        query,
        key,
        value,
        attn_mask,
        inv_scale,
        dropout_p,
        lambda m, bs, k_len, scores: torch.logical_not(m).unsqueeze(1).unsqueeze(1),
    )


def _sfdp_replacement_20(query, key, value, attn_mask, inv_scale, dropout_p):
    counters["inductor"]["fuse_attention"] += 1
    bs = query.size(0)
    n_head = query.size(2)
    q_len = query.size(1)
    k_len = key.size(1)
    # do attn_mask->logical_not() in _scaled_dot_product_attention
    attn_mask = (
        (attn_mask == 1).view((bs, 1, 1, k_len)).expand((bs, n_head, q_len, k_len))
    )
    return _scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=attn_mask.to(dtype=torch.bool),
        dropout_p=dropout_p,
        is_causal=False,
        scale=1.0 / inv_scale,
    )


def _sfdp_pattern_21(query, key, value, attn_mask):
    # for T5 with inplace add
    query = query.permute([0, 2, 1, 3])
    key = key.permute([0, 2, 1, 3])
    value = value.permute([0, 2, 1, 3])
    score = torch.matmul(query, key.permute(0, 1, 3, 2))
    masked_score = score + attn_mask
    score = masked_score.type_as(query)
    return score.float().softmax(dim=-1).type_as(query).matmul(value)


def _sfdp_replacement_21(query, key, value, attn_mask):
    counters["inductor"]["fuse_attention"] += 1
    query = query.permute(0, 2, 1, 3)
    key = key.permute(0, 2, 1, 3)
    value = value.permute(0, 2, 1, 3)
    return _scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attn_mask.to(dtype=query.dtype),
        is_causal=False,
        scale=1.0,
    )


def _sfdp_pattern_22(query, key, value, attn_mask):
    # for T5 with inplace add and return key and value
    query = query.permute([0, 2, 1, 3])
    key = key.permute([0, 2, 1, 3])
    value = value.permute([0, 2, 1, 3])
    score = torch.matmul(query, key.permute(0, 1, 3, 2))
    masked_score = score + attn_mask
    score = masked_score.type_as(query)
    return score.float().softmax(dim=-1).type_as(query).matmul(value), key, value


def _sfdp_replacement_22(query, key, value, attn_mask):
    counters["inductor"]["fuse_attention"] += 1
    query = query.permute(0, 2, 1, 3)
    key = key.permute(0, 2, 1, 3)
    value = value.permute(0, 2, 1, 3)
    return (
        _scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask.to(dtype=query.dtype),
            is_causal=False,
            scale=1.0,
        ),
        key,
        value,
    )


def _sfdp_pattern_23(query, key, value):
    # for T5 with inplace add and
    # return key and value and
    # attn_mask is generated by atem.full(..., 0)
    query = query.permute([0, 2, 1, 3])
    key = key.permute([0, 2, 1, 3])
    value = value.permute([0, 2, 1, 3])
    score = torch.matmul(query, key.permute(0, 1, 3, 2))
    fp32_score = score.float()
    score = fp32_score.type_as(query)
    return score.float().softmax(dim=-1).type_as(query).matmul(value), key, value


def _sfdp_replacement_23(query, key, value):
    counters["inductor"]["fuse_attention"] += 1
    query = query.permute(0, 2, 1, 3)
    key = key.permute(0, 2, 1, 3)
    value = value.permute(0, 2, 1, 3)
    return (
        _scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=None,
            is_causal=False,
            scale=1.0,
        ),
        key,
        value,
    )


def _sfdp_pattern_24(query, key, value, attention_mask):
    """
    this pattern is for MBartForCausalLM/PLBartForCausalLM.
    attn_mask has a different dtype with QKV.
    there is no scale in sdpa.
    """
    bs = query.size(0)
    n_head = query.size(1)
    seq_len = query.size(2)
    head_size = query.size(3)
    q = query.view(bs * n_head, -1, head_size)
    k = key.reshape(bs * n_head, -1, head_size)
    v = value.reshape(bs * n_head, -1, head_size)
    attn_weights = torch.bmm(q, k.transpose(1, 2))
    attn_weights = attn_weights.view(bs, n_head, seq_len, -1) + attention_mask
    attn_weights = attn_weights.view(bs * n_head, seq_len, -1)
    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
    if query.dtype in (torch.half, torch.bfloat16):
        attn_weights = attn_weights.to(query.dtype)
    attn_output = torch.bmm(attn_weights, v)
    attn_output = attn_output.view(bs, n_head, seq_len, head_size)
    return attn_output


def _sfdp_replacement_24(query, key, value, attention_mask):
    counters["inductor"]["fuse_attention"] += 1
    return _scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask.to(dtype=query.dtype),
        is_causal=False,
        scale=1,
    )


def _sfdp_pattern_25(query, key, value, attn_mask, dropout_p):
    # for T5 with inplace add
    query = query.permute([0, 2, 1, 3])
    key = key.permute([0, 2, 1, 3])
    value = value.permute([0, 2, 1, 3])
    score = torch.matmul(query, key.permute(0, 1, 3, 2))
    masked_score = score + attn_mask
    return torch.nn.functional.dropout(
        masked_score.float().softmax(dim=-1).type_as(query), dropout_p
    ).matmul(value)


def _sfdp_replacement_25(query, key, value, attn_mask, dropout_p):
    counters["inductor"]["fuse_attention"] += 1
    query = query.permute(0, 2, 1, 3)
    key = key.permute(0, 2, 1, 3)
    value = value.permute(0, 2, 1, 3)
    if _attention_iface(attn_mask.device.type).needs_contiguous_attn_mask():
        attn_mask = attn_mask.contiguous()
    return _scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=False,
        scale=1.0,
    )


def _sfdp_pattern_26(query, key, value, attn_mask, dropout_p):
    # for T5 with inplace add and return key and value
    query = query.permute([0, 2, 1, 3])
    key = key.permute([0, 2, 1, 3])
    value = value.permute([0, 2, 1, 3])
    score = torch.matmul(query, key.permute(0, 1, 3, 2))
    masked_score = score + attn_mask
    return (
        torch.nn.functional.dropout(
            masked_score.float().softmax(dim=-1).type_as(query), dropout_p
        ).matmul(value),
        key,
        value,
    )


def _sfdp_replacement_26(query, key, value, attn_mask, dropout_p):
    counters["inductor"]["fuse_attention"] += 1
    query = query.permute(0, 2, 1, 3)
    key = key.permute(0, 2, 1, 3)
    value = value.permute(0, 2, 1, 3)
    if _attention_iface(attn_mask.device.type).needs_contiguous_attn_mask():
        attn_mask = attn_mask.contiguous()
    return (
        _scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=False,
            scale=1.0,
        ),
        key,
        value,
    )


def _sfdp_pattern_27(query, key, value, dropout_p):
    # for T5 with inplace add and
    # return key and value and
    # attn_mask is generated by atem.full(..., 0)
    query = query.permute([0, 2, 1, 3])
    key = key.permute([0, 2, 1, 3])
    value = value.permute([0, 2, 1, 3])
    score = torch.matmul(query, key.permute(0, 1, 3, 2))
    return (
        torch.nn.functional.dropout(
            score.float().softmax(dim=-1).type_as(query), dropout_p
        ).matmul(value),
        key,
        value,
    )


def _sfdp_replacement_27(query, key, value, dropout_p):
    counters["inductor"]["fuse_attention"] += 1
    query = query.permute(0, 2, 1, 3)
    key = key.permute(0, 2, 1, 3)
    value = value.permute(0, 2, 1, 3)
    return (
        _scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=False,
            scale=1.0,
        ),
        key,
        value,
    )


def _sfdp_pattern_28(query, key, value, scale_factor, dropout_p):
    # Visformer pattern
    # same as pattern 4 but non-contiguous q/k/v
    return _sfdp_pattern_4(query, key, value, scale_factor, dropout_p)


def _sfdp_replacement_28(query, key, value, scale_factor, dropout_p):
    counters["inductor"]["fuse_attention"] += 1
    return _scaled_dot_product_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        attn_mask=None,
        dropout_p=dropout_p,
        is_causal=False,
        scale=scale_factor,
    )


def _sfdp_pattern_29(query, key, value, attn_mask, inv_scale):
    # Matches _scaled_dot_product_attention_math decomposition for
    # BERT-like models calling F.scaled_dot_product_attention with attn_mask.
    # Scale is split as sqrt across Q and K (mul.Scalar in fp16), bmm stays
    # in fp16, and _safe_softmax upcasts to fp32 internally.
    # Permutations are needed to create clones in graph since real workloads
    # have non-contiguous inputs from .transpose(1, 2).
    q = query.permute([0, 2, 1, 3])
    k = key.permute([0, 2, 1, 3])
    v = value.permute([0, 2, 1, 3])
    q = torch.ops.aten.mul.Scalar(q, inv_scale)
    k = torch.ops.aten.mul.Scalar(k.transpose(-2, -1), inv_scale)
    attn_weight = (q @ k) + attn_mask
    attn_weight = torch.ops.aten._safe_softmax(attn_weight, -1)
    return attn_weight @ v


def _sfdp_replacement_29(query, key, value, attn_mask, inv_scale):
    counters["inductor"]["fuse_attention"] += 1
    return _scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=attn_mask.to(dtype=query.dtype),
        dropout_p=0.0,
        is_causal=False,
        scale=inv_scale * inv_scale,
    )


def _sfdp_pattern_30(query, key, value, inv_scale):
    # Same as pattern 29 but without attention mask.
    # Permutations are needed to create clones in graph.
    q = query.permute([0, 2, 1, 3])
    k = key.permute([0, 2, 1, 3])
    v = value.permute([0, 2, 1, 3])
    q = torch.ops.aten.mul.Scalar(q, inv_scale)
    k = torch.ops.aten.mul.Scalar(k.transpose(-2, -1), inv_scale)
    attn_weight = q @ k
    attn_weight = torch.ops.aten._safe_softmax(attn_weight, -1)
    return attn_weight @ v


def _sfdp_replacement_30(query, key, value, inv_scale):
    counters["inductor"]["fuse_attention"] += 1
    return _scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=inv_scale * inv_scale,
    )


def _sfdp_pattern_31(query, key, value, attn_mask, scale_factor):
    # pattern 14 with mul(scale_factor) instead of div(inv_scale)
    q = query.permute([0, 2, 1, 3])
    k = key.permute([0, 2, 1, 3])
    v = value.permute([0, 2, 1, 3])
    return (
        (torch.matmul(q, k.transpose(-2, -1)).mul(scale_factor) + attn_mask)
        .softmax(dim=-1)
        .matmul(v)
    )


def _sfdp_replacement_31(query, key, value, attn_mask, scale_factor):
    counters["inductor"]["fuse_attention"] += 1
    return _scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=attn_mask.to(dtype=query.dtype),
        dropout_p=0.0,
        is_causal=False,
        scale=scale_factor,
    )


def _sfdp_pattern_32(query, key, value, attn_bias, attn_mask, sinks, scale_factor):
    # attention with one sink logit per query: the sink joins the softmax as
    # an extra column and is sliced off before the matmul with value
    attn_weight = torch.matmul(query, key.transpose(-2, -1)).mul(scale_factor)
    attn_weight = attn_weight + attn_bias
    attn_weight = attn_weight + attn_mask
    attn_weight = torch.cat([attn_weight, sinks], dim=-1).float()
    attn_weight = attn_weight.softmax(dim=-1)[..., :-1].to(query.dtype)
    return attn_weight.matmul(value)


def _sfdp_replacement_32(query, key, value, attn_bias, attn_mask, sinks, scale_factor):
    # The sink becomes an extra key with zero K/V whose mask column holds the
    # sink logit. The appended keys round the key length up to a multiple of 8,
    # so with static shapes the mem-efficient kernel needs no extra mask padding.
    # Padding in place, instead of building n_pad-wide blocks and concatenating
    # them, keeps a dynamic key length from guarding on kv_len % 8.
    counters["inductor"]["fuse_attention"] += 1
    kv_len = key.size(-2)
    n_pad = 8 - kv_len % 8
    mask = attn_bias.to(dtype=query.dtype) + attn_mask.to(dtype=query.dtype)
    mask = mask.expand(*sinks.shape[:-1], kv_len)
    mask = torch.nn.functional.pad(mask, (0, n_pad), value=float("-inf"))
    is_sink = torch.arange(kv_len + n_pad, device=query.device) == kv_len
    mask = torch.where(is_sink, sinks.to(dtype=query.dtype), mask)
    return _scaled_dot_product_attention(
        query,
        torch.nn.functional.pad(key, (0, 0, 0, n_pad)),
        torch.nn.functional.pad(value, (0, 0, 0, n_pad)),
        attn_mask=mask,
        dropout_p=0.0,
        is_causal=False,
        scale=scale_factor,
    )


@functools.lru_cache(None)
def _warn_tf32_disabled() -> None:
    perf_hint_log.info(
        "TensorFloat32 tensor cores for float32 matrix multiplication available but not enabled. "
        "Skipping pattern matching to fused flash-attention. "
        "Consider setting `torch.set_float32_matmul_precision('high')` for better performance."
    )


def _scale_value(scale):
    return scale.meta.get("val") if isinstance(scale, torch.fx.Node) else scale


def _is_supported_scale(scale) -> bool:
    # The matcher may bind the scale to a graph node, whose value lives in
    # meta["val"]; a node carrying no "val" leaves the scale unknown, so we
    # conservatively skip the fusion. The fused kernel takes a scalar scale, so
    # a tensor scale is rejected here. SymFloat scales are tensorified into 0-d
    # tensors before the joint graph passes run, so they arrive as tensors too;
    # an untensorified one would land in the same conservative skip.
    # TODO: the scalar behind a tensorified SymFloat scale (e.g. head_dim**0.5
    # under dynamic shapes) could be recovered from the aten.scalar_tensor node
    # to keep the fusion - tracked in #194444.
    return isinstance(_scale_value(scale), (float, int, torch.SymInt))


def _is_zero_scale(scale) -> bool:
    # Gated for the replacements that invert the scale into SDPA's scale
    # argument: computing 1.0 / scale in Python raises on a concrete zero.
    # Patterns 2, 4, 28 multiply and 29/30 square the scale, so they are not
    # gated. A SymInt scale skips == 0 (that would install a guard) in favor
    # of its best-effort hint, so an unbacked, hint-less scale falls through
    # as not zero; and because patterns 3/12 name their scale kwarg
    # inv_scale_factor instead of inv_scale, the div-node operand check in
    # _sfdp_extra_check is their only guard.
    scale = _scale_value(scale)
    if isinstance(scale, torch.SymInt):
        hint = scale.node.hint
        return isinstance(hint, (int, float)) and hint == 0
    return isinstance(scale, (float, int)) and scale == 0


def _sfdp_params_check(match, *, reject_zero_scale=False):
    if not all(k in match.kwargs for k in ("query", "key", "value")):
        raise AssertionError("expected query, key, value in match.kwargs")
    inv_scale = match.kwargs.get("inv_scale")
    if inv_scale is not None and not _is_supported_scale(inv_scale):
        return False
    if reject_zero_scale and _is_zero_scale(inv_scale):
        return False
    query = match.kwargs["query"].meta["val"]
    key = match.kwargs["key"].meta["val"]
    value = match.kwargs["value"].meta["val"]
    if not (query.dtype == key.dtype == value.dtype) or not (
        query.device == key.device == value.device
    ):
        return False
    # fused kernels use tf32
    iface = _attention_iface(query.device.type)
    if not iface.is_fp32_attention_fusion_safe(query.dtype):
        if iface.should_warn_tf32_disabled():
            _warn_tf32_disabled()
        return False

    add_mask_node = filter_nodes(match.nodes, aten.add.Tensor)
    # Has attn_mask add.
    if len(add_mask_node) > 0:
        return _is_supported_attn_mask(add_mask_node[0].args[1], query)
    return True


def _is_supported_attn_mask(attn_mask_node, query):
    # attn_mask_node may be a float/int number.
    if not hasattr(attn_mask_node, "meta"):
        return False
    attn_mask = attn_mask_node.meta["val"]
    # Make sure attn_mask.dtype == query.dtype or attn_mask.dtype == torch.bool
    # attn_mask.dtype == torch.float for models like albert.
    return (
        isinstance(attn_mask, torch.Tensor)
        and (
            attn_mask.dtype == query.dtype
            or attn_mask.dtype == torch.bool
            or attn_mask.dtype == torch.float
        )
        and query.device == attn_mask.device
        # When we tensorify floats we end up turning floats
        # into 0d scalar tensors. It doesn't make any sense
        # to have a 0d scalar tensor attention mask so
        # conveniently we can insert this check to get
        # tests that erroneously passing in a float
        # attention mask to fail as expected.
        and attn_mask.dim() != 0
    )


def _sfdp_extra_check(
    scale_factor_op=None,
    fp32_upcast_softmax=False,
    math_path_only=False,
    *,
    reject_zero_scale=False,
):
    def fn(match):
        if math_path_only and "query" in match.kwargs:
            query = match.kwargs["query"].meta["val"]
            iface = _attention_iface(query.device.type)
            if iface.keep_attention_on_math_path():
                return False
        if fp32_upcast_softmax and "query" in match.kwargs:
            query = match.kwargs["query"].meta["val"]
            iface = _attention_iface(query.device.type)
            if not iface.is_fp32_softmax_attention_fusion_safe():
                return False
        if scale_factor_op is not None:
            scale_factor_node = filter_nodes(match.nodes, scale_factor_op)[0]
            # Note: args[1] of the scale_factor_node is always the scale_factor for the current patterns.
            if not _is_supported_scale(scale_factor_node.args[1]):
                return False
            if reject_zero_scale and _is_zero_scale(scale_factor_node.args[1]):
                return False
        return _sfdp_params_check(match, reject_zero_scale=reject_zero_scale)

    return fn


def _sfdp_sink_check(match):
    if not _sfdp_extra_check(aten.mul.Tensor)(match):
        return False
    # _sfdp_params_check only validates the first add's operand, attn_bias
    query = match.kwargs["query"].meta["val"]
    if not _is_supported_attn_mask(match.kwargs["attn_mask"], query):
        return False
    # the serialized pattern leaves the sink's shape Ignored(), and the
    # replacement handles a single sink column only
    sinks = match.kwargs["sinks"].meta["val"]
    key = match.kwargs["key"].meta["val"]
    value = match.kwargs["value"].meta["val"]
    # rules out a bias or mask that broadcasts the key length out to a wider score
    return sinks.size(-1) == 1 and key.size(-2) == value.size(-2)


def partialize_and_update_signature(func, **kwargs):
    """
    Equivalent to functools.partial but also updates the signature on returned function
    """
    original_sig = inspect.signature(func)
    parameters = original_sig.parameters

    new_parameters = {
        key: value for key, value in parameters.items() if key not in kwargs
    }
    new_sig = inspect.Signature(parameters=list(new_parameters.values()))

    partial_func = functools.partial(func, **kwargs)

    def wrapper(*args, **kwargs):
        return partial_func(*args, **kwargs)

    wrapper.__signature__ = new_sig  # type: ignore[attr-defined]
    wrapper.__name__ = func.__name__

    return wrapper


def _get_sfdp_patterns(device: str):
    from .joint_graph import patterns

    # sizes/values don't actually matter for initial trace
    # once we get a possible match we re-trace with the actual values and verify the match still holds
    g_inp = functools.partial(
        torch.empty, (2, 4, 8, 16), device=device, requires_grad=True
    )
    # non-contiguous input to cover more patterns.
    gn_inp = functools.partial(
        torch.empty_strided,
        (2, 6, 16, 8),
        (2304, 128, 1, 16),
        device=device,
        requires_grad=True,
    )
    # attn_mask
    b_inp = functools.partial(torch.empty, (1, 1, 8, 8), device=device)
    m_inp = functools.partial(torch.empty, (2, 1, 1, 4), device=device)
    # need 2d attn_mask to generate patterns with view op
    m_inp_2d = functools.partial(torch.empty, (2, 4), device=device)
    # inv_scale
    c_inp = functools.partial(torch.tensor, 2.0, device=device)
    # workaround https://github.com/pytorch/pytorch/issues/97894
    # 0.113377 is a "magic" value that lets us recover the lost input arg relationship
    d = {"dropout_p": 0.113377}
    s = {"inv_scale": 0.66666}
    sd = {"inv_scale": 0.66666, "dropout_p": 0.113377}

    # we could also generate all these patterns in 3d.. TODO
    g_3d_inp = functools.partial(
        torch.empty, (1024, 128, 128), device=device, requires_grad=True
    )

    # reshape in matmul decomposition generates a clone when batch_size>1 due to the memory layout change.
    # however when batch_size=1, reshape does not change the memory layout, so clone would not be generated.
    # here we need to trace with input of batch_size=1 to generate a pattern graph without clone.
    g_bs1_inp = functools.partial(
        torch.empty, (1, 4, 8, 16), device=device, requires_grad=True
    )
    m_bs1_inp = functools.partial(torch.empty, (1, 1, 1, 4), device=device)

    # For patterns with permute([0,2,1,3]) inside (e.g. BERT-like models),
    # input is [B, S, H, D] and after permute becomes [B, H, S, D].
    # S must match the mask dimension (8) so Q@K^T shape [B, H, S, S] matches b().
    # gp = "generic with permute"; gp_bs1 is the batch_size=1 variant (no clone).
    gp_inp = functools.partial(
        torch.empty, (2, 8, 4, 16), device=device, requires_grad=True
    )
    gp_bs1_inp = functools.partial(
        torch.empty, (1, 8, 4, 16), device=device, requires_grad=True
    )

    # softmax will generate a dtype conversion on inputs if they are in half,
    # but will not in float, so we generate a pattern for both
    for dtype in [torch.float, torch.half]:
        g = functools.partial(g_inp, dtype=dtype)
        gn = functools.partial(gn_inp, dtype=dtype)
        b = functools.partial(b_inp, dtype=dtype)
        b_float = functools.partial(b_inp, dtype=torch.float)
        b_bool = functools.partial(b_inp, dtype=torch.bool)
        m = functools.partial(m_inp, dtype=dtype)
        m_float = functools.partial(m_inp, dtype=torch.float)
        m_bool = functools.partial(m_inp, dtype=torch.bool)
        m_2d = functools.partial(m_inp_2d, dtype=dtype)
        c = functools.partial(c_inp, dtype=dtype)
        g_3d = functools.partial(g_3d_inp, dtype=dtype)
        g_bs1 = functools.partial(g_bs1_inp, dtype=dtype)
        gp = functools.partial(gp_inp, dtype=dtype)
        gp_bs1 = functools.partial(gp_bs1_inp, dtype=dtype)
        m_bs1 = functools.partial(m_bs1_inp, dtype=dtype)
        m_bs1_float = functools.partial(m_bs1_inp, dtype=torch.float)
        m_bs1_bool = functools.partial(m_bs1_inp, dtype=torch.bool)
        # attention sinks (one logit per batch, head and query) and a full-shape
        # position bias, as in models that compute both from the hidden states
        sink = functools.partial(torch.empty, (2, 4, 8, 1), device=device, dtype=dtype)
        pb = functools.partial(torch.empty, (2, 4, 8, 8), device=device, dtype=dtype)

        candidates = [
            (
                _sfdp_pattern_1,
                _sfdp_replacement_1,
                [g(), g(), g(), c()],
                {},
                _sfdp_extra_check(aten.div.Tensor, reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_2,
                _sfdp_replacement_2,
                [g(), g(), g(), c()],
                {},
                _sfdp_extra_check(aten.mul.Tensor),
            ),
            (
                _sfdp_pattern_3,
                _sfdp_replacement_3,
                [g(), g(), g(), c()],
                d,
                _sfdp_extra_check(aten.div.Tensor, reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_4,
                _sfdp_replacement_4,
                [g(), g(), g(), c()],
                d,
                _sfdp_extra_check(aten.mul.Tensor),
            ),
            (
                _sfdp_pattern_5,
                _sfdp_replacement_5,
                [g(), g(), g(), b()],
                s,
                _sfdp_extra_check(reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_6,
                _sfdp_replacement_6,
                [g(), g(), g(), b()],
                sd,
                _sfdp_extra_check(reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_7,
                _sfdp_replacement_7,
                [g(), g(), g()],
                sd,
                _sfdp_extra_check(reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_8,
                _sfdp_replacement_8,
                [g(), g(), g()],
                s,
                _sfdp_extra_check(reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_9,
                _sfdp_replacement_9,
                [g(), g(), g()],
                sd,
                _sfdp_extra_check(reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_10,
                _sfdp_replacement_10,
                [g(), g(), g()],
                s,
                _sfdp_extra_check(reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_11,
                _sfdp_replacement_11,
                [g(), g(), g(), c()],
                {},
                _sfdp_extra_check(aten.div.Tensor, reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_12,
                _sfdp_replacement_12,
                [g(), g(), g(), c()],
                d,
                _sfdp_extra_check(aten.div.Tensor, reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_13,
                _sfdp_replacement_13,
                [g_3d(), g_3d(), g_3d()],
                d,
                _sfdp_params_check,
            ),
            (
                _sfdp_pattern_14,
                _sfdp_replacement_14,
                [g(), g(), g(), m(), c()],
                {},
                _sfdp_extra_check(aten.div.Tensor, reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_15,
                _sfdp_replacement_15,
                [g(), g(), g(), m_2d(), c()],
                {},
                _sfdp_extra_check(aten.div.Tensor, reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_15_unsqueeze,
                _sfdp_replacement_15,
                [g(), g(), g(), m_2d(), c()],
                {},
                _sfdp_extra_check(aten.div.Tensor, reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_15_broadcast,
                _sfdp_replacement_15,
                [g(), g(), g(), m_2d(), c()],
                {},
                _sfdp_extra_check(aten.div.Tensor, reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_15_logical_not,
                _sfdp_replacement_15,
                [g(), g(), g(), m_2d(), c()],
                {},
                _sfdp_extra_check(aten.div.Tensor, reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_15_unsqueeze_broadcast,
                _sfdp_replacement_15,
                [g(), g(), g(), m_2d(), c()],
                {},
                _sfdp_extra_check(aten.div.Tensor, reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_15_logical_not_unsqueeze,
                _sfdp_replacement_15,
                [g(), g(), g(), m_2d(), c()],
                {},
                _sfdp_extra_check(aten.div.Tensor, reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_15_logical_not_broadcast,
                _sfdp_replacement_15,
                [g(), g(), g(), m_2d(), c()],
                {},
                _sfdp_extra_check(aten.div.Tensor, reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_15_logical_not_unsqueeze_broadcast,
                _sfdp_replacement_15,
                [g(), g(), g(), m_2d(), c()],
                {},
                _sfdp_extra_check(aten.div.Tensor, reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_16,
                _sfdp_replacement_16,
                [g(), g(), g(), m(), c()],
                d,
                _sfdp_extra_check(aten.div.Tensor, reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_16,
                _sfdp_replacement_16,
                [g_bs1(), g_bs1(), g_bs1(), m_bs1(), c()],
                d,
                _sfdp_extra_check(aten.div.Tensor, reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_17,
                _sfdp_replacement_17,
                [g(), g(), g(), m_2d(), c()],
                d,
                _sfdp_extra_check(aten.div.Tensor, reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_18,
                _sfdp_replacement_18,
                [g(), g(), g(), m_bool()],
                sd,
                _sfdp_extra_check(reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_18,
                _sfdp_replacement_18,
                [g_bs1(), g_bs1(), g_bs1(), m_bs1_bool()],
                sd,
                _sfdp_extra_check(reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_19,
                _sfdp_replacement_19,
                [g(), g(), g(), b_bool(), b_float()],
                sd,
                _sfdp_extra_check(reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_20,
                _sfdp_replacement_20,
                [g(), g(), g(), m_2d()],
                sd,
                _sfdp_extra_check(reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_20_unsqueeze,
                _sfdp_replacement_20,
                [g(), g(), g(), m_2d()],
                sd,
                _sfdp_extra_check(reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_20_broadcast,
                _sfdp_replacement_20,
                [g(), g(), g(), m_2d()],
                sd,
                _sfdp_extra_check(reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_20_logical_not,
                _sfdp_replacement_20,
                [g(), g(), g(), m_2d()],
                sd,
                _sfdp_extra_check(reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_20_unsqueeze_broadcast,
                _sfdp_replacement_20,
                [g(), g(), g(), m_2d()],
                sd,
                _sfdp_extra_check(reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_20_logical_not_unsqueeze,
                _sfdp_replacement_20,
                [g(), g(), g(), m_2d()],
                sd,
                _sfdp_extra_check(reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_20_logical_not_broadcast,
                _sfdp_replacement_20,
                [g(), g(), g(), m_2d()],
                sd,
                _sfdp_extra_check(reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_20_logical_not_unsqueeze_broadcast,
                _sfdp_replacement_20,
                [g(), g(), g(), m_2d()],
                sd,
                _sfdp_extra_check(reject_zero_scale=True),
            ),
            (
                _sfdp_pattern_21,
                _sfdp_replacement_21,
                [g(), g(), g(), m_float()],
                {},
                _sfdp_params_check,
            ),
            (
                _sfdp_pattern_21,
                _sfdp_replacement_21,
                [g_bs1(), g_bs1(), g_bs1(), m_bs1_float()],
                {},
                _sfdp_params_check,
            ),
            (
                _sfdp_pattern_22,
                _sfdp_replacement_22,
                [g(), g(), g(), m_float()],
                {},
                _sfdp_params_check,
            ),
            (
                _sfdp_pattern_22,
                _sfdp_replacement_22,
                [g_bs1(), g_bs1(), g_bs1(), m_bs1_float()],
                {},
                _sfdp_params_check,
            ),
            (
                _sfdp_pattern_23,
                _sfdp_replacement_23,
                [g(), g(), g()],
                {},
                _sfdp_params_check,
            ),
            (
                _sfdp_pattern_23,
                _sfdp_replacement_23,
                [g_bs1(), g_bs1(), g_bs1()],
                {},
                _sfdp_params_check,
            ),
            (
                _sfdp_pattern_24,
                _sfdp_replacement_24,
                [g(), g(), g(), b_float()],
                {},
                _sfdp_extra_check,
            ),
            (
                _sfdp_pattern_25,
                _sfdp_replacement_25,
                [g(), g(), g(), m()],
                d,
                _sfdp_extra_check(fp32_upcast_softmax=True),
            ),
            (
                _sfdp_pattern_25,
                _sfdp_replacement_25,
                [g_bs1(), g_bs1(), g_bs1(), m_bs1()],
                d,
                _sfdp_extra_check(fp32_upcast_softmax=True),
            ),
            (
                _sfdp_pattern_26,
                _sfdp_replacement_26,
                [g(), g(), g(), m()],
                d,
                _sfdp_extra_check(fp32_upcast_softmax=True),
            ),
            (
                _sfdp_pattern_26,
                _sfdp_replacement_26,
                [g_bs1(), g_bs1(), g_bs1(), m_bs1()],
                d,
                _sfdp_extra_check(fp32_upcast_softmax=True),
            ),
            (
                _sfdp_pattern_27,
                _sfdp_replacement_27,
                [g(), g(), g()],
                d,
                _sfdp_extra_check(fp32_upcast_softmax=True),
            ),
            (
                _sfdp_pattern_27,
                _sfdp_replacement_27,
                [g_bs1(), g_bs1(), g_bs1()],
                d,
                _sfdp_extra_check(fp32_upcast_softmax=True),
            ),
            (
                _sfdp_pattern_28,
                _sfdp_replacement_28,
                [gn(), gn(), gn(), c()],
                d,
                _sfdp_extra_check(aten.mul.Tensor),
            ),
            (
                _sfdp_pattern_29,
                _sfdp_replacement_29,
                [gp(), gp(), gp(), b()],
                s,
                _sfdp_extra_check(aten.mul.Scalar),
            ),
            (
                _sfdp_pattern_29,
                _sfdp_replacement_29,
                [gp_bs1(), gp_bs1(), gp_bs1(), b()],
                s,
                _sfdp_extra_check(aten.mul.Scalar),
            ),
            (
                _sfdp_pattern_30,
                _sfdp_replacement_30,
                [gp(), gp(), gp()],
                s,
                _sfdp_extra_check(aten.mul.Scalar),
            ),
            (
                _sfdp_pattern_30,
                _sfdp_replacement_30,
                [gp_bs1(), gp_bs1(), gp_bs1()],
                s,
                _sfdp_extra_check(aten.mul.Scalar),
            ),
            (
                _sfdp_pattern_31,
                _sfdp_replacement_31,
                [g(), g(), g(), m(), c()],
                {},
                _sfdp_extra_check(aten.mul.Tensor),
            ),
            (
                _sfdp_pattern_31,
                _sfdp_replacement_31,
                [g_bs1(), g_bs1(), g_bs1(), m_bs1(), c()],
                {},
                _sfdp_extra_check(aten.mul.Tensor),
            ),
            # no permute in this pattern, so batch_size=1 traces the same graph
            (
                _sfdp_pattern_32,
                _sfdp_replacement_32,
                [g(), g(), g(), pb(), b(), sink(), c()],
                {},
                _sfdp_sink_check,
            ),
        ]
        mask_fp32_patterns = ["pattern_16"]
        if dtype == torch.half:
            # Add inputs of bf16 q/k/v and fp32 mask, for models like albert.
            candidates.append(
                (
                    _sfdp_pattern_16,
                    _sfdp_replacement_16,
                    [g(), g(), g(), m_float(), c()],
                    d,
                    _sfdp_extra_check(
                        aten.div.Tensor, math_path_only=True, reject_zero_scale=True
                    ),
                )
            )
            candidates.append(
                (
                    _sfdp_pattern_16,
                    _sfdp_replacement_16,
                    [g_bs1(), g_bs1(), g_bs1(), m_bs1_float(), c()],
                    d,
                    _sfdp_extra_check(
                        aten.div.Tensor, math_path_only=True, reject_zero_scale=True
                    ),
                )
            )

        for pattern, replacement, args, workaround, extra_check in candidates:
            # XXX: when adding a new pattern, re-run `gen_attention_patterns` so the pattern
            # gets serialized to a python file and does not require tracing at runtime.
            if not isinstance(workaround, dict):
                raise AssertionError(
                    f"expected workaround to be a dict, got {type(workaround)}"
                )
            name = pattern.__name__
            pattern_name = name

            if dtype != torch.float:
                name += "_half"
                if (
                    any(p in name for p in mask_fp32_patterns)
                    and args[3].dtype == torch.float32
                ):
                    name += "_mask_fp32"
            if args[0].size(0) == 1:
                name += "_bs1"

            if pattern_name not in _INFERENCE_ONLY_SFDP_PATTERNS:
                training_name = name + "_training"
                yield (
                    training_name,
                    {
                        "search_fn": pattern,
                        "replace_fn": replacement,
                        "example_inputs": args,
                        "trace_fn": joint_fwd_bwd,
                        "pass_dicts": patterns,
                        "extra_check": extra_check,
                        "scalar_workaround": workaround,
                        "skip_duplicates": True,
                    },
                )
            inference_workaround = {}
            if workaround:
                if len(workaround) > 2:
                    raise AssertionError(
                        f"expected len(workaround) <= 2, got {len(workaround)}"
                    )
                if "inv_scale" in workaround:
                    inference_workaround["inv_scale"] = workaround["inv_scale"]
                if "dropout_p" in workaround:
                    # functools.partial insufficient because we look at signature downstream
                    pattern = partialize_and_update_signature(pattern, dropout_p=0.0)
                    replacement = partialize_and_update_signature(
                        replacement, dropout_p=0.0
                    )

            inference_name = name + "_inference"
            yield (
                inference_name,
                {
                    "search_fn": pattern,
                    "replace_fn": replacement,
                    "example_inputs": args,
                    "trace_fn": fwd_only,
                    "pass_dicts": patterns,
                    "extra_check": extra_check,
                    "scalar_workaround": inference_workaround,
                    # with dropout turned into clone, we end up with a number of
                    # semantically identical graphs
                    "skip_duplicates": True,
                },
            )


@functools.cache
def _sfdp_init(device: str):
    for key, register_replacement_kwargs in _get_sfdp_patterns(device):
        gen_register_replacement(key, **register_replacement_kwargs)
