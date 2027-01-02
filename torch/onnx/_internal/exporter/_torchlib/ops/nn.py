"""torch.ops.aten operators under the `core` module."""
# mypy: disable-error-code="misc,arg-type,type-arg,valid-type,assignment,return-value,type-var,operator,no-untyped-def,index"
# pyrefly: ignore-errors
# ruff: noqa: TC001

from __future__ import annotations

from typing import Sequence, TYPE_CHECKING  # noqa: UP035

from onnxscript.onnx_opset import (  # type: ignore[attr-defined]
    opset18 as op18,
    opset20 as op20,
    opset21 as op21,
    opset23 as op23,
)

import torch
from torch.onnx._internal._lazy_import import onnx_ir as ir
from torch.onnx._internal.exporter._torchlib._tensor_typing import (
    TFloat,
    TReal,
    TTensor,
)
from torch.onnx._internal.exporter._torchlib._torchlib_registry import onnx_impl


if TYPE_CHECKING:
    from onnxscript.values import Opset

aten = torch.ops.aten

_IR_TO_TORCH_FLOAT_DTYPE = {
    ir.DataType.FLOAT16: torch.float16,
    ir.DataType.BFLOAT16: torch.bfloat16,
    ir.DataType.FLOAT: torch.float32,
    ir.DataType.DOUBLE: torch.float64,
}
_TORCH_TO_IR_FLOAT_DTYPE = {v: k for k, v in _IR_TO_TORCH_FLOAT_DTYPE.items()}


def _promote_ir_float_dtype(*dtypes: ir.DataType | None) -> ir.DataType | None:
    promoted: torch.dtype | None = None
    for dtype in dtypes:
        if dtype is None or dtype not in _IR_TO_TORCH_FLOAT_DTYPE:
            continue
        torch_dtype = _IR_TO_TORCH_FLOAT_DTYPE[dtype]
        promoted = (
            torch_dtype
            if promoted is None
            else torch.promote_types(promoted, torch_dtype)
        )
    return _TORCH_TO_IR_FLOAT_DTYPE[promoted] if promoted is not None else None


def _cross_entropy_loss_prob_target(
    self: TFloat,
    target: TTensor,
    weight: TTensor | None,
    reduction: int,
    label_smoothing: float,
) -> TTensor:
    rank = len(self.shape)
    class_dim = 0 if rank == 1 else 1
    self_dtype = self.dtype
    target_dtype = target.dtype
    weight_dtype = weight.dtype if weight is not None else None
    log_probs = op18.LogSoftmax(self, axis=class_dim)
    n_classes_i64 = op18.Gather(op18.Shape(self), op18.Constant(value_int=class_dim))

    if label_smoothing > 0.0:
        one_minus_eps = op18.CastLike(
            op18.Constant(
                value=ir.tensor(1.0 - label_smoothing, dtype=ir.DataType.DOUBLE)
            ),
            target,
        )
        eps_over_c = op18.CastLike(
            op18.Div(
                op18.Constant(
                    value=ir.tensor(float(label_smoothing), dtype=ir.DataType.DOUBLE)
                ),
                op18.Cast(n_classes_i64, to=ir.DataType.DOUBLE),
            ),
            target,
        )
        target = op18.Add(op18.Mul(target, one_minus_eps), eps_over_c)

    # Promote (log_probs * target) first, then promote the product with weight,
    # matching ATen's (input * target) * weight_ evaluation order.
    prod_dtype = _promote_ir_float_dtype(self_dtype, target_dtype)
    if prod_dtype is not None:
        if self_dtype != prod_dtype:
            log_probs = op18.Cast(log_probs, to=prod_dtype)
        if target_dtype != prod_dtype:
            target = op18.Cast(target, to=prod_dtype)

    prod = op18.Mul(log_probs, target)
    final_dtype = prod_dtype
    if weight is not None:
        final_dtype = _promote_ir_float_dtype(prod_dtype, weight_dtype)
        if final_dtype is not None:
            if prod_dtype != final_dtype:
                prod = op18.Cast(prod, to=final_dtype)
            if weight_dtype != final_dtype:
                weight = op18.Cast(weight, to=final_dtype)
        if rank > 1:
            unsqueeze_axes = [d for d in range(rank) if d != class_dim]
            weight = op18.Unsqueeze(weight, op18.Constant(value_ints=unsqueeze_axes))
        prod = op18.Mul(prod, weight)

    if reduction == 0:  # "none"
        return op18.Neg(
            op18.ReduceSum(prod, op18.Constant(value_ints=[class_dim]), keepdims=0)
        )

    total = op18.Neg(op18.ReduceSum(prod, keepdims=0))
    if reduction == 2:  # "sum"
        return total

    zero_i64 = op18.Constant(value_int=0)
    one_i64 = op18.Constant(value_int=1)
    safe_c = op18.Where(op18.Equal(n_classes_i64, zero_i64), one_i64, n_classes_i64)
    batch_elems = op18.Div(op18.Size(self), safe_c)
    if final_dtype in (ir.DataType.FLOAT16, ir.DataType.BFLOAT16):
        return op18.CastLike(
            op18.Div(
                op18.Cast(total, to=ir.DataType.FLOAT),
                op18.Cast(batch_elems, to=ir.DataType.FLOAT),
            ),
            total,
        )
    denom = op18.CastLike(batch_elems, total)
    return op18.Div(total, denom)


def _div_by_int64_count(
    numerator: TFloat, count_i64: TTensor, out_dtype: ir.DataType | None
) -> TFloat:
    """Divide by an INT64 count without overflowing float16/bfloat16 denominators."""
    if out_dtype in (ir.DataType.FLOAT16, ir.DataType.BFLOAT16):
        return op18.CastLike(
            op18.Div(
                op18.Cast(numerator, to=ir.DataType.FLOAT),
                op18.Cast(count_i64, to=ir.DataType.FLOAT),
            ),
            numerator,
        )
    return op18.Div(numerator, op18.CastLike(count_i64, numerator))


@onnx_impl(aten.cross_entropy_loss.default, trace_only=True, opset_introduced=18)
def aten_cross_entropy_loss(
    self: TFloat,
    target: TTensor,
    weight: TTensor | None = None,
    reduction: int = 1,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
) -> TTensor:
    """cross_entropy_loss(Tensor self, Tensor target, Tensor? weight=None, int reduction=Mean, SymInt ignore_index=-100, float label_smoothing=0.0) -> Tensor"""
    if target.dtype in _IR_TO_TORCH_FLOAT_DTYPE:
        return _cross_entropy_loss_prob_target(
            self, target, weight, reduction, label_smoothing
        )

    self_dtype = self.dtype
    target_dtype = target.dtype
    target_rank = len(target.shape) if target.shape is not None else None
    if target_dtype not in (ir.DataType.INT32, ir.DataType.INT64):
        target = op18.Cast(target, to=ir.DataType.INT64)
        target_dtype = ir.DataType.INT64

    if reduction == 0:
        reduction_str = "none"
    elif reduction == 2:
        reduction_str = "sum"
    else:
        reduction_str = "mean"

    rank = len(self.shape)
    is_1d = rank == 1
    if is_1d:
        axis0 = op18.Constant(value_ints=[0])
        self = op18.Unsqueeze(self, axis0)
        if target_rank == 0:
            target = op18.Unsqueeze(target, axis0)
        rank = 2

    static_ignore_index = isinstance(ignore_index, int)
    use_smoothing = label_smoothing > 0.0

    if static_ignore_index and not use_smoothing:
        result, _ = op18.SoftmaxCrossEntropyLoss(
            self, target, weight, reduction=reduction_str, ignore_index=ignore_index
        )
        if is_1d and reduction == 0:
            result = op18.Squeeze(result, op18.Constant(value_ints=[0]))
        return result

    target_i64 = (
        target
        if target_dtype == ir.DataType.INT64
        else op18.Cast(target, to=ir.DataType.INT64)
    )
    ignore_idx_i64 = (
        op18.Constant(value_int=ignore_index)
        if static_ignore_index
        else op18.Cast(ignore_index, to=ir.DataType.INT64)
    )
    ignore_mask = op18.Equal(target_i64, ignore_idx_i64)
    zero_f = op18.CastLike(op18.Constant(value_float=0.0), self)
    zero_i = op18.CastLike(op18.Constant(value_int=0), target)
    safe_target = op18.Where(ignore_mask, zero_i, target)

    # Pad weight with a trailing zero so Gather stays valid even when C == 0
    # and all targets are ignored (safe_target == 0).
    tgt_weights: TTensor | None = None
    valid_weights: TTensor | None = None
    weight_denom: TTensor | None = None
    valid_count_i64: TTensor | None = None
    if weight is not None and (not static_ignore_index or reduction == 1):
        padded_weight = op18.Concat(
            weight, op18.Unsqueeze(zero_f, op18.Constant(value_ints=[0])), axis=0
        )
        tgt_weights = op18.Gather(padded_weight, safe_target, axis=0)
        valid_weights = op18.Where(ignore_mask, zero_f, tgt_weights)
        if reduction == 1:
            weight_denom = op18.ReduceSum(valid_weights, keepdims=0)
    elif reduction == 1:
        valid_mask = op18.Not(ignore_mask)
        valid_count_i64 = op18.ReduceSum(
            op18.Cast(valid_mask, to=ir.DataType.INT64), keepdims=0
        )

    if static_ignore_index:
        nll_loss, log_prob = op18.SoftmaxCrossEntropyLoss(
            self, target, weight, reduction=reduction_str, ignore_index=ignore_index
        )
    else:
        log_prob = op18.LogSoftmax(self, axis=1)
        gathered = op18.Squeeze(
            op18.GatherElements(
                log_prob,
                op18.Unsqueeze(safe_target, op18.Constant(value_ints=[1])),
                axis=1,
            ),
            op18.Constant(value_ints=[1]),
        )
        nll_per_elem = op18.Neg(gathered)
        if tgt_weights is not None:
            nll_per_elem = op18.Mul(nll_per_elem, tgt_weights)
        nll_per_elem = op18.Where(ignore_mask, zero_f, nll_per_elem)
        if reduction == 1:  # "mean"
            nll_sum = op18.ReduceSum(nll_per_elem, keepdims=0)
            if weight_denom is not None:
                nll_loss = op18.Div(nll_sum, weight_denom)
            else:
                nll_loss = _div_by_int64_count(nll_sum, valid_count_i64, self_dtype)
        elif reduction == 2:  # "sum"
            nll_loss = op18.ReduceSum(nll_per_elem, keepdims=0)
        else:
            nll_loss = nll_per_elem

        if not use_smoothing:
            if is_1d and reduction == 0:
                nll_loss = op18.Squeeze(nll_loss, op18.Constant(value_ints=[0]))
            return nll_loss

    if weight is not None:
        unsqueeze_axes = [d for d in range(rank) if d != 1]
        weight_bcast = op18.Unsqueeze(weight, op18.Constant(value_ints=unsqueeze_axes))
        weighted_log_prob = op18.Mul(log_prob, weight_bcast)
        smooth_loss = op18.Neg(
            op18.ReduceSum(weighted_log_prob, op18.Constant(value_ints=[1]), keepdims=0)
        )
    else:
        smooth_loss = op18.Neg(
            op18.ReduceSum(log_prob, op18.Constant(value_ints=[1]), keepdims=0)
        )

    smooth_loss = op18.Where(ignore_mask, zero_f, smooth_loss)

    if reduction == 1:  # "mean"
        smooth_sum = op18.ReduceSum(smooth_loss, keepdims=0)
        if weight_denom is not None:
            smooth_loss = op18.Div(smooth_sum, weight_denom)
        else:
            smooth_loss = _div_by_int64_count(smooth_sum, valid_count_i64, self_dtype)
    elif reduction == 2:  # "sum"
        smooth_loss = op18.ReduceSum(smooth_loss, keepdims=0)

    n_classes_i64 = op18.Gather(op18.Shape(self), op18.Constant(value_int=1))
    one_minus_eps = op18.CastLike(
        op18.Constant(value=ir.tensor(1.0 - label_smoothing, dtype=ir.DataType.DOUBLE)),
        self,
    )
    eps_over_c = op18.CastLike(
        op18.Div(
            op18.Constant(
                value=ir.tensor(float(label_smoothing), dtype=ir.DataType.DOUBLE)
            ),
            op18.Cast(n_classes_i64, to=ir.DataType.DOUBLE),
        ),
        self,
    )
    result = op18.Add(
        op18.Mul(one_minus_eps, nll_loss),
        op18.Mul(smooth_loss, eps_over_c),
    )
    if is_1d and reduction == 0:
        result = op18.Squeeze(result, op18.Constant(value_ints=[0]))
    return result


@onnx_impl(aten.gelu.default, trace_only=True, opset_introduced=20)
def aten_gelu_opset20(
    self: TReal,
    approximate: str = "none",
) -> TReal:
    """gelu(Tensor self, *, str approximate="none") -> Tensor"""
    return op20.Gelu(self, approximate=approximate)


@onnx_impl(aten.group_norm.default, trace_only=True, opset_introduced=21)
def aten_group_norm(
    input: TFloat,
    num_groups: int,
    weight: TFloat | None = None,
    bias: TFloat | None = None,
    eps: float = 1e-05,
    cudnn_enabled: bool = True,
) -> TFloat:
    """group_norm(Tensor input, int num_groups, Tensor? weight=None, Tensor? bias=None, float eps=1e-05, bool cudnn_enabled=True) -> Tensor"""

    c = op21.Shape(input, start=1, end=2)
    if weight is None:
        weight = op21.ConstantOfShape(c, value=ir.tensor([1.0], dtype=input.dtype))
    if bias is None:
        bias = op21.ConstantOfShape(c, value=ir.tensor([0.0], dtype=input.dtype))
    return op21.GroupNormalization(
        input, weight, bias, epsilon=eps, num_groups=num_groups
    )


@onnx_impl(aten.rms_norm.default, trace_only=True, opset_introduced=23)
def aten_rms_norm(
    input: TFloat,
    normalized_shape: Sequence[int],
    weight: TFloat | None = None,
    eps: float | None = None,
) -> TFloat:
    """rms_norm(Tensor input, SymInt[] normalized_shape, Tensor? weight=None, float? eps=None) -> Tensor"""

    # Default eps value if not provided
    if eps is None:
        eps = torch.finfo(torch.float).eps  # Observed from decomp

    # Calculate axis: the first normalization dimension
    # For normalized_shape with D dimensions, normalize over last D dimensions
    # Since ONNX RMSNormalization supports negative axis values, we use -len(normalized_shape)
    # which correctly maps to the first axis of the normalized dimensions
    normalized_dims = len(normalized_shape)
    axis = -normalized_dims

    # Create weight tensor if not provided
    if weight is None:
        weight = op23.ConstantOfShape(
            op23.Shape(input), value=ir.tensor([1], dtype=input.dtype)
        )

    return op23.RMSNormalization(input, weight, axis=axis, epsilon=eps)


@onnx_impl(
    aten.scaled_dot_product_attention.default, trace_only=True, opset_introduced=23
)
def aten_scaled_dot_product_attention_23(
    query: TFloat,
    key: TFloat,
    value: TFloat,
    attn_mask: TFloat | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> TFloat:
    """scaled_dot_product_attention(Tensor query, Tensor key, Tensor value, Tensor? attn_mask=None, float dropout_p=0.0, bool is_causal=False, *, float? scale=None, bool enable_gqa=False) -> Tensor

    Reference:
        1. https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
        2. https://onnx.ai/onnx/operators/onnx__Attention.html

    Attempts to convert SDPA to Attention onnx op and fallbacks to an onnx graph equivalent to the following PyTorch code::
        scale_factor = 1 / math.sqrt(Q.size(-1)) if scale is None else scale
        attn_mask = (
            torch.ones(L, S, dtype=torch.bool).tril(diagonal=0)
            if is_causal
            else attn_mask
        )
        attn_mask = (
            attn_mask.masked_fill(not attn_mask, -float("inf"))
            if attn_mask.dtype == torch.bool
            else attn_mask
        )
        attn_weight = torch.softmax(
            (Q @ K.transpose(-2, -1) * scale_factor) + attn_mask, dim=-1
        )
        attn_weight = torch.dropout(attn_weight, dropout_p)
        return attn_weight @ V

    where Q, K, V are the query, key, and value tensors, respectively.
    L is the target sequence length, S is the source sequence length, and E is the embedding size.
    """
    if is_causal and attn_mask is not None:
        raise AssertionError("is_causal and attn_mask cannot be set at the same time")
    if not (len(query.shape) == 4 and len(key.shape) == 4 and len(value.shape) == 4):
        raise AssertionError("only 4D query, key, and value are supported")

    # Attention onnx op can only handle non-training scenarios where dropout is disabled.
    if dropout_p == 0:
        if enable_gqa:
            if not (
                query.shape[1] > key.shape[1] == value.shape[1]
                and query.shape[1] % key.shape[1] == 0
            ):
                raise AssertionError(
                    "SDPA (GQA or MQA) requires q_num_heads > kv_num_heads & "
                    "q_num_heads % kv_num_heads == 0"
                )
        else:
            if not (query.shape[1] == key.shape[1] == value.shape[1]):
                raise AssertionError("SDPA (MHA) requires q_num_heads = kv_num_heads")

        # NOTE: num_heads attributes (q_num_heads/kv_num_heads) should not be specified for 4D.
        # They are not populated with 4D inputs because this information directly comes from input shapes:
        # `q_num_heads=query.shape[1]` and `kv_num_heads=key.shape[1]`.
        # This dimension is usually static but it could not be dynamic if also given as an attribute.
        # num_heads attributes are needed for 3D attention inputs:
        # (shape: [B, S, N*H]), 4D shape is ([B, N, S, H]).

        Y, _, _, _ = op23.Attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            scale=scale,
            is_causal=is_causal,
        )
        return Y

    if scale is None:
        scale = _attention_scale(query, op23)
    scale = op23.CastLike(scale, query)

    if is_causal:
        attn_mask = _causal_attention_mask(query, key, op23)

    if enable_gqa:
        key, value = _attention_repeat_kv_for_group_query(query, key, value, op23)

    if attn_mask is None:
        return _aten_scaled_dot_product_attention_no_mask_onnx(
            query, key, value, scale, dropout_p, op23
        )

    return _aten_scaled_dot_product_attention_float_mask_onnx(
        query, key, value, attn_mask, scale, dropout_p, op23
    )


def _attention_repeat_kv_for_group_query(
    query: TFloat, key: TFloat, value: TFloat, op: Opset
) -> tuple[TFloat, TFloat]:
    """Expand key and value for group query attention.

    repeat_interleave is applied on key and value to match the number of heads in query.

    Args:
        query: Tensor of shape [B, q_num_heads, q_S, E]
        key: Tensor of shape [B, k_num_heads, kv_S, E]
        value: Tensor of shape [B, v_num_heads, kv_S, E]

    Returns:
        Tuple of (expanded_key, expanded_value) where:
            - expanded_key: Tensor of shape [B, q_num_heads, kv_S, E]
            - expanded_value: Tensor of shape [B, q_num_heads, kv_S, E]
    """

    if not (
        query.shape[1] > key.shape[1] == value.shape[1]
        and query.shape[1] % key.shape[1] == 0
    ):
        raise AssertionError(
            "SDPA (GQA or MQA) requires q_num_heads > kv_num_heads & "
            "q_num_heads % kv_num_heads == 0"
        )

    # NOTE: QKV are expected to be 4D tensors

    batch_size = op.Shape(query, start=0, end=1)  # [B]
    q_num_heads = op.Shape(query, start=1, end=2)  # [Hq]
    kv_num_heads = op.Shape(key, start=1, end=2)  # [Hk]
    qk_head_size = op.Shape(key, start=3, end=4)  # [Dk]
    v_head_size = op.Shape(value, start=3, end=4)  # [Dv]
    new_kv_seq_len = op.Shape(key, start=2, end=3)  # [T]

    interleave_dim = op.Div(q_num_heads, kv_num_heads)  # Hq / Hk
    two = op.Constant(value_int=2)
    k_unsqueezed = op.Unsqueeze(key, two)  # [B, Hk, 1, T, Dk]
    v_unsqueezed = op.Unsqueeze(value, two)  # [B, Hv, 1, T, Dv]

    k_expand_shape = op.Concat(
        batch_size, kv_num_heads, interleave_dim, new_kv_seq_len, qk_head_size, axis=0
    )
    k_expand = op.Expand(k_unsqueezed, k_expand_shape)
    v_expand_shape = op.Concat(
        batch_size, kv_num_heads, interleave_dim, new_kv_seq_len, v_head_size, axis=0
    )
    v_expand = op.Expand(v_unsqueezed, v_expand_shape)

    k_attention_shape = op.Concat(
        batch_size, q_num_heads, new_kv_seq_len, qk_head_size, axis=0
    )
    v_attention_shape = op.Concat(
        batch_size, q_num_heads, new_kv_seq_len, v_head_size, axis=0
    )

    expanded_key = op.Reshape(k_expand, k_attention_shape)
    expanded_value = op.Reshape(v_expand, v_attention_shape)

    return expanded_key, expanded_value


def _attention_scale(query: TFloat, op: Opset) -> TFloat:
    """Calculate the scale factor for the attention result.

    Args:
        query: Tensor of shape [..., L, E]

    Returns:
        Scalar scale factor := 1 / math.sqrt(query.size(-1))
    """
    q_shape = op.Shape(query)
    q_last_dim = op.Gather(q_shape, op.Constant(value_ints=[-1]))
    embedding_size = op.CastLike(q_last_dim, query)
    one = op.Constant(value_float=1.0)
    cast_one = op.CastLike(one, query)
    scale = op.Div(cast_one, op.Sqrt(embedding_size))
    return scale


def _causal_attention_mask(query: TFloat, key: TFloat, op: Opset) -> TFloat:
    """Create a causal mask for the given query and key tensors.

    Equivalent to::
        mask = torch.ones(L, S, dtype=torch.bool).tril(diagonal=0)
        attn_mask = torch.zeros(L, S, dtype=torch.float)
        attn_mask = attn_mask.masked_fill(not mask, -float("inf"))

    Args:
        query: Tensor of shape [..., L, E]
        key: Tensor of shape [..., S, E]

    Returns:
        Tensor of shape [L, S]
    """
    q_shape = op.Shape(query)
    k_shape = op.Shape(key)

    target_length = op.Slice(
        q_shape, op.Constant(value_ints=[-2]), op.Constant(value_ints=[-1])
    )
    source_length = op.Slice(
        k_shape, op.Constant(value_ints=[-2]), op.Constant(value_ints=[-1])
    )
    # attn_mask = torch.ones(L, S) := {
    size = op.Concat(target_length, source_length, axis=0)
    attn_mask = op.Expand(op.Constant(value_float=1.0), size)
    # }
    attn_mask = op.Trilu(attn_mask, upper=0)
    # The causal mask has 0s in the lower triangle and -inf in the upper triangle.
    attn_mask = op.Where(
        op.Equal(attn_mask, op.Constant(value_float=0.0)),
        op.Constant(value_float=-float("inf")),
        op.Constant(value_float=0.0),
    )
    attn_mask = op.CastLike(attn_mask, query)
    return attn_mask


def _aten_scaled_dot_product_attention_no_mask_onnx(
    query: TFloat,
    key: TFloat,
    value: TFloat,
    scale: TFloat,
    dropout_p: float,
    op: Opset,
) -> TFloat:
    # Swap the last two axes of key
    key_last_dim = op.Shape(key, start=-1)
    key_second_last_dim = op.Shape(key, start=-2, end=-1)
    key_first_dims = op.Shape(key, end=-2)
    # Contract the dimensions that are not the last two so we can transpose
    # with a static permutation.
    key_squeezed_shape = op.Concat(
        op.Constant(value_ints=[-1]), key_second_last_dim, key_last_dim, axis=0
    )
    key_squeezed = op.Reshape(key, key_squeezed_shape)
    key_squeezed_transposed = op.Transpose(key_squeezed, perm=[0, 2, 1])
    key_transposed_shape = op.Concat(
        key_first_dims, key_last_dim, key_second_last_dim, axis=0
    )
    key_transposed = op.Reshape(key_squeezed_transposed, key_transposed_shape)

    # https://github.com/pytorch/pytorch/blob/12da0c70378b5be9135c6fda62a9863bce4a4818/aten/src/ATen/native/transformers/attention.cpp#L653
    # Scale q, k before matmul for stability see https://tinyurl.com/sudb9s96 for math
    query_scaled = op.Mul(query, op.Sqrt(scale))
    key_transposed_scaled = op.Mul(
        key_transposed, op.CastLike(op.Sqrt(scale), key_transposed)
    )
    attn_weight = op.Softmax(
        op.MatMul(query_scaled, key_transposed_scaled),
        axis=-1,
    )
    attn_weight, _ = op.Dropout(attn_weight, dropout_p)
    return op.MatMul(attn_weight, value)


def _aten_scaled_dot_product_attention_float_mask_onnx(
    query: TFloat,
    key: TFloat,
    value: TFloat,
    attn_mask: TFloat,
    scale: TFloat,
    dropout_p: float,
    op: Opset,
) -> TFloat:
    # Swap the last two axes of key
    key_last_dim = op.Shape(key, start=-1)
    key_second_last_dim = op.Shape(key, start=-2, end=-1)
    key_first_dims = op.Shape(key, end=-2)
    # Contract the dimensions that are not the last two so we can transpose
    # with a static permutation.
    key_squeezed_shape = op.Concat(
        op.Constant(value_ints=[-1]), key_second_last_dim, key_last_dim, axis=0
    )
    key_squeezed = op.Reshape(key, key_squeezed_shape)
    key_squeezed_transposed = op.Transpose(key_squeezed, perm=[0, 2, 1])
    key_transposed_shape = op.Concat(
        key_first_dims, key_last_dim, key_second_last_dim, axis=0
    )
    key_transposed = op.Reshape(key_squeezed_transposed, key_transposed_shape)

    # https://github.com/pytorch/pytorch/blob/12da0c70378b5be9135c6fda62a9863bce4a4818/aten/src/ATen/native/transformers/attention.cpp#L653
    # Scale q, k before matmul for stability see https://tinyurl.com/sudb9s96 for math
    query_scaled = op.Mul(query, op.Sqrt(scale))
    key_transposed_scaled = op.Mul(key_transposed, op.Sqrt(scale))
    attn_weight = op.Softmax(
        op.Add(op.MatMul(query_scaled, key_transposed_scaled), attn_mask),
        axis=-1,
    )
    attn_weight, _ = op.Dropout(attn_weight, dropout_p)
    return op.MatMul(attn_weight, value)
