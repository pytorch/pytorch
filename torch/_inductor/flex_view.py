"""The PyTorch side owns HOP tuple layouts. No dependency on Helion."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

import torch
from torch._inductor.ir import TensorBox


@dataclass(frozen=True)
class BlockMask:
    q_len: object
    kv_len: object
    kv_count: TensorBox
    kv_index: TensorBox
    full_kv_count: TensorBox | None
    full_kv_index: TensorBox | None
    q_count: TensorBox | None
    q_index: TensorBox | None
    full_q_count: TensorBox | None
    full_q_index: TensorBox | None
    dq_order: object
    dq_full: object
    dq_kv: object
    dq_kv_spt: object
    m: int
    n: int
    mask: torch.fx.GraphModule


@dataclass(frozen=True)
class FlexCall:
    q: TensorBox
    k: TensorBox
    v: TensorBox
    score: torch.fx.GraphModule
    blocks: BlockMask
    scale: float
    backend: str
    options: dict
    kernel_options: object
    score_buffers: tuple
    mask_buffers: tuple
    dtype: torch.dtype
    backward: bool
    out: TensorBox | None = None
    lse: TensorBox | None = None
    do: TensorBox | None = None
    dlse: TensorBox | None = None
    joint: torch.fx.GraphModule | None = None


@dataclass(frozen=True)
class Outputs:
    out: TensorBox
    lse: TensorBox
    maximum: TensorBox | None


@dataclass(frozen=True)
class Gradients:
    dq: TensorBox
    dk: TensorBox
    dv: TensorBox
    captured: tuple


def build_flex_call(op, q, k, v, *args, out_dtype=None, grad_dtype=None) -> FlexCall:
    """Convert forward or backward lowering arguments into a typed provider call."""
    backward = op is torch.ops.higher_order.flex_attention_backward
    extra = ()
    if backward:
        out, lse, do, dlse, score, joint, blocks, scale, opts, sc, mc = args
        extra = (out, lse, do, dlse, joint.graph_module)
    else:
        score, blocks, scale, opts, sc, mc = args
    opts = dict(opts)
    backend = opts.pop("BACKEND", "AUTO")
    options = opts.pop("BACKEND_OPTIONS", {})
    mask = BlockMask(*blocks[:-1], blocks[-1].graph_module)
    return FlexCall(
        q,
        k,
        v,
        score.graph_module,
        mask,
        scale,
        backend,
        options,
        MappingProxyType(opts),
        tuple(sc),
        tuple(mc),
        (grad_dtype if backward else out_dtype) or q.get_dtype(),
        backward,
        *extra,
    )


def validate_and_pack_outputs(call: FlexCall, result: Outputs | Gradients):
    """Check the provider result and return the IR tuple Inductor expects."""
    from torch._inductor.lowering import empty_strided

    device = call.q.get_device()

    def check(t, shape, dtype):
        if not (
            isinstance(t, TensorBox)
            and t.get_device() == device
            and list(t.get_size()) == list(shape)
            and t.get_dtype() == dtype
        ):
            raise ValueError(
                f"invalid result: expected {shape} {device} {dtype}, got {t}"
            )
        return t

    if call.backward:
        if not isinstance(result, Gradients) or len(result.captured) != len(
            call.score_buffers
        ):
            raise ValueError("incomplete backward result")
        return (
            check(result.dq, call.q.get_size(), call.dtype),
            check(result.dk, call.k.get_size(), call.dtype),
            check(result.dv, call.v.get_size(), call.dtype),
            result.captured,
        )
    if not isinstance(result, Outputs):
        raise TypeError("expected flex Outputs")
    stats = call.q.get_size()[:3]
    out = check(result.out, [*stats, call.v.get_size()[-1]], call.dtype)
    lse = check(result.lse, stats, torch.float32)
    if result.maximum is None and not call.kernel_options.get("OUTPUT_MAX"):
        maximum = empty_strided(stats, None, dtype=torch.float32, device=device)
    else:
        maximum = check(result.maximum, stats, torch.float32)
    return out, lse, maximum
