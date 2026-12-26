"""
Joint-graph pass to recompute LayerNorm/RMSNorm normalized activations (x_hat)
in backward from the norm output via ``(y - bias) * inv_w`` (guarded 1D
reciprocal) instead of saving the norm input, when the output is already
consumed by a backward op (not merely returned as a forward graph output), the
input is not otherwise saved, and ``config.numerics == "default"``.

Limitations (opt-in only; see ``config.norm_backward_save_output``):
- For affine norms (``weight is not None``), zero or subnormal weights set
  ``inv_w = 0`` so rebuilt ``x_hat_j = 0``. ``d_weight_j`` becomes 0 (a
  zero-init norm gain never trains, unlike eager), and ``d_input_j`` is wrong
  (LayerNorm drops ``-rstd * x_hat_j * mean(g * w * x_hat)``; RMSNorm zeroes
  ``d_input_j``). Wrong finite gradients propagate upstream into ``dx``,
  upstream weights (e.g. ``dw1``), and residual streams; the reciprocal guard
  only prevents NaN/inf.
- Even for normal-range weights, catastrophic cancellation occurs when
  ``|w_j * x_hat_j| << eps * |bias_j|``.
- Downcast saved outputs (e.g., bf16/fp16 under autocast) amplify rounding
  error by ``1 / |w|`` (~2^-8 |y|/|w| worst-case, ~2^-9 RMS for bf16;
  ~2^-11 |y|/|w| for fp16) and grow with ``|bias| / |w|``.
- Bias-only LayerNorm (``weight is None``) avoids division by weight (still
  subject to bias cancellation and downcast rounding).
- Nodes marked ``must_recompute`` (activation checkpointing) are skipped.

See https://github.com/pytorch/pytorch/issues/136733
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch._dynamo.utils import counters
from torch.fx.experimental.symbolic_shapes import statically_known_true, sym_eq
from torch._functorch.partitioners import (
    _has_tag_is_backward,
    _has_tag_is_forward,
    must_recompute,
)
from torch.utils._ordered_set import OrderedSet

from .. import config
from ..pattern_matcher import _transfer_meta
from ..virtualized import NullHandler, V
from .fusion_regions import is_view_node
from .joint_graph import _is_lossless_fp_widening_cast


aten = torch.ops.aten
prims = torch.ops.prims


@dataclass
class _NormBackwardMatch:
    kind: Literal["layer_norm", "rms_norm"]
    x_raw: torch.fx.Node
    y_out: torch.fx.Node
    x_hat_bwd_nodes: list[torch.fx.Node]
    mean: torch.fx.Node | None
    rstd: torch.fx.Node
    weight_raw: torch.fx.Node | None
    bias_raw: torch.fx.Node | None
    fwd_nodes: OrderedSet[torch.fx.Node]
    bwd_nodes: OrderedSet[torch.fx.Node]
    comp_dtype: torch.dtype


def _is_fp_tensor_node(node: Any) -> bool:
    if not isinstance(node, torch.fx.Node):
        return False
    val = node.meta.get("val")
    return (
        isinstance(val, torch.Tensor)
        and val.is_floating_point()
        and not val.is_complex()
    )


def _is_view_op_node(node: torch.fx.Node) -> bool:
    return node.op == "call_function" and (
        is_view_node(node) or node.target is aten._unsafe_view.default
    )


def _is_view_or_view_getitem(node: torch.fx.Node) -> bool:
    if _is_view_op_node(node):
        return True
    return (
        node.op == "call_function"
        and node.target is operator.getitem
        and len(node.args) == 2
        and isinstance(node.args[0], torch.fx.Node)
        and _is_view_op_node(node.args[0])
    )


def _unwrap_alias(node: torch.fx.Node) -> torch.fx.Node:
    cur = node
    seen: set[torch.fx.Node] = set()
    while (
        cur not in seen
        and cur.op == "call_function"
        and cur.target is aten.alias.default
        and len(cur.args) == 1
        and isinstance(cur.args[0], torch.fx.Node)
    ):
        seen.add(cur)
        cur = cur.args[0]
    return cur


def _unwrap_cast_and_clone(node: torch.fx.Node) -> torch.fx.Node:
    cur = node
    seen: set[torch.fx.Node] = set()
    while cur not in seen and cur.op == "call_function":
        seen.add(cur)
        if cur.target is aten.alias.default and len(cur.args) == 1:
            arg = cur.args[0]
            if isinstance(arg, torch.fx.Node):
                cur = arg
                continue
        elif cur.target is aten.clone.default and len(cur.args) == 1:
            mf = cur.kwargs.get("memory_format")
            if mf in (None, torch.contiguous_format, torch.preserve_format):
                arg = cur.args[0]
                if isinstance(arg, torch.fx.Node):
                    cur = arg
                    continue
        elif cur.target is prims.convert_element_type.default and len(cur.args) == 2:
            src, dst_dtype = cur.args
            if (
                isinstance(src, torch.fx.Node)
                and _is_fp_tensor_node(src)
                and isinstance(dst_dtype, torch.dtype)
                and _is_lossless_fp_widening_cast(src.meta["val"].dtype, dst_dtype)
            ):
                cur = src
                continue
        break
    return cur


def _get_storage_root(node: torch.fx.Node) -> torch.fx.Node:
    cur = node
    seen: set[torch.fx.Node] = set()
    while (
        cur not in seen
        and _is_view_or_view_getitem(cur)
        and cur.args
        and isinstance(cur.args[0], torch.fx.Node)
        and (
            cur.target is operator.getitem
            or isinstance(cur.args[0].meta.get("val"), torch.Tensor)
        )
    ):
        seen.add(cur)
        cur = cur.args[0]
    return cur


def _is_trailing_norm_dims(dims: Any, ndim: int) -> list[int] | None:
    if not isinstance(dims, (list, tuple)) or len(dims) == 0 or len(dims) >= ndim:
        return None
    norm_dims: list[int] = []
    for d in dims:
        if not isinstance(d, int):
            return None
        norm_dims.append(d % ndim)
    norm_dims.sort()
    expected = list(range(ndim - len(norm_dims), ndim))
    return norm_dims if norm_dims == expected else None


def _is_small_affine_param(
    param_node: torch.fx.Node,
    x_raw: torch.fx.Node,
    norm_ndim: int,
) -> bool:
    """Verify param_node has trailing normalized_shape and won't keep a huge activation alive."""
    if not _is_fp_tensor_node(param_node):
        return False
    p_val = param_node.meta["val"]
    x_val = x_raw.meta["val"]
    if p_val.ndim != norm_ndim:
        return False
    expected_shape = x_val.shape[x_val.ndim - norm_ndim :]
    if not statically_known_true(sym_eq(p_val.shape, expected_shape)):
        return False
    if param_node.op == "placeholder":
        return True
    # Non-placeholder affine parameter is only safe if strictly smaller than x_raw.
    return statically_known_true(p_val.ndim < x_val.ndim)


def _match_binary_arg(
    node: torch.fx.Node,
    target: Any,
    known_arg: torch.fx.Node,
    *,
    require_fwd: bool = True,
) -> tuple[torch.fx.Node, torch.fx.Node] | None:
    if node.op != "call_function" or node.target is not target:
        return None
    if require_fwd and not _has_tag_is_forward(node):
        return None
    if len(node.args) != 2 or node.kwargs:
        return None
    a, b = node.args
    if a is known_arg and isinstance(b, torch.fx.Node):
        return node, b
    if b is known_arg and isinstance(a, torch.fx.Node):
        return node, a
    return None


def _is_scalar_eps_add(node: torch.fx.Node, var_node: torch.fx.Node) -> bool:
    if node.op != "call_function":
        return False
    if node.target not in (aten.add.Tensor, aten.add.Scalar):
        return False
    if not _has_tag_is_forward(node) or len(node.args) != 2:
        return False
    a, b = node.args
    if a is var_node and isinstance(b, (int, float)):
        return True
    if b is var_node and isinstance(a, (int, float)):
        return True
    return False


def _match_affine_tail(
    x_hat_fwd: torch.fx.Node,
    x_raw: torch.fx.Node,
    norm_ndim: int,
    fwd_nodes: OrderedSet[torch.fx.Node],
) -> tuple[torch.fx.Node, torch.fx.Node | None, torch.fx.Node | None] | None:
    """
    Match affine tail after x_hat_fwd:
      - x_hat_fwd * weight + bias
      - x_hat_fwd * weight
      - x_hat_fwd + bias
    Returns (y_cast, weight_raw, bias_raw) or None.
    """
    if len(x_hat_fwd.users) != 1:
        return None
    u1 = next(iter(x_hat_fwd.users))

    mul_match = _match_binary_arg(u1, aten.mul.Tensor, x_hat_fwd, require_fwd=True)
    if mul_match is not None:
        mul_w, w_arg = mul_match
        w_raw = _unwrap_cast_and_clone(w_arg)
        if not _is_small_affine_param(w_raw, x_raw, norm_ndim):
            return None
        fwd_nodes.add(mul_w)
        if len(mul_w.users) == 1:
            u2 = next(iter(mul_w.users))
            add_match = _match_binary_arg(u2, aten.add.Tensor, mul_w, require_fwd=True)
            if add_match is not None:
                add_b, b_arg = add_match
                b_raw = _unwrap_cast_and_clone(b_arg)
                if _is_small_affine_param(b_raw, x_raw, norm_ndim):
                    fwd_nodes.add(add_b)
                    return add_b, w_raw, b_raw
        return mul_w, w_raw, None

    add_match = _match_binary_arg(u1, aten.add.Tensor, x_hat_fwd, require_fwd=True)
    if add_match is not None:
        add_b, b_arg = add_match
        b_raw = _unwrap_cast_and_clone(b_arg)
        if _is_small_affine_param(b_raw, x_raw, norm_ndim):
            fwd_nodes.add(add_b)
            return add_b, None, b_raw

    return None


def _is_node_live_in_backward(
    node: torch.fx.Node,
    excluded_nodes: OrderedSet[torch.fx.Node],
    *,
    walk_casts: bool,
) -> bool:
    """
    Return True if `node` (outside `excluded_nodes`) is consumed by a
    backward-tagged op (directly or via zero-cost views, and optionally
    lossless casts/clones). Forward graph-output users are intentionally NOT
    counted so a user-visible output is never newly saved for backward (which
    would fail version-counter checks on out-of-graph in-place mutation).
    """
    stack = [node]
    visited: set[torch.fx.Node] = set()
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        for user in cur.users:
            if user in excluded_nodes:
                continue
            if _has_tag_is_backward(user):
                return True
            if _is_view_or_view_getitem(user):
                stack.append(user)
            elif walk_casts and user.op == "call_function":
                if user.target is aten.clone.default:
                    mf = user.kwargs.get("memory_format")
                    if mf in (None, torch.contiguous_format, torch.preserve_format):
                        stack.append(user)
                elif (
                    user.target is prims.convert_element_type.default
                    and len(user.args) == 2
                    and isinstance(user.args[1], torch.dtype)
                    and _is_fp_tensor_node(cur)
                    and _is_lossless_fp_widening_cast(
                        cur.meta["val"].dtype, user.args[1]
                    )
                ):
                    stack.append(user)
    return False


def _pick_saved_y_out(
    y_cast: torch.fx.Node,
    x_raw: torch.fx.Node,
    excluded_nodes: OrderedSet[torch.fx.Node],
) -> torch.fx.Node | None:
    """
    Return `y_cast` if already live in backward, otherwise a floating-point
    cast user of `y_cast` (with dtype at least as wide as `x_raw`) that is
    already live in backward.
    """
    if not _is_fp_tensor_node(y_cast):
        return None
    if _is_node_live_in_backward(y_cast, excluded_nodes, walk_casts=False):
        return y_cast

    x_dtype = x_raw.meta["val"].dtype
    y_shape = y_cast.meta["val"].shape
    for user in y_cast.users:
        if (
            user.op == "call_function"
            and user.target is prims.convert_element_type.default
            and _has_tag_is_forward(user)
            and len(user.args) == 2
            and _is_fp_tensor_node(user)
        ):
            u_val = user.meta["val"]
            if _is_lossless_fp_widening_cast(
                x_dtype, u_val.dtype
            ) and statically_known_true(sym_eq(u_val.shape, y_shape)):
                excl = excluded_nodes | OrderedSet([user])
                if _is_node_live_in_backward(user, excl, walk_casts=False):
                    return user
    return None


def _collect_dead_x_bwd_cast_chain(
    start: torch.fx.Node,
    stop: torch.fx.Node,
    bwd_nodes: OrderedSet[torch.fx.Node],
) -> None:
    """
    Record cast/clone/alias wrappers from `start` (inclusive) toward `stop`
    (exclusive) that only feed backward nodes already in `bwd_nodes`.
    """
    cur = start
    while cur is not stop and cur.op == "call_function":
        if cur.target not in (
            aten.alias.default,
            aten.clone.default,
            prims.convert_element_type.default,
        ):
            break
        if _has_tag_is_forward(cur):
            break
        if not all(u in bwd_nodes for u in cur.users):
            break
        bwd_nodes.add(cur)
        if not cur.args or not isinstance(cur.args[0], torch.fx.Node):
            break
        cur = cur.args[0]


def _match_layer_norm(var_mean_node: torch.fx.Node) -> _NormBackwardMatch | None:
    if (
        var_mean_node.op != "call_function"
        or var_mean_node.target is not aten.var_mean.correction
        or not _has_tag_is_forward(var_mean_node)
    ):
        return None
    if len(var_mean_node.args) != 2:
        return None
    if var_mean_node.kwargs.get("correction", 1) != 0:
        return None
    if var_mean_node.kwargs.get("keepdim", False) is not True:
        return None

    x_fwd_cast, dims = var_mean_node.args
    if not _is_fp_tensor_node(x_fwd_cast):
        return None
    norm_dims = _is_trailing_norm_dims(dims, x_fwd_cast.meta["val"].ndim)
    if norm_dims is None:
        return None

    x_raw = _unwrap_cast_and_clone(x_fwd_cast)
    if not _is_fp_tensor_node(x_raw):
        return None

    var_node: torch.fx.Node | None = None
    mean_node: torch.fx.Node | None = None
    for u in var_mean_node.users:
        if (
            u.op == "call_function"
            and u.target is operator.getitem
            and len(u.args) == 2
        ):
            if u.args[1] == 0:
                var_node = u
            elif u.args[1] == 1:
                mean_node = u
    if var_node is None or mean_node is None or len(var_node.users) != 1:
        return None

    add_eps = next(iter(var_node.users))
    if not _is_scalar_eps_add(add_eps, var_node) or len(add_eps.users) != 1:
        return None
    rstd = next(iter(add_eps.users))
    if rstd.op != "call_function" or rstd.target is not aten.rsqrt.default:
        return None
    if not _has_tag_is_forward(rstd):
        return None

    sub_fwd: torch.fx.Node | None = None
    for u in mean_node.users:
        if (
            u.op == "call_function"
            and u.target is aten.sub.Tensor
            and _has_tag_is_forward(u)
            and len(u.args) == 2
            and u.args[0] is x_fwd_cast
            and u.args[1] is mean_node
        ):
            sub_fwd = u
            break
    if sub_fwd is None or len(sub_fwd.users) != 1:
        return None

    x_hat_cand = next(iter(sub_fwd.users))
    mul_match = _match_binary_arg(
        x_hat_cand, aten.mul.Tensor, sub_fwd, require_fwd=True
    )
    if mul_match is None or mul_match[1] is not rstd:
        return None
    x_hat_fwd = x_hat_cand

    fwd_nodes: OrderedSet[torch.fx.Node] = OrderedSet(
        [var_mean_node, var_node, mean_node, add_eps, rstd, sub_fwd, x_hat_fwd]
    )
    tail = _match_affine_tail(x_hat_fwd, x_raw, len(norm_dims), fwd_nodes)
    if tail is None:
        return None
    y_cast, weight_raw, bias_raw = tail
    if weight_raw is None and bias_raw is None:
        return None

    # Find backward x_hat recomputation: (x_bwd_cast - mean) * rstd.
    x_hat_bwd_nodes: list[torch.fx.Node] = []
    bwd_nodes: OrderedSet[torch.fx.Node] = OrderedSet()
    comp_dtype = x_hat_fwd.meta["val"].dtype
    x_shape = x_raw.meta["val"].shape

    for u in mean_node.users:
        if not (
            u.op == "call_function"
            and u.target is aten.sub.Tensor
            and _has_tag_is_backward(u)
            and len(u.args) == 2
            and _unwrap_alias(u.args[1]) is mean_node
            and isinstance(u.args[0], torch.fx.Node)
            and _unwrap_cast_and_clone(u.args[0]) is x_raw
        ):
            continue
        for mu in u.users:
            if not _has_tag_is_backward(mu):
                continue
            bm = _match_binary_arg(mu, aten.mul.Tensor, u, require_fwd=False)
            if bm is None or _unwrap_alias(bm[1]) is not rstd:
                continue
            if not _is_fp_tensor_node(mu):
                continue
            mu_val = mu.meta["val"]
            if mu_val.dtype != comp_dtype or not statically_known_true(
                sym_eq(mu_val.shape, x_shape)
            ):
                continue
            x_hat_bwd_nodes.append(mu)
            bwd_nodes.add(u)
            bwd_nodes.add(mu)
            _collect_dead_x_bwd_cast_chain(u.args[0], x_raw, bwd_nodes)

    if not x_hat_bwd_nodes:
        return None

    y_out = _pick_saved_y_out(y_cast, x_raw, fwd_nodes | bwd_nodes)
    if y_out is None:
        return None
    fwd_nodes.add(y_out)
    if any(must_recompute(n) for n in fwd_nodes):
        return None

    return _NormBackwardMatch(
        kind="layer_norm",
        x_raw=x_raw,
        y_out=y_out,
        x_hat_bwd_nodes=x_hat_bwd_nodes,
        mean=mean_node,
        rstd=rstd,
        weight_raw=weight_raw,
        bias_raw=bias_raw,
        fwd_nodes=fwd_nodes,
        bwd_nodes=bwd_nodes,
        comp_dtype=comp_dtype,
    )


def _match_rms_norm(pow_node: torch.fx.Node) -> _NormBackwardMatch | None:
    if (
        pow_node.op != "call_function"
        or pow_node.target is not aten.pow.Tensor_Scalar
        or not _has_tag_is_forward(pow_node)
        or len(pow_node.args) != 2
        or pow_node.args[1] != 2
    ):
        return None

    x_fwd_cast = pow_node.args[0]
    if not _is_fp_tensor_node(x_fwd_cast) or len(pow_node.users) != 1:
        return None
    x_raw = _unwrap_cast_and_clone(x_fwd_cast)
    if not _is_fp_tensor_node(x_raw):
        return None

    mean_sq = next(iter(pow_node.users))
    if (
        mean_sq.op != "call_function"
        or mean_sq.target is not aten.mean.dim
        or not _has_tag_is_forward(mean_sq)
        or len(mean_sq.args) < 3
        or mean_sq.args[0] is not pow_node
        or mean_sq.args[2] is not True
        or len(mean_sq.users) != 1
    ):
        return None
    norm_dims = _is_trailing_norm_dims(mean_sq.args[1], x_fwd_cast.meta["val"].ndim)
    if norm_dims is None:
        return None

    add_eps = next(iter(mean_sq.users))
    if not _is_scalar_eps_add(add_eps, mean_sq) or len(add_eps.users) != 1:
        return None
    rstd = next(iter(add_eps.users))
    if rstd.op != "call_function" or rstd.target is not aten.rsqrt.default:
        return None
    if not _has_tag_is_forward(rstd):
        return None

    x_hat_fwd: torch.fx.Node | None = None
    for u in rstd.users:
        if not _has_tag_is_forward(u):
            continue
        mm = _match_binary_arg(u, aten.mul.Tensor, rstd, require_fwd=True)
        if mm is not None and mm[1] is x_fwd_cast:
            x_hat_fwd = u
            break
    if x_hat_fwd is None or len(x_hat_fwd.users) != 1:
        return None

    fwd_nodes: OrderedSet[torch.fx.Node] = OrderedSet(
        [pow_node, mean_sq, add_eps, rstd, x_hat_fwd]
    )
    tail = _match_affine_tail(x_hat_fwd, x_raw, len(norm_dims), fwd_nodes)
    if tail is None:
        return None
    y_cast, weight_raw, bias_raw = tail
    if weight_raw is None or bias_raw is not None:
        return None

    # Find backward x_hat recomputation: x_bwd_cast * rstd (possibly via alias).
    rstd_aliases: list[torch.fx.Node] = []
    stack = [rstd]
    seen_alias: set[torch.fx.Node] = set()
    while stack:
        cur = stack.pop()
        if cur in seen_alias:
            continue
        seen_alias.add(cur)
        rstd_aliases.append(cur)
        for u in cur.users:
            if u.op == "call_function" and u.target is aten.alias.default:
                stack.append(u)

    x_hat_bwd_nodes: list[torch.fx.Node] = []
    bwd_nodes: OrderedSet[torch.fx.Node] = OrderedSet()
    comp_dtype = x_hat_fwd.meta["val"].dtype
    x_shape = x_raw.meta["val"].shape

    for ra in rstd_aliases:
        for u in ra.users:
            if not _has_tag_is_backward(u):
                continue
            bm = _match_binary_arg(u, aten.mul.Tensor, ra, require_fwd=False)
            if bm is None:
                continue
            x_bwd_cast = bm[1]
            if _unwrap_cast_and_clone(x_bwd_cast) is not x_raw:
                continue
            if not _is_fp_tensor_node(u):
                continue
            u_val = u.meta["val"]
            if u_val.dtype != comp_dtype or not statically_known_true(
                sym_eq(u_val.shape, x_shape)
            ):
                continue
            x_hat_bwd_nodes.append(u)
            bwd_nodes.add(u)
            _collect_dead_x_bwd_cast_chain(x_bwd_cast, x_raw, bwd_nodes)

    if not x_hat_bwd_nodes:
        return None

    y_out = _pick_saved_y_out(y_cast, x_raw, fwd_nodes | bwd_nodes)
    if y_out is None:
        return None
    fwd_nodes.add(y_out)
    if any(must_recompute(n) for n in fwd_nodes):
        return None

    return _NormBackwardMatch(
        kind="rms_norm",
        x_raw=x_raw,
        y_out=y_out,
        x_hat_bwd_nodes=x_hat_bwd_nodes,
        mean=None,
        rstd=rstd,
        weight_raw=weight_raw,
        bias_raw=None,
        fwd_nodes=fwd_nodes,
        bwd_nodes=bwd_nodes,
        comp_dtype=comp_dtype,
    )


def _emit_bwd(
    graph: torch.fx.Graph,
    target: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any] | None,
    fake_mode: Any,
    anchor: torch.fx.Node,
) -> torch.fx.Node:
    kw = kwargs or {}
    node = graph.call_function(target, args, kw)
    val_args = tuple(a.meta["val"] if isinstance(a, torch.fx.Node) else a for a in args)
    val_kwargs = {
        k: v.meta["val"] if isinstance(v, torch.fx.Node) else v for k, v in kw.items()
    }
    with fake_mode:
        node.meta["val"] = target(*val_args, **val_kwargs)
    # Populate val before _transfer_meta so anchor's val is not copied over.
    _transfer_meta(node.meta, anchor, "norm_saved_activation_passes")
    if "seq_nr" in anchor.meta:
        node.meta["seq_nr"] = anchor.meta["seq_nr"]
    node.meta["partitioner_tag"] = "is_backward"
    return node


def _rewrite_match(
    graph: torch.fx.Graph, match: _NormBackwardMatch, erased: set[torch.fx.Node]
) -> bool:
    # Check x_raw (and its underlying storage root) isn't already saved for another backward use.
    excluded = match.fwd_nodes | match.bwd_nodes
    x_root = _get_storage_root(match.x_raw)
    if _is_node_live_in_backward(x_root, excluded, walk_casts=True):
        return False
    # Re-verify y_out is still live in backward (an earlier rewrite in reverse topo order may have removed its use).
    if not _is_node_live_in_backward(match.y_out, excluded, walk_casts=False):
        return False

    fake_mode = V.fake_mode
    if isinstance(fake_mode, NullHandler):
        return False
    comp_dtype = match.comp_dtype
    insert_anchor = match.x_hat_bwd_nodes[0]

    with graph.inserting_before(insert_anchor):
        y_node = match.y_out
        if y_node.meta["val"].dtype != comp_dtype:
            y_node = _emit_bwd(
                graph,
                prims.convert_element_type.default,
                (y_node, comp_dtype),
                None,
                fake_mode,
                insert_anchor,
            )

        if match.bias_raw is not None:
            b_node = match.bias_raw
            if b_node.meta["val"].dtype != comp_dtype:
                b_node = _emit_bwd(
                    graph,
                    prims.convert_element_type.default,
                    (b_node, comp_dtype),
                    None,
                    fake_mode,
                    insert_anchor,
                )
            num_node = _emit_bwd(
                graph,
                aten.sub.Tensor,
                (y_node, b_node),
                None,
                fake_mode,
                insert_anchor,
            )
        else:
            num_node = y_node

        if match.weight_raw is not None:
            w_node = match.weight_raw
            if w_node.meta["val"].dtype != comp_dtype:
                w_node = _emit_bwd(
                    graph,
                    prims.convert_element_type.default,
                    (w_node, comp_dtype),
                    None,
                    fake_mode,
                    insert_anchor,
                )
            device = w_node.meta["val"].device
            # Guarded 1D reciprocal on weight avoids 0/0 NaNs and subnormal
            # reciprocal overflow to inf. It does NOT preserve correctness for
            # zero/subnormal channels: inv_w = 0 yields x_hat_j = 0, so
            # d_weight_j becomes 0 (zero-init gains never train) and wrong
            # finite d_input_j propagates upstream into dx, upstream weights,
            # and residual streams.
            abs_w = _emit_bwd(
                graph, aten.abs.default, (w_node,), None, fake_mode, insert_anchor
            )
            w_is_normal = _emit_bwd(
                graph,
                aten.ge.Scalar,
                (abs_w, torch.finfo(comp_dtype).tiny),
                None,
                fake_mode,
                insert_anchor,
            )
            ones_scalar = _emit_bwd(
                graph,
                aten.full.default,
                ((), 1.0),
                {"dtype": comp_dtype, "device": device},
                fake_mode,
                insert_anchor,
            )
            zeros_scalar = _emit_bwd(
                graph,
                aten.full.default,
                ((), 0.0),
                {"dtype": comp_dtype, "device": device},
                fake_mode,
                insert_anchor,
            )
            safe_w = _emit_bwd(
                graph,
                aten.where.self,
                (w_is_normal, w_node, ones_scalar),
                None,
                fake_mode,
                insert_anchor,
            )
            raw_inv_w = _emit_bwd(
                graph,
                aten.reciprocal.default,
                (safe_w,),
                None,
                fake_mode,
                insert_anchor,
            )
            inv_w = _emit_bwd(
                graph,
                aten.where.self,
                (w_is_normal, raw_inv_w, zeros_scalar),
                None,
                fake_mode,
                insert_anchor,
            )
            x_hat_from_y = _emit_bwd(
                graph,
                aten.mul.Tensor,
                (num_node, inv_w),
                None,
                fake_mode,
                insert_anchor,
            )
        else:
            x_hat_from_y = num_node

    for old_node in match.x_hat_bwd_nodes:
        old_node.replace_all_uses_with(x_hat_from_y)

    # Erase dead backward nodes from our replaced x_hat recomputation.
    changed = True
    while changed:
        changed = False
        for dead in reversed(list(match.bwd_nodes)):
            if not dead._erased and len(dead.users) == 0:
                graph.erase_node(dead)
                erased.add(dead)
                changed = True

    counters["inductor"]["norm_saved_activation_rewrites"] += 1
    return True


def norm_saved_activation_passes(graph: torch.fx.Graph) -> int:
    """
    Rewrite backward x_hat recomputation for LayerNorm and RMSNorm to use the
    norm output when the output is already consumed in backward and the input
    is not otherwise saved.
    """
    if config.numerics != "default":
        return 0
    matches: list[_NormBackwardMatch] = []
    # Reverse topological order ensures downstream rewrites drop their backward
    # use of an upstream norm's output before we decide on the upstream norm.
    for node in reversed(list(graph.nodes)):
        if node.op != "call_function" or not _has_tag_is_forward(node):
            continue
        match: _NormBackwardMatch | None = None
        if node.target is aten.var_mean.correction:
            match = _match_layer_norm(node)
        elif node.target is aten.pow.Tensor_Scalar:
            match = _match_rms_norm(node)
        if match is not None:
            matches.append(match)

    count = 0
    erased: set[torch.fx.Node] = set()
    for match in matches:
        # Guard against stale nodes already erased by an earlier rewrite.
        if any(n in erased or n._erased for n in match.x_hat_bwd_nodes):
            continue
        if _rewrite_match(graph, match, erased):
            count += 1
    return count
