"""
Rewrite GEMMs that read a copy of a strided activation into a bmm that reads it in place.

A linear on a non-contiguous activation T [..., K] of 3 or more dims traces to a copy of T and a 2D GEMM:

    y = mm(view(clone(T), [P, K]), w)        # w: [K, M]; addmm with a bias; pad_mm may pad K

e.g. a linear over the token axis (T = x.transpose(1, 2)), on a slice (x[:, :-1]), on x.transpose(0, 1)
or after a head split. matmul folds all leading dims into the rows of one mm, which needs the copy,
whenever the weight requires grad, even under no_grad. If T's leading dims split into a batch group and
a row group that each merge into one stride, the same values come from

    y = view(bmm(view(T, [B, R, K]), w.expand(B, K, M)), [P, M])     # baddbmm with a bias

which reads T in place and returns the mm's output layout, so nothing downstream changes.
"""

import contextlib
import math
import operator
from typing import Any

import torch
from torch._dynamo.utils import counters
from torch.fx.experimental.symbolic_shapes import statically_known_true

from ..lowering import fallbacks as lowering_fallbacks
from ..pattern_matcher import _transfer_meta
from ..utils import is_view


aten = torch.ops.aten

# Measured on CUDA only (H100, GH200; ROCm is off by default through the config). MTIA, XPU and MPS
# also count as GPUs (is_gpu), but their batched GEMM with a stride-0 weight is unmeasured.
_DEVICE_TYPE = "cuda"

# GEMM kernels tile each batch's [R, M] output in 64-128 row blocks, so for few rows per batch the B
# GEMMs waste most of their tensor-core work, which the one [B * R, K] x [K, M] mm does not. Below this
# that costs more than the copy saves (H100 sweep: R = 8 and 16 regress, 32 wins).
MIN_BATCH_ROWS = 32

# Byte model, per batch in elements (B and the itemsize cancel). The rewrite saves the copy of T
# (_copy_saved) and adds a re-read of each [K, M] weight per batch, mostly from L2. An addmm becomes a
# baddbmm, which (unlike addmm's cuBLASLt bias epilogue) first writes the bias broadcast to its [R, M]
# output and reads it back with beta = 1: a write from HBM and a read partly from L2, 1.5 * R * M.
# The pass runs after post_grad's unfuse_bias_* patterns, so an addmm left at that point keeps its bias
# in the GEMM. It fires when
#     copy_saved > sum(2 * K * M / C + (1.5 * R * M for an addmm)),
# i.e. M < C * R for one mm reading a materialized T. C = 2 * (cost of an HBM byte / cost of a re-read
# weight byte). Peak bandwidths (L2 about 2x HBM on H100) suggest C = 4, but the mm re-reads the weight
# too, once per row tile, so only part of the bmm's reads are extra; fit on an H100 sweep: C = 16.
WEIGHT_REREAD_C = 16
ADDMM_BIAS_COST = 1.5

# Without TF32, fp32 GEMMs run on CUDA cores and are compute-bound, so the copy matters less than which
# cuBLAS kernel each form gets, and the bmm loses when R is not a multiple of its tile: an empirical
# guard (H100, R = 48: the mm gets a 64x64 tile plus split-K, the bmm a 32x32 tile without).
FP32_CUDA_CORE_ROW_MULTIPLE = 64

# What a fake-tensor op raises when its meta function rejects its inputs or a guard is attempted
_FAKE_ERRORS = (RuntimeError, ValueError, TypeError, IndexError)

_VIEWS = (aten.reshape.default, aten.view.default, aten._unsafe_view.default)


def _val(n: Any) -> Any:
    return n.meta.get("val") if isinstance(n, torch.fx.Node) else n


def _is_k_pad(n: torch.fx.Node) -> bool:
    """constant_pad_nd(x, [0, p], 0) with p >= 0: pad_mm padding K of a 2D x."""
    if n.target is not aten.constant_pad_nd.default:
        return False
    value = n.args[2] if len(n.args) > 2 else n.kwargs.get("value", 0)
    pad = n.args[1]
    return (
        value in (0, 0.0)
        and isinstance(pad, (list, tuple))
        and len(pad) == 2
        and isinstance(pad[0], int)
        and pad[0] == 0
        and isinstance(pad[1], int)
        and pad[1] >= 0
    )


def _cublas_layout(t: torch.Tensor) -> bool:
    """A GEMM operand cuBLAS reads in place: unit stride in one of the last two dims."""
    (rows, cols), (row_stride, col_stride) = t.shape[-2:], t.stride()[-2:]
    known = statically_known_true
    return (known(col_stride == 1) and known(row_stride >= torch.sym_max(1, cols))) or (
        known(row_stride == 1) and known(col_stride >= torch.sym_max(1, rows))
    )


def _batch_rows(t: torch.Tensor) -> int | None:
    """
    R such that t views as [B, R, K] in a layout cuBLAS reads in place, i.e. t's leading dims split into
    a batch group and a row group that each merge into one stride, or None.
    """
    # raise instead of guarding: a rewrite must not specialize a dynamic batch
    env = getattr(getattr(t, "fake_mode", None), "shape_env", None)
    no_guards = env.error_on_new_guards if env else contextlib.nullcontext
    *lead, K = t.shape
    for split in range(1, len(lead)):
        R = math.prod(lead[split:])
        if not isinstance(R, int):
            continue
        try:
            with no_guards():
                view = t.view(-1, R, K)
        except _FAKE_ERRORS:
            continue
        if _cublas_layout(view):
            return R
    return None


def _copy_saved(src: torch.fx.Node, R: int, K: int) -> int:
    """
    HBM elements per batch the rewrite saves by not copying src: the copy's read and write, unless the
    producer of src (through views) is an Inductor pointwise kernel, which the copy fuses into. Then the
    copy costs only its write, and only if the producer's output is materialized anyway for another
    user. A copy fused into a reduction kernel still costs at least as much as a separate one (H100: with
    x from a sum the rewrite wins 0.57-0.91x), so reductions count as materializing their output.
    """
    n, shared = src, len(src.users) > 1
    while (
        isinstance(n.target, torch._ops.OpOverload)
        and is_view(n.target)
        and isinstance(inp := n.args[0], torch.fx.Node)
    ):
        n = inp
        shared = shared or len(n.users) > 1
    # the other outputs of a multi-output op don't materialize this one
    if n.target is operator.getitem and isinstance(inp := n.args[0], torch.fx.Node):
        n = inp
    fusible = n.op == "call_function" and n.target not in lowering_fallbacks
    fusible = fusible and torch.Tag.pointwise in getattr(n.target, "tags", ())
    if not fusible:
        return 2 * R * K
    return R * K if shared else 0


def _match_gemms(clone: torch.fx.Node, K: int) -> list[torch.fx.Node] | None:
    """The mm / addmm GEMMs reading clone as their [P, K] activation, or None if clone has other uses."""
    dtype = _val(clone).dtype
    gemms = []
    for view in clone.users:
        if view.target not in _VIEWS or list(_val(view).shape[1:]) != [K]:
            return None
        for user in view.users:
            act, users = (user, list(user.users)) if _is_k_pad(user) else (view, [user])
            for gemm in users:
                if (
                    gemm.target not in (aten.mm.default, aten.addmm.default)
                    or gemm.kwargs
                ):
                    return None
                *bias, mat1, w = gemm.args
                w_val = _val(w)
                if mat1 is not act or w is act or w_val.dtype != dtype:
                    return None
                # A symbolic M would need sym_size nodes for the new view sizes
                M = w_val.shape[1]
                if not isinstance(M, int):
                    return None
                if bias and (
                    _val(bias[0]).dtype != dtype
                    or list(_val(bias[0]).shape) not in ([M], [1, M])
                ):
                    return None
                gemms.append(gemm)
    return gemms


def _rewrite(clone: torch.fx.Node, gemm: torch.fx.Node, R: int, K: int) -> None:
    graph = clone.graph
    src = clone.args[0]

    def emit(target: Any, *args: Any) -> torch.fx.Node:
        with graph.inserting_before(gemm):
            node = graph.call_function(target, args)
        node.meta["val"] = target(*torch.fx.map_arg(args, _val))
        _transfer_meta(node.meta, gemm, "strided_mm_to_bmm")
        return node

    *bias, act, w = gemm.args
    M = _val(w).shape[1]
    x = emit(aten.view.default, src, [-1, R, K])
    B = _val(x).shape[0]
    # graph args carry symbolic sizes as sym_size nodes
    batch = emit(aten.sym_size.int, x, 0) if isinstance(B, torch.SymInt) else B
    if _val(w).shape[0] != K:
        # slice rather than unpad: the padded weight has an aligned row stride
        w = emit(aten.slice.Tensor, w, 0, 0, K)
    w = emit(aten.expand.default, w, [batch, K, M])
    # baddbmm adds the bias before rounding to the output dtype, like addmm
    y = (
        emit(aten.baddbmm.default, *bias, x, w)
        if bias
        else emit(aten.bmm.default, x, w)
    )
    gemm.replace_all_uses_with(emit(aten.view.default, y, [-1, M]))
    graph.erase_node(gemm)
    while isinstance(act, torch.fx.Node) and act is not clone and not act.users:
        act, dead = act.args[0], act
        graph.erase_node(dead)


def strided_mm_to_bmm_pass(graph: torch.fx.Graph) -> None:
    for clone in graph.find_nodes(op="call_function", target=aten.clone.default):
        src, val = clone.args[0], _val(clone)
        if not (
            isinstance(src, torch.fx.Node)
            and isinstance(val, torch.Tensor)
            and val.dim() >= 3
            and val.device.type == _DEVICE_TYPE
            and val.is_floating_point()
            and val.is_contiguous()
            and isinstance(val.shape[-1], int)
        ):
            continue
        K = val.shape[-1]
        gemms = _match_gemms(clone, K)
        if not gemms:
            continue
        R = _batch_rows(_val(src))
        if R is None or R < MIN_BATCH_ROWS:
            continue
        # the precision Inductor's bmm lowering reads (kernel/bmm.py)
        tf32 = torch.backends.cuda.matmul.allow_tf32
        if val.dtype == torch.float32 and not tf32 and R % FP32_CUDA_CORE_ROW_MULTIPLE:
            continue
        cost = 0.0
        for gemm in gemms:
            M = _val(gemm.args[-1]).shape[1]
            cost += 2 * K * M / WEIGHT_REREAD_C
            if gemm.target is aten.addmm.default:
                cost += ADDMM_BIAS_COST * R * M
        if _copy_saved(src, R, K) <= cost:
            continue
        for gemm in gemms:
            _rewrite(clone, gemm, R, K)
        if not clone.users:
            graph.erase_node(clone)
        counters["inductor"]["strided_mm_to_bmm"] += len(gemms)
