"""
Rewrite GEMMs on a contiguous copy of a strided activation T [..., K] into a bmm that reads T in place:

    mm(view(clone(T), [P, K]), w)  ->  view(bmm(view(T, [B, R, K]), w.expand(B, K, M)), [P, M])

and addmm -> baddbmm. The copy comes from matmul, which folds the leading dims of a 3D+ activation into
the rows of one mm whenever the weight requires grad. The rewrite needs T's leading dims to split into a
batch group and a row group that each merge into one stride, and every user of the copy to be such a
GEMM, so the copy dies. The output keeps the mm's layout, so nothing downstream changes.

Runs at the end of post_grad, after pad_mm (a K it padded hides the copy, so the GEMM stays an mm) and
after unfuse_bias_add_to_pointwise (an addmm still here keeps its bias). In training the copy usually also
feeds the weight gradient, so it has another user and stays.
"""

import dataclasses
import itertools
import math
import operator

import torch
from torch._dynamo.utils import counters
from torch.fx.experimental.symbolic_shapes import statically_known_true

from .. import config
from ..lowering import fallbacks as lowering_fallbacks
from ..pattern_matcher import (
    CallFunction,
    Ignored,
    KeywordArg,
    Match,
    MULTIPLE,
    PatternMatcherPass,
    register_graph_pattern,
)
from ..utils import _use_autotune_backend, is_view


aten = torch.ops.aten
patterns = PatternMatcherPass(pass_name="strided_mm_to_bmm")

# Per-batch GEMMs tile R in 64-128 row blocks and waste most of their tensor-core work below this
# (H100 sweep: R = 8 and 16 regress, 32 wins).
MIN_BATCH_ROWS = 32
# Byte model in elements per batch (B and the itemsize cancel): the copy of T saved
# (_copy_elements_saved: 0, R * K or 2 * R * K) against what the bmm adds per GEMM:
# - a re-read of the [K, M] weight per batch, mostly from L2, charged as 2 * K * M / C. Against a
#   standalone copy (2 * R * K) the rewrite fires iff M < C * R, i.e. C is the M / R break-even ratio
#   (fit on an H100 sweep);
# - a baddbmm that keeps its bias first writes the [R, M] bias broadcast to its output and reads it
#   back with beta = 1: a write plus a partial (L2) read, 1.5 * R * M.
WEIGHT_REREAD_C = 16
ADDMM_BIAS_COST = 1.5
# Without TF32 the fp32 GEMMs run on CUDA cores / non-DPAS paths and the bmm loses unless R is a
# multiple of its tile.
FP32_CUDA_CORE_ROW_MULTIPLE = 64


@dataclasses.dataclass(frozen=True)
class _CostModel:
    min_batch_rows: int
    weight_reread_c: int
    addmm_bias_cost: float
    allow_col_col: bool


_CUDA_COST_MODEL = _CostModel(
    min_batch_rows=MIN_BATCH_ROWS,
    weight_reread_c=WEIGHT_REREAD_C,
    addmm_bias_cost=ADDMM_BIAS_COST,
    allow_col_col=True,
)
# XPU default lowering dispatches to oneDNN aten.bmm / aten.baddbmm (BMG sweep):
# - col-major A @ col-major B (e.g. F.linear on x.transpose(1, 2)) hits a 1.8x (bf16/fp16),
#   2.6x (fp32 IEEE) or 6.5x (fp32 TF32) slower oneDNN kernel than row-major mm, so skip it;
# - BMG's smaller LLC (18 MB) tightens the weight re-read break-even to M / R < 8;
# - aten.baddbmm does not fuse a 1D bias post-op (broadcast write + beta=1 readback of [B, R, M]),
#   costing a full 2.0 * R * M in HBM traffic.
# TODO(XPU): Re-enable allow_col_col once oneDNN fixes the Xe2/BMG jit:gemm:any performance
# regression for acb x cab -> abc batched matmul with broadcast weight (1.8x on bf16/fp16,
# 6.8x on f32+tf32).
# TODO(XPU): Lower addmm_bias_cost (or drop the bias penalty) once aten/src/ATen/native/mkldnn/
# xpu/Blas.cpp integrates native oneDNN bias fusion in baddbmm_out (matching addmm_out).
_XPU_DEFAULT_COST_MODEL = _CostModel(
    min_batch_rows=MIN_BATCH_ROWS,
    weight_reread_c=8,
    addmm_bias_cost=2.0,
    allow_col_col=False,
)
# Under max-autotune (with TRITON backend) or native_matmul, XPU lowers bf16/fp16 bmm/baddbmm
# through Triton / XPU descriptor templates, which handle col-major A @ col-major B natively and
# fuse the 1D bias in the epilogue.
_XPU_TRITON_COST_MODEL = _CostModel(
    min_batch_rows=MIN_BATCH_ROWS,
    weight_reread_c=WEIGHT_REREAD_C,
    addmm_bias_cost=0.0,
    allow_col_col=True,
)


def _cost_model(device_type: str, dtype: torch.dtype) -> _CostModel:
    if device_type == "xpu":
        triton_bmm = config.triton.native_matmul or (
            dtype in (torch.bfloat16, torch.float16)
            and (config.max_autotune or config.max_autotune_gemm)
            and _use_autotune_backend("TRITON")
        )
        return _XPU_TRITON_COST_MODEL if triton_bmm else _XPU_DEFAULT_COST_MODEL
    return _CUDA_COST_MODEL


def _is_tf32_enabled(device_type: str) -> bool:
    if device_type == "xpu":
        return bool(torch.backends.mkldnn.allow_tf32)
    # the precision Inductor's bmm lowering reads (kernel/bmm.py)
    # (the legacy allow_tf32 getter raises once fp32_precision has been set)
    return torch.backends.cuda.matmul.fp32_precision == "tf32"


_VIEWS = (aten.view.default, aten.reshape.default, aten._unsafe_view.default)
_GEMMS = (aten.mm.default, aten.addmm.default)


def should_rewrite(match: Match) -> bool:
    if not (config.strided_mm_to_bmm and config.numerics == "default"):
        return False
    src = match.kwargs["src"]
    # mm(mat1, w) and addmm(bias, mat1, w) both have mat1 at args[-2]; the matched GEMM itself is
    # re-checked by the group walk below
    view = match.output_node().args[-2]
    clone = view.args[0]  # pyrefly: ignore [missing-attribute]
    clone_val = clone.meta["val"]
    device_type = clone_val.device.type
    # "cuda" includes ROCm; other GPUs (MTIA, MPS) are unmeasured
    if not (
        device_type in ("cuda", "xpu")
        and clone_val.is_floating_point()
        and clone_val.dim() >= 3
        and _known_contiguous(clone_val)
    ):
        return False
    K = clone_val.shape[-1]
    # an empty copy has nothing to save, and the rewrite's view(-1, R, K) of it would be ambiguous
    if not isinstance(K, int) or statically_known_true(clone_val.numel() == 0):
        return False
    gemms = _gemms_on_copy(clone, K)
    if gemms is None:
        return False
    split = _batch_rows_and_layout(src.meta["val"])
    if split is None:
        return False
    R, a_col_major = split
    model = _cost_model(device_type, clone_val.dtype)
    if R < model.min_batch_rows:
        return False
    if not model.allow_col_col and a_col_major:
        known = statically_known_true
        for gemm, _ in gemms:
            ws0, ws1 = gemm.args[-1].meta["val"].stride()
            if known(ws0 == 1) and not known(ws1 == 1):
                return False
    tf32 = _is_tf32_enabled(device_type)
    if (
        clone_val.dtype == torch.float32
        and not tf32
        and R % FP32_CUDA_CORE_ROW_MULTIPLE
    ):
        return False
    # Each GEMM is matched on its own, but the gate sums over all GEMMs on the copy, so a group is
    # rewritten all or nothing: once one passes, the rest see a smaller cost and pass too.
    cost = 0.0
    for gemm, M in gemms:
        cost += 2 * K * M / model.weight_reread_c
        if gemm.target is aten.addmm.default:
            cost += model.addmm_bias_cost * R * M
    return _copy_elements_saved(src, R, K) > cost


_copy = CallFunction(
    _VIEWS,
    CallFunction(
        aten.clone, KeywordArg("src"), memory_format=Ignored(), _users=MULTIPLE
    ),
    Ignored(),
    _users=MULTIPLE,
)


@register_graph_pattern(
    CallFunction(aten.mm, _copy, KeywordArg("w")),
    extra_check=should_rewrite,
    # pyrefly: ignore [bad-argument-type]
    pass_dict=patterns,
)
def strided_mm_to_bmm(match: Match, *, src, w):
    R = _batch_rows(src.meta["val"])
    if R is None:
        raise AssertionError("should_rewrite accepted a copy with no batch/row split")
    batched = _is_batched(src.meta["val"], R)

    def repl(src, w):
        x = src if batched else src.view(-1, R, src.shape[-1])
        w = w.expand(x.shape[0], *w.shape)
        return torch.bmm(x, w).view(-1, w.shape[-1])

    match.replace_by_example(repl, [src, w])
    counters["inductor"]["strided_mm_to_bmm"] += 1


@register_graph_pattern(
    CallFunction(aten.addmm, KeywordArg("bias"), _copy, KeywordArg("w")),
    extra_check=should_rewrite,
    # pyrefly: ignore [bad-argument-type]
    pass_dict=patterns,
)
def strided_addmm_to_baddbmm(match: Match, *, bias, src, w):
    R = _batch_rows(src.meta["val"])
    if R is None:
        raise AssertionError("should_rewrite accepted a copy with no batch/row split")
    batched = _is_batched(src.meta["val"], R)

    def repl(bias, src, w):
        x = src if batched else src.view(-1, R, src.shape[-1])
        w = w.expand(x.shape[0], *w.shape)
        return torch.baddbmm(bias, x, w).view(-1, w.shape[-1])

    match.replace_by_example(repl, [bias, src, w])
    counters["inductor"]["strided_mm_to_bmm"] += 1


def _gemms_on_copy(
    clone: torch.fx.Node, K: int
) -> list[tuple[torch.fx.Node, int]] | None:
    """(gemm, M) for each mm / addmm reading clone as its [P, K] activation; None if the copy has other uses."""
    dtype = clone.meta["val"].dtype
    gemms = []
    for view in clone.users:
        if view.target not in _VIEWS:
            return None
        view_val = view.meta["val"]
        if view_val.ndim != 2 or not statically_known_true(view_val.shape[1] == K):
            return None
        for gemm in view.users:
            if gemm.target not in _GEMMS or gemm.kwargs:
                return None
            if gemm.target is aten.addmm.default:
                bias, mat1, w = gemm.args
            else:
                bias = None
                mat1, w = gemm.args
            # w is view: mm(v, v) would keep the copy alive through w
            if mat1 is not view or w is view or not isinstance(w, torch.fx.Node):
                return None
            if w.meta["val"].dtype != dtype:
                return None
            M = w.meta["val"].shape[1]
            # the byte model compares sizes, so M (like K) must be static to not guard; an empty
            # GEMM has nothing to save, and the rewrite's view(-1, M) of its output would be ambiguous
            if not isinstance(M, int) or M == 0:
                return None
            # bmm reads w.expand(B, K, M) in place only if w is a layout cuBLAS takes as is (unit stride in
            # M or K); otherwise the bmm lowering copies the expanded weight into a [B, K, M] buffer
            ws0, ws1 = w.meta["val"].stride()
            known = statically_known_true
            if not (
                (known(ws1 == 1) and known(ws0 >= max(1, M)))
                or (known(ws0 == 1) and known(ws1 >= max(1, K)))
            ):
                return None
            if bias is not None:
                if not isinstance(bias, torch.fx.Node):
                    return None
                bias_val = bias.meta["val"]
                # the bias shapes that broadcast the same way against [P, M] and [B, R, M]
                bshape = bias_val.shape
                if not (
                    bias_val.dtype == dtype
                    and len(bshape) in (1, 2)
                    and known(bshape[-1] == M)
                    and (len(bshape) == 1 or known(bshape[0] == 1))
                ):
                    return None
            gemms.append((gemm, M))
    return gemms


def _batch_rows_and_layout(t: torch.Tensor) -> tuple[int, bool] | None:
    """
    (R, a_col_major) such that t views as [B, R, K] with a unit stride in K (row-major) or R
    (col-major), else bmm copies t anyway: t's leading dims split into a batch group and a row
    group that each merge into one stride. Never guards.
    """
    known = statically_known_true
    *lead, K = t.shape
    *lead_strides, k_stride = t.stride()
    dims = [(n, s) for n, s in zip(lead, lead_strides) if not known(n == 1)]
    if len(dims) < 2:
        return None
    merges = [known(s0 == s1 * n1) for (_, s0), (n1, s1) in itertools.pairwise(dims)]
    r_stride = dims[-1][1]
    for split in range(1, len(dims)):
        batch_merges = all(merges[: split - 1])
        row_merges = all(merges[split:])
        R = math.prod(n for n, _ in dims[split:])
        if not (isinstance(R, int) and batch_merges and row_merges):
            continue
        # cuBLAS / oneDNN read [R, K] in place with a unit stride in K (row-major) or in R
        # (column-major) and the other stride at least the row / column length (no overlap) and
        # 16-byte aligned like pad_mm's alignment (H100, bf16, R = 132: a 264-byte stride loses
        # 1.3-3.1x to the mm)
        align = 16 // t.element_size()
        if (
            known(k_stride == 1)
            and known(r_stride >= max(1, K))
            and known(r_stride % align == 0)
        ):
            return R, False
        if (
            known(r_stride == 1)
            and known(k_stride >= R)
            and known(k_stride % align == 0)
        ):
            return R, True
    return None


def _batch_rows(t: torch.Tensor) -> int | None:
    """
    R such that t views as [B, R, K] with a unit stride in K or R (else bmm copies t anyway).
    """
    split = _batch_rows_and_layout(t)
    return None if split is None else split[0]


def _known_contiguous(t: torch.Tensor) -> bool:
    # Tensor.is_contiguous() guards on symbolic sizes (and raises on unbacked ones)
    expected = 1
    for n, s in reversed(list(zip(t.shape, t.stride()))):
        if not statically_known_true(n == 1) and not statically_known_true(
            s == expected
        ):
            return False
        expected = expected * n
    return True


def _is_batched(t: torch.Tensor, R: int) -> bool:
    # t is already [B, R, K]: viewing it as [-1, R, K] again would guard on a symbolic B
    return t.dim() == 3 and statically_known_true(t.shape[1] == R)


def _copy_elements_saved(src: torch.fx.Node, R: int, K: int) -> int:
    """
    HBM elements per batch the copy of src costs, i.e. what removing it saves:
    - src comes from a pointwise kernel (through views):
      the copy fuses into that kernel, which then writes the contiguous layout directly. Free (0), unless
      src is also used elsewhere, in which case the copy is one extra write (R * K).
    - otherwise, including reductions: the copy is its own kernel, a read and a write (2 * R * K).
    """
    n: torch.fx.Node = src
    shared = len(src.users) > 1
    while isinstance(n.target, torch._ops.OpOverload) and is_view(n.target):
        n = n.args[0]  # pyrefly: ignore [bad-assignment]
        shared = shared or len(n.users) > 1
    # the other outputs of a multi-output op don't materialize this one, so shared is not updated
    if n.target is operator.getitem:
        n = n.args[0]  # pyrefly: ignore [bad-assignment]
    target = n.target
    tags = getattr(target, "tags", ())
    if torch.Tag.pointwise in tags and target not in lowering_fallbacks:
        return R * K if shared else 0
    return 2 * R * K
