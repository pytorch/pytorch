# mypy: allow-untyped-defs
"""
Runtime hot-row pre-aggregation for 2-D row scatter-adds
(``out.index_add_(0, index, src)``) that ``partitioned_scatter`` skips when
copy buffers exceed the memory budget or average contention is low.

Three launches run back-to-back with no host synchronization or autotuning:
1. ``_probe_hot_rows_kernel`` samples ``S`` strided entries of ``index`` in one
   program and records up to ``K`` hot rows exceeding both an absolute batch
   share and 8x the uniform expectation (0 when inputs are uniform/low-skew).
2. ``_flat_when_cold_kernel`` runs the 1-D flat atomic scatter when ``n_hot == 0``
   and exits immediately when ``n_hot > 0``.
3. ``_hot_when_skewed_kernel`` accumulates hot rows in fp32 registers and flushes
   each once per program when ``n_hot > 0``, exiting immediately when ``n_hot == 0``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.library import wrap_triton


if TYPE_CHECKING:
    import triton
    import triton.language as tl
else:
    from torch._inductor.runtime.triton_compat import tl, triton


_S = 1024
_C = 64
_K = 8
# Out of S=1024 samples: 44 ~= 4.3% per hot row; 85 ~= 8.3% peak when D > 128;
# 96 ~= 9.4% peak for multi-hot power-law tails when D < 128 (90 on ROCm).
_MIN_COUNT = 44
_PEAK_WIDE = 85
_PEAK_MULTI_NARROW = 96
_PEAK_ROCM = 90


@triton.jit
def _probe_hot_rows_kernel(
    idx_ptr,
    hot_ptr,
    N,
    R,
    stride_idx,
    sample_stride,
    cand_stride,
    S: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
    MIN_COUNT: tl.constexpr,
    PEAK_WIDE: tl.constexpr,
    PEAK_MULTI_NARROW: tl.constexpr,
    PEAK_ROCM: tl.constexpr,
    WIDE_D: tl.constexpr,
    NARROW_D: tl.constexpr,
    IS_ROCM: tl.constexpr,
    WRAP_NEG: tl.constexpr,
):
    n64 = N.to(tl.int64)
    r64 = R.to(tl.int64)
    s = tl.arange(0, S).to(tl.int64) * sample_stride
    m_s = s < n64
    smp = tl.load(idx_ptr + s * stride_idx, mask=m_s, other=0).to(tl.int64)
    if WRAP_NEG:
        smp = tl.where(smp < 0, smp + r64, smp)
    smp = tl.where(m_s & (smp >= 0) & (smp < r64), smp, -1)

    c = tl.arange(0, C)
    cp = c.to(tl.int64) * cand_stride
    m_c = cp < n64
    cand = tl.load(idx_ptr + cp * stride_idx, mask=m_c, other=0).to(tl.int64)
    if WRAP_NEG:
        cand = tl.where(cand < 0, cand + r64, cand)
    cand = tl.where(m_c & (cand >= 0) & (cand < r64), cand, -2)

    cnt = tl.sum((cand[:, None] == smp[None, :]).to(tl.int32), 1)
    dup = (cand[:, None] == cand[None, :]) & (c[None, :] < c[:, None])
    earlier = tl.sum(dup.to(tl.int32), 1)

    eff_s = tl.minimum(n64, S).to(tl.int32)
    row_floor = tl.maximum(6, (MIN_COUNT * eff_s) // S)
    uni_floor = ((8 * eff_s).to(tl.int64) // tl.maximum(r64, 1)).to(tl.int32)
    thresh = tl.maximum(row_floor, uni_floor)

    sel = (earlier == 0) & (cnt >= thresh) & (cand >= 0)
    raw_n_hot = tl.sum(sel.to(tl.int32), 0)
    max_cnt = tl.max(tl.where(sel, cnt, 0), 0)
    if IS_ROCM:
        rocm_floor = tl.maximum(8, (PEAK_ROCM * eff_s) // S)
        sel = sel & (raw_n_hot == 1) & (max_cnt >= rocm_floor)
    else:
        if WIDE_D:
            peak_floor = tl.maximum(8, (PEAK_WIDE * eff_s) // S)
            sel = sel & (max_cnt >= peak_floor)
        if NARROW_D:
            multi_floor = tl.maximum(10, (PEAK_MULTI_NARROW * eff_s) // S)
            sel = sel & ((raw_n_hot < 2) | (max_cnt >= multi_floor))

    slot = tl.cumsum(sel.to(tl.int32), 0) - 1
    kk = tl.arange(0, K)
    hit = (slot[None, :] == kk[:, None]) & sel[None, :]
    hot = tl.sum(tl.where(hit, cand[None, :] + 1, 0), 1) - 1
    n_hot = tl.sum((hot >= 0).to(tl.int64), 0)
    tl.store(hot_ptr, n_hot)
    tl.store(hot_ptr + 1 + kk, hot)


@triton.jit
def _flat_when_cold_kernel(
    idx_ptr,
    src_ptr,
    hot_ptr,
    out_ptr,
    N,
    R,
    stride_idx,
    stride_src,
    stride_out,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    UNROLL: tl.constexpr,
    INT64: tl.constexpr,
    IDX_CONTIG: tl.constexpr,
    SRC_CONTIG: tl.constexpr,
    OUT_CONTIG: tl.constexpr,
    EVICT: tl.constexpr,
    WRAP_NEG: tl.constexpr,
    ASSERT_OOB: tl.constexpr,
):
    if tl.load(hot_ptr) == 0:
        pid = tl.program_id(0)
        r64 = R.to(tl.int64)
        for u in tl.static_range(UNROLL):
            bid = pid * UNROLL + u
            if INT64:
                offs = bid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            else:
                offs = bid * BLOCK + tl.arange(0, BLOCK)
            row = offs // D
            col = offs % D
            m = row < N
            idx_off = row if IDX_CONTIG else row.to(tl.int64) * stride_idx
            src = src_ptr + offs if SRC_CONTIG else src_ptr + row * stride_src + col
            idx = tl.load(
                idx_ptr + idx_off, mask=m, other=0, eviction_policy="evict_last"
            ).to(tl.int64)
            if EVICT:
                v = tl.load(src, mask=m, other=0.0, eviction_policy="evict_first")
            else:
                v = tl.load(src, mask=m, other=0.0)
            if WRAP_NEG:
                idx = tl.where(idx < 0, idx + r64, idx)
            in_bounds = (idx >= 0) & (idx < r64)
            if ASSERT_OOB:
                tl.device_assert(in_bounds | (~m), "index out of bounds")
            valid = m & in_bounds
            dst = (
                out_ptr + idx * D + col
                if OUT_CONTIG
                else out_ptr + idx * stride_out + col
            )
            tl.atomic_add(
                dst, v.to(out_ptr.dtype.element_ty), mask=valid, sem="relaxed"
            )


@triton.jit
def _hot_when_skewed_kernel(
    idx_ptr,
    src_ptr,
    hot_ptr,
    out_ptr,
    N,
    R,
    ntiles,
    stride_idx,
    stride_src,
    stride_out,
    D: tl.constexpr,
    DB: tl.constexpr,
    RB: tl.constexpr,
    K: tl.constexpr,
    IDX_CONTIG: tl.constexpr,
    WRAP_NEG: tl.constexpr,
    ASSERT_OOB: tl.constexpr,
):
    n_hot = tl.load(hot_ptr).to(tl.int32)
    if n_hot > 0:
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        r64 = R.to(tl.int64)
        cols = tl.program_id(1) * DB + tl.arange(0, DB)
        cm = cols < D
        kk = tl.arange(0, K)
        acc = tl.zeros([K, DB], dtype=tl.float32)
        for t in tl.range(pid, ntiles, nprog):
            rows = t.to(tl.int64) * RB + tl.arange(0, RB)
            m = rows < N
            idx_off = rows if IDX_CONTIG else rows * stride_idx
            idx = tl.load(idx_ptr + idx_off, mask=m, other=0).to(tl.int64)
            if WRAP_NEG:
                idx = tl.where(idx < 0, idx + r64, idx)
            in_bounds = (idx >= 0) & (idx < r64)
            if ASSERT_OOB:
                tl.device_assert(in_bounds | (~m), "index out of bounds")
            valid = m & in_bounds
            src = src_ptr + rows[:, None] * stride_src + cols[None, :]
            v = tl.load(src, mask=valid[:, None] & cm[None, :], other=0.0).to(
                tl.float32
            )
            cold = valid
            for k in range(n_hot):
                hk = tl.load(hot_ptr + 1 + k)
                hit_k = (idx == hk) & cold
                cold = cold & ~hit_k
                part = tl.sum(tl.where(hit_k[:, None], v, 0.0), 0)
                acc += tl.where(kk[:, None] == k, part[None, :], 0.0)
            dst = out_ptr + idx[:, None] * stride_out + cols[None, :]
            tl.atomic_add(
                dst,
                v.to(out_ptr.dtype.element_ty),
                mask=cold[:, None] & cm[None, :],
                sem="relaxed",
            )
        # Triton TR003: mask vector load by active hot-row count.
        hot = tl.load(hot_ptr + 1 + kk, mask=kk < n_hot, other=-1)
        hm = (kk < n_hot) & (hot >= 0) & (hot < r64)
        dst = out_ptr + hot[:, None] * stride_out + cols[None, :]
        tl.atomic_add(
            dst,
            acc.to(out_ptr.dtype.element_ty),
            mask=hm[:, None] & cm[None, :],
            sem="relaxed",
        )


def _int64(
    n: int, r: int, d: int, index: torch.Tensor, src: torch.Tensor, out: torch.Tensor
) -> bool:
    return (
        max(
            n * abs(index.stride(0)),
            n * max(src.stride(0), d),
            r * out.stride(0),
        )
        >= 2**31 - 4096
    )


def rewrite_supported(
    device: torch.device, out_dtype: torch.dtype, rows: int, d: int, n: int
) -> bool:
    """Supported on ROCm and CUDA sm80+ for fp32 outputs or narrow floats widened to fp32."""
    if device.type != "cuda":
        return False
    if torch.version.hip is None and torch.cuda.get_device_capability(device) < (8, 0):
        return False
    if out_dtype == torch.float32:
        return True
    from torch._inductor import config

    return (
        config.partitioned_scatter_fp32_accumulation
        and out_dtype in (torch.bfloat16, torch.float16)
        and 2 * rows * d <= n * d
    )


def _supported_tensors(
    out_dtype: torch.dtype,
    rows: int,
    d: int,
    index: torch.Tensor,
    src: torch.Tensor,
) -> bool:
    return (
        src.is_cuda
        and index.is_cuda
        and index.dim() == 1
        and index.numel() > 0
        and src.dim() == 2
        and src.shape == (index.numel(), d)
        and src.stride(1) == 1
        and src.is_floating_point()
        and out_dtype in (torch.float32, torch.bfloat16, torch.float16)
        and rows > 0
        and d > 0
    )


def _use_fp32_buffer(out_dtype: torch.dtype) -> bool:
    if out_dtype == torch.float32:
        return False
    from torch._inductor import config
    from torch._inductor.utils import needs_fallback_due_to_atomic_add_limitations

    return config.partitioned_scatter_fp32_accumulation or (
        needs_fallback_due_to_atomic_add_limitations(out_dtype)
    )


def _run_hot_row_scatter(
    out: torch.Tensor, index: torch.Tensor, src: torch.Tensor, wrap_neg: bool
) -> None:
    from torch._inductor import config

    n = index.numel()
    r, d = out.shape
    device = out.device
    stride_idx = index.stride(0)
    idx_contig = stride_idx == 1
    is_rocm = torch.version.hip is not None
    assert_oob = config.assert_indirect_indexing and not is_rocm

    # Citrine C3: allocate probe buffer directly on target device.
    hot_buf = torch.empty((_K + 1,), dtype=torch.int64, device=device)

    sample_stride = max(1, n // _S)
    cand_stride = max(1, n // _C)
    wrap_triton(_probe_hot_rows_kernel)[(1,)](
        index,
        hot_buf,
        n,
        r,
        stride_idx,
        sample_stride,
        cand_stride,
        S=_S,
        C=_C,
        K=_K,
        MIN_COUNT=_MIN_COUNT,
        PEAK_WIDE=_PEAK_WIDE,
        PEAK_MULTI_NARROW=_PEAK_MULTI_NARROW,
        PEAK_ROCM=_PEAK_ROCM,
        WIDE_D=d > 128,
        NARROW_D=d < 128,
        IS_ROCM=is_rocm,
        WRAP_NEG=wrap_neg,
        num_warps=4,
    )

    sms = torch.cuda.get_device_properties(device).multi_processor_count
    sm80 = not is_rocm and torch.cuda.get_device_capability(device)[0] == 8
    block = 256 if sm80 else 512
    unroll = 8 if (not sm80 and n * d >= (1 << 24)) else 1
    flat_warps = 8
    nblocks = max(1, triton.cdiv(n * d, block * unroll))
    wrap_triton(_flat_when_cold_kernel)[(nblocks,)](
        index,
        src,
        hot_buf,
        out,
        n,
        r,
        stride_idx,
        src.stride(0),
        out.stride(0),
        D=d,
        BLOCK=block,
        UNROLL=unroll,
        INT64=_int64(n, r, d, index, src, out),
        IDX_CONTIG=idx_contig,
        SRC_CONTIG=not sm80 and src.stride(0) == d,
        OUT_CONTIG=not sm80 and out.stride(0) == d,
        EVICT=sm80,
        WRAP_NEG=wrap_neg,
        ASSERT_OOB=assert_oob,
        num_warps=flat_warps,
    )

    rb = 64 if is_rocm else 16
    hot_warps = 4 if is_rocm else 2
    db = max(16, min(triton.next_power_of_2(d), 128))
    nd = triton.cdiv(d, db)
    ntiles = triton.cdiv(n, rb)
    hot_progs = max(1, min(ntiles, max(1, (sms * 8) // nd)))
    wrap_triton(_hot_when_skewed_kernel)[(hot_progs, nd)](
        index,
        src,
        hot_buf,
        out,
        n,
        r,
        ntiles,
        stride_idx,
        src.stride(0),
        out.stride(0),
        D=d,
        DB=db,
        RB=rb,
        K=_K,
        IDX_CONTIG=idx_contig,
        WRAP_NEG=wrap_neg,
        ASSERT_OOB=assert_oob,
        num_warps=hot_warps,
    )


def _eager_fallback(
    out: torch.Tensor, index: torch.Tensor, src: torch.Tensor, wrap_neg: bool
) -> torch.Tensor:
    src_cast = src.to(out.dtype)
    if wrap_neg:
        return out.index_put_((index,), src_cast, accumulate=True)
    return out.index_add_(0, index, src_cast)


def hot_row_scatter_zeros(
    index: torch.Tensor,
    src: torch.Tensor,
    rows: int,
    cols: int,
    dtype: torch.dtype,
    wrap_neg: bool = False,
) -> torch.Tensor:
    """``zeros(rows, cols, dtype=dtype)`` accumulated with ``(index, src)``."""
    if not _supported_tensors(dtype, rows, cols, index, src):
        out = torch.zeros((rows, cols), dtype=dtype, device=src.device)
        return _eager_fallback(out, index, src, wrap_neg)
    acc_fp32 = _use_fp32_buffer(dtype)
    acc_dtype = torch.float32 if acc_fp32 else dtype
    # Citrine C3: allocate directly on device.
    out = torch.zeros((rows, cols), dtype=acc_dtype, device=src.device)
    _run_hot_row_scatter(out, index, src, wrap_neg)
    return out.to(dtype) if acc_fp32 else out


def hot_row_index_add_(
    out: torch.Tensor,
    index: torch.Tensor,
    src: torch.Tensor,
    wrap_neg: bool = False,
) -> torch.Tensor:
    """In-place row scatter-add into ``out``."""
    if (
        out.dim() != 2
        or out.stride(1) != 1
        or not _supported_tensors(out.dtype, out.shape[0], out.shape[1], index, src)
    ):
        return _eager_fallback(out, index, src, wrap_neg)
    if _use_fp32_buffer(out.dtype):
        # Citrine C3: allocate directly on device.
        acc = torch.zeros(out.shape, dtype=torch.float32, device=out.device)
        _run_hot_row_scatter(acc, index, src, wrap_neg)
        return out.add_(acc)
    _run_hot_row_scatter(out, index, src, wrap_neg)
    return out
