"""An attention with one query position over a key-value cache, for the
rows of a batch that still run: one launch.

A decode step's attention is one query position per row and head against
every slot of a cache of fixed size. As PyTorch's operators it is two
batched products with the scaling of all the keys, the mask and the softmax
between them; a compiler behind them makes two kernels of it that compute
every row. Here a block per (row, head) computes the scores of the slots
the mask lets through, their softmax and the weighted sum of the values,
for the rows that run.

    from torch.vm.library import rows_attention
    out = rows_attention.attention(query, keys, values, allowed, scale, True, running)

``query`` [rows, heads, 1, D], ``keys`` and ``values`` [rows, heads, slots,
D], ``allowed`` bool [rows or 1, heads or 1, 1, slots] (True: the query
reads the slot), ``scale`` the factor of the scores (``1 / sqrt(D)``),
``running`` [rows] bool or None (every row). The result is ``softmax(scale
* query @ keys^T + (0 where allowed else -inf)) @ values``, [rows, heads,
1, D]; a row that does not run gets zero. What a slot that is not allowed
holds does not matter (the operators add ``-inf`` to its score, which keeps
a NaN a NaN). ``safe`` says what a (row, head) with no allowed slot gets:
zeros (``_safe_softmax``) or NaN (a plain softmax). ``early`` (False): a
thread requests its first slot's key row and the values of its first 16
or 32 slots in front of its first barrier (the values are otherwise asked
for behind the softmax), where the mask allows the last of them, the
keys' rows are 16-byte aligned and a block has several threads an
element; a slot in front of an allowed one is then read whether or not it
is allowed (what it holds is not used); the same results bit for bit.

The kernel is float32, CUDA, for at most 16 rows, up to 8192 slots and D
up to 1024; for other inputs PyTorch's own operators compute the result.
"""

from typing import Any

import torch
from torch.vm.library import _rows


__all__ = ["attention", "covers"]


CATALOG = [
    {
        "name": "torch.vm.library.rows_attention.attention",
        "needs": "a decode step's attention (one query position over a cache of fixed size) for the rows that still run, in one launch: attention(query, keys, values, allowed, scale, safe, running, early=False), where scale is the factor of the scores, safe says that no allowed slot gives zeros instead of NaN, running is a bool [rows] of the rows to compute (None: every row), and early has a thread ask for its first key row and values in front of its first barrier (no result changes)",
        "knobs": {},
        "regime": "12 heads of 64 elements over 132 slots, 33 to 80 of them allowed, on an H100: 5.0 to 5.9 us at 1 to 8 running rows of 16 and 6.2 to 9.2 us at 16, where the compiler's two fused kernels for the same attention take 9.1 us in a step; in the decoding loop of DistilGPT2 10,116 new tokens/s with it against 9,675 without (one process, in turn); with early, six attentions between a step's products over a cache of 136 slots, a slot's key and value next to each other, us each at 1 / 4 / 8 / 16 running rows: 5.5 / 5.9 / 6.1 / 10.8 against 6.1 / 6.4 / 7.1 / 7.8 with 33 slots allowed and 6.1 / 6.5 / 7.0 / 13.1 against 7.3 / 7.6 / 8.7 / 10.5 with 80 (it costs where more than 11 rows run); in the greedy recipe 13,112 new tokens/s with early against 13,005 without",
        "guard": "PyTorch's own operators compute the result (zero in rows that do not run) for another device or dtype than float32 on CUDA, more than 16 rows, more than one query position, a mask that is no bool [rows or 1, heads or 1, 1, slots]",
        "example": "library_greedy mask",
    },
]

_SOURCE = r"""
#define NEG_INF __int_as_float(0xff800000)
// One block per (row, head): scores of the slots the mask lets through, their softmax, the weighted sum of the
// values. blockDim.x is a power of two. A row whose byte of `running` is 0 (masked != 0) gets zeros.
// A slot's D elements of k (and of v) are next to each other; a (row, head)'s slots are SK elements apart (SK ==
// D: slot after slot; more where keys and values share a tensor), rows and heads follow each other.
extern "C" __global__ void vm_rows_attention(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                             const unsigned char* __restrict__ mask, float* __restrict__ out,
                                             const unsigned char* __restrict__ running,
                                             int H, int S, int D, int q_stride_b, int mask_stride_b, int mask_stride_h, int masked,
                                             int safe, double scale_d, int SK)
{
    extern __shared__ float sh[];
    float* qs = sh;          // the query, D
    float* w = sh + D;       // scores, then weights, S
    float* red = w + S;      // a reduction, blockDim.x
    const int bh = blockIdx.x, b = bh / H, h = bh % H, tid = threadIdx.x, T = blockDim.x;
    if (masked && !running[b]) {
        for (int d = tid; d < D; d += T) out[(long long)bh * D + d] = 0.f;
        return;
    }
    const float scale = (float)scale_d;
    const float* qp = q + (long long)b * q_stride_b + (long long)h * D;
    const float* kp = k + (long long)bh * S * SK;
    const float* vp = v + (long long)bh * S * SK;
    const unsigned char* mp = mask + (long long)b * mask_stride_b + (long long)h * mask_stride_h;
#if defined(EARLY) && defined(DIM) && defined(VP)
#define EARLY_READS
    // What this thread reads of the cache first is requested here, in front of the first barrier (a request is a
    // wait, and the output waits for the values, which are otherwise asked for behind the softmax): its first
    // slot's key row where the mask allows that slot, and the values of its first 16 or 32 slots where the mask
    // allows the last of them (a cache that is filled in order allows the slots in front of an allowed one; a
    // slot among them that is not allowed is read, and what it holds is not used).
    float4 er[DIM / 4];
    unsigned char em = 0;
    if (tid < S) em = mp[tid];
    int early = 0;
    {
        const int at16 = tid / DIM + 15 * VP, at32 = tid / DIM + 31 * VP;
        if (at16 < S && mp[at16]) early = 16;
        if (at32 < S && mp[at32]) early = 32;
    }
    if (em) {
        const float4* first4 = (const float4*)(kp + (long long)tid * SK);
        for (int j = 0; j < DIM / 4; j++) er[j] = first4[j];
    }
    float ev[32];
    for (int j = 0; j < 32; j++) ev[j] = j < early ? vp[(long long)(tid / DIM + j * VP) * SK + tid % DIM] : 0.f;
#endif
    for (int d = tid; d < D; d += T) qs[d] = qp[d];
    __syncthreads();
    float mx = NEG_INF;
    for (int s = tid; s < S; s += T) {
        float score = NEG_INF;
#ifdef EARLY_READS
        if (s == tid ? em : mp[s]) {
#else
        if (mp[s]) {
#endif
            const float* row = kp + (long long)s * SK;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#ifdef DIM
            // The whole key row is requested before the first product: a thread waits for memory once, not once
            // per few elements.
            const float4* row4 = (const float4*)row;
            const float4* q4 = (const float4*)qs;
            float4 r[DIM / 4];
#ifdef EARLY_READS
            if (s == tid) {
                for (int j = 0; j < DIM / 4; j++) r[j] = er[j];
            } else {
                for (int j = 0; j < DIM / 4; j++) r[j] = row4[j];
            }
#else
            for (int j = 0; j < DIM / 4; j++) r[j] = row4[j];
#endif
            for (int j = 0; j < DIM / 4; j++) {
                const float4 qv = q4[j];
                a0 = fmaf(qv.x, r[j].x, a0);
                a1 = fmaf(qv.y, r[j].y, a1);
                a2 = fmaf(qv.z, r[j].z, a2);
                a3 = fmaf(qv.w, r[j].w, a3);
            }
            int d = DIM;
#else
            int d = 0;
#endif
            for (; d + 4 <= D; d += 4) {
                a0 = fmaf(qs[d], row[d], a0);
                a1 = fmaf(qs[d + 1], row[d + 1], a1);
                a2 = fmaf(qs[d + 2], row[d + 2], a2);
                a3 = fmaf(qs[d + 3], row[d + 3], a3);
            }
            for (; d < D; d++) a0 = fmaf(qs[d], row[d], a0);
            score = ((a0 + a1) + (a2 + a3)) * scale;
        }
        w[s] = score;
        mx = fmaxf(mx, score);
    }
    // The greatest score, and how far the slots that take part reach: within the warp by shuffles, across the
    // warps through shared memory.
    int reach = 0;
    for (int s = tid; s < S; s += T)
        if (mp[s]) reach = s + 1;
    for (int o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const int other = __shfl_xor_sync(0xffffffffu, reach, o);
        reach = other > reach ? other : reach;
    }
    int* reaches = (int*)(red + (T >> 5));
    if ((tid & 31) == 0) {
        red[tid >> 5] = mx;
        reaches[tid >> 5] = reach;
    }
    __syncthreads();
    for (int i = 0; i < (T >> 5); i++) {
        mx = fmaxf(mx, red[i]);
        reach = reaches[i] > reach ? reaches[i] : reach;
    }
    __syncthreads();
    float sum = 0.f;
    for (int s = tid; s < S; s += T) {
        float score = w[s];
        float e = (score == NEG_INF) ? 0.f : expf(score - mx);
        w[s] = e;
        sum += e;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((tid & 31) == 0) red[tid >> 5] = sum;
    __syncthreads();
    float total = 0.f;
    for (int i = 0; i < (T >> 5); i++) total += red[i];
    // No slot allowed: zeros where the graph's softmax is the safe one, else NaN, as the operators give.
    const float inv = total > 0.f ? 1.f / total : (safe ? 0.f : __int_as_float(0x7fc00000));
    __syncthreads();
#ifdef VP
    // Thread (element d, part): the slots part, part + VP, ... below `reach`, 32 of them requested at once.
    // T == VP * D.
    {
#ifdef DIM
        const int d = tid % DIM, part = tid / DIM;
#else
        const int d = tid % D, part = tid / D;
#endif
        float acc = 0.f;
        for (int s0 = part; s0 < reach; s0 += 32 * VP) {
            const int have = (reach - s0 + VP - 1) / VP;
            const float* pv = vp + (long long)s0 * SK + d;
            const float* pw = w + s0;
            float val[32], wt[32];
            for (int j = 0; j < 32; j++) {
#ifdef EARLY_READS
                val[j] = j < have ? (s0 == part && j < early ? ev[j] : pv[(long long)j * VP * SK]) : 0.f;
#else
                val[j] = j < have ? pv[(long long)j * VP * SK] : 0.f;
#endif
                wt[j] = j < have ? pw[j * VP] : 0.f;
            }
            for (int j = 0; j < 32; j++) acc = wt[j] != 0.f ? fmaf(wt[j], val[j], acc) : acc;
        }
        red[tid] = acc;
        __syncthreads();
        if (part == 0) {
            float all = 0.f;
            for (int i = 0; i < VP; i++) all += red[i * D + d];
            out[(long long)bh * D + d] = all * inv;
        }
    }
#else
    for (int d = tid; d < D; d += T) {
        float a0 = 0.f, a1 = 0.f;
        int s = 0;
        for (; s + 32 <= reach; s += 32) {
            float val[32];
            for (int j = 0; j < 32; j++) val[j] = vp[(long long)(s + j) * SK + d];
            for (int j = 0; j < 32; j += 2) {
                const float e0 = w[s + j], e1 = w[s + j + 1];
                if (e0 != 0.f) a0 = fmaf(e0, val[j], a0);
                if (e1 != 0.f) a1 = fmaf(e1, val[j + 1], a1);
            }
        }
        for (; s < reach; s++) {
            const float e0 = w[s];
            if (e0 != 0.f) a0 = fmaf(e0, vp[(long long)s * SK + d], a0);
        }
        out[(long long)bh * D + d] = (a0 + a1) * inv;
    }
#endif
}
"""


def covers(query: Any, keys: Any, values: Any, allowed: Any) -> str | None:
    """Why the kernel does not take an attention of these tensors (or of
    tensors the graph knows like these), or None. Device and layout are
    the launch's to look at (``attention``)."""
    if not (query.dtype == keys.dtype == values.dtype == torch.float32):
        return "a dtype other than float32"
    if not (query.dim() == keys.dim() == values.dim() == 4) or query.shape[2] != 1:
        return "no attention of one query position per row and head"
    rows, heads, _, d = query.shape
    if (
        tuple(keys.shape[:2]) != (rows, heads)
        or keys.shape[3] != d
        or values.shape != keys.shape
    ):
        return "keys or values that are no [rows, heads, slots, D]"
    if not 1 <= rows <= _rows.MAX_ROWS:
        return f"more than {_rows.MAX_ROWS} rows"
    if not (1 <= keys.shape[2] <= 8192 and 1 <= d <= 1024):
        return "more than 8192 slots or an element count above 1024"
    if allowed.dtype != torch.bool or allowed.dim() != 4:
        return "a mask that is no bool [rows or 1, heads or 1, 1, slots]"
    fits = allowed.shape[0] in (1, rows) and allowed.shape[1] in (1, heads)
    if not fits or allowed.shape[2] != 1 or allowed.shape[3] != keys.shape[2]:
        return "a mask that is no bool [rows or 1, heads or 1, 1, slots]"
    return None


def _slots(t: torch.Tensor) -> bool:
    """Whether ``t`` [rows, heads, slots, D] is as the kernel reads keys and
    values: a slot's elements next to each other, the slots of a (row,
    head) a fixed number of elements apart (a multiple of 4, at least D),
    rows and heads one after the other."""
    if t.is_conj() or t.is_neg():
        return False
    rows, heads, slots, d = t.shape
    apart = t.stride(2) if slots > 1 else d
    if (d > 1 and t.stride(3) != 1) or apart < d or apart % 4:
        return False
    if heads > 1 and t.stride(1) != slots * apart:
        return False
    return rows == 1 or t.stride(0) == heads * slots * apart


def _launches(query, keys, values, allowed) -> bool:
    if not query.is_cuda or covers(query, keys, values, allowed) is not None:
        return False
    if any(t.device != query.device for t in (keys, values, allowed)):
        return False
    if not (_slots(keys) and _slots(values) and keys.stride(2) == values.stride(2)):
        return False
    if query.is_conj() or query.is_neg() or allowed.is_conj() or allowed.is_neg():
        return False
    rows, heads, _, d = query.shape
    # The query may be a slice of a wider tensor: its rows apart, each
    # row's heads and elements next to each other.
    if not ((d == 1 or query.stride(3) == 1) and (heads == 1 or query.stride(1) == d)):
        return False
    if rows > 1 and query.stride(0) < heads * d:
        return False
    return allowed.shape[3] == 1 or allowed.stride(3) == 1


def _reference(query, keys, values, allowed, scale, safe):
    scores = (query @ keys.transpose(-2, -1)) * scale
    scores = scores + torch.where(allowed, 0.0, float("-inf"))
    weights = scores.softmax(-1)
    if safe:
        weights = torch.where(allowed.any(-1, keepdim=True), weights, 0.0)
    return weights @ values


def _launch(query, keys, values, allowed, scale, safe, running, early=False):
    rows, heads, _, d = query.shape
    slots = keys.shape[2]
    out = torch.empty((rows, heads, 1, d), dtype=query.dtype, device=query.device)
    running = _rows.mask_of(running, rows, query.device)
    # A thread per slot up to 256 (at least one per element of a head); a
    # whole key row requested at once where rows are 16-byte aligned; 4
    # threads an element in the weighted sum where a block has them.
    threads = 64
    while threads < min(max(d, slots), 256):
        threads *= 2
    defines = []
    if d % 4 == 0 and d <= 256 and keys.data_ptr() % 16 == 0:
        defines.append(f"DIM {d}")
    if d <= 64 and 256 % d == 0:
        threads = 256
        defines.append(f"VP {256 // d}")
    elif threads % d == 0 and threads // d >= 2:
        defines.append(f"VP {threads // d}")
    if early and len(defines) == 2:
        defines.append("EARLY")
    made = _rows.kernel(query.device, _SOURCE, "vm_rows_attention", ";".join(defines))
    made(
        grid=(rows * heads, 1, 1),
        block=(threads, 1, 1),
        shared_mem=4 * (d + slots + threads),
        args=[
            query,
            keys,
            values,
            allowed,
            out,
            query if running is None else running,
            heads,
            slots,
            d,
            query.stride(0) if rows > 1 else 0,
            allowed.stride(0) if allowed.shape[0] == rows and rows > 1 else 0,
            allowed.stride(1) if allowed.shape[1] == heads and heads > 1 else 0,
            int(running is not None),
            int(bool(safe)),
            float(scale),
            keys.stride(2) if slots > 1 else d,
        ],
    )
    return out


@torch.library.custom_op("vmrows::attention", mutates_args=())
def attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    allowed: torch.Tensor,
    scale: float,
    safe: bool,
    running: torch.Tensor | None,
    early: bool = False,
) -> torch.Tensor:
    """``softmax(scale * query @ keys^T + (0 where allowed else -inf)) @
    values`` for one query position per row and head, for the rows that
    ``running`` names (None: every row); the other rows of the result are
    zero. ``safe``: a (row, head) with no allowed slot gives zeros (else
    NaN, as a plain softmax does). ``early``: a thread requests what it
    reads of the cache first in front of its first barrier (no result
    changes)."""
    if not _launches(query, keys, values, allowed):
        made = _reference(query, keys, values, allowed, scale, safe)
        return _rows.left_out(made, running)
    return _launch(query, keys, values, allowed, scale, safe, running, early)


@attention.register_fake
def _(query, keys, values, allowed, scale, safe, running, early=False):
    return query.new_empty(query.shape)
