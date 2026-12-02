"""The choice of the next token without storing the scores: ``linear(x,
weight).argmax(-1)`` for the rows of a batch that still run, in two
launches.

The vocabulary's product of a decode step writes rows x vocabulary scores
(16 x 50,257) that only an argmax reads. Here a warp takes one candidate
token at a time: its lanes request the candidate's row of the matrix at
once, then per running row the products with ``x`` and their sum; the
warp keeps its best candidate per running row, the block its warps' best,
and a second launch takes the best of the blocks.

    from torch.vm.library import rows_vocab
    token = rows_vocab.linear_argmax(x, weight, running)

``x`` [rows, K], ``weight`` [N, K] (a row per candidate, as an output
embedding has it), ``running`` [rows] bool or None (every row). The
result is the index of the greatest score per row, the lowest index among
equal scores, a NaN counting as the greatest (``argmax``'s rule); a row
that does not run gets 0. The scores are sums in another order than the
library's product makes them: two candidates whose scores differ by less
than the rounding of a sum may come out the other way round.

The kernel is float32, CUDA, for at most 16 rows and K a multiple of 4 up
to 1024; for other inputs PyTorch's own operators compute the result.
"""

from typing import Any

import torch
import torch.nn.functional as F
from torch.vm.library import _rows


__all__ = ["covers", "linear_argmax"]


CATALOG = [
    {
        "name": "torch.vm.library.rows_vocab.linear_argmax",
        "needs": "the next token from the last hidden state and the vocabulary's matrix when only an argmax reads the scores, for the rows that still run: linear_argmax(x, weight, running), where running is a bool [rows] of the rows to choose for (None: every row)",
        "knobs": {},
        "regime": "768 to 50,257 at 1 / 2 / 4 / 8 / 10 / 16 running rows of 16: 66.7 / 59.8 / 64.8 / 83.1 / 97.1 / 141.6 us on an H100, where the library's product and argmax take 97.8 us whatever runs: pays up to 8 running rows, which a decoding loop with early exit has in most of its steps",
        "guard": "PyTorch's own operators compute the result (0 in rows that do not run) for another device or dtype than float32 on CUDA, more than 16 rows, K no multiple of 4 or above 1024, a layout that is not row after row",
        "example": "library_greedy kernels masked",
    },
]

_SOURCE = (
    _rows.RUNNING_BITS
    + r"""
// vm_vocab_best: for the rows of x [M <= 16, K] that run and the candidates n of w [N, K], the greatest sum over k
// of x[row, k] * w[n, k] and its n (the lowest n among equal sums; NaN counts as the greatest). K is a multiple of
// 4, at most 128 * LOADS; x and w are 16-byte aligned. Block b has the candidates [b * NB, b * NB + NB). A warp
// takes one candidate at a time: every lane requests its parts of the candidate's row of w at once (four elements
// a load, LOADS loads), then per running row the products with x and their sum over the warp. Lane 0 keeps the
// warp's best candidate per running row in shared memory; the block's best per running row goes to part_v and
// part_i [blocks, 16] (in the order of the running rows).
// vm_rows_best: a block per row takes the best of the blocks' candidates; a row that does not run gets 0.
#define NONE 0x7fffffff
#define TAKES(w, j, v, i) ((j) != NONE && ((i) == NONE || ((w) != (w) ? ((v) == (v) || (j) < (i)) : ((v) == (v) && ((w) > (v) || ((w) == (v) && (j) < (i)))))))
extern "C" __global__ void vm_vocab_best(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ part_v, int* __restrict__ part_i,
                                         const unsigned char* __restrict__ running, int M, int K, int N, int NB, int masked)
{
    __shared__ float bv[32 * 16];
    __shared__ int bi[32 * 16];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x >> 5;
    RUNNING_BITS(bits, M, running, masked)
    const int count = __popc(bits);
    if (count == 0) return;
    if (lane == 0) {
        for (int i = 0; i < count; i++) {
            bv[warp * 16 + i] = 0.f;
            bi[warp * 16 + i] = NONE;
        }
    }
    const int quads = K / 4;
    const int n1 = blockIdx.x * NB + NB < N ? blockIdx.x * NB + NB : N;
    const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int n = blockIdx.x * NB + warp; n < n1; n += warps) {
        const float4* wr = (const float4*)(w + (long long)n * K);
        float4 wv[LOADS];
#ifdef EXACT
        for (int j = 0; j < LOADS; j++) wv[j] = wr[lane + 32 * j];
#else
        for (int j = 0; j < LOADS; j++) {
            const int q = lane + 32 * j;
            const float4 got = wr[q < quads ? q : quads - 1];
            wv[j] = q < quads ? got : zero;
        }
#endif
        unsigned left = bits;
        for (int i = 0; i < count; i++) {
            const float4* xr = (const float4*)(x + (long long)(__ffs(left) - 1) * K);
            left &= left - 1u;
            float a = 0.f;
            for (int j = 0; j < LOADS; j++) {
#ifdef EXACT
                const float4 xv = xr[lane + 32 * j];
#else
                const int q = lane + 32 * j;
                const float4 got = xr[q < quads ? q : quads - 1];
                const float4 xv = q < quads ? got : zero;
#endif
                a = fmaf(xv.x, wv[j].x, a);
                a = fmaf(xv.y, wv[j].y, a);
                a = fmaf(xv.z, wv[j].z, a);
                a = fmaf(xv.w, wv[j].w, a);
            }
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) {
                const float v = bv[warp * 16 + i];
                const int at = bi[warp * 16 + i];
                if (TAKES(a, n, v, at)) {
                    bv[warp * 16 + i] = a;
                    bi[warp * 16 + i] = n;
                }
            }
        }
    }
    __syncthreads();
    if (tid < count) {
        float v = bv[tid];
        int at = bi[tid];
        for (int u = 1; u < warps; u++) {
            if (TAKES(bv[u * 16 + tid], bi[u * 16 + tid], v, at)) {
                v = bv[u * 16 + tid];
                at = bi[u * 16 + tid];
            }
        }
        part_v[blockIdx.x * 16 + tid] = v;
        part_i[blockIdx.x * 16 + tid] = at;
    }
}

extern "C" __global__ void vm_rows_best(const float* __restrict__ part_v, const int* __restrict__ part_i, long long* __restrict__ out,
                                        const unsigned char* __restrict__ running, int B, int M, int masked)
{
    __shared__ float bv[32];
    __shared__ int bi[32];
    const int row = blockIdx.x, tid = threadIdx.x, T = blockDim.x, lane = tid & 31, warp = tid >> 5, warps = T >> 5;
    RUNNING_BITS(bits, M, running, masked)
    if (!((bits >> row) & 1u)) {
        if (tid == 0) out[row] = 0;
        return;
    }
    const int slot = __popc(bits & ((1u << row) - 1u));  // which of the running rows this row is
    float best = 0.f;
    int idx = NONE;
    for (int b = tid; b < B; b += T) {
        const float v = part_v[b * 16 + slot];
        const int at = part_i[b * 16 + slot];
        if (TAKES(v, at, best, idx)) {
            best = v;
            idx = at;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float v = __shfl_down_sync(0xffffffffu, best, o);
        const int at = __shfl_down_sync(0xffffffffu, idx, o);
        if (TAKES(v, at, best, idx)) {
            best = v;
            idx = at;
        }
    }
    if (lane == 0) {
        bv[warp] = best;
        bi[warp] = idx;
    }
    __syncthreads();
    if (warp == 0) {
        // The warps' bests, one a lane, then the best of them by shuffles.
        best = lane < warps ? bv[lane] : 0.f;
        idx = lane < warps ? bi[lane] : NONE;
        for (int o = 16; o > 0; o >>= 1) {
            const float v = __shfl_down_sync(0xffffffffu, best, o);
            const int at = __shfl_down_sync(0xffffffffu, idx, o);
            if (TAKES(v, at, best, idx)) {
                best = v;
                idx = at;
            }
        }
        if (lane == 0) out[row] = idx == NONE ? 0 : idx;
    }
}
"""
)

# Candidates and threads of a block of vm_vocab_best.
_CANDIDATES, _THREADS = 64, 512


def covers(x: Any, weight: Any) -> str | None:
    """Why the kernel does not take these tensors (or tensors the graph
    knows like these), or None. Device and layout are the launch's to look
    at (``linear_argmax``)."""
    if x.dtype != torch.float32 or weight.dtype != torch.float32:
        return "a dtype other than float32"
    if x.dim() != 2 or weight.dim() != 2 or x.shape[1] != weight.shape[1]:
        return "no product of a [rows, K] with the rows of a [N, K]"
    if not 1 <= x.shape[0] <= _rows.MAX_ROWS:
        return f"more than {_rows.MAX_ROWS} rows"
    if x.shape[1] % 4 or not 4 <= x.shape[1] <= 1024:
        return "inner positions that are no multiple of 4 up to 1024"
    if not 1 <= weight.shape[0] < (1 << 31) - 1:
        return "too many candidates"
    return None


def _launches(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if not x.is_cuda or weight.device != x.device or covers(x, weight) is not None:
        return False
    if not _rows.plain(x) or not _rows.plain(weight):
        return False
    return x.data_ptr() % 16 == 0 and weight.data_ptr() % 16 == 0


def _launch(x, weight, running):
    rows, k = x.shape
    n = weight.shape[0]
    running = _rows.mask_of(running, rows, x.device)
    blocks = -(-n // _CANDIDATES)
    part_v = torch.empty((blocks, 16), dtype=torch.float32, device=x.device)
    part_i = torch.empty((blocks, 16), dtype=torch.int32, device=x.device)
    out = torch.empty(rows, dtype=torch.long, device=x.device)
    mask, how = (x if running is None else running), _rows.masked(running)
    # EXACT: no lane's load is behind the row.
    define = f"LOADS {-(-k // 128)}" + (";EXACT" if k % 128 == 0 else "")
    _rows.kernel(x.device, _SOURCE, "vm_vocab_best", define)(
        grid=(blocks, 1, 1),
        block=(_THREADS, 1, 1),
        args=[x, weight, part_v, part_i, mask, rows, k, n, _CANDIDATES, how],
    )
    width = 32
    while width < 1024 and width < blocks:
        width *= 2
    _rows.kernel(x.device, _SOURCE, "vm_rows_best", define)(
        grid=(rows, 1, 1),
        block=(width, 1, 1),
        args=[part_v, part_i, out, mask, blocks, rows, how],
    )
    return out


@torch.library.custom_op("vmrows::linear_argmax", mutates_args=())
def linear_argmax(
    x: torch.Tensor, weight: torch.Tensor, running: torch.Tensor | None
) -> torch.Tensor:
    """``torch.nn.functional.linear(x, weight).argmax(-1)`` for the rows of
    ``x`` that ``running`` names (None: every row), without the products
    being stored; a row that does not run gets 0."""
    if not _launches(x, weight):
        return _rows.left_out(F.linear(x, weight).argmax(-1), running)
    return _launch(x, weight, running)


@linear_argmax.register_fake
def _(x, weight, running):
    return x.new_empty((x.shape[0],), dtype=torch.long)
