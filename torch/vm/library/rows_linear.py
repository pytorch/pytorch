"""The matrix product of the rows of a batch that still run: ``x @ weight
+ bias`` for an ``x`` of at most 16 rows, computed for the rows a mask
names, in one launch.

The library's product takes the same time for 16 rows as for one. A
decoding loop that keeps its finished sequences in their rows has a few
running rows in most of its steps; a kernel that computes those rows only
is left with reading the weight.

    from torch.vm.library import rows_linear
    y = rows_linear.linear(x, weight, bias, False, running)

``x`` [rows, K], ``weight`` [K, N] (a row per inner position, as GPT-2's
projections have it), ``bias`` [N] or None, ``gelu``: the tanh form of
GELU on the result, ``running`` [rows] bool or None (every row). A row
that does not run is not computed: its row of the result is zero (never
what was in memory: a value that is not finite, written on into a cache,
would reach the rows that run through an additive mask).

Two kernels (float32, CUDA; compiled by NVRTC at their first launch).
``fours`` (the default), for a weight whose rows are 16-byte aligned (N a
multiple of 4): a thread has four columns of the result next to each other
and at most 16 inner positions; it requests its weights once, a load per
four of them, and keeps them for every group of four running rows, so each
weight is read once whatever number of rows runs, by a quarter of the loads.
``crowded`` (0: never) is from how many running rows on a thread requests
a group's rows of ``x`` before the first product instead of row by row,
which pays when most rows run and costs with one or two; ``loads_first``
has a thread request its weights before it reads which rows run (the mask
is written by the step before: read first, it is a wait in front of the
launch's own reads). The other kernel
(``fours=False``, and where the first does not launch): a block has 16 or 8
columns; the running rows are taken four at a time by a thread, and the
block's warps share the inner positions, so a thread adds up as few inner
positions as the count of running rows allows, 16 at a time. Neither changes
what is computed. For inputs they do not cover (another device or dtype,
more than 16 rows, K no multiple of 4, a layout that is not row after row)
PyTorch's own operators compute the result, with zero in the rows that do
not run.
"""

import math
from typing import Any

import torch
from torch.vm.library import _rows


__all__ = ["covers", "linear"]


CATALOG = [
    {
        "name": "torch.vm.library.rows_linear.linear",
        "needs": "a layer's products when few rows of the batch still run (the library's product costs the same for 16 rows as for one): linear(x, weight, bias, gelu, running, fours=True, crowded=0, loads_first=False), where running is a bool [rows] of the rows to compute (None: every row), gelu asks for the tanh form of GELU on the result, and the last three choose how the kernel reads (no result changes)",
        "knobs": {},
        "regime": "a decode step's 24 products of DistilGPT2 (768 to 2304, 768, 3072; 3072 to 768; six layers, each weight read from memory, one CUDA graph) at 1 / 2 / 4 / 8 / 12 / 16 running rows of 16 on an H100: 126 / 136 / 161 / 212 / 263 / 320 us with four columns a thread (fours) against 138 / 148 / 168 / 215 / 274 / 321 us without; with crowded=5 134 / 145 / 168 / 201 / 242 / 289 us (the same with 8); with loads_first 128 / 138 / 163 / 215 / 266 / 321 us; the library's four products of a layer take 49 us in a step whatever runs",
        "guard": "PyTorch's own operators compute the result (zero in rows that do not run) for another device or dtype than float32 on CUDA, more than 16 rows, K no multiple of 4, a layout that is not row after row",
        "example": "library_greedy kernels masked",
    },
]

_SOURCE = (
    _rows.RUNNING_BITS
    + r"""
// y = act(x @ w + bias) for the rows of x that run: x [M <= 16, K] (rows next to each other, 16-byte aligned, K a
// multiple of 4), w [K, N] (rows of w are inner positions), y [M, N]; mask [M] bytes (flags & 16; flags & 32: 16
// bytes readable as two words): a row whose byte is 0 is not computed and its row of y is zero. A block has
// CW columns of y (lane l: column l % CW, and the (l / CW)-th of the warp's 32 / CW parts of the inner positions).
// The rows that run are taken R at a time: with `count` of them the block's warps are split into ceil(count / R)
// groups of rows, and a group's warps share the inner positions among them, so a thread adds up as few inner
// positions as the count allows, UNIT at a time (UNIT weights requested, then per row UNIT / 4 loads of four
// elements of x and UNIT products). A column's sums are added up in the warp, then across the warps through shared
// memory, then + bias, + the tanh GELU.
#define NEWGELU(v) (0.5f * (v) * (1.f + tanhf(0.7978845608028654f * ((v) + 0.044715f * ((v) * (v) * (v))))))
extern "C" __global__ void vm_rows_linear(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,
                                          float* __restrict__ y, const unsigned char* __restrict__ mask,
                                          int M, int K, int N, int CW, int flags)
{
    extern __shared__ float part[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x >> 5;
    RUNNING_BITS(bits, M, mask, (flags & 32) ? 2 : ((flags & 16) ? 1 : 0))
    const int count = __popc(bits);
    // The rows that do not run get zeros: a row of y is then never what was in memory before (a value that is
    // not finite, written on into a cache, would reach the rows that run through an additive mask).
    {
        const unsigned idle = ~bits & ((M) >= 32 ? 0xffffffffu : (1u << (M)) - 1u);
        const int rest = __popc(idle), CWL = (flags >> 8) & 15;
        for (int o = tid; o < (rest << CWL); o += blockDim.x) {
            const int i = o >> CWL, nn = blockIdx.x * CW + (o & (CW - 1));
            if (nn < N) {
                unsigned left = idle;
                for (int t = 0; t < i; t++) left &= left - 1u;
                y[(long long)(__ffs(left) - 1) * N + nn] = 0.f;
            }
        }
    }
    if (count == 0) return;
    // CW = 1 << LC columns a block. `groups` groups of rows; a warp's group and its place in it by the reciprocal
    // of `groups` in 16 bits (exact for up to 64 warps and 16 groups) instead of two divisions in every thread.
    const int LC = (flags >> 8) & 15;
    const int groups = (count + R - 1) / R;
    const unsigned recip = groups == 1 ? 65536u : groups == 2 ? 32768u : groups == 4 ? 16384u : groups == 8 ? 8192u : 65536u / (unsigned)groups + 1u;
    const int JW = (int)(((unsigned)warps * recip) >> 16);   // warps of a group (warps >= 16 / R: at least one)
    const int jw = (int)(((unsigned)warp * recip) >> 16), g = warp - jw * groups;
    const int LP = 5 - LC;                              // 32 / CW parts of the inner positions in a warp
    const int share = JW << LP;                         // threads of a column and group
    int KC = (K + share - 1) / share;                   // inner positions a thread
    KC = (KC + UNIT - 1) / UNIT * UNIT;
    const int col = lane & (CW - 1), sub = lane >> LC;
    const int n = blockIdx.x * CW + col;
    const int k0 = ((jw << LP) + sub) * KC;
    const int k1 = k0 + KC < K ? k0 + KC : K;
    const int mine = jw < JW ? (count - g * R < R ? count - g * R : R) : 0;   // rows of this thread
    float acc[R];
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    // The column's bias is asked for with the weights (a thread writes its own column): read at the end, it would
    // be one more wait for memory.
    float bn = 0.f;
    if (n < N && (flags & 1)) bn = bias[n];
    if (n < N && mine > 0) {
        const float* wp = w + n;
        const float* xr[R];
        {
            unsigned left = bits;  // the running rows from this thread's first on
            for (int i = 0; i < g * R; i++) left &= left - 1u;
            for (int r = 0; r < R; r++) {
                xr[r] = x + (long long)(__ffs(left) - 1) * K;
                if (r + 1 < mine) left &= left - 1u;
            }
        }
        int k = k0;
        for (; k + UNIT <= k1; k += UNIT) {
            float wv[UNIT];
            for (int j = 0; j < UNIT; j++) wv[j] = wp[(long long)(k + j) * N];
            for (int r = 0; r < R; r++) {
                if (r < mine) {
                    const float4* xp = (const float4*)(xr[r] + k);
                    float a = acc[r];
                    for (int j = 0; j < UNIT / 4; j++) {
                        const float4 v = xp[j];
                        a = fmaf(v.x, wv[4 * j], a);
                        a = fmaf(v.y, wv[4 * j + 1], a);
                        a = fmaf(v.z, wv[4 * j + 2], a);
                        a = fmaf(v.w, wv[4 * j + 3], a);
                    }
                    acc[r] = a;
                }
            }
        }
        for (; k < k1; k++) {
            const float w0 = wp[(long long)k * N];
            for (int r = 0; r < R; r++)
                if (r < mine) acc[r] = fmaf(xr[r][k], w0, acc[r]);
        }
    }
    for (int o = CW; o < 32; o <<= 1)
        for (int r = 0; r < R; r++) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], o);
    if (sub == 0 && jw < JW) {
        float* to = part + ((jw * CW + col) * groups + g) * R;
        for (int r = 0; r < R; r++) to[r] = acc[r];
    }
    __syncthreads();
    for (int o = tid; o < count * CW; o += blockDim.x) {
        const int i = o >> LC, c = o & (CW - 1), nn = blockIdx.x * CW + c;
        if (nn < N) {
            float v = 0.f;
            for (int j = 0; j < JW; j++) v += part[(j * CW + c) * groups * R + i];
            v += bn;  // nn is this thread's column: the columns of a block divide 32
            if (flags & 2) v = NEWGELU(v);
            unsigned left = bits;  // the i-th running row
            for (int t = 0; t < i; t++) left &= left - 1u;
            y[(long long)(__ffs(left) - 1) * N + nn] = v;
        }
    }
}
"""
)

_SOURCE4 = (
    _rows.RUNNING_BITS
    + r"""
// vm_rows_linear with four columns of y a thread, for a weight and a result whose rows are 16-byte aligned (N a
// multiple of 4): y = act(x @ w + bias) for the rows of x that run; x [M <= 16, K] (rows next to each other, 16-byte
// aligned, K a multiple of 4), w [K, N], y [M, N]; the mask and the flags as for vm_rows_linear (a row that does
// not run gets zeros), bits 8 and 9 of the flags: LQ. A block has CW = 4 << LQ columns of y: lane l has the four
// columns from 4 * (l % QW) on (QW = 1 << LQ) and the (l / QW)-th of its warp's 32 / QW parts of the inner
// positions, KC <= UNIT of them (the launch gives a block the warps for that). A thread requests its KC loads of
// four weights at once and keeps them; then, for the running rows taken R at a time, per row KC / 4 loads of four
// elements of x and 4 * KC products. So every weight is read once, by one load per four of them, whatever number
// of rows runs. A column's sums are added up in the warp by shuffles, across the block's warps through shared
// memory, then + bias, + the tanh GELU.
// FIRST: what a thread reads whatever runs (its weights, its bias) is requested before the mask is read (the
// mask is written by the step before: read first, it is a wait in front of the launch's own reads).
// CROWD: from this many running rows on, a group's rows of x at the thread's inner positions are all requested
// before the first product (above 16: never).
#define NEWGELU(v) (0.5f * (v) * (1.f + tanhf(0.7978845608028654f * ((v) + 0.044715f * ((v) * (v) * (v))))))
#define GROUPS ((16 + R - 1) / R)
#define FOUR(a, s, q) a.x = fmaf(s, q.x, a.x); a.y = fmaf(s, q.y, a.y); a.z = fmaf(s, q.z, a.z); a.w = fmaf(s, q.w, a.w);
extern "C" __global__ void vm_rows_linear4(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,
                                           float* __restrict__ y, const unsigned char* __restrict__ mask,
                                           int M, int K, int N, int KC, int flags)
{
    extern __shared__ float part[];  // [warp][group of rows][row of the group][column of the block]
    const int tid = threadIdx.x, lane = tid & 31, jw = tid >> 5, JW = blockDim.x >> 5;
    const int LQ = (flags >> 8) & 3, QW = 1 << LQ, LC = LQ + 2, CW = 1 << LC;
    const int qi = lane & (QW - 1), sub = lane >> LQ;
    const int n = blockIdx.x * CW + 4 * qi;                         // the first of this thread's four columns
    const int k0 = ((jw << (5 - LQ)) + sub) * KC;                   // its inner positions: kn from k0 on
    const int kn = k0 < K ? (K - k0 < KC ? K - k0 : KC) : 0;
    const bool work = n < N && kn > 0;
    const int cn = blockIdx.x * CW + (tid & (CW - 1));              // the column this thread writes at the end
    // The rows that do not run get zeros (see vm_rows_linear), four columns a store: thread t has the quad t % QW
    // of the block's columns for row t / QW.
#define RUNNING_ROWS \
    RUNNING_BITS(bits, M, mask, (flags & 32) ? 2 : ((flags & 16) ? 1 : 0)) \
    const int count = __popc(bits); \
    for (int o = tid; o < (M << LQ); o += blockDim.x) { \
        const int nn = blockIdx.x * CW + 4 * (o & (QW - 1)); \
        if (nn < N && !((bits >> (o >> LQ)) & 1u)) *(float4*)(y + (long long)(o >> LQ) * N + nn) = make_float4(0.f, 0.f, 0.f, 0.f); \
    } \
    if (count == 0) return;
    float bn = 0.f;
#ifdef FIRST
    if ((flags & 1) && tid < M * CW && cn < N) bn = bias[cn];
#else
    RUNNING_ROWS
    if ((flags & 1) && tid < count * CW && cn < N) bn = bias[cn];
#endif
    float4 wv[UNIT];
    if (work) {
        const float4* wp = (const float4*)(w + n);
        const long long apart = N >> 2;
        for (int j = 0; j < UNIT; j++) wv[j] = wp[(long long)(k0 + (j < kn ? j : kn - 1)) * apart];
    }
#ifdef FIRST
    RUNNING_ROWS
#endif
    const int groups = (count + R - 1) / R;
    unsigned left = bits;  // the running rows from the group's first on
    for (int g = 0; g < groups; g++) {
        const int mine = count - g * R < R ? count - g * R : R;
        float4 acc[R];
#if CROWD <= 16
        if (count >= CROWD) {
            float4 xv[R][UNIT / 4];
            for (int r = 0; r < R; r++) {
                if (r < mine) {
                    const int row = __ffs(left) - 1;
                    left &= left - 1u;
                    if (work) {
                        const float4* xp = (const float4*)(x + (long long)row * K + k0);
                        for (int j = 0; j < UNIT / 4; j++) xv[r][j] = xp[4 * j < kn ? j : 0];
                    }
                }
            }
            for (int r = 0; r < R; r++) {
                acc[r] = make_float4(0.f, 0.f, 0.f, 0.f);
                if (r < mine && work) {
                    float4 a = acc[r];
                    for (int j = 0; j < UNIT / 4; j++) {
                        if (4 * j < kn) {
                            const float4 v = xv[r][j];
                            FOUR(a, v.x, wv[4 * j])
                            FOUR(a, v.y, wv[4 * j + 1])
                            FOUR(a, v.z, wv[4 * j + 2])
                            FOUR(a, v.w, wv[4 * j + 3])
                        }
                    }
                    acc[r] = a;
                }
            }
        } else
#endif
        {
            for (int r = 0; r < R; r++) {
                acc[r] = make_float4(0.f, 0.f, 0.f, 0.f);
                if (r < mine) {
                    const int row = __ffs(left) - 1;
                    left &= left - 1u;
                    if (work) {
                        const float4* xp = (const float4*)(x + (long long)row * K + k0);
                        float4 a = acc[r];
                        for (int j = 0; j < UNIT / 4; j++) {
                            if (4 * j < kn) {
                                const float4 v = xp[j];
                                FOUR(a, v.x, wv[4 * j])
                                FOUR(a, v.y, wv[4 * j + 1])
                                FOUR(a, v.z, wv[4 * j + 2])
                                FOUR(a, v.w, wv[4 * j + 3])
                            }
                        }
                        acc[r] = a;
                    }
                }
            }
        }
        // (Every lane takes part in the shuffles: a lane without work has zeros.)
        for (int o = QW; o < 32; o <<= 1) {
            for (int r = 0; r < R; r++) {
                if (r < mine) {
                    acc[r].x += __shfl_xor_sync(0xffffffffu, acc[r].x, o);
                    acc[r].y += __shfl_xor_sync(0xffffffffu, acc[r].y, o);
                    acc[r].z += __shfl_xor_sync(0xffffffffu, acc[r].z, o);
                    acc[r].w += __shfl_xor_sync(0xffffffffu, acc[r].w, o);
                }
            }
        }
        if (sub == 0) {
            float* to = part + (((jw * GROUPS + g) * R) << LC) + 4 * qi;
            for (int r = 0; r < R; r++) {
                if (r < mine) {
                    to[(r << LC)] = acc[r].x;
                    to[(r << LC) + 1] = acc[r].y;
                    to[(r << LC) + 2] = acc[r].z;
                    to[(r << LC) + 3] = acc[r].w;
                }
            }
        }
    }
    __syncthreads();
    // Thread t writes column t % CW of the block for the (t / CW)-th running row (and every blockDim.x-th behind).
    for (int o = tid; o < (count << LC); o += blockDim.x) {
        const int i = o >> LC, c = o & (CW - 1);
        if (cn < N) {
            const int g = i / R, r = i % R;
            float v = 0.f;
            for (int j = 0; j < JW; j++) v += part[(((j * GROUPS + g) * R + r) << LC) + c];
            v += bn;
            if (flags & 2) v = NEWGELU(v);
            unsigned rest = bits;  // the i-th running row
            for (int t = 0; t < i; t++) rest &= rest - 1u;
            y[(long long)(__ffs(rest) - 1) * N + cn] = v;
        }
    }
}
"""
)

# The launch (see the regime in CATALOG): rows of a thread, weights
# requested at once, threads of a block (a power of two, at least 32 * 16 /
# rows), and those for 2,048 inner positions or more.
_ROWS, _UNIT, _THREADS, _THREADS_LONG = 4, 16, 512, 1024
_fits: dict[str, int] = {}
# The four-column kernel: the fewest blocks a launch should have (a block
# has 4, 8, 16 or 32 columns), the loads of four weights a thread requests
# at once, the most warps of a block (its threads' registers have to fit a
# processor), and the launches a device refused, per variant.
_BLOCKS4, _UNIT4, _WARPS4 = 64, 16, 16
_refused4: set[tuple[Any, ...]] = set()


def covers(x: Any, weight: Any, bias: Any) -> str | None:
    """Why the kernel does not take a product of these tensors (or of
    tensors the graph knows like these), or None. Device and layout are
    the launch's to look at (``linear``)."""
    if x.dtype != torch.float32 or weight.dtype != torch.float32:
        return "a dtype other than float32"
    if x.dim() != 2 or weight.dim() != 2 or x.shape[1] != weight.shape[0]:
        return "no product of a [rows, K] with a [K, N]"
    if not 1 <= x.shape[0] <= _rows.MAX_ROWS:
        return f"more than {_rows.MAX_ROWS} rows"
    if x.shape[1] % 4 or not 4 <= x.shape[1] <= 65536:
        return "inner positions that are no multiple of 4 up to 65536"
    if not 1 <= weight.shape[1] <= (1 << 22):
        return "more than 4194304 columns"
    if bias is not None and (
        bias.dtype != torch.float32 or bias.shape != (weight.shape[1],)
    ):
        return "a bias that is no float32 [N]"
    return None


def _launches(x: torch.Tensor, weight: torch.Tensor, bias: Any) -> bool:
    if (
        not x.is_cuda
        or weight.device != x.device
        or covers(x, weight, bias) is not None
    ):
        return False
    if not _rows.plain(x) or not _rows.plain(weight) or x.data_ptr() % 16:
        return False
    return bias is None or (bias.device == x.device and _rows.plain(bias))


def _reference(
    x: torch.Tensor, weight: torch.Tensor, bias: Any, gelu: bool
) -> torch.Tensor:
    y = torch.mm(x, weight) if bias is None else torch.addmm(bias, x, weight)
    if gelu:
        inner = math.sqrt(2.0 / math.pi) * (y + 0.044715 * torch.pow(y, 3.0))
        y = 0.5 * y * (1.0 + torch.tanh(inner))
    return y


def _fours(k: int, n: int) -> tuple[int, int, int] | None:
    """How the four-column kernel is launched for a weight [k, n]: (log2 of
    the quads of columns of a block, warps of a block, inner positions of a
    thread); None for an inner size it has no launch for."""
    lq = 3
    while lq > 0 and n // (4 << lq) < _BLOCKS4:
        lq -= 1
    while True:
        parts = 32 >> lq
        warps = -(-k // (parts * _UNIT4))  # at most _UNIT4 inner positions a thread
        if warps <= _WARPS4:
            break
        if lq == 0:
            return None
        lq -= 1
    positions = -(-k // (warps * parts))
    return lq, warps, (positions + 3) // 4 * 4


def _launch(x, weight, bias, gelu, running, fours=True, crowded=0, loads_first=False):
    m, k = x.shape
    n = weight.shape[1]
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    running = _rows.mask_of(running, m, x.device)
    how = _rows.masked(running)
    flags = (1 if bias is not None else 0) | (2 if gelu else 0)
    flags |= (16 if how else 0) | (32 if how == 2 else 0)
    args = [
        x,
        weight,
        x if bias is None else bias,
        y,
        x if running is None else running,
    ]
    aligned = n % 4 == 0 and weight.data_ptr() % 16 == 0 and y.data_ptr() % 16 == 0
    shape = _fours(k, n) if fours and aligned else None
    if shape is not None:
        lq, warps, positions = shape
        crowd = crowded if 1 <= crowded <= _rows.MAX_ROWS else _rows.MAX_ROWS + 1
        define = f"R {_ROWS};UNIT {_UNIT4};CROWD {crowd}"
        if loads_first:
            define += ";FIRST"
        if (define, shape) not in _refused4:
            made = _rows.kernel(x.device, _SOURCE4, "vm_rows_linear4", define)
            columns = 4 << lq
            try:
                made(
                    grid=(-(-n // columns), 1, 1),
                    block=(32 * warps, 1, 1),
                    shared_mem=4 * warps * -(-16 // _ROWS) * _ROWS * columns,
                    args=[*args, m, k, n, positions, flags | (lq << 8)],
                )
                return y
            except RuntimeError as e:
                # A block of this many threads needs more registers than a
                # processor has: the other kernel takes this product, and
                # the refusal is remembered for this variant and geometry.
                if "too many resources" not in str(e):
                    raise
                _refused4.add((define, shape))
    define = f"R {_ROWS};UNIT {_UNIT}"
    made = _rows.kernel(x.device, _SOURCE, "vm_rows_linear", define)
    columns = 16 if n >= 96 * 16 else 8
    threads = min(_THREADS_LONG if k >= 2048 else _THREADS, _fits.get(define, 1024))
    while True:
        warps = threads // 32
        word = flags | ((columns.bit_length() - 1) << 8)
        try:
            made(
                grid=(-(-n // columns), 1, 1),
                block=(32 * warps, 1, 1),
                shared_mem=4 * warps * columns * _ROWS,
                args=[*args, m, k, n, columns, word],
            )
            return y
        except RuntimeError as e:
            # A block of this many threads needs more registers than a
            # processor has: fewer threads a block.
            if "too many resources" not in str(e) or threads // 2 < 32 * 16 // _ROWS:
                raise
            threads //= 2
            _fits[define] = threads


@torch.library.custom_op("vmrows::linear", mutates_args=())
def linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    gelu: bool,
    running: torch.Tensor | None,
    fours: bool = True,
    crowded: int = 0,
    loads_first: bool = False,
) -> torch.Tensor:
    """``x @ weight (+ bias)``, then the tanh GELU if ``gelu``, for the rows
    of ``x`` that ``running`` names (None: every row); the other rows of the
    result are zero. ``fours``, ``crowded`` and ``loads_first`` choose how
    the kernel reads (see the module) and change no result."""
    if not _launches(x, weight, bias):
        return _rows.left_out(_reference(x, weight, bias, gelu), running)
    return _launch(x, weight, bias, gelu, running, fours, crowded, loads_first)


@linear.register_fake
def _(x, weight, bias, gelu, running, fours=True, crowded=0, loads_first=False):
    return x.new_empty((x.shape[0], weight.shape[1]))
