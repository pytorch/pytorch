"""Two dependent products of a layer in ONE launch, and the block pass that
puts it in behind ``layer_products.fuse_layer_products``.

``pair_products(x, weight, residual, norm_weight, weights, eps, swiglu,
warps, at_once)`` is what two operators of ``layer_products`` compute one
after the other:

    h, weighted, squares = linear_residual(x, weight, residual, norm_weight, warps)
    out = fused_linear(weighted, weights, None, eps, None, swiglu, squares, warps, at_once)
    return h, weighted, squares, out

the product that ends a block of a decoder layer (the attention's output
projection or the MLP's down projection, with its residual and what the
next RMS normalization needs) and the products of the normalized rows
behind it (gate and up with ``silu(a) * b``, or the next layer's query,
key and value). Where the kernel below covers the sizes and the device, it
is one launch instead of two: the blocks of the first product and those
of the second are blocks of one grid and run side by side on different
multiprocessors; a block of the second asks for its weights first (they
are on their way into its threads' registers while the first product is
computed) and then waits until every block of the first has written its
part of ``weighted`` and ``squares``. Everything else runs the two
launches of ``layer_products`` exactly as that module runs them (and those
run the operators where their kernels do not launch).

    from torch.vm.library import layer_products, pair_products, skinny_linear
    passes = (
        *vm.DEFAULT_PASSES,
        skinny_linear.fuse_skinny_linear(),
        layer_products.fuse_layer_products(),
        pair_products.fuse_pair_products(),
    )

In the recipe ``decode_step.passes`` the pass is left out unless
``pair=True`` is given.

WHAT THE KERNEL IS BUILT FOR, and what happens outside it. bfloat16 on one
CUDA device; 1 to 8 rows (the tensor-core instruction has 8 columns); a
hidden size H (the rows of ``weight``, the columns of every weight behind
it) that is a multiple of 128 from 512 to 1536: a block has H / 128 warps
(4 to 12), one per 128 columns of the second product's input; an inner
size of the first product that is a multiple of 128 up to ``MAX_ROUNDS_FIRST``
x H (a warp holds that many rounds of its weights' loads in registers);
behind it one to three weights side by side, or two of one shape with
``silu(a) * b``, each with a multiple of 16 rows; every tensor the kernel
loads 16 bytes at a time 16-byte aligned; and ALL blocks of the launch on
the device at once: H / 16 blocks of the first product plus the second's
are no more than the device's multiprocessors. A block of the second
product has at most ``rounds`` lanes of 16 output features (a gate takes
two lanes per 16), and at most what its threads have registers for
(``lanes_a_block``): 6 lanes with up to 8 warps a block (H up to 1024),
4 with 9 to 12 warps (H from 1152 on; a form with more compiles and the
device turns its launch down: every form was launched once on an H100).
So the output features behind the first product are at most 16 x lanes x
(multiprocessors - H / 16), and a gate half of that. On an H100 (132):
    H =  512   9,600 side by side, a gate of 4,800
    H = 1024   6,528               a gate of 3,264
    H = 1152   3,840               a gate of 1,920 (NOT a gate of 2 x H)
    H = 1536   2,304               a gate of 1,152 (NOT a gate of H, and
               not its own q, k and v of H, H / 2 and H / 2 side by side)
Outside any of these, or where the device turns the
launch down, or where the launch is recorded into a CUDA graph by
somebody who did not say which graph it is (see below), the two launches
run: nothing fails, and a row of ``torch.vm.explain`` says at trace time
which products stayed and why. Measured for speed only at H = 1024 on an
H100; the other sizes are tested for their results.

THE WAIT, and what it rests on. The blocks count each other in two int32
words of device memory: a block of the first product makes its stores
visible (``__threadfence``) and adds one to the first word; a block of the
second reads ``weighted`` only after it saw the first word at H / 16, and
adds one to the second word; the block that finds the second word
complete puts both back to zero, so the words are zero whenever no launch
that uses them runs. A block that waits holds a multiprocessor. That is
why the launch is only made where all blocks fit on the device at once:
then no waiting block holds what a block of the first product needs,
in whatever order the device starts the blocks. WHAT IS NOT CHECKED: that
the multiprocessors are this launch's alone. Blocks of other launches on
other streams (or other clients of the device under MPS, or a limit on
the multiprocessors of this client) only delay it as long as the blocks
of a launch are started in the order of their index, which every device
tried does and CUDA does not promise; with fewer multiprocessors free
than the second product's blocks AND another starting order, a launch
would wait for good.

THE WORDS' MEMORY. A launch that is not recorded gets two fresh zeroed
words. A recorded launch must find its words zero at every replay without
a kernel of the graph filling them, and their address must stay theirs
for as long as the graph can be replayed. So: a lowering that records
says which graph it records into (``_shared.recording(graph)``, which
``one_cuda_graph`` does around each of its recordings); the words of the
launches of one recording (one pair for all of them: the launches of a
recording run one after the other) are a pair made FOR THAT RECORDING and
zeroed OUTSIDE any capture, in front of it (``recording`` asks this
module for them; no two recordings can take the same pair, on whatever
threads they record at the same time), and handed to the graph
with ``CUDAGraph.retain_object``: the graph holds the tensor until it is
destroyed or reset (and ``_shared.HELD_ON`` for a while longer: a graph
that is let go of may still be running its last replay), nothing else
frees or reuses it, and nothing here keeps a table of addresses that
could go stale. A launch under a capture
that named no graph (another lowering's, Inductor's own CUDA graphs) has
nobody to hold its words: the two launches are recorded instead.

What it costs in error: the sums are float32 sums of the same products in
another order than the two kernels of ``layer_products`` add them, rounded
to bfloat16 where those round, so a result is theirs within one rounding
of bfloat16 (the tests say how many elements differ), and as far from the
operators as theirs.

WHERE THE KERNEL COMES FROM. Its layout and its wait are those of an
earlier kernel written for the same decode step under ``torch.compile``
(``sb_pair``, in a tuning experiment of 2026-12-05). Moved
as they were: the two roles of one grid, the loads of a round into
registers in front of the products, the test that keeps every load in
front of the first product (``zero``), the two counts and their reset, the
partial sums in shared memory and the order they are added in. Rewritten:
the hidden size (1024 there; here 128 x the warps of a block, the lanes
and the sums per row following it), the first product's inner size (a
multiple of 1024 there; here of 128, a round of a warp that has no chunk
left loading nothing), the results side by side in one tensor as
``fused_linear`` hands them on (three tensors there), the rounding helpers
and ``silu`` (this library's, so that a NaN and the gate are what the two
launches give), no advance of a cache position in the launch (this
library's ``counters`` has a launch for all of them), and where the count
words live (a pool of 4,096 rows there, restocked from its second row on
while recorded graphs still held the old rows' address: the defect this
module is not to have).
"""

import operator
from typing import Any

import torch
import torch.fx
from torch.vm.kernels._shared import calls, val
from torch.vm.library import _shared, layer_products, skinny_linear
from torch.vm.library._shared import between, Left, NO_LAUNCH, Pass, yes_or_no
from torch.vm.library.layer_products import fused_linear, linear_residual


# A block has H / 128 warps: from MIN_WARPS (the second product's results are added up by four warps) to
# MAX_WARPS (the partial sums of ROUNDS rounds, 12 warps and 128 threads' four numbers are 36 KB of a block's
# 48 KB of shared memory).
MIN_WARPS, MAX_WARPS = 4, 12
# The rounds of the first product a warp holds in registers (48 a round), and the most lanes of the second's
# weights (32 a lane).
MAX_ROUNDS_FIRST = 3
ROUNDS = 6
# The lanes a block of the second product has registers for: a block's threads x the registers of its lanes are
# no more than a multiprocessor's. Measured on an H100, every form launched once (4 to 12 warps, 1 to 3 rounds
# of the first product, 1 to 6 lanes, gated or not): 6 lanes launch with up to 8 warps a block, 4 with more
# ("too many resources requested for launch" otherwise, whatever the first product's rounds).
WARPS_OF_ALL_ROUNDS, ROUNDS_OF_MORE_WARPS = 8, 4
MAX_BEHIND = 3
_SOURCE = (
    _shared.BF16
    + r"""
#define W @W@
#define H (128 * W)
#define LANES (8 * W)
#define C1 @C1@
#define R1 @R1@
#define R2 @R2@
#define GATED @GATED@
#define RMAX (R1 > R2 ? R1 : R2)
#define MMA(a0, a1, a2, a3, b0, b1) \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};" \
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) \
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3)); \
    c0 = d0; c1 = d1; c2 = d2; c3 = d3;
#define MMA8(P, Q, X) \
    MMA(P[0].x, Q[0].x, P[0].y, Q[0].y, X[0].x, X[0].y) \
    MMA(P[0].z, Q[0].z, P[0].w, Q[0].w, X[0].z, X[0].w) \
    MMA(P[1].x, Q[1].x, P[1].y, Q[1].y, X[1].x, X[1].y) \
    MMA(P[1].z, Q[1].z, P[1].w, Q[1].w, X[1].z, X[1].w) \
    MMA(P[2].x, Q[2].x, P[2].y, Q[2].y, X[2].x, X[2].y) \
    MMA(P[2].z, Q[2].z, P[2].w, Q[2].w, X[2].z, X[2].w) \
    MMA(P[3].x, Q[3].x, P[3].y, Q[3].y, X[3].x, X[3].y) \
    MMA(P[3].z, Q[3].z, P[3].w, Q[3].w, X[3].z, X[3].w)
// silu(a) * b on two products, each rounded where the operators round (as layer_products' kernel has it).
__device__ __forceinline__ float glu(float a, float b) {
    a = rnd(a);
    return rnd(a / (1.0f + __expf(-a))) * rnd(b);
}

// Blocks 0 .. LANES - 1: lane l (16 columns) of h = resid + x @ w.T for x [B, 128 * C1] and w [H, 128 * C1], with
// z = normw * h and, by row and lane, the sum of h * h. A block has W warps; a warp takes 128 inner positions a
// round, R1 rounds (chunk warp + W * r of the C1 chunks; none left: nothing).
// Blocks LANES .. LANES + n2 - 1: R2 units each of the products of z by v0, v1, v2 ([16 * m_i, H]), every result
// times its row's rsqrt(sum of the row's sums / H + eps). A unit is a lane of v0, v1, v2 one after the other, or
// (GATED) lane u / 2 of v0 (the gate, u even) or of v1 (u odd), and the result is silu(gate) * up. The results
// go side by side into out ([B, 16 * (m0 + m1 + m2)], GATED [B, 16 * m0]).
// sync: two words, zero when the launch begins and when it ends (see the module, THE WAIT).
extern "C" __global__ void pair_products(
    const elem_t* __restrict__ x, const elem_t* __restrict__ w, const elem_t* __restrict__ resid, const elem_t* __restrict__ normw,
    elem_t* h, elem_t* z, float* sums,
    const elem_t* __restrict__ v0, const elem_t* __restrict__ v1, const elem_t* __restrict__ v2,
    elem_t* out, int* sync,
    int B, int n2, int m0, int m1, int m2, double eps_, int zero)
{
    __shared__ float sm[RMAX * W * 128];
    __shared__ float ss[8];
    const int tx = threadIdx.x, warp = tx >> 5, t = tx & 31, g = t >> 2, tig = t & 3;
    float d0, d1, d2, d3;
    if ((int)blockIdx.x < LANES) {
        const int l = blockIdx.x;
        const size_t K = (size_t)128 * C1;
        uint4 P[R1][4], Q[R1][4], X[R1][4];
        for (int r = 0; r < R1; r++) {
            const int c = warp + W * r;
#if C1 == W * R1
            const bool on = true;
#else
            const bool on = c < C1;
#endif
            const size_t off = (size_t)(on ? c : 0) * 128 + tig * 32;
            const uint4* pa = (const uint4*)(w + (size_t)(l * 16 + g) * K + off);
            const uint4* pb = (const uint4*)(w + (size_t)(l * 16 + g + 8) * K + off);
            const uint4* px = (const uint4*)(x + (size_t)(g < B ? g : 0) * K + off);
            for (int j = 0; j < 4; j++) {
                if (on) { P[r][j] = pa[j]; Q[r][j] = pb[j]; }
                else { P[r][j] = make_uint4(0u, 0u, 0u, 0u); Q[r][j] = P[r][j]; }
                if (on && g < B) X[r][j] = px[j];
                else X[r][j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // The first product waits for every load of the weight, and what is read behind the products (the
        // residual, the normalization's weight) is asked for now. `zero` is 0, which the compiler cannot know.
        unsigned dep = X[0][0].x;
        for (int r = 0; r < R1; r++)
            for (int j = 0; j < 4; j++) dep ^= P[r][j].x ^ Q[r][j].x;
        if (warp < 2) {
            for (int i = warp; i < 4; i += 2) {
                const int m = g + ((i & 2) ? 8 : 0), rr = 2 * tig + (i & 1);
                if (rr < B) {
                    dep ^= (unsigned)resid[(size_t)rr * H + l * 16 + m];
                    dep ^= (unsigned)normw[l * 16 + m];
                }
            }
        }
        dep &= (unsigned)zero;
        for (int r = 0; r < R1; r++) {
            float c0 = __uint_as_float(dep), c1 = c0, c2 = c0, c3 = c0;
            MMA8(P[r], Q[r], X[r])
            float* mine = sm + ((warp + W * r) * 32 + t) * 4;
            mine[0] = c0; mine[1] = c1; mine[2] = c2; mine[3] = c3;
        }
        __syncthreads();
        if (warp < 2) {
            // Warp 0 has the even rows of x, warp 1 the odd ones: a row's squares are all in one warp.
            float va[2][4];
            for (int j = 0; j < 2; j++)
                for (int q = 0; q < 4; q++) va[j][q] = 0.f;
            for (int ws = 0; ws < W * R1; ws++)
                for (int j = 0; j < 2; j++) va[j][ws & 3] += sm[(ws * 32 + t) * 4 + warp + j * 2];
            float sq = 0.f;
            for (int j = 0; j < 2; j++) {
                const int i = warp + j * 2;
                const int m = g + ((i & 2) ? 8 : 0), n = 2 * tig + (i & 1);
                const float v = (va[j][0] + va[j][1]) + (va[j][2] + va[j][3]);
                if (n >= B) continue;
                const size_t at = (size_t)n * H + l * 16 + m;
                const elem_t hb = st(ld(resid[at]) + rnd(v));
                h[at] = hb;
                const float hf = ld(hb);
                z[at] = st(ld(normw[l * 16 + m]) * hf);
                sq += hf * hf;
            }
            sq += __shfl_xor_sync(0xffffffffu, sq, 4); sq += __shfl_xor_sync(0xffffffffu, sq, 8); sq += __shfl_xor_sync(0xffffffffu, sq, 16);
            if (t < 4) {
                const int rr = 2 * tig + warp;
                if (rr < B) sums[(size_t)rr * LANES + l] = sq;
            }
            // This thread's stores are visible to every block before the block is counted.
            __threadfence();
        }
        __syncthreads();
        if (tx == 0) atomicAdd(sync, 1);
        return;
    }
    const int b2 = (int)blockIdx.x - LANES;
    const size_t off = (size_t)warp * 128 + tig * 32;
    uint4 P[R2][4], Q[R2][4];
    unsigned dep = 0u;
    for (int r = 0; r < R2; r++) {
        const int u = b2 * R2 + r;
#if GATED
        const bool ok = u < 2 * m0;
        const elem_t* wr = (u & 1) ? v1 : v0;
        const int lane = u >> 1;
#else
        const bool ok = u < m0 + m1 + m2;
        const elem_t* wr = u < m0 ? v0 : u < m0 + m1 ? v1 : v2;
        const int lane = u < m0 ? u : u < m0 + m1 ? u - m0 : u - m0 - m1;
#endif
        if (ok) {
            const uint4* pa = (const uint4*)(wr + (size_t)(lane * 16 + g) * H + off);
            const uint4* pb = (const uint4*)(wr + (size_t)(lane * 16 + g + 8) * H + off);
            for (int j = 0; j < 4; j++) { P[r][j] = pa[j]; Q[r][j] = pb[j]; dep ^= P[r][j].x ^ Q[r][j].x; }
        } else {
            for (int j = 0; j < 4; j++) { P[r][j] = make_uint4(0u, 0u, 0u, 0u); Q[r][j] = P[r][j]; }
        }
    }
    // (The weights are asked for in front of the wait, not behind it.)
    if (dep & (unsigned)zero) ss[0] = 0.f;
    if (tx == 0) {
        while (atomicAdd(sync, 0) != LANES) { }
    }
    __syncthreads();
    // Every block of the second product is behind its wait when the last of them counts itself: nobody reads
    // the first word any more, and both are zero for the next launch.
    if (tx == 0 && atomicAdd(sync + 1, 1) == n2 - 1) { sync[0] = 0; sync[1] = 0; }
    uint4 X[4];
    if (g < B) {
        const uint4* px = (const uint4*)(z + (size_t)g * H + off);
        for (int j = 0; j < 4; j++) X[j] = px[j];
    } else {
        for (int j = 0; j < 4; j++) X[j] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (warp == 0) {
        // The normalization's scale of every row, from the sums of squares (LANES a row).
        const int sn = t & 7, sj = t >> 3;
        float sacc = 0.f;
        if (sn < B) {
            const float4* ps = (const float4*)(sums + (size_t)sn * LANES);
            for (int i = sj; i < LANES / 4; i += 4) { const float4 S = ps[i]; sacc += (S.x + S.y) + (S.z + S.w); }
        }
        sacc += __shfl_xor_sync(0xffffffffu, sacc, 8);
        sacc += __shfl_xor_sync(0xffffffffu, sacc, 16);
        if (t < 8) ss[t] = rsqrtf(sacc / (float)H + (float)eps_);
    }
    for (int r = 0; r < R2; r++) {
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        MMA8(P[r], Q[r], X)
        float* mine = sm + ((r * W + warp) * 32 + t) * 4;
        mine[0] = c0; mine[1] = c1; mine[2] = c2; mine[3] = c3;
    }
    __syncthreads();
    if (warp >= 4) return;
    const int m = g + ((warp & 2) ? 8 : 0), n = 2 * tig + (warp & 1);
    if (n >= B) return;
    float tot[R2];
    for (int r = 0; r < R2; r++) {
        float va[4] = {0.f, 0.f, 0.f, 0.f};
        for (int ws = 0; ws < W; ws++) va[ws & 3] += sm[((r * W + ws) * 32 + t) * 4 + warp];
        tot[r] = ((va[0] + va[1]) + (va[2] + va[3])) * ss[n];
    }
#if GATED
    for (int r = 0; r < R2; r += 2) {
        const int u = b2 * R2 + r;
        if (u >= 2 * m0) continue;
        out[(size_t)n * ((size_t)m0 * 16) + (u >> 1) * 16 + m] = st(glu(tot[r], tot[r + 1]));
    }
#else
    for (int r = 0; r < R2; r++) {
        const int u = b2 * R2 + r;
        if (u >= m0 + m1 + m2) continue;
        out[(size_t)n * ((size_t)(m0 + m1 + m2) * 16) + (size_t)u * 16 + m] = st(tot[r]);
    }
#endif
}
"""
)


_kernels: dict[Any, Any] = {}
# The kernel forms whose launch a device turned down: the two launches from then on.
_refused: set[Any] = set()
# The devices the kernel was launched on, by index: a recording gets words for each in front of its capture.
_devices: set[int] = set()
# In a recording's ``kept``: the words made for it in front of its capture, by device index (_STOCK), and the
# words its launches on a device use, which its graph holds ((_KEPT, index)).
_KEPT, _STOCK = "pair_products", "pair_products: words made in front of the capture"
# The multiprocessors of each device, by its index.
_processors: dict[int, int] = {}


def plain(x, weight, residual, norm_weight, weights, eps, swiglu):
    """The operators ``pair_products`` stands for."""
    h, weighted, squares = layer_products.plain_summed(x, weight, residual, norm_weight)
    out = layer_products.plain(weighted, weights, None, eps, None, swiglu, squares)
    return h, weighted, squares, out


def two(x, weight, residual, norm_weight, weights, eps, swiglu, warps, at_once):
    """The two launches of ``layer_products``, as its operators make and count them."""
    first = layer_products.launch_summed(x, weight, residual, norm_weight, warps)
    _shared.count("linear_residual" if first is not None else "linear_residual_plain")
    if first is None:
        first = layer_products.plain_summed(x, weight, residual, norm_weight)
    h, weighted, squares = first
    out = layer_products.launch(
        weighted, weights, None, eps, None, swiglu, squares, warps, at_once
    )
    _shared.count("fused_linear" if out is not None else "fused_linear_plain")
    if out is None:
        out = layer_products.plain(weighted, weights, None, eps, None, swiglu, squares)
    return h, weighted, squares, out


def shape_of(x, weight, weights, swiglu):
    """(warps a block, chunks of the first product, its rounds, units of the second product) for sizes the
    kernel is laid out for, else why not (a str). The sizes are the graph's: whatever the device and dtype."""
    if x.dim() != 2 or weight.dim() != 2 or any(w.dim() != 2 for w in weights):
        return "not products of matrices"
    rows, k = x.shape
    hidden = weight.shape[0]
    if not 1 <= rows <= skinny_linear.MAX_ROWS:
        return f"{rows} rows, and the kernel takes 1 to {skinny_linear.MAX_ROWS}"
    if hidden % 128 or not MIN_WARPS <= hidden // 128 <= MAX_WARPS:
        return f"a hidden size of {hidden}, and the kernel takes a multiple of 128 from {128 * MIN_WARPS} to {128 * MAX_WARPS}"
    block_warps = hidden // 128
    if (
        weight.shape[1] != k
        or k % 128
        or not 1 <= k // 128 <= MAX_ROUNDS_FIRST * block_warps
    ):
        return f"a first product of {k} input features, and the kernel takes a multiple of 128 up to {MAX_ROUNDS_FIRST} x the hidden size"
    if swiglu and (len(weights) != 2 or weights[0].shape != weights[1].shape):
        return "a gate whose two weights differ in shape"
    if not 1 <= len(weights) <= MAX_BEHIND or any(
        w.shape[1] != hidden for w in weights
    ):
        return "weights behind the first product that the kernel has no place for"
    if any(w.shape[0] < 16 or w.shape[0] % 16 for w in weights):
        return "output features that are no multiple of 16"
    units = (
        2 * (weights[0].shape[0] // 16)
        if swiglu
        else sum(w.shape[0] // 16 for w in weights)
    )
    chunks = k // 128
    return block_warps, chunks, -(-chunks // block_warps), units


def unfit(x, weight, residual, norm_weight, weights, swiglu):
    """Why the kernel does not take these products whatever the device and dtype, or None."""
    shape = shape_of(x, weight, weights, swiglu)
    if isinstance(shape, str):
        return shape
    rows, hidden = x.shape[0], weight.shape[0]
    if residual.numel() != rows * hidden or tuple(norm_weight.shape) != (hidden,):
        return "a residual or a normalization weight of another size than the first product"
    return None


def on_device(x, weight, residual, norm_weight, weights):
    """Why the kernel does not launch for these tensors, or None."""
    why = layer_products.on_device(x, [weight, *weights], norm_weight, residual)
    if why is not None:
        return why
    if len({t.device for t in (x, weight, residual, norm_weight, *weights)}) != 1:
        return "tensors on several devices"
    return None


def lanes_a_block(block_warps, rounds=ROUNDS):
    """The most lanes a block of the second product may have: ``rounds``, and no more than its threads have
    registers for."""
    return min(
        rounds, ROUNDS if block_warps <= WARPS_OF_ALL_ROUNDS else ROUNDS_OF_MORE_WARPS
    )


def blocks(device, block_warps, units, swiglu, rounds=ROUNDS):
    """(lanes a block of the second product, its blocks) where all blocks of the launch are on ``device`` at
    once, the fewest lanes a block that fit; else why not (a str)."""
    rounds = lanes_a_block(block_warps, rounds)
    index = device.index if device.index is not None else torch.cuda.current_device()
    total = _processors.get(index)
    if total is None:
        total = _processors[index] = torch.cuda.get_device_properties(
            index
        ).multi_processor_count
    first = 8 * block_warps
    step = 2 if swiglu else 1
    for lanes in range(step, rounds + 1, step):
        second = -(-units // lanes)
        if first + second <= total:
            return lanes, second
    return f"its blocks ({first} of the first product and those of the second for {units} lane(s) of 16 output features, {rounds} a block at most) are more than the device's {total} multiprocessors, and a block that waits must not hold what a block it waits for needs"


def _stock(recording) -> None:
    """In front of a recording: two zeroed words OF ITS OWN for each device the kernel was launched on, in the
    recording's ``kept``. (Never under a capture: the kernel that zeroes them would be part of the graph, and
    their memory the graph's own.) No recording takes words that another could take: two threads that record
    at the same time have each their own."""
    if torch.cuda.is_current_stream_capturing():
        return
    recording.kept[_STOCK] = {
        index: torch.zeros(2, dtype=torch.int32, device=torch.device("cuda", index))
        for index in sorted(_devices)
    }


_shared.before_recording.append(_stock)


def _words(index):
    """Two zeroed int32 words for one launch on the device ``index``, or None where nobody would hold them for
    as long as the launch can run again (the module, THE WORDS' MEMORY)."""
    if not torch.cuda.is_current_stream_capturing():
        _devices.add(index)
        return torch.zeros(2, dtype=torch.int32, device=torch.device("cuda", index))
    recording = _shared.recording_now()
    if recording is None:
        return None
    words = recording.kept.get((_KEPT, index))
    if words is None:
        words = recording.kept.get(_STOCK, {}).pop(index, None)
        if words is None:
            return None
        # The graph that is being recorded holds the tensor until it is destroyed or reset.
        if not recording.hold(words):
            return None
        recording.kept[(_KEPT, index)] = words
    return words


def _kernel(index, block_warps, chunks, first_rounds, lanes, swiglu):
    key = (index, block_warps, chunks, first_rounds, lanes, swiglu)
    kernel = _kernels.get(key)
    if kernel is None:
        source = _SOURCE
        for name, value in (
            ("W", block_warps),
            ("C1", chunks),
            ("R1", first_rounds),
            ("R2", lanes),
            ("GATED", int(swiglu)),
        ):
            source = source.replace(f"@{name}@", str(value))
        with torch.cuda.device(index):
            kernel = _kernels[key] = torch.cuda._compile_kernel(source, "pair_products")
    return kernel


def launch(x, weight, residual, norm_weight, weights, eps, swiglu, rounds=ROUNDS):
    """The kernel's four results, or None where it does not launch."""
    if unfit(x, weight, residual, norm_weight, weights, swiglu) is not None:
        return None
    if on_device(x, weight, residual, norm_weight, weights) is not None:
        return None
    block_warps, chunks, first_rounds, units = shape_of(x, weight, weights, swiglu)
    fit = blocks(x.device, block_warps, units, swiglu, rounds)
    if isinstance(fit, str):
        return None
    lanes, second = fit
    form = (x.device.index, block_warps, chunks, first_rounds, lanes, swiglu)
    if form in _refused:
        return None
    xc, wc, res, norm = (
        x.contiguous(),
        weight.contiguous(),
        residual.contiguous(),
        norm_weight.contiguous(),
    )
    behind = [w.contiguous() for w in weights]
    if any(t.data_ptr() % 16 for t in (xc, wc, *behind)):
        return None
    try:
        kernel = _kernel(*form)
    except RuntimeError:
        _refused.add(form)
        return None
    words = _words(x.device.index)
    if words is None:
        return None
    rows, hidden = xc.shape[0], wc.shape[0]
    wide = behind[0].shape[0] if swiglu else sum(w.shape[0] for w in behind)
    h = torch.empty((rows, hidden), dtype=x.dtype, device=x.device)
    weighted = torch.empty((rows, hidden), dtype=x.dtype, device=x.device)
    squares = torch.empty((rows, hidden // 16), dtype=torch.float32, device=x.device)
    out = torch.empty((rows, wide), dtype=x.dtype, device=x.device)
    sizes = (
        [behind[0].shape[0] // 16, 0, 0]
        if swiglu
        else [w.shape[0] // 16 for w in behind] + [0] * (MAX_BEHIND - len(behind))
    )
    pointers = behind + [behind[0]] * (MAX_BEHIND - len(behind))
    try:
        kernel(
            grid=(8 * block_warps + second, 1, 1),
            block=(32 * block_warps, 1, 1),
            args=[
                xc,
                wc,
                res,
                norm,
                h,
                weighted,
                squares,
                *pointers,
                out,
                words,
                rows,
                second,
                *sizes,
                float(eps),
                0,
            ],
        )
    except RuntimeError as error:
        # A launch the device turns down launched nothing. For good only where it is the form the device does
        # not take (a block's threads x registers are more than a multiprocessor has); any other error (a
        # capture that somebody else broke) says nothing about the next launch.
        if "too many resources" in str(error):
            _refused.add(form)
        return None
    return h, weighted, squares, out


@torch.library.custom_op("vmlibrary::pair_products", mutates_args=())
def pair_products(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    weights: list[torch.Tensor],
    eps: float,
    swiglu: bool,
    rounds: int,
    warps: int,
    at_once: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``linear_residual(x, weight, residual, norm_weight, warps)`` and ``fused_linear`` of its second and
    third result by ``weights`` (``swiglu``: silu(first) * second), in one launch where the kernel covers it:
    (h, h * norm_weight, the squares of h summed over every 16 columns, the products)."""
    made = launch(x, weight, residual, norm_weight, weights, eps, swiglu, rounds)
    _shared.count("pair_products" if made is not None else "pair_products_plain")
    if made is not None:
        return made
    return two(x, weight, residual, norm_weight, weights, eps, swiglu, warps, at_once)


@pair_products.register_fake
def _(x, weight, residual, norm_weight, weights, eps, swiglu, rounds, warps, at_once):
    rows, hidden = x.shape[0], weight.shape[0]
    wide = weights[0].shape[0] if swiglu else sum(w.shape[0] for w in weights)
    return (
        torch.empty((rows, hidden), dtype=x.dtype, device=x.device),
        torch.empty((rows, hidden), dtype=x.dtype, device=x.device),
        torch.empty((rows, hidden // 16), dtype=torch.float32, device=x.device),
        torch.empty((rows, wide), dtype=x.dtype, device=x.device),
    )


def proved(xv, wv, wvs, swiglu, rounds):
    """Why ``pair_products`` is not its operators for tensors like these (launched once per combination on
    tensors of the pass's own), or None."""
    if skinny_linear.on_device(xv, [wv, *wvs]) is not None:
        return NO_LAUNCH
    rows, hidden = xv.shape[0], wv.shape[0]

    def make(g: torch.Generator) -> tuple[Any, ...]:
        x = _shared.drawn(g, xv.shape, xv)
        weight = _shared.drawn(g, wv.shape, wv, 0.05)
        residual = _shared.drawn(g, (rows, hidden), xv)
        nw = (_shared.drawn(g, (hidden,), xv, 0.25) + 1.0).to(xv.dtype)
        return (
            x,
            weight,
            residual,
            nw,
            [_shared.drawn(g, w.shape, w, 0.05) for w in wvs],
        )

    key = ("pair_products", _shared.signature(xv, wv, wvs), swiglu, rounds)
    return _shared.launch_checked(
        key,
        make,
        lambda x, w, res, nw, ws: launch(x, w, res, nw, ws, 1e-6, swiglu, rounds),
        lambda x, w, res, nw, ws: plain(x, w, res, nw, ws, 1e-6, swiglu),
        dtype=xv.dtype,
    )


def _writer_between(
    first: torch.fx.Node, second: torch.fx.Node
) -> torch.fx.Node | None:
    """The first node behind ``first`` and in front of ``second`` that writes one of its arguments, or that
    does not say what it writes (no operator with a schema), or None."""
    node = first.next
    while node is not second and node.op != "output":
        if node.op in ("call_method", "call_module"):
            return node
        if node.op == "call_function" and node.target is not operator.getitem:
            schema = getattr(node.target, "_schema", None)
            if schema is None or schema.is_mutable:
                return node
        node = node.next
    return None


class FusePairProducts(Pass):
    """The block pass ``fuse_pair_products`` returns."""

    name = "fuse_pair_products"

    def __init__(
        self,
        pair: bool = True,
        pair_gated: bool = True,
        pair_plain: bool = True,
        rounds: int = ROUNDS,
        fallback: bool = False,
    ) -> None:
        self.pair = yes_or_no("pair", pair)
        self.pair_gated = yes_or_no("pair_gated", pair_gated)
        self.pair_plain = yes_or_no("pair_plain", pair_plain)
        self.rounds = between("rounds", rounds, 1, ROUNDS)
        self.fallback = yes_or_no("fallback", fallback)
        super().__init__(
            pair=pair,
            pair_gated=pair_gated,
            pair_plain=pair_plain,
            rounds=rounds,
            fallback=fallback,
        )

    def __call__(
        self, gm: torch.fx.GraphModule, input_types: list[Any]
    ) -> torch.fx.GraphModule:
        graph = gm.graph
        found = [n for n in graph.nodes if calls(n, linear_residual._opoverload)]
        if not self.pair or not found:
            return gm
        on_cuda = any(
            val(n.args[0]) is not None and val(n.args[0]).is_cuda
            for n in found
            if n.args
        )
        why = _shared.whole_graph(gm, on_cuda, self.fallback)
        if why is not None:
            self.say(gm, f"the graph is left as it is: {why}")
            return gm
        left = Left("pair(s) of product launches")
        order = {n: i for i, n in enumerate(graph.nodes)}
        counts = {"gated": 0, "plain": 0}
        alone = 0
        for first in found:
            if first.kwargs or len(first.args) != 5:
                continue
            parts = list(first.users)
            if any(
                not calls(p, operator.getitem) or p.args[0] is not first for p in parts
            ):
                continue
            by_place: dict[int, list[torch.fx.Node]] = {}
            for p in parts:
                by_place.setdefault(p.args[1], []).append(p)
            # The products behind: one fused_linear that reads this launch's second and third result.
            behind = [
                u
                for p in by_place.get(1, [])
                for u in p.users
                if calls(u, fused_linear._opoverload)
                and not u.kwargs
                and len(u.args) == 9
                and u.args[0] is p
                and u.args[2] is None
                and u.args[4] is None
                and isinstance(u.args[6], torch.fx.Node)
                and calls(u.args[6], operator.getitem)
                and u.args[6].args[0] is first
                and u.args[6].args[1] == 2
            ]
            if len(behind) != 1:
                alone += 1
                continue
            node = behind[0]
            weights, eps, swiglu, warps, at_once = (
                node.args[1],
                node.args[3],
                bool(node.args[5]),
                node.args[7],
                node.args[8],
            )
            if not (self.pair_gated if swiglu else self.pair_plain):
                left.add(f"pair_{'gated' if swiglu else 'plain'}=False", node)
                continue
            x, weight, residual, norm_weight = first.args[:4]
            xv, wv, rv, nwv = val(x), val(weight), val(residual), val(norm_weight)
            wvs = [val(w) for w in weights]
            if any(v is None for v in (xv, wv, rv, nwv, *wvs)) or any(
                v.requires_grad for v in (xv, wv, rv, nwv, *wvs)
            ):
                left.add(
                    "values the graph does not record, or that need gradients", node
                )
                continue
            # The second product moves in front of everything between the two launches: its weights have to be
            # there already, and what it reads must be what it would have read where it stood.
            if any(
                not isinstance(w, torch.fx.Node)
                or order[w] > order[first]
                or _shared.mutated(w)
                for w in weights
            ):
                left.add(
                    "a weight of the second launch is made or written behind the first",
                    node,
                )
                continue
            if any(_shared.mutated(p) for p in parts):
                left.add("the graph writes a result of the first launch", node)
                continue
            # The second product would run in front of whatever stands between the two launches. An operator
            # there that writes one of its arguments may write what the second product reads under another
            # name (a second tensor over the memory of a weight): then the order stays the trace's.
            if _writer_between(first, node) is not None:
                left.add(
                    "an operator between the two launches writes one of its arguments",
                    node,
                )
                continue
            if first.args[4] != warps:
                left.add("the two launches were made with different parameters", node)
                continue
            why = unfit(xv, wv, rv, nwv, wvs, swiglu)
            if why is None and not self.fallback:
                why = on_device(xv, wv, rv, nwv, wvs)
                if why is None:
                    fit = blocks(
                        xv.device,
                        wv.shape[0] // 128,
                        shape_of(xv, wv, wvs, swiglu)[3],
                        swiglu,
                        self.rounds,
                    )
                    why = fit if isinstance(fit, str) else None
            if why is None:
                why = proved(xv, wv, wvs, swiglu, self.rounds)
            if not (why is None or (why is NO_LAUNCH and self.fallback)):
                left.add(why, node)
                continue
            ov = val(node)
            with graph.inserting_before(first):
                made = graph.call_function(
                    pair_products._opoverload,
                    (
                        x,
                        weight,
                        residual,
                        norm_weight,
                        weights,
                        eps,
                        swiglu,
                        self.rounds,
                        warps,
                        at_once,
                    ),
                )
                made.meta["val"] = (
                    *(_shared.empty(gm, v.shape, v) for v in first.meta["val"]),
                    _shared.empty(gm, ov.shape, ov),
                )
                out = graph.call_function(operator.getitem, (made, 3))
                out.meta["val"] = _shared.empty(gm, ov.shape, ov)
            for p in parts:
                p.replace_input_with(first, made)
            node.replace_all_uses_with(out)
            _shared.replaced(gm, pair_products._opoverload)
            counts["gated" if swiglu else "plain"] += 1
        if any(counts.values()):
            # The two launches of each pair, which nothing reads any more.
            _shared.sweep(graph)
            graph.lint()
            gm.recompile()
        left.say(gm)
        self.say(
            gm,
            f"of {len(found)} product launch(es) that end a block (linear_residual): {counts['gated']} are one launch with the gated products behind them and {counts['plain']} with the products side by side behind them (pair_products); {alone} have no such products behind them",
        )
        return gm


def fuse_pair_products(
    pair: bool = True,
    pair_gated: bool = True,
    pair_plain: bool = True,
    rounds: int = ROUNDS,
    fallback: bool = False,
) -> FusePairProducts:
    """The block pass that makes one launch of a ``linear_residual`` and the ``fused_linear`` behind it (see
    the module); behind ``layer_products.fuse_layer_products``."""
    return FusePairProducts(pair, pair_gated, pair_plain, rounds, fallback)


CATALOG = _shared.catalog(
    [
        {
            "name": "torch.vm.library.pair_products.fuse_pair_products",
            "needs": "kernels for a regime: two dependent products in one launch (a product that ends a block of a layer, and the products of its normalized rows behind it)",
            "knobs": {
                "pair": "the pass itself; False: it changes nothing (default True; decode_step.passes leaves the pass out unless pair=True)",
                "pair_gated": "a product with silu(gate) * up of its normalized rows behind it (default True)",
                "pair_plain": "a product with one to three products side by side behind it, the next layer's query, key and value (default True)",
                "rounds": "up to how many lanes of 16 output features a block of the second product computes, 1 to 6; fewer: more blocks, and all blocks of a launch have to be on the device at once (default 6)",
                "fallback": "put the operator in where the kernel does not launch too; it then runs the two launches of layer_products, and those the operators (default False)",
            },
            "regime": "bfloat16 on CUDA, 1 to 8 rows, a hidden size H that is a multiple of 128 from 512 to 1536, all blocks of a launch on the device at once: behind the first product at most 16 x lanes x (multiprocessors - H / 16) output features, a gate half of that, with 6 lanes a block up to H = 1024 and 4 above (of 132 multiprocessors: 6,528 or a gate of 3,264 at H = 1024; 3,840 or a gate of 1,920 at H = 1152; 2,304 or a gate of 1,152 at H = 1536); measured on an H100 in the decode_step recipe (28 layers, hidden size 1024, bfloat16, 8 sequences, 128 slots): 882 us a step with pair=True and 946 us without, 841 and 902 us back to back; 55 pairs of the step's 111 product launches are one launch each; not measured for speed at another size or device",
            "guard": "refuses other sizes, dtypes and devices, a second product whose weights are made or written behind the first, results the graph writes, gradients (the two launches stay, with a row); a launch that is recorded by a lowering that did not say which graph it records (_shared.recording; one_cuda_graph says it) records the two launches; each kernel form is launched once per combination against the operators it stands for; measured by the recipe's check on that model (greedy decoding beside eager, 504 tokens): largest error of the logits 1.24 x eager's own against float32 with pair=True and 1.43 x without, 504 and 502 tokens eager's; against the two launches a result differs by at most one rounding of bfloat16",
            "example": "library_decode pair_products",
        }
    ]
)
