"""The products of a decoder layer on a few rows, each fused with what the
layer does around it, and the block pass that puts them in.

``fused_linear(x, weights, norm_weight, eps, residual, swiglu, squares,
warps, at_once)`` computes, for ``x`` [M, K]:

    if squares is not None:      # x is h * w for a normalization's weight w; squares: those of h, [M, K / 16]
        x = x * rsqrt(squares.sum(-1, keepdim=True) / K + eps)
    if norm_weight is not None:  # an RMS normalization in front (computed in float32, as the modules do)
        x = norm_weight * (x.float() * rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)
    outs = [x @ w.T for w in weights]
    out = silu(outs[0]) * outs[1] if swiglu else cat(outs, dim=1)
    if residual is not None:
        out = out + residual

``linear_residual(x, weight, residual, norm_weight, warps)`` is
``h = x @ weight.T + residual`` with what an RMS normalization of ``h``
needs: (h, h * norm_weight, the squares of h summed over every 16 columns),
one launch. ``fused_linear(h * norm_weight, weights, None, eps, None,
swiglu, squares, ...)`` is then the products of the normalized ``h``: each
product multiplies its rows by rsqrt(mean of squares + eps) (the row scale
of the normalization commutes with a product), so the normalization has no
kernel of its own and no block reads all of the input.

On CUDA with bfloat16 each is one launch of the tensor-core kernel of
``torch.vm.library.skinny_linear`` with the work around it; every
intermediate value is rounded to bfloat16 where the operators above round
it. Everything else runs the operators above.

    from torch.vm.library import layer_products, skinny_linear
    passes = (
        *vm.DEFAULT_PASSES,
        skinny_linear.fuse_skinny_linear(),
        layer_products.fuse_layer_products(split_norm=False),
    )

``fuse_layer_products`` runs behind ``fuse_skinny_linear`` and widens its
``multi_linear`` calls: where the two halves of one go through
``silu(a) * b`` (``swiglu``); where the input of the products is the RMS
normalization of a residual plus one product (``split_norm``); and, both
measured slower than the kernels a compiler makes of those nodes and off
by default, a normalization in front (``fuse_norm``) or a residual behind
(``fuse_residual``). A product that is none of these stays a
``multi_linear``; one that is, and that the kernel does not cover (sizes,
dtype, device, a tensor the graph writes, or a combination for which the
kernel, launched once on tensors of those shapes, does not give what the
operators give), stays too, with a row in ``torch.vm.explain``.

Measured on an H100 (28 launches replayed in a CUDA graph): silu(a) * b in
the launch costs nothing (6.6 us, against 6.6 + 2.7 for the product and a
pointwise kernel); a normalization in front costs 3.3 us (every block
reads all of x), more than the reduction kernel it replaces; a residual
behind costs 0.45 us and only saves a launch where the next normalization
is fused too. A launch is about 3.2 us + 0.285 us per MB of weights
whatever its shape.
"""

import operator
from typing import Any

import torch
import torch.fx
from torch.vm.kernels._shared import calls, val
from torch.vm.library import _shared, skinny_linear
from torch.vm.library._shared import between, Left, NO_LAUNCH, Pass, yes_or_no
from torch.vm.library.skinny_linear import MAX_WEIGHTS, multi_linear


_SOURCE = (
    _shared.BF16
    + r"""
#define MMA(A0, A1, A2, A3, B0, B1) { float d0, d1, d2, d3; \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n" \
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) : "r"(A0), "r"(A1), "r"(A2), "r"(A3), "r"(B0), "r"(B1), "f"(c0), "f"(c1), "f"(c2), "f"(c3)); \
    c0 = d0; c1 = d1; c2 = d2; c3 = d3; }
// 8 values of x, each times the row's scale, rounded, times its weight, rounded: what the normalization hands on.
__device__ __forceinline__ uint4 normalized(const uint4 xv, const uint4 wv, const float scale) {
    float x[8], w[8];
    unsigned int r[8];
    unpack8(xv, x); unpack8(wv, w);
    for (int i = 0; i < 8; ++i) r[i] = st(rnd(x[i] * scale) * w[i]);
    return make_uint4(r[0] | (r[1] << 16), r[2] | (r[3] << 16), r[4] | (r[5] << 16), r[6] | (r[7] << 16));
}
// silu(a) * b on two products, each rounded where the operators round.
__device__ __forceinline__ float glu(float a, float b) {
    a = rnd(a);
    return rnd(a / (1.0f + __expf(-a))) * rnd(b);
}

// The kernel of torch.vm.library.skinny_linear (one block per 16 output features of one weight; its warps split K; a lane
// takes 16 bytes of two rows of the weight and of one row of x per 64 bytes, for two tensor-core products), with
// NORM: x is normalized first (every block computes the 8 scales itself: x is small, the weights are not);
// EPI 1: a residual is added to the result; EPI 2: a block is 8 output features, the 16 rows of its products are
// 8 rows of w0 over the same 8 rows of w1, and the result is silu(first) * second.
// WITHSQ (with EPI 1): the result times nw goes to `weighted`, and the squares of the result go to `squares`, by
// row and block; SCALEX: x is such a `weighted`, `squares` those of what it was made from ([M][K / 16]), and
// every product is multiplied by its row's rsqrt(mean of squares + eps): the normalization, whose row scale
// commutes with the product, without a kernel of its own and without any block reading all of x.
extern "C" __global__ void fused_linear(const elem_t* x, const elem_t* w0, const elem_t* w1, const elem_t* w2,
                                        const elem_t* w3, elem_t* out, const elem_t* nw, const elem_t* res,
                                        elem_t* weighted, float* squares,
                                        int M, int K, int N0, int N1, int N2, int N3, double eps_d) {
    extern __shared__ float shared[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    int tile = blockIdx.x;
    const int kw = warps, part = warp;
#if EPI == 2
    // A block is 8 output features: the 16 rows of its products are 8 rows of w0 over the same 8 rows of w1.
    const int column = 0, total = N0;
    const int n0 = tile * 8;
    const elem_t* w = w0;
    const elem_t* wsecond = w1 + (size_t)(n0 + g) * K;
#else
    const elem_t* w = w0;
    int column = 0;
    if (tile >= N0 / 16) { tile -= N0 / 16; column += N0; w = w1;
        if (tile >= N1 / 16) { tile -= N1 / 16; column += N1; w = w2;
            if (tile >= N2 / 16) { tile -= N2 / 16; column += N2; w = w3; } } }
    const int total = N0 + N1 + N2 + N3;
    const int n0 = tile * 16;
    const elem_t* wsecond = w + (size_t)(n0 + g + 8) * K;
#endif
    const int pairs = K >> 5;            // 32 columns (64 bytes of a row) each: two products
    const int per = (pairs + kw - 1) / kw;
    const int first = part * per;
    const int last = min(pairs, first + per);
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    const uint4* wa = (const uint4*)(w + (size_t)(n0 + g) * K) + t;
    const uint4* wb = (const uint4*)wsecond + t;
    const uint4* xr = (const uint4*)(x + (size_t)(g < M ? g : 0) * K) + t;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    uint4 a[UNROLL], b[UNROLL], xx[UNROLL];
#if SCALEX && SQPER
    // This lane's squares of rows 2t and 2t + 1 (lane g has a run of SQPER of each row) are asked for in front of
    // the weights, as 16-byte loads whose number the compiler knows: all of them are on their way at once, and
    // the scales are there before the weights are. (Measured on an H100, 28 launches as one CUDA graph, K 1024,
    // 256 blocks: 5.2 us against 5.4 with the loop below, which asks for a load when the one before it has come
    // back, behind the weights. Not for silu(a) * b, EPI 2: 7.8 us against 7.1 there, as the note below has it.)
    float4 sqe[SQPER / 4], sqo[SQPER / 4];
    if (warp == 0) {
        const float4 none = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4* pe = (const float4*)(squares + (size_t)(2 * t) * (8 * SQPER) + g * SQPER);
        const float4* po = (const float4*)(squares + (size_t)(2 * t + 1) * (8 * SQPER) + g * SQPER);
        for (int i = 0; i < SQPER / 4; ++i) { sqe[i] = 2 * t < M ? pe[i] : none; sqo[i] = 2 * t + 1 < M ? po[i] : none; }
    }
#endif
    // The first loads of the weight are asked for before the scales are computed.
    for (int j = 0; j < UNROLL; ++j) {
        const bool on = first + j < last;
        const int o = on ? (first + j) * 4 : 0;
        a[j] = on ? wa[o] : zero; b[j] = on ? wb[o] : zero; xx[j] = (on && g < M) ? xr[o] : zero;
    }
    // What the block's first warp needs behind its products (the residual, the normalization's weight, the row
    // scales) is read now, beside the weights, not behind the last product. `never` is 0 (M is at most 8),
    // which the compiler cannot know: the first product then needs what was read, so the reads stay here.
    const unsigned int never = M > 255 ? 0xffffffffu : 0u;
    unsigned int early = 0u;
    const size_t col0 = (size_t)column + n0 + g;
    const size_t at0 = (size_t)(2 * t) * total + col0, at1 = (size_t)(2 * t + 1) * total + col0;
#if EPI == 1
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (warp == 0) {
        if (2 * t < M) { q0 = ld(res[at0]); q2 = ld(res[at0 + 8]); }
        if (2 * t + 1 < M) { q1 = ld(res[at1]); q3 = ld(res[at1 + 8]); }
        early |= __float_as_uint(q0) | __float_as_uint(q1) | __float_as_uint(q2) | __float_as_uint(q3);
    }
#endif
#if WITHSQ
    float nwa = 0.0f, nwb = 0.0f;
    if (warp == 0) {
        nwa = ld(nw[col0]); nwb = ld(nw[col0 + 8]);
        early |= __float_as_uint(nwa) | __float_as_uint(nwb);
    }
#endif
#if SCALEX && SQSTRIDED
    // With silu(a) * b: this lane's squares of rows 2t and 2t + 1 (one of every 8, as the loop below reads them),
    // asked for here, behind the weights' first loads, all at once: the kernel is compiled for their number. In
    // the loop below, whose length the compiler does not know, a load is asked for when the one before it has
    // come back, and the first warp's first product waits for the last (the launch of 384 blocks: 7.1 us with
    // the squares read so, 6.6 without squares).
    float sqe[SQSTRIDED], sqo[SQSTRIDED];
    if (warp == 0) {
        const float* pe = squares + (size_t)(2 * t) * (8 * SQSTRIDED) + g;
        const float* po = squares + (size_t)(2 * t + 1) * (8 * SQSTRIDED) + g;
        for (int i = 0; i < SQSTRIDED; ++i) { sqe[i] = 2 * t < M ? pe[8 * i] : 0.0f; sqo[i] = 2 * t + 1 < M ? po[8 * i] : 0.0f; }
    }
#endif
#if SCALEX
    // The scales of rows 2t and 2t + 1: the 8 lanes that have these rows share the rows' squares.
    float se = 1.0f, so = 1.0f;
    if (warp == 0) {
        const int parts = K >> 4;
        float even = 0.0f, odd = 0.0f;
#if SQSTRIDED
        for (int i = 0; i < SQSTRIDED; ++i) {
            if (2 * t < M) even += sqe[i];
            if (2 * t + 1 < M) odd += sqo[i];
        }
#else
#if SQPER
        // (Lane g's run of each row, summed as the 16-byte loop below sums it.)
        for (int i = 0; i < SQPER / 4; ++i) {
            if (2 * t < M) even += (sqe[i].x + sqe[i].y) + (sqe[i].z + sqe[i].w);
            if (2 * t + 1 < M) odd += (sqo[i].x + sqo[i].y) + (sqo[i].z + sqo[i].w);
        }
#else
#if EPI != 2
        // (Measured: 16-byte loads of the squares are faster here, 5.6 us against 5.8, and slower in the launch
        // with silu(a) * b, 8.1 against 7.1.)
        if (parts % 32 == 0) {
            // Lane g has a run of parts / 8 squares of each row.
            const int run = parts >> 3;
            if (2 * t < M) {
                const float4* sq = (const float4*)(squares + (size_t)(2 * t) * parts + g * run);
                for (int i = 0; i < run / 4; ++i) { const float4 v = sq[i]; even += (v.x + v.y) + (v.z + v.w); }
            }
            if (2 * t + 1 < M) {
                const float4* sq = (const float4*)(squares + (size_t)(2 * t + 1) * parts + g * run);
                for (int i = 0; i < run / 4; ++i) { const float4 v = sq[i]; odd += (v.x + v.y) + (v.z + v.w); }
            }
        } else
#endif
        {
            if (2 * t < M) { const float* sq = squares + (size_t)(2 * t) * parts; for (int i = g; i < parts; i += 8) even += sq[i]; }
            if (2 * t + 1 < M) { const float* sq = squares + (size_t)(2 * t + 1) * parts; for (int i = g; i < parts; i += 8) odd += sq[i]; }
        }
#endif
#endif
        for (int o = 4; o < 32; o <<= 1) {
            even += __shfl_xor_sync(0xffffffffu, even, o);
            odd += __shfl_xor_sync(0xffffffffu, odd, o);
        }
        se = rsqrtf(even / (float)K + (float)eps_d);
        so = rsqrtf(odd / (float)K + (float)eps_d);
        early |= __float_as_uint(se) | __float_as_uint(so);
    }
#endif
    xx[0].x ^= early & never;
#if NORM
    // The mean of the squares of row g: the lanes (g, 0..3) of every warp share the row's 16-byte chunks.
    float scale = 0.0f;
    {
        float p = 0.0f;
        if (g < M) {
            const uint4* row = (const uint4*)(x + (size_t)g * K);
            const int chunks = K >> 3, step = warps * 4;
            for (int c = warp * 4 + t; c < chunks; c += step) {
                float e[8];
                unpack8(row[c], e);
                for (int i = 0; i < 8; ++i) p += e[i] * e[i];
            }
        }
        p += __shfl_xor_sync(0xffffffffu, p, 1);
        p += __shfl_xor_sync(0xffffffffu, p, 2);
        float* rows = shared + warps * 128;
        if (t == 0) rows[warp * 8 + g] = p;
        __syncthreads();
        float sum = 0.0f;
        for (int i = 0; i < warps; ++i) sum += rows[i * 8 + g];
        scale = rsqrtf(sum / (float)K + (float)eps_d);
    }
    const uint4* nwp = (const uint4*)nw + t;
#endif
    // UNROLL pairs at a time: every load of them is issued before the first product waits for one.
    for (int s = first; s < last; s += UNROLL) {
        if (s != first) {
            for (int j = 0; j < UNROLL; ++j) {
                const bool on = s + j < last;
                const int o = on ? (s + j) * 4 : 0;
                a[j] = on ? wa[o] : zero; b[j] = on ? wb[o] : zero; xx[j] = (on && g < M) ? xr[o] : zero;
            }
        }
#if NORM
        for (int j = 0; j < UNROLL; ++j)
            if (s + j < last && g < M) xx[j] = normalized(xx[j], nwp[(s + j) * 4], scale);
#endif
        for (int j = 0; j < UNROLL; ++j) {
            MMA(a[j].x, b[j].x, a[j].y, b[j].y, xx[j].x, xx[j].y)
            MMA(a[j].z, b[j].z, a[j].w, b[j].w, xx[j].z, xx[j].w)
        }
    }
    float* mine = shared + (warp * 32 + lane) * 4;
    mine[0] = c0; mine[1] = c1; mine[2] = c2; mine[3] = c3;
    __syncthreads();
    if (warp == 0) {
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        for (int i = 0; i < kw; ++i) {
            const float* p = shared + (i * 32 + lane) * 4;
            r0 += p[0]; r1 += p[1]; r2 += p[2]; r3 += p[3];
        }
#if SCALEX
        r0 *= se; r2 *= se; r1 *= so; r3 *= so;
#endif
#if EPI == 2
        if (2 * t < M) out[at0] = st(glu(r0, r2));
        if (2 * t + 1 < M) out[at1] = st(glu(r1, r3));
#else
#if EPI == 1
        if (2 * t < M) { r0 = rnd(r0) + q0; r2 = rnd(r2) + q2; }
        if (2 * t + 1 < M) { r1 = rnd(r1) + q1; r3 = rnd(r3) + q3; }
#endif
        if (2 * t < M) { out[at0] = st(r0); out[at0 + 8] = st(r2); }
        if (2 * t + 1 < M) { out[at1] = st(r1); out[at1 + 8] = st(r3); }
#if WITHSQ
        {
            float even = 0.0f, odd = 0.0f;
            if (2 * t < M) {
                r0 = rnd(r0); r2 = rnd(r2);
                weighted[at0] = st(r0 * nwa); weighted[at0 + 8] = st(r2 * nwb);
                even = r0 * r0 + r2 * r2;
            }
            if (2 * t + 1 < M) {
                r1 = rnd(r1); r3 = rnd(r3);
                weighted[at1] = st(r1 * nwa); weighted[at1 + 8] = st(r3 * nwb);
                odd = r1 * r1 + r3 * r3;
            }
            for (int o = 4; o < 32; o <<= 1) {
                even += __shfl_xor_sync(0xffffffffu, even, o);
                odd += __shfl_xor_sync(0xffffffffu, odd, o);
            }
            const int tiles = total >> 4;
            if (g == 0) {
                if (2 * t < M) squares[(size_t)(2 * t) * tiles + tile] = even;
                if (2 * t + 1 < M) squares[(size_t)(2 * t + 1) * tiles + tile] = odd;
            }
        }
#endif
#endif
    }
}
"""
)


_kernels: dict[Any, Any] = {}


def _kernel(
    unroll, norm, epi, with_squares=False, scaled=False, squares_per_lane=0, strided=0
):
    key = (unroll, norm, epi, with_squares, scaled, squares_per_lane, strided)
    kernel = _kernels.get(key)
    if kernel is None:
        source = (
            _SOURCE.replace("UNROLL", str(unroll))
            .replace("NORM", str(int(norm)))
            .replace("EPI", str(epi))
        )
        source = source.replace("WITHSQ", str(int(with_squares))).replace(
            "SCALEX", str(int(scaled))
        )
        source = source.replace("SQPER", str(squares_per_lane)).replace(
            "SQSTRIDED", str(strided)
        )
        kernel = _kernels[key] = torch.cuda._compile_kernel(source, "fused_linear")
    return kernel


def plain(x, weights, norm_weight, eps, residual, swiglu, squares=None):
    """The operators ``fused_linear`` stands for."""
    if squares is not None:
        scale = torch.rsqrt(squares.sum(-1, keepdim=True) / x.shape[1] + eps)
        x = (x.to(torch.float32) * scale).to(x.dtype)
    if norm_weight is not None:
        x = _shared.rms(x, norm_weight, eps)
    outs = [torch.mm(x, w.t()) for w in weights]
    if swiglu:
        out = torch.nn.functional.silu(outs[0]) * outs[1]
    else:
        out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)
    if residual is not None:
        out = out + residual.reshape(out.shape)
    return out


def unfit(x, weights, norm_weight, residual, swiglu, squares=None, max_rows=8):
    """Why the kernel does not take these products whatever the device
    and dtype (the sizes are the graph's), or None."""
    why = skinny_linear.unfit(x, weights, max_rows)
    if why is not None:
        return why
    if squares is not None:
        if tuple(squares.shape) != (x.shape[0], x.shape[1] // 16) or x.shape[1] % 16:
            return "squares that are not one per 16 columns of every row"
        if (
            squares.dtype != torch.float32
            or norm_weight is not None
            or residual is not None
        ):
            return "a form the kernel does not have"
    if norm_weight is not None and tuple(norm_weight.shape) != (x.shape[1],):
        return "a normalization weight that is not one per input feature"
    wide = weights[0].shape[0] if swiglu else sum(w.shape[0] for w in weights)
    if swiglu and (
        len(weights) != 2
        or weights[0].shape != weights[1].shape
        or residual is not None
    ):
        return "a gate whose two weights differ in shape"
    if residual is not None and residual.numel() != x.shape[0] * wide:
        return "a residual of another size than the products"
    return None


def on_device(x, weights, norm_weight, residual, squares=None):
    """Why the kernel does not launch for these tensors, or None."""
    why = skinny_linear.on_device(x, weights)
    if why is not None:
        return why
    for t in (norm_weight, residual):
        if t is not None and not (t.is_cuda and t.dtype == x.dtype):
            return "a normalization weight or residual of another dtype or device"
    if squares is not None and not squares.is_cuda:
        return "not on CUDA"
    return None


def launch(x, weights, norm_weight, eps, residual, swiglu, squares, warps, at_once):
    """The kernel's result, or None where it does not launch."""
    if unfit(x, weights, norm_weight, residual, swiglu, squares) is not None:
        return None
    if on_device(x, weights, norm_weight, residual, squares) is not None:
        return None
    x = x.contiguous()
    weights = [w.contiguous() for w in weights]
    norm = norm_weight.contiguous() if norm_weight is not None else None
    res = residual.contiguous() if residual is not None else None
    sq = squares.contiguous() if squares is not None else None
    if any(t is not None and t.data_ptr() % 16 for t in (x, norm, sq, *weights)):
        return None
    rows, k = x.shape
    sizes = [w.shape[0] for w in weights] + [0] * (MAX_WEIGHTS - len(weights))
    pointers = list(weights) + [weights[0]] * (MAX_WEIGHTS - len(weights))
    wide = sizes[0] if swiglu else sum(sizes)
    out = torch.empty((rows, wide), dtype=x.dtype, device=x.device)
    tiles = sizes[0] // 8 if swiglu else sum(sizes) // 16
    block_warps, unroll = skinny_linear.launch_shape(k, tiles, warps)
    epi = 2 if swiglu else 1 if res is not None else 0
    try:
        # The squares of a row that a lane of a block's first warp sums (an eighth of them, one after the other),
        # where the products are side by side and those are a few whole 16-byte loads: the kernel is compiled for
        # that number and asks for them in front of the weights.
        parts = k >> 4
        each = (
            parts // 8
            if sq is not None
            and not swiglu
            and parts % 32 == 0
            and parts // 8 <= at_once
            else 0
        )
        # With silu(a) * b: the same squares, one of every 8 as that kernel's loop reads them, where they are few.
        strided = (
            parts // 8
            if sq is not None and swiglu and parts % 8 == 0 and parts // 8 <= at_once
            else 0
        )
        _kernel(unroll, norm is not None, epi, False, sq is not None, each, strided)(
            grid=(tiles, 1, 1),
            block=(32 * block_warps, 1, 1),
            args=[
                x,
                *pointers,
                out,
                norm if norm is not None else x,
                res if res is not None else x,
                x,
                sq if sq is not None else x,
                rows,
                k,
                *sizes,
                float(eps),
            ],
            shared_mem=block_warps * 32 * 4 * 4 + block_warps * 8 * 4,
        )
    except RuntimeError:
        # A launch the device turns down launched nothing.
        return None
    return out


@torch.library.custom_op("vmlibrary::fused_linear", mutates_args=())
def fused_linear(
    x: torch.Tensor,
    weights: list[torch.Tensor],
    norm_weight: torch.Tensor | None,
    eps: float,
    residual: torch.Tensor | None,
    swiglu: bool,
    squares: torch.Tensor | None,
    warps: int,
    at_once: int,
) -> torch.Tensor:
    out = launch(
        x, weights, norm_weight, eps, residual, swiglu, squares, warps, at_once
    )
    _shared.count("fused_linear" if out is not None else "fused_linear_plain")
    return (
        out
        if out is not None
        else plain(x, weights, norm_weight, eps, residual, swiglu, squares)
    )


@fused_linear.register_fake
def _(x, weights, norm_weight, eps, residual, swiglu, squares, warps, at_once):
    wide = weights[0].shape[0] if swiglu else sum(w.shape[0] for w in weights)
    return torch.empty((x.shape[0], wide), dtype=x.dtype, device=x.device)


def plain_summed(x, weight, residual, norm_weight):
    """The operators ``linear_residual`` stands for."""
    h = torch.mm(x, weight.t()) + residual.reshape(x.shape[0], weight.shape[0])
    squares = h.to(torch.float32).pow(2).reshape(h.shape[0], -1, 16).sum(-1)
    return h, h * norm_weight, squares


def unfit_summed(x, weight, residual, norm_weight, max_rows=8):
    why = skinny_linear.unfit(x, [weight], max_rows)
    if why is not None:
        return why
    rows, wide = x.shape[0], weight.shape[0]
    if residual.numel() != rows * wide or tuple(norm_weight.shape) != (wide,):
        return "a residual or a normalization weight of another size than the product"
    return None


def launch_summed(x, weight, residual, norm_weight, warps):
    """The kernel's three results, or None where it does not launch."""
    if unfit_summed(x, weight, residual, norm_weight) is not None:
        return None
    if on_device(x, [weight], norm_weight, residual) is not None:
        return None
    xc, wc, res, norm = (
        x.contiguous(),
        weight.contiguous(),
        residual.contiguous(),
        norm_weight.contiguous(),
    )
    if any(t.data_ptr() % 16 for t in (xc, wc)):
        return None
    rows, k = xc.shape
    wide = wc.shape[0]
    h = torch.empty((rows, wide), dtype=x.dtype, device=x.device)
    weighted = torch.empty((rows, wide), dtype=x.dtype, device=x.device)
    squares = torch.empty((rows, wide // 16), dtype=torch.float32, device=x.device)
    tiles = wide // 16
    block_warps, unroll = skinny_linear.launch_shape(k, tiles, warps)
    try:
        _kernel(unroll, False, 1, True, False)(
            grid=(tiles, 1, 1),
            block=(32 * block_warps, 1, 1),
            args=[
                xc,
                wc,
                wc,
                wc,
                wc,
                h,
                norm,
                res,
                weighted,
                squares,
                rows,
                k,
                wide,
                0,
                0,
                0,
                0.0,
            ],
            shared_mem=block_warps * 32 * 4 * 4 + block_warps * 8 * 4,
        )
    except RuntimeError:
        return None
    return h, weighted, squares


@torch.library.custom_op("vmlibrary::linear_residual", mutates_args=())
def linear_residual(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    warps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``h = x @ weight.T + residual`` with what an RMS normalization of
    ``h`` needs, in one launch: (h, h * norm_weight, the squares of h
    summed over every 16 columns)."""
    out = launch_summed(x, weight, residual, norm_weight, warps)
    _shared.count("linear_residual" if out is not None else "linear_residual_plain")
    return out if out is not None else plain_summed(x, weight, residual, norm_weight)


@linear_residual.register_fake
def _(x, weight, residual, norm_weight, warps):
    rows, wide = x.shape[0], weight.shape[0]
    return (
        torch.empty((rows, wide), dtype=x.dtype, device=x.device),
        torch.empty((rows, wide), dtype=x.dtype, device=x.device),
        torch.empty((rows, wide // 16), dtype=torch.float32, device=x.device),
    )


def proved(xv, wvs, norm, residual, swiglu, squares, warps, at_once):
    """Why ``fused_linear`` is not its operators for tensors like these
    (launched once per combination on tensors of the pass's own), or None.
    ``norm``, ``residual``, ``squares``: whether the call has one."""
    if skinny_linear.on_device(xv, wvs) is not None:
        return NO_LAUNCH
    rows, k = xv.shape
    wide = wvs[0].shape[0] if swiglu else sum(w.shape[0] for w in wvs)

    def make(g: torch.Generator) -> tuple[Any, ...]:
        x = _shared.drawn(g, xv.shape, xv)
        weights = [_shared.drawn(g, w.shape, w, 0.05) for w in wvs]
        nw = (_shared.drawn(g, (k,), xv, 0.25) + 1.0).to(xv.dtype) if norm else None
        res = _shared.drawn(g, (rows, wide), xv) if residual else None
        sq = None
        if squares:
            sq = (torch.rand((rows, k // 16), generator=g) * 16.0 + 4.0).to(xv.device)
        return (x, weights, nw, res, sq)

    key = (
        "fused_linear",
        _shared.signature(xv, wvs),
        norm,
        residual,
        swiglu,
        squares,
        warps,
        at_once,
    )
    return _shared.launch_checked(
        key,
        make,
        lambda x, ws, nw, res, sq: launch(
            x, ws, nw, 1e-6, res, swiglu, sq, warps, at_once
        ),
        lambda x, ws, nw, res, sq: plain(x, ws, nw, 1e-6, res, swiglu, sq),
        dtype=xv.dtype,
    )


def proved_summed(xv, wv, warps):
    """The same for ``linear_residual``."""
    if skinny_linear.on_device(xv, [wv]) is not None:
        return NO_LAUNCH
    rows, wide = xv.shape[0], wv.shape[0]

    def make(g: torch.Generator) -> tuple[Any, ...]:
        x = _shared.drawn(g, xv.shape, xv)
        nw = (_shared.drawn(g, (wide,), xv, 0.25) + 1.0).to(xv.dtype)
        return (
            x,
            _shared.drawn(g, wv.shape, wv, 0.05),
            _shared.drawn(g, (rows, wide), xv),
            nw,
        )

    key = ("linear_residual", _shared.signature(xv, wv), warps)
    return _shared.launch_checked(
        key, make, lambda *a: launch_summed(*a, warps), plain_summed, dtype=xv.dtype
    )


class FuseLayerProducts(Pass):
    """The block pass ``fuse_layer_products`` returns."""

    name = "fuse_layer_products"

    def __init__(
        self,
        swiglu: bool = True,
        split_norm: bool = True,
        fuse_norm: bool = False,
        fuse_residual: bool = False,
        at_once: int = 16,
        warps: int = 2048,
        fallback: bool = False,
    ) -> None:
        self.swiglu = yes_or_no("swiglu", swiglu)
        self.split_norm = yes_or_no("split_norm", split_norm)
        self.fuse_norm = yes_or_no("fuse_norm", fuse_norm)
        self.fuse_residual = yes_or_no("fuse_residual", fuse_residual)
        self.at_once = between("at_once", at_once, 0, 64)
        self.warps = between("warps", warps, 32, 8192)
        self.fallback = yes_or_no("fallback", fallback)
        super().__init__(
            swiglu=swiglu,
            split_norm=split_norm,
            fuse_norm=fuse_norm,
            fuse_residual=fuse_residual,
            at_once=at_once,
            warps=warps,
            fallback=fallback,
        )

    def _ok(self, why: str | None) -> bool:
        return why is None or (why is NO_LAUNCH and self.fallback)

    def _summed(self, gm: torch.fx.GraphModule, x: torch.fx.Node) -> Any:
        """(the product, the residual, their sum, the normalization's
        weight, its eps) if ``x`` is a view of the RMS normalization of
        residual + (a view of) one product of a single weight that nothing
        else reads; a reason where it is that and the kernel does not
        cover it; else None."""
        aten = torch.ops.aten
        views = (aten.view.default, aten._unsafe_view.default, aten.reshape.default)
        if not (
            calls(x, *views)
            and isinstance(x.args[0], torch.fx.Node)
            and len(x.users) == 1
        ):
            return None
        scaled = x.args[0]
        found = _shared.rms_of(scaled)
        if found is None or len(scaled.users) != 1:
            return None
        total, norm_weight, eps = found
        if not calls(total, aten.add.Tensor) or len(total.args) != 2 or total.kwargs:
            return None
        if _shared.mutated(total) or _shared.mutated(norm_weight):
            return None
        tv, xv = val(total), val(x)
        if tv is None or xv is None or tv.numel() != xv.numel() or xv.dim() != 2:
            return None
        for tail, other in (total.args, total.args[::-1]):
            if (
                not isinstance(tail, torch.fx.Node)
                or not isinstance(other, torch.fx.Node)
                or tail is other
            ):
                continue
            n = tail
            while calls(n, *views) and len(n.users) == 1:
                n = n.args[0]
            if not (
                calls(n, multi_linear._opoverload)
                and len(n.users) == 1
                and len(n.args[1]) == 1
            ):
                continue
            rv, av, nv = val(other), val(n.args[0]), val(n)
            if (
                rv is None
                or av is None
                or nv is None
                or rv.requires_grad
                or av.requires_grad
            ):
                continue
            if (
                _shared.mutated(other)
                or nv.shape[1] != xv.shape[1]
                or nv.shape[0] != xv.shape[0]
            ):
                continue
            wv, nwv = val(n.args[1][0]), val(norm_weight)
            why = unfit_summed(av, wv, rv, nwv)
            if why is None and not self.fallback:
                why = on_device(av, [wv], nwv, rv)
            if why is None:
                why = proved_summed(av, wv, self.warps)
            if self._ok(why):
                return n, other, total, norm_weight, eps
            return f"its input's product and residual are not taken into one launch ({why})"
        return None

    def __call__(
        self, gm: torch.fx.GraphModule, input_types: list[Any]
    ) -> torch.fx.GraphModule:
        aten = torch.ops.aten
        graph = gm.graph
        views = (aten.view.default, aten._unsafe_view.default, aten.reshape.default)
        found = [n for n in graph.nodes if calls(n, multi_linear._opoverload)]
        if not found:
            return gm
        on_cuda = any(val(n) is not None and val(n).is_cuda for n in found)
        why = _shared.whole_graph(gm, on_cuda, self.fallback)
        if why is not None:
            self.say(gm, f"the graph is left as it is: {why}")
            return gm
        left = Left("product launch(es)")
        counts = {"gate": 0, "split": 0, "norm": 0, "residual": 0}

        def make(target: Any, args: Any, shape: Any, like: Any) -> torch.fx.Node:
            node = graph.call_function(target, args)
            node.meta["val"] = _shared.empty(gm, shape, like)
            return node

        def chain(n: torch.fx.Node) -> tuple[torch.fx.Node, Any]:
            """(the last of the views of ``n`` that only the next node
            reads, or ``n``; the node that reads it)."""
            while len(n.users) == 1:
                reader = next(iter(n.users))
                if not calls(reader, *views):
                    return n, reader
                n = reader
            return n, None

        _shared.sweep(graph)
        for node in list(graph.nodes):
            if getattr(node, "_erased", False):
                continue
            if (
                not calls(node, multi_linear._opoverload)
                or node.kwargs
                or len(node.args) != 3
            ):
                continue
            x, weights = node.args[:2]
            xv, out = val(x), val(node)
            if xv is None or out is None or xv.requires_grad or xv.dim() != 2:
                continue
            norm = None
            if (
                self.fuse_norm
                and calls(x, *views)
                and isinstance(x.args[0], torch.fx.Node)
            ):
                seen = _shared.rms_of(x.args[0])
                if (
                    seen is not None
                    and not _shared.mutated(seen[0])
                    and not _shared.mutated(seen[1])
                ):
                    norm = seen
            gate = residual = last = None
            users = list(node.users)
            same = len(weights) == 2 and val(weights[0]).shape == val(weights[1]).shape
            if self.swiglu and same and len(users) == 2:
                wide = val(weights[0]).shape[0]
                halves = {}
                for u in users:
                    if (
                        calls(u, aten.slice.Tensor)
                        and len(u.args) == 4
                        and not u.kwargs
                        and u.args[1] == 1
                    ):
                        if u.args[2] == 0 and u.args[3] == wide:
                            halves[0] = u
                        elif u.args[2] == wide and u.args[3] >= 2 * wide:
                            halves[1] = u
                if len(halves) == 2:
                    _, act = chain(halves[0])
                    up, product = chain(halves[1])
                    if (
                        calls(act, aten.silu.default)
                        and len(act.users) == 1
                        and next(iter(act.users)) is product
                    ):
                        if (
                            calls(product, aten.mul.Tensor)
                            and not product.kwargs
                            and tuple(product.args) in ((act, up), (up, act))
                        ):
                            pv = val(product)
                            if (
                                pv is not None
                                and pv.dtype == xv.dtype
                                and pv.numel() == xv.shape[0] * wide
                            ):
                                gate, last = True, product
            elif self.fuse_residual and len(weights) == 1 and len(users) == 1:
                tail, end = chain(node)
                if (
                    calls(end, aten.add.Tensor)
                    and len(end.args) == 2
                    and not end.kwargs
                ):
                    rest = [arg for arg in end.args if arg is not tail]
                    if len(rest) == 1 and isinstance(rest[0], torch.fx.Node):
                        rv, ev = val(rest[0]), val(end)
                        if (
                            rv is not None
                            and ev is not None
                            and rv.dtype == xv.dtype
                            and rv.shape == ev.shape
                            and rv.numel() == out.numel()
                        ):
                            if not rv.requires_grad and not _shared.mutated(rest[0]):
                                residual, last = rest[0], end
            # The input a normalization of (a residual + one product): that product's launch leaves what the
            # normalization needs, and these products scale their rows themselves (see linear_residual).
            split = (
                self._summed(gm, x)
                if self.split_norm and norm is None and residual is None
                else None
            )
            if isinstance(split, str):
                left.add(split, node)
                split = None
            if norm is None and last is None and split is None:
                continue
            wvs = [val(w) for w in weights]
            nwv = val(norm[1]) if norm is not None else None
            rv = val(residual) if residual is not None else None
            sqv = (
                _shared.empty(gm, (xv.shape[0], xv.shape[1] // 16), xv, torch.float32)
                if split is not None
                else None
            )
            why = unfit(xv, wvs, nwv, rv, bool(gate), sqv)
            if why is None and not self.fallback:
                why = on_device(xv, wvs, nwv, rv)
            if why is None:
                why = proved(
                    xv,
                    wvs,
                    norm is not None,
                    residual is not None,
                    bool(gate),
                    split is not None,
                    self.warps,
                    self.at_once,
                )
            if not self._ok(why):
                left.add(why, node)
                continue
            squares, eps = None, norm[2] if norm is not None else 0.0
            if split is not None:
                first, summand, total, norm_weight, eps = split
                tv = val(total)
                rows, wide = xv.shape
                with graph.inserting_before(total):
                    made = graph.call_function(
                        linear_residual._opoverload,
                        (
                            first.args[0],
                            first.args[1][0],
                            summand,
                            norm_weight,
                            self.warps,
                        ),
                    )
                    made.meta["val"] = (
                        _shared.empty(gm, (rows, wide), xv),
                        _shared.empty(gm, (rows, wide), xv),
                        _shared.empty(gm, (rows, wide // 16), xv, torch.float32),
                    )
                    summed = make(operator.getitem, (made, 0), (rows, wide), xv)
                    shaped = make(
                        aten.view.default, (summed, list(tv.shape)), tv.shape, tv
                    )
                    weighted = make(operator.getitem, (made, 1), (rows, wide), xv)
                    squares = graph.call_function(operator.getitem, (made, 2))
                    squares.meta["val"] = _shared.empty(
                        gm, (rows, wide // 16), xv, torch.float32
                    )
                total.replace_all_uses_with(shaped)
                _shared.replaced(gm, linear_residual._opoverload)
                counts["split"] += 1
            where = last if last is not None else node
            with graph.inserting_before(where):
                if split is not None:
                    source = weighted
                else:
                    source = (
                        make(aten.view.default, (norm[0], list(xv.shape)), xv.shape, xv)
                        if norm is not None
                        else x
                    )
                shape = (xv.shape[0], val(weights[0]).shape[0]) if gate else out.shape
                args = (
                    source,
                    weights,
                    norm[1] if norm is not None else None,
                    eps,
                    residual,
                    bool(gate),
                    squares,
                    self.warps,
                    self.at_once,
                )
                new = make(fused_linear._opoverload, args, shape, xv)
                if last is not None:
                    lv = val(last)
                    new = make(aten.view.default, (new, list(lv.shape)), lv.shape, lv)
            (last if last is not None else node).replace_all_uses_with(new)
            _shared.replaced(gm, fused_linear._opoverload)
            counts["gate"] += bool(gate)
            counts["norm"] += norm is not None
            counts["residual"] += residual is not None
        if any(counts.values()):
            # What only the replaced nodes read.
            _shared.sweep(graph)
            graph.lint()
            gm.recompile()
        left.say(gm)
        still = sum(1 for n in graph.nodes if calls(n, multi_linear._opoverload))
        self.say(
            gm,
            f"of {len(found)} product launch(es): {counts['gate']} also compute silu(a) * b, {counts['split']} scale their rows by a normalization whose squares the product in front of it leaves (linear_residual), {counts['norm']} normalize in front, {counts['residual']} add a residual; {still} stay multi_linear",
        )
        return gm


def fuse_layer_products(
    swiglu: bool = True,
    split_norm: bool = True,
    fuse_norm: bool = False,
    fuse_residual: bool = False,
    at_once: int = 16,
    warps: int = 2048,
    fallback: bool = False,
) -> FuseLayerProducts:
    """The block pass that widens ``multi_linear`` over a layer's gate,
    normalizations and residuals (see the module)."""
    return FuseLayerProducts(
        swiglu, split_norm, fuse_norm, fuse_residual, at_once, warps, fallback
    )


CATALOG = _shared.catalog(
    [
        {
            "name": "torch.vm.library.layer_products.fuse_layer_products",
            "needs": "kernels for a regime: a product with its norm (a layer's products fused with its gate, normalizations and residuals)",
            "knobs": {
                "swiglu": "silu(a) * b of two products of one input in their launch (default True)",
                "split_norm": "a normalization between two products split over them: no kernel of its own (default True)",
                "fuse_norm": "a normalization in front in the product's launch; measured slower (default False)",
                "fuse_residual": "a residual behind in the product's launch; measured slower alone (default False)",
                "at_once": "up to how many of a row's squares a lane asks for at once, 0 to 64; 0: one after the other (default 16)",
                "warps": "about how many warps a launch has in all, 32 to 8192 (default 2048)",
                "fallback": "put the operators in where the kernel does not launch too; they then run the operators they stand for (default False)",
            },
            "regime": "bfloat16 on CUDA, 1 to 8 rows; measured on an H100 in the decode_step recipe (28 layers, hidden size 1024, bfloat16, 8 sequences, 128 slots; the step 995 us): 995 us a step, 1,059 us with split_norm=False, 1,302 us with swiglu=False; a launch is about 3.2 us + 0.285 us per MB of weights",
            "guard": "refuses other sizes, dtypes and devices, a gate whose weights differ in shape, tensors the graph writes, gradients; each kernel form is launched once per combination against the operators it stands for; measured by torch.vm.trial of this pass behind fuse_skinny_linear on a 28-layer model in bfloat16 (8 entries, against a float64 run): largest error at most 1.9 x the operators' on the logits and 2.0 x on a new cache row, median 1.0 (with split_norm=False 2.7 x and 4.2 x, as fuse_skinny_linear alone)",
            "example": "library_decode layer_products",
        }
    ]
)
