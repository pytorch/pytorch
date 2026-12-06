"""The attention of one new position over a key-value cache together with
what a decoder layer does around it, as ONE launch, and the block pass
that puts it in.

``attention_step(q, k, v, q_weight, k_weight, eps_q, eps_k, cos, sin, keys,
values, position, mask, n_rep, scale, loads, block_warps)`` is

    q, k = [w * rms(t) for t, w in ((q, q_weight), (k, k_weight))]   # skipped where the weight is None
    q, k = [t * cos + rotate_half(t) * sin for t in (q, k)]          # the rotary embedding
    keys.index_copy_(2, position, k); values.index_copy_(2, position, v)
    out = scaled_dot_product_attention(q, repeat(keys), repeat(values), attn_mask=mask, scale=scale)

with ``q`` [B, Hkv * n_rep, 1, D], ``k`` and ``v`` [B, Hkv, 1, D], ``keys``
and ``values`` [B, Hkv, S, D], ``position`` one index and a boolean ``mask``
broadcastable to [B, 1, 1, S]. On CUDA with bfloat16 it is one kernel that
reads every tensor where it is and writes the new row into the cache; every
intermediate value is rounded to bfloat16 where the operators above round
it, products and sums accumulate in float32. Everything else runs the
operators above.

    from torch.vm.library import attention_step, cache_attention
    passes = (
        *vm.DEFAULT_PASSES,
        cache_attention.fuse_cache_attention(),
        attention_step.fuse_attention_step(head_dims=(64,)),
    )

``fuse_attention_step`` runs behind ``fuse_cache_attention``. What it
assumes of the graph, and checks node by node:

- a STATIC cache: the keys and values a ``cache_attention`` reads are two
  inputs of the graph, each written once, by ``index_copy_(2, index, row)``,
  and read by that attention only; ``index`` is ``arange(1) + position``
  for a one-element int64 input that nothing has written by then;
- the query and the new key are ``t * cos + rotate_half(t) * sin`` of one
  pair of tables, of a transposed projection, with or without an RMS
  normalization in float32 in front;
- a head of one of ``head_dims`` elements; everything the call reads is
  there where the index is made, and nothing writes it.

An attention that is not exactly this stays a ``cache_attention``, with a
row in ``torch.vm.explain`` that says which of these it is not; so does one
for which the kernel, launched once on tensors of those shapes, does not
give what the operators give (the cache rows it writes are compared too).

The kernel writes memory the graph did not make, so ``vm.swap_checked``
cannot run the nodes it replaces a second time: this pass rests on the
comparison above and on ``torch.vm.trial`` on the program's own calls.
"""

from typing import Any

import torch
import torch.fx
from torch.vm.kernels._shared import calls, val
from torch.vm.library import _shared, cache_attention, one_cuda_graph
from torch.vm.library._shared import between, Left, NO_LAUNCH, Pass, subset, yes_or_no


HEAD_DIMS = (16, 32, 64, 128)
# The attention of one new position over the cache, with the step's work in front. One block per query head. A
# slot's row of D elements is C chunks of 16 bytes; C lanes of a warp are a stream, and a stream takes the slots
# stream, stream + NS, ... (NS streams in the block), NB of them at a time: each lane has one chunk of each, so
# a slot's score is a sum over the stream's lanes (shuffles; nothing goes through shared memory but the scores,
# once, for the softmax, and each warp's part of the result). The first warp of a block prepares the block's
# query (its first stream) and the new key of its key-value head (its second), normalized and rotated, and puts
# them in shared memory; in the first query head of a key-value head it also writes the new row into the cache.
# No stream reads that slot of the cache: its key is the block's own, its value the row it is written from.
_SOURCE = (
    _shared.BF16
    + r"""
#define C LANES
#define HALF (C / 2)
#define NB LOADS
__device__ __forceinline__ uint4 pack8(const float* x) {
    unsigned int r[8];
    for (int i = 0; i < 8; ++i) r[i] = st(x[i]);
    return make_uint4(r[0] | (r[1] << 16), r[2] | (r[3] << 16), r[4] | (r[5] << 16), r[6] | (r[7] << 16));
}
// x: this lane's 8 elements of a row of D whose other chunks the lanes of its stream hold. Normalized (RMS, as
// the modules round) if `normed`, then rotated: x * cos + rotate_half(x) * sin. w, cs, sn: the lane's 8 elements
// of the normalization's weight and of the cos and sin tables. (No branch: lanes of one warp differ in `normed`.)
__device__ __forceinline__ void prepare(float* x, const bool normed, const float* w, const float eps, const int D,
                                        const float* cs, const float* sn, const int c) {
    float sum = 0.0f;
    for (int e = 0; e < 8; ++e) sum += x[e] * x[e];
    for (int o = 1; o < C; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float r = rsqrtf(sum / (float)D + eps);
    for (int e = 0; e < 8; ++e) x[e] = normed ? rnd(rnd(x[e] * r) * w[e]) : x[e];
    const float sign = c < HALF ? -1.0f : 1.0f;
    float y[8];
    for (int e = 0; e < 8; ++e) {
        const float other = __shfl_xor_sync(0xffffffffu, x[e], HALF);
        y[e] = rnd(rnd(x[e] * cs[e]) + rnd(sign * other * sn[e]));
    }
    for (int e = 0; e < 8; ++e) x[e] = y[e];
}

extern "C" __global__ void attention_step(
        const elem_t* q, const elem_t* kn, const elem_t* vn, const unsigned char* mask, elem_t* out,
        elem_t* keys, elem_t* values, const elem_t* qw, const elem_t* kwt, const elem_t* cosp, const elem_t* sinp,
        const long long* posp, int n_kv_heads, int n_rep, int S, int D, int mask_stride, int q_stride,
        int kn_stride, int vn_stride, int cs_stride, int has_qw, int has_kw,
        double scale_d, double eps_q, double eps_k) {
    extern __shared__ float shared[];
    const int tid = threadIdx.x, T = blockDim.x, lane = tid & 31, warp = tid >> 5, warps = T >> 5;
    float* p = shared;                           // [S]: the scores
    float* part = shared + ((S + 3) & ~3);       // [warps][D]: each warp's part of the weighted sum
    float* qsh = part + warps * D;               // [D]: the query, prepared
    float* ksh = qsh + D;                        // [D]: the new key, prepared
    float* wm = ksh + D;                         // [warps]: each warp's largest score
    float* wz = wm + warps;                      // [warps]: each warp's sum of the weights
    const int c = lane % C;
    const int NS = warps * (32 / C);
    const int stream = warp * (32 / C) + lane / C;
    const int n_q = n_kv_heads * n_rep;
    const size_t head = blockIdx.x;
    const int b = (int)(head / n_q), hq = (int)(head % n_q), hk = hq / n_rep;
    const size_t bh = (size_t)b * n_kv_heads + hk;
    const long long pos = posp[0];
    const float scale = (float)scale_d;
    const uint4* kb = (const uint4*)(keys + bh * S * D) + c;
    const uint4* vb = (const uint4*)(values + bh * S * D) + c;
    const uint4* vrow = (const uint4*)(vn + (size_t)b * vn_stride + (size_t)hk * D) + c;
    const unsigned char* mb = mask + (size_t)b * mask_stride;
    const float ninf = -__int_as_float(0x7f800000);
    const bool single = S <= NB * NS;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    uint4 kw[NB], vw[NB];
    bool on[NB];
    // What the block's first warp prepares the query and the new key from is asked for in front of the cache's
    // rows: every warp of the block waits for what it makes of them, and a warp's loads are served in their order.
    uint4 prow = zero, pcs = zero, psn = zero, pw = zero;
    if (warp == 0) {
        const bool key = lane / C == 1;
        const elem_t* row = key ? kn + (size_t)b * kn_stride + (size_t)hk * D : q + (size_t)b * q_stride + (size_t)hq * D;
        prow = ((const uint4*)row)[c];
        pcs = ((const uint4*)(cosp + (size_t)b * cs_stride))[c];
        psn = ((const uint4*)(sinp + (size_t)b * cs_stride))[c];
        if (key ? has_kw != 0 : has_qw != 0) pw = ((const uint4*)(key ? kwt : qw))[c];
    }
    // The first slots' loads are asked for before anything is computed. The slot that is being written is not
    // read from the cache: its key is the block's own (ksh), its value the row it is written from.
    for (int j = 0; j < NB; ++j) {
        const int s = stream + j * NS;
        on[j] = s < S && mb[s];
        kw[j] = (on[j] && s != pos) ? kb[(size_t)s * C] : zero;
        vw[j] = (on[j] && single) ? (s == pos ? vrow[0] : vb[(size_t)s * C]) : zero;
    }
    if (warp == 0) {
        // The first stream of the block's first warp prepares the query, the second the new key.
        const int role = lane / C;
        const bool key = role == 1;
        const bool normed = key ? has_kw != 0 : has_qw != 0;
        float x[8], cs[8], sn[8], w[8];
        unpack8(prow, x);
        unpack8(pcs, cs);
        unpack8(psn, sn);
        unpack8(pw, w);
        prepare(x, normed, w, key ? (float)eps_k : (float)eps_q, D, cs, sn, c);
        const bool writes = hq % n_rep == 0 && pos >= 0 && pos < S;
        if (role == 0) {
            for (int e = 0; e < 8; ++e) qsh[c * 8 + e] = x[e];
            if (writes) ((uint4*)(values + (bh * S + (size_t)pos) * D))[c] = vrow[0];
        } else if (role == 1) {
            for (int e = 0; e < 8; ++e) ksh[c * 8 + e] = x[e];
            if (writes) ((uint4*)(keys + (bh * S + (size_t)pos) * D))[c] = pack8(x);
        }
    }
    __syncthreads();
    float qv[8];
    for (int e = 0; e < 8; ++e) qv[e] = qsh[c * 8 + e];
    // Scores. Every lane of a stream has its slots' scores: the largest of them (of the warp's, below).
    float largest = ninf;
    for (int base = 0; base * NS < S; base += NB) {
        if (base != 0) {
            for (int j = 0; j < NB; ++j) {
                const int s = stream + (base + j) * NS;
                on[j] = s < S && mb[s];
                kw[j] = (on[j] && s != pos) ? kb[(size_t)s * C] : zero;
            }
        }
        for (int j = 0; j < NB; ++j) {
            const int s = stream + (base + j) * NS;
            float x[8];
            unpack8(kw[j], x);
            if (s == pos) { for (int e = 0; e < 8; ++e) x[e] = ksh[c * 8 + e]; }
            float a = 0.0f;
            for (int e = 0; e < 8; ++e) a += qv[e] * x[e];
            for (int o = 1; o < C; o <<= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (c == 0 && s < S) p[s] = on[j] ? a * scale : ninf;
            if (s < S && on[j]) largest = fmaxf(largest, a * scale);
        }
    }
    for (int o = C; o < 32; o <<= 1) largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, o));
    if (lane == 0) wm[warp] = largest;
    __syncthreads();
    // The softmax's largest score: every warp puts the warps' together for itself (no warp waits for another's
    // arithmetic), and sums its own slots' weights beside its values.
    float m = ninf;
    for (int w = lane; w < warps; w += 32) m = fmaxf(m, wm[w]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float weights = 0.0f;
    // Values.
    float acc[8];
    for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
    for (int base = 0; base * NS < S; base += NB) {
        if (!single) {
            for (int j = 0; j < NB; ++j) {
                const int s = stream + (base + j) * NS;
                on[j] = s < S && mb[s];
                vw[j] = on[j] ? (s == pos ? vrow[0] : vb[(size_t)s * C]) : zero;
            }
        }
        for (int j = 0; j < NB; ++j) {
            const int s = stream + (base + j) * NS;
            if (on[j]) {
                float x[8];
                unpack8(vw[j], x);
                const float w = __expf(p[s] - m);
                weights += w;
                for (int e = 0; e < 8; ++e) acc[e] += w * x[e];
            }
        }
    }
    // (Every lane of a stream has the sum of its stream's weights.)
    for (int o = C; o < 32; o <<= 1) weights += __shfl_xor_sync(0xffffffffu, weights, o);
    if (lane == 0) wz[warp] = weights;
    for (int e = 0; e < 8; ++e) {
        float a = acc[e];
        for (int o = C; o < 32; o <<= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane < C) part[warp * D + c * 8 + e] = a;
    }
    __syncthreads();
    float z = 0.0f;
    for (int w = 0; w < warps; ++w) z += wz[w];
    const float inv = 1.0f / z;
    for (int i = tid; i < D; i += T) {
        float a = 0.0f;
        for (int w = 0; w < warps; ++w) a += part[w * D + i];
        out[head * D + i] = st(a * inv);
    }
}
"""
)


_kernels: dict[Any, Any] = {}


def layout(
    slots: int, dim: int, loads: int = 4, block_warps: int = 16
) -> tuple[int, int]:
    """(threads per block, bytes of shared memory) for a cache row of
    ``dim`` elements: its 16-byte chunks are the lanes of a stream, and the
    block has enough streams for ``loads`` slots each where ``block_warps`` warps
    allow."""
    lanes = dim // 8
    streams = -(-slots // loads)
    used = min(block_warps, max(1, -(-streams * lanes // 32)))
    return 32 * used, 4 * (slots + 4 + used * dim + 2 * dim + 2 * used)


def rotated(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = t.shape[-1] // 2
    return (t * cos) + (torch.cat((-t[..., half:], t[..., :half]), dim=-1) * sin)


def plain(
    q,
    k,
    v,
    q_weight,
    k_weight,
    eps_q,
    eps_k,
    cos,
    sin,
    keys,
    values,
    position,
    mask,
    n_rep,
    scale,
):
    """The operators ``attention_step`` stands for."""
    if q_weight is not None:
        q = _shared.rms(q, q_weight, eps_q)
    if k_weight is not None:
        k = _shared.rms(k, k_weight, eps_k)
    q, k = rotated(q, cos, sin), rotated(k, cos, sin)
    keys.index_copy_(2, position, k)
    values.index_copy_(2, position, v)
    return cache_attention.plain(q, keys, values, mask, n_rep, scale)


def _batch_rows(t: torch.Tensor, batch: int) -> tuple[torch.Tensor, int]:
    """(the tensor, the distance of its batch rows in elements) where each
    batch row of ``t`` is contiguous."""
    if t.shape[0] != batch or not t[0].is_contiguous():
        t = t.contiguous()
    return t, (t.stride(0) if batch > 1 else 0)


def unfit(
    q,
    k,
    v,
    q_weight,
    k_weight,
    cos,
    sin,
    keys,
    values,
    position,
    mask,
    n_rep,
    head_dims=(64, 128),
    block_warps=16,
):
    """Why the kernel does not take this step whatever the device and
    dtype (the sizes are the graph's), or None."""
    if q.dim() != 4 or keys.dim() != 4 or mask.dim() != 4:
        return "tensors that are not [batch, heads, positions, size]"
    batch, kv_heads, slots, dim = keys.shape
    if values.shape != keys.shape or keys.numel() == 0:
        return "keys and values of different or no size"
    if tuple(q.shape) != (batch, kv_heads * n_rep, 1, dim):
        return "a query that is not one position for every head of the cache"
    if tuple(k.shape) != (batch, kv_heads, 1, dim) or tuple(v.shape) != (
        batch,
        kv_heads,
        1,
        dim,
    ):
        return "new rows that are not one position for every key-value head"
    if position.numel() != 1 or position.dtype != torch.int64:
        return "a position that is not one int64 index"
    if (
        mask.dtype != torch.bool
        or tuple(mask.shape[1:]) != (1, 1, slots)
        or mask.shape[0] not in (1, batch)
    ):
        return "a mask that is not boolean [batch or 1, 1, 1, slots]"
    for w in (q_weight, k_weight):
        if w is not None and tuple(w.shape) != (dim,):
            return "a normalization weight that is not one per element of a head"
    for t in (cos, sin):
        if (
            t.shape[-1] != dim
            or t.numel() not in (dim, batch * dim)
            or cos.numel() != sin.numel()
        ):
            return "rotary tables that are not one row, or one per batch row"
    if dim not in head_dims:
        return f"a head of {dim} elements, and the kernel is put in for {tuple(head_dims)} (head_dims)"
    if 4 * (slots + 4 + (block_warps + 2) * dim + 2 * block_warps) > 40 * 1024:
        return f"{slots} slots of {dim} elements, more than a block of {block_warps} warps (block_warps) has shared memory for"
    return None


def on_device(q, k, v, q_weight, k_weight, cos, sin, keys, values, position):
    """Why the kernel does not launch for these tensors, or None."""
    tensors = [
        t
        for t in (q, k, v, q_weight, k_weight, cos, sin, keys, values)
        if t is not None
    ]
    if not all(t.is_cuda for t in (*tensors, position)):
        return "not on CUDA"
    if any(t.dtype != torch.bfloat16 for t in tensors):
        return f"{q.dtype}, and the kernel is written for bfloat16"
    return None


def launch(
    q,
    k,
    v,
    q_weight,
    k_weight,
    eps_q,
    eps_k,
    cos,
    sin,
    keys,
    values,
    position,
    mask,
    n_rep,
    scale,
    loads,
    block_warps,
):
    """The kernel's result (the new rows are in ``keys`` and ``values``), or
    None where it does not launch (nothing is written)."""
    if (
        unfit(
            q,
            k,
            v,
            q_weight,
            k_weight,
            cos,
            sin,
            keys,
            values,
            position,
            mask,
            n_rep,
            HEAD_DIMS,
            block_warps,
        )
        is not None
    ):
        return None
    if (
        on_device(q, k, v, q_weight, k_weight, cos, sin, keys, values, position)
        is not None
    ):
        return None
    if (
        not (keys.is_contiguous() and values.is_contiguous())
        or keys.data_ptr() % 16
        or values.data_ptr() % 16
    ):
        return None
    if any(w is not None and not w.is_contiguous() for w in (q_weight, k_weight)):
        return None
    batch, kv_heads, slots, dim = keys.shape
    q, q_stride = _batch_rows(q, batch)
    k, k_stride = _batch_rows(k, batch)
    v, v_stride = _batch_rows(v, batch)
    # Every chunk a lane loads is at a multiple of 16 bytes.
    if any(
        t.data_ptr() % 16 or s % 8
        for t, s in ((q, q_stride), (k, k_stride), (v, v_stride))
    ):
        return None
    cos = cos.reshape(-1, dim).contiguous()
    sin = sin.reshape(-1, dim).contiguous()
    cs_stride = dim if cos.shape[0] == batch and batch > 1 else 0
    if any(t is not None and t.data_ptr() % 16 for t in (cos, sin, q_weight, k_weight)):
        return None
    if mask.stride(3) != 1:
        mask = mask.contiguous()
    mask_stride = mask.stride(0) if mask.shape[0] == batch else 0
    out = torch.empty((batch, kv_heads * n_rep, 1, dim), dtype=q.dtype, device=q.device)
    threads, shared = layout(slots, dim, loads, block_warps)
    try:
        kernel = _kernels.get((dim // 8, loads))
        if kernel is None:
            source = _SOURCE.replace("LANES", str(dim // 8)).replace(
                "LOADS", str(loads)
            )
            kernel = _kernels[(dim // 8, loads)] = torch.cuda._compile_kernel(
                source, "attention_step"
            )
        kernel(
            grid=(batch * kv_heads * n_rep, 1, 1),
            block=(threads, 1, 1),
            args=[
                q,
                k,
                v,
                mask,
                out,
                keys,
                values,
                q_weight if q_weight is not None else q,
                k_weight if k_weight is not None else q,
                cos,
                sin,
                position,
                kv_heads,
                n_rep,
                slots,
                dim,
                mask_stride,
                q_stride,
                k_stride,
                v_stride,
                cs_stride,
                int(q_weight is not None),
                int(k_weight is not None),
                float(scale),
                float(eps_q),
                float(eps_k),
            ],
            shared_mem=shared,
        )
    except RuntimeError:
        # A launch the device turns down launched nothing.
        return None
    return out


@torch.library.custom_op("vmlibrary::attention_step", mutates_args=("keys", "values"))
def attention_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor | None,
    k_weight: torch.Tensor | None,
    eps_q: float,
    eps_k: float,
    cos: torch.Tensor,
    sin: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    position: torch.Tensor,
    mask: torch.Tensor,
    n_rep: int,
    scale: float,
    loads: int,
    block_warps: int,
) -> torch.Tensor:
    out = launch(
        q,
        k,
        v,
        q_weight,
        k_weight,
        eps_q,
        eps_k,
        cos,
        sin,
        keys,
        values,
        position,
        mask,
        n_rep,
        scale,
        loads,
        block_warps,
    )
    _shared.count("attention_step" if out is not None else "attention_step_plain")
    if out is None:
        return plain(
            q,
            k,
            v,
            q_weight,
            k_weight,
            eps_q,
            eps_k,
            cos,
            sin,
            keys,
            values,
            position,
            mask,
            n_rep,
            scale,
        )
    torch.autograd.graph.increment_version((keys, values))
    return out


# The kernel writes row ``position`` of ``keys`` and of ``values`` along dim 2, and nothing where the position is out
# of range (see one_cuda_graph.ROWS).
one_cuda_graph.ROWS["vmlibrary::attention_step"] = {
    "keys": (2, "position"),
    "values": (2, "position"),
}


@attention_step.register_fake
def _(
    q,
    k,
    v,
    q_weight,
    k_weight,
    eps_q,
    eps_k,
    cos,
    sin,
    keys,
    values,
    position,
    mask,
    n_rep,
    scale,
    loads,
    block_warps,
):
    return torch.empty(tuple(q.shape), dtype=q.dtype, device=q.device)


def proved(
    qv, kv, vv, wq, wk, cv, sv, keys_v, values_v, pv, mv, n_rep, loads, block_warps
):
    """Why the kernel is not the step for tensors like these (launched once
    per combination on tensors of the pass's own, the rows it writes
    compared too), or None."""
    if on_device(qv, kv, vv, wq, wk, cv, sv, keys_v, values_v, pv) is not None:
        return NO_LAUNCH
    slots, dim = keys_v.shape[2], keys_v.shape[3]
    scale = dim**-0.5

    def make(g: torch.Generator) -> tuple[Any, ...]:
        q, k, v, keys, values = (
            _shared.drawn(g, t.shape, t) for t in (qv, kv, vv, keys_v, values_v)
        )
        weights = [
            None
            if w is None
            else (_shared.drawn(g, w.shape, w, 0.25) + 1.0).to(w.dtype)
            for w in (wq, wk)
        ]
        angles = torch.rand(tuple(cv.shape), generator=g) * 6.0
        cos, sin = (
            f(angles).to(device=q.device, dtype=q.dtype) for f in (torch.cos, torch.sin)
        )
        at = slots // 2
        position = torch.full(tuple(pv.shape), at, dtype=torch.int64, device=q.device)
        mask = (torch.arange(slots) <= at).view(1, 1, 1, slots).expand(tuple(mv.shape))
        return (
            q,
            k,
            v,
            *weights,
            cos,
            sin,
            keys,
            values,
            position,
            mask.contiguous().to(q.device),
        )

    def fused(q, k, v, w_q, w_k, cos, sin, keys, values, position, mask):
        return launch(
            q,
            k,
            v,
            w_q,
            w_k,
            1e-6,
            1e-6,
            cos,
            sin,
            keys,
            values,
            position,
            mask,
            n_rep,
            scale,
            loads,
            block_warps,
        )

    def stated(q, k, v, w_q, w_k, cos, sin, keys, values, position, mask):
        return plain(
            q,
            k,
            v,
            w_q,
            w_k,
            1e-6,
            1e-6,
            cos,
            sin,
            keys,
            values,
            position,
            mask,
            n_rep,
            scale,
        )

    key = (
        "attention_step",
        _shared.signature(qv, wq, wk, cv, keys_v, pv, mv),
        n_rep,
        loads,
        block_warps,
    )
    return _shared.launch_checked(
        key, make, fused, stated, writes=(7, 8), dtype=qv.dtype
    )


def rotary_of(node: Any) -> Any:
    """(t, cos, sin) if ``node`` is ``t * cos + cat((-t[..., half:],
    t[..., :half]), -1) * sin``."""
    aten = torch.ops.aten
    if not calls(node, aten.add.Tensor) or len(node.args) != 2 or node.kwargs:
        return None
    for straight, turned in (node.args, node.args[::-1]):
        if not (calls(straight, aten.mul.Tensor) and calls(turned, aten.mul.Tensor)):
            continue
        if (
            len(straight.args) != 2
            or len(turned.args) != 2
            or straight.kwargs
            or turned.kwargs
        ):
            continue
        t, cos = straight.args
        cat, sin = turned.args
        tv = val(t)
        if (
            tv is None
            or not calls(cat, aten.cat.default)
            or len(cat.args) != 2
            or cat.kwargs
        ):
            continue
        parts, dim = cat.args
        last = tv.dim() - 1
        size = tv.shape[-1]
        if len(parts) != 2 or dim not in (-1, last) or size % 2:
            continue
        negated, low = parts
        if not calls(negated, aten.neg.default):
            continue
        high = negated.args[0]

        def piece(n: Any, start: int, end: Any) -> bool:
            if not calls(n, aten.slice.Tensor) or n.kwargs or len(n.args) != 4:
                return False
            if n.args[0] is not t or n.args[1] not in (-1, last) or n.args[2] != start:
                return False
            return n.args[3] == end if end is not None else n.args[3] >= size

        if not (piece(high, size // 2, None) and piece(low, 0, size // 2)):
            continue
        return t, cos, sin
    return None


class FuseAttentionStep(Pass):
    """The block pass ``fuse_attention_step`` returns."""

    name = "fuse_attention_step"

    def __init__(
        self,
        loads: int = 4,
        block_warps: int = 16,
        head_dims: Any = (64, 128),
        fallback: bool = False,
    ) -> None:
        self.loads = between("loads", loads, 1, 8)
        self.block_warps = between("block_warps", block_warps, 1, 32)
        self.head_dims = subset("head_dims", head_dims, HEAD_DIMS)
        self.fallback = yes_or_no("fallback", fallback)
        super().__init__(
            loads=loads,
            block_warps=block_warps,
            head_dims=self.head_dims,
            fallback=fallback,
        )

    def _step(
        self, gm: torch.fx.GraphModule, node: torch.fx.Node, at: dict[Any, int]
    ) -> str | None:
        """Puts the step in the place of ``node`` (a cache_attention) and
        the writes in front of it; why not, where it is not that case."""
        aten = torch.ops.aten
        graph = gm.graph
        views = (aten.view.default, aten._unsafe_view.default, aten.reshape.default)
        if node.kwargs or len(node.args) != 8:
            return "a form the pass does not know"
        q, kc, vc, mask, n_rep, scale = node.args[:6]
        if not (
            calls(kc, aten.index_copy_.default) and calls(vc, aten.index_copy_.default)
        ):
            return "a cache the graph does not write a new row into in front of it: no step to fuse"
        if len(kc.args) != 4 or len(vc.args) != 4 or kc.kwargs or vc.kwargs:
            return "a form the pass does not know"
        keys, kdim, index, k_new = kc.args
        values, vdim, v_index, v_new = vc.args
        if kdim != 2 or vdim != 2 or index is not v_index or keys is values:
            return "rows written at different places, or along another dimension than the slots"
        if keys.op != "placeholder" or values.op != "placeholder":
            return "a cache that is no input of the graph (not static)"
        # The cache is read by this attention only, and written by these two writes only.
        if (
            list(keys.users) != [kc]
            or list(values.users) != [vc]
            or list(kc.users) != [node]
            or list(vc.users) != [node]
        ):
            return "a cache that something else of the graph reads or writes"
        # The position: arange(1) + p for a one-element p that nothing has written when the index is made.
        position = None
        if calls(index, aten.add.Tensor) and len(index.args) == 2 and not index.kwargs:
            for counted, p in (index.args, index.args[::-1]):
                if (
                    calls(counted, aten.arange.default)
                    and counted.args == (1,)
                    and isinstance(p, torch.fx.Node)
                ):
                    position = p
        pv = val(position) if position is not None else None
        if (
            pv is None
            or position.op != "placeholder"
            or pv.dtype != torch.int64
            or pv.numel() != 1
        ):
            return "a position that is not arange(1) + a one-element int64 input (the cache's own counter)"
        if _shared.written_by(
            position, [u for u in position.users if u in at and at[u] < at[index]]
        ):
            return "a position the graph writes before the row is written"
        rq, rk = rotary_of(q), rotary_of(k_new)
        if rq is None or rk is None or rq[1] is not rk[1] or rq[2] is not rk[2]:
            return (
                "a query or a new key that is not rotated by one pair of rotary tables"
            )

        # The tables as they are before the views a layer makes of them: one node for every layer's call, so
        # that they are put in memory once (a compiler that inlines small values computes each view's again).
        def whole(n: torch.fx.Node) -> torch.fx.Node:
            while calls(n, aten.unsqueeze.default, *views) and val(n) is not None:
                inner = n.args[0]
                if (
                    not isinstance(inner, torch.fx.Node)
                    or val(inner) is None
                    or val(inner).numel() != val(n).numel()
                ):
                    break
                n = inner
            return n

        cos, sin = whole(rq[1]), whole(rq[2])
        raws = []
        for t in (rq[0], rk[0]):
            if not (calls(t, aten.transpose.int) and sorted(t.args[1:]) == [1, 2]):
                return "a query or a new key that is not a transposed projection"
            inner = t.args[0]
            found = _shared.rms_of(inner)
            raws.append(found if found is not None else (inner, None, 0.0))
        (xq, wq, eps_q), (xk, wk, eps_k) = raws
        qv, kv, vv, cv, sv, mv = (
            val(q),
            val(k_new),
            val(v_new),
            val(cos),
            val(sin),
            val(mask),
        )
        keys_v, values_v = val(keys), val(values)
        if any(v is None for v in (qv, kv, vv, cv, sv, mv, keys_v, values_v)):
            return "tensors without known sizes"
        if qv.requires_grad or keys_v.requires_grad:
            return "a tensor that needs gradients, and the kernel has no derivative"
        if not isinstance(scale, float):
            return "a scale that is no number"
        wqv, wkv = (val(w) if w is not None else None for w in (wq, wk))
        why = unfit(
            qv,
            kv,
            vv,
            wqv,
            wkv,
            cv,
            sv,
            keys_v,
            values_v,
            pv,
            mv,
            n_rep,
            self.head_dims,
            self.block_warps,
        )
        if why is None and not self.fallback:
            why = on_device(qv, kv, vv, wqv, wkv, cv, sv, keys_v, values_v, pv)
        if why is not None:
            return why
        # Everything the call reads is there where the index is made (the call goes right behind it).
        reads = [xq, xk, v_new, cos, sin, mask, *(w for w in (wq, wk) if w is not None)]
        if any(at[r] > at[index] for r in reads):
            return "a value the step reads that is made behind the place the row is written at"
        if any(_shared.mutated(r) for r in (xq, xk, v_new, cos, sin, mask)):
            return "a value the step reads that the graph writes"
        why = proved(
            qv,
            kv,
            vv,
            wqv,
            wkv,
            cv,
            sv,
            keys_v,
            values_v,
            pv,
            mv,
            n_rep,
            self.loads,
            self.block_warps,
        )
        if why is not None and not (why is NO_LAUNCH and self.fallback):
            return why
        with graph.inserting_before(index.next):
            tq = graph.call_function(aten.transpose.int, (xq, 1, 2))
            tq.meta["val"] = _shared.empty(gm, qv.shape, qv)
            tk = graph.call_function(aten.transpose.int, (xk, 1, 2))
            tk.meta["val"] = _shared.empty(gm, kv.shape, kv)
            args = (
                tq,
                tk,
                v_new,
                wq,
                wk,
                eps_q,
                eps_k,
                cos,
                sin,
                keys,
                values,
                position,
                mask,
                n_rep,
                scale,
                self.loads,
                self.block_warps,
            )
            new = graph.call_function(attention_step._opoverload, args)
            new.meta["val"] = _shared.empty(gm, qv.shape, qv)
        node.replace_all_uses_with(new)
        graph.erase_node(node)
        graph.erase_node(kc)
        graph.erase_node(vc)
        _shared.replaced(gm, attention_step._opoverload)
        return None

    def __call__(
        self, gm: torch.fx.GraphModule, input_types: list[Any]
    ) -> torch.fx.GraphModule:
        target = cache_attention.cache_attention._opoverload
        nodes = [n for n in gm.graph.nodes if calls(n, target)]
        if not nodes:
            return gm
        on_cuda = any(val(n) is not None and val(n).is_cuda for n in nodes)
        why = _shared.whole_graph(gm, on_cuda, self.fallback)
        if why is not None:
            self.say(gm, f"the graph is left as it is: {why}")
            return gm
        left = Left("attention(s)")
        at = {n: i for i, n in enumerate(gm.graph.nodes)}
        steps = 0
        for node in nodes:
            why = self._step(gm, node, at)
            if why is None:
                steps += 1
            else:
                left.add(why, node)
        if steps:
            _shared.sweep(gm.graph)
            gm.graph.lint()
            gm.recompile()
        left.say(gm)
        self.say(
            gm,
            f"{steps} attention(s) with their cache writes, normalizations and rotations are one launch of attention_step each",
        )
        return gm


def fuse_attention_step(
    loads: int = 4,
    block_warps: int = 16,
    head_dims: Any = (64, 128),
    fallback: bool = False,
) -> FuseAttentionStep:
    """The block pass that widens ``cache_attention`` over the cache's
    writes and the query's and new key's normalization and rotation (see
    the module)."""
    return FuseAttentionStep(loads, block_warps, head_dims, fallback)


CATALOG = _shared.catalog(
    [
        {
            "name": "torch.vm.library.attention_step.fuse_attention_step",
            "needs": "kernels for a regime: an attention step over a static cache (the new row normalized, rotated and written and the attention, in one launch)",
            "knobs": {
                "loads": "slots of the cache a lane asks for at a time, 1 to 8 (default 4)",
                "block_warps": "most warps of a block, 1 to 32 (default 16)",
                "head_dims": "the head sizes the kernel is put in for, a selection of (16, 32, 64, 128) (default (64, 128), the measured ones)",
                "fallback": "put the operators in where the kernel does not launch too; they then run the operators they stand for (default False)",
            },
            "regime": "bfloat16 on CUDA, heads of 64 or 128 elements, a static cache; measured on an H100 in the decode_step recipe (28 layers, hidden size 1024, bfloat16, 8 sequences, 128 slots; the step 995 us): with it 995 us a step, with the attentions left as cache_attention 1,263 us; the launch itself 5.7 us of a step's 920 us of kernels",
            "guard": "refuses a cache that is no input of the graph or is read or written elsewhere, a position that is not the cache's own counter read before any write, a query or key not rotated by one pair of tables, a head size outside head_dims, gradients; the kernel is launched once per combination against the operators, the written rows compared; measured by torch.vm.trial of this pass behind fuse_cache_attention on a 28-layer model in bfloat16 (8 entries, against a float64 run): largest error at most 1.2 x the operators' on the logits and 2.9 x on a new cache row, median 1.0",
            "example": "library_decode attention_step",
        }
    ]
)
