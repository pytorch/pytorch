"""Attention of one query position over a key-value cache, as one CUDA
kernel, and the block pass that puts it in the place of a graph's
``scaled_dot_product_attention``.

``cache_attention(q, k, v, mask, n_rep, scale, loads, threads)`` is

    scaled_dot_product_attention(q, repeat(k), repeat(v), attn_mask=mask, scale=scale)

for ``q`` [B, Hkv * n_rep, 1, D], ``k`` and ``v`` [B, Hkv, S, D] (each
key-value head serves ``n_rep`` query heads: grouped-query attention;
``repeat`` is the ``repeat_interleave`` over the heads that models write as
unsqueeze, expand, reshape) and a boolean ``mask`` broadcastable to
[B, 1, 1, S] (True: attend). On CUDA with bfloat16 or float32 one kernel
reads the keys and values where they are (the repeated copies are never
made), accumulates in float32 and rounds once; a slot the mask excludes has
weight exactly zero. Everything else runs the operators above.

    from torch.vm.library import cache_attention
    passes = (*vm.DEFAULT_PASSES, cache_attention.fuse_cache_attention(loads=2))

What ``fuse_cache_attention`` matches: an attention operator without
dropout (eval mode), not causal, with a boolean mask handed on as
``where(mask, 0, -inf)``, one query position, sizes the graph knows.

What it leaves, each with a row in ``torch.vm.explain``: dropout (a model
in training mode), a causal or missing or float mask, more than one query
position, more than 8 query heads to a key-value head, a cache row the
kernel has no layout for under ``threads``, another dtype or device
(unless ``fallback``), tensors that need gradients, and a combination for
which the kernel, launched once on tensors of those shapes, does not give
what the operators give.

It keeps nothing of a tensor between calls: the cache and the mask are
read where they are on every call.
"""

import math
import operator
from typing import Any

import torch
import torch.fx
from torch.vm._graph import Kernel
from torch.vm.kernels._shared import calls, val
from torch.vm.library import _shared
from torch.vm.library._shared import between, Left, NO_LAUNCH, Pass, yes_or_no


MAX_REP = 8
_SOURCE = r"""
// One block per (batch, key-value head): n_rep query heads over S slots of D elements.
// A thread is (g, c): c is a chunk of E consecutive elements (one 16-byte load), g a group of slots; it takes the
// slots g, g + G, g + 2G, ..., four at a time: the loads of a batch are all issued before one is waited for.
#if DTYPE_BF16
typedef unsigned short elem_t;
#define E 8
__device__ __forceinline__ void unpack(const uint4 w, float* x) {
    x[0] = __uint_as_float(w.x << 16); x[1] = __uint_as_float(w.x & 0xffff0000u);
    x[2] = __uint_as_float(w.y << 16); x[3] = __uint_as_float(w.y & 0xffff0000u);
    x[4] = __uint_as_float(w.z << 16); x[5] = __uint_as_float(w.z & 0xffff0000u);
    x[6] = __uint_as_float(w.w << 16); x[7] = __uint_as_float(w.w & 0xffff0000u);
}
__device__ __forceinline__ float ld(elem_t x) { return __uint_as_float(((unsigned int)x) << 16); }
__device__ __forceinline__ elem_t st(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (elem_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (elem_t)(u >> 16);
}
#else
typedef float elem_t;
#define E 4
__device__ __forceinline__ void unpack(const uint4 w, float* x) {
    x[0] = __uint_as_float(w.x); x[1] = __uint_as_float(w.y); x[2] = __uint_as_float(w.z); x[3] = __uint_as_float(w.w);
}
__device__ __forceinline__ float ld(elem_t x) { return x; }
__device__ __forceinline__ elem_t st(float f) { return f; }
#endif
#define MAX_REP 8
#define NB LOADS

extern "C" __global__ void decode_attention(const elem_t* q, const elem_t* k, const elem_t* v, const unsigned char* mask,
                                            elem_t* out, int n_kv_heads, int n_rep_all, int S, int D, int mask_stride,
                                            int G, int split, double scale_d) {
    extern __shared__ float shared[];
    // With `split`, a block is one query head (the heads of a key-value head read its keys and values once
    // each, on processors that would have nothing to do); else one key-value head with its n_rep query heads.
    const int n_rep = split ? 1 : n_rep_all;
    const int C = D / E;                 // chunks per slot
    float* p = shared;                   // [n_rep][S]: scores, then weights
    float* qs = p + n_rep * S;           // [n_rep][D]
    float* norm = qs + n_rep * D;        // [n_rep]: max, then 1 / sum
    float* part = norm + n_rep;          // [C][n_rep][S] in the first pass, [G][n_rep][D] in the second
    const int tid = threadIdx.x, T = blockDim.x;
    const int g = tid / C, c = tid % C;
    const int warp = tid >> 5, lane = tid & 31;
    const size_t head = blockIdx.x;      // the first query head of the block, counted over the batch
    const size_t bh = split ? head / n_rep_all : head;   // batch * n_kv_heads + kv head
    const size_t first = split ? head : head * n_rep_all;
    const float scale = (float)scale_d;
    const elem_t* qb = q + first * D;
    const uint4* kb = (const uint4*)(k + bh * S * D);
    const uint4* vb = (const uint4*)(v + bh * S * D);
    const unsigned char* mb = mask + (bh / n_kv_heads) * (size_t)mask_stride;
    const float ninf = -__int_as_float(0x7f800000);
    const bool active = g < G;
    // With all of a thread's slots in one batch, its keys and its values are both asked for before anything
    // waits for either.
    const bool single = S <= NB * G;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    uint4 kw[NB], vw[NB];
    bool on[NB];
    for (int j = 0; j < NB; ++j) {
        const int s = g + j * G;
        on[j] = active && s < S && mb[s];
        kw[j] = on[j] ? kb[(size_t)s * C + c] : zero;
        vw[j] = (on[j] && single) ? vb[(size_t)s * C + c] : zero;
    }
    for (int i = tid; i < n_rep * D; i += T) qs[i] = ld(qb[i]);
    __syncthreads();
    // Scores: the part of each slot's dot product that is in chunk c.
    if (active) {
        for (int base = g; base < S; base += NB * G) {
            if (base != g) {
                for (int j = 0; j < NB; ++j) {
                    const int s = base + j * G;
                    on[j] = s < S && mb[s];
                    kw[j] = on[j] ? kb[(size_t)s * C + c] : zero;
                }
            }
            for (int j = 0; j < NB; ++j) {
                const int s = base + j * G;
                if (s >= S) break;
                float x[E];
                unpack(kw[j], x);
                for (int r = 0; r < n_rep; ++r) {
                    const float* qr = qs + r * D + c * E;
                    float a = 0.0f;
                    for (int e = 0; e < E; ++e) a += qr[e] * x[e];
                    part[(c * n_rep + r) * S + s] = on[j] ? a : 0.0f;
                }
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < n_rep * S; i += T) {
        float a = 0.0f;
        for (int cc = 0; cc < C; ++cc) a += part[cc * n_rep * S + i];
        p[i] = mb[i % S] ? a * scale : ninf;
    }
    __syncthreads();
    if (warp < n_rep) {  // warp r: the largest score of query head r
        float m = ninf;
        for (int s = lane; s < S; s += 32) m = fmaxf(m, p[warp * S + s]);
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) norm[warp] = m;
    }
    __syncthreads();
    for (int i = tid; i < n_rep * S; i += T) p[i] = mb[i % S] ? expf(p[i] - norm[i / S]) : 0.0f;
    __syncthreads();
    if (warp < n_rep) {  // warp r: the sum of its weights
        float sum = 0.0f;
        for (int s = lane; s < S; s += 32) sum += p[warp * S + s];
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane == 0) norm[warp] = 1.0f / sum;
    }
    // Values: the part of the weighted sum that group g's slots give to chunk c.
    if (active) {
        float acc[MAX_REP][E];
        for (int r = 0; r < n_rep; ++r)
            for (int e = 0; e < E; ++e) acc[r][e] = 0.0f;
        for (int base = g; base < S; base += NB * G) {
            if (!single) {
                for (int j = 0; j < NB; ++j) {
                    const int s = base + j * G;
                    on[j] = s < S && mb[s];
                    vw[j] = on[j] ? vb[(size_t)s * C + c] : zero;
                }
            }
            for (int j = 0; j < NB; ++j) {
                const int s = base + j * G;
                if (s >= S) break;
                if (on[j]) {
                    float x[E];
                    unpack(vw[j], x);
                    for (int r = 0; r < n_rep; ++r) {
                        const float w = p[r * S + s];
                        for (int e = 0; e < E; ++e) acc[r][e] += w * x[e];
                    }
                }
            }
        }
        for (int r = 0; r < n_rep; ++r)
            for (int e = 0; e < E; ++e) part[(g * n_rep + r) * D + c * E + e] = acc[r][e];
    }
    __syncthreads();
    for (int i = tid; i < n_rep * D; i += T) {
        float a = 0.0f;
        for (int gg = 0; gg < G; ++gg) a += part[gg * n_rep * D + i];
        out[first * D + i] = st(a * norm[i / D]);
    }
}
"""

_kernels: dict[Any, Any] = {}


def plain(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor,
    n_rep: int,
    scale: float,
) -> torch.Tensor:
    """The operators the kernel stands for."""
    if n_rep != 1:
        b, h, s, d = k.shape
        k = k[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)
        v = v[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)
    return torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, scale=scale
    )


def layout(dtype: Any, n_rep: int, slots: int, dim: int, threads: int = 512) -> Any:
    """(threads per block, slot groups, bytes of shared memory) for the
    kernel with ``n_rep`` query heads in a block, or None where it has no
    layout: a chunk is one 16-byte load, a thread a (slot group, chunk).
    ``threads``: the most a block gets (measured on an H100: a block of
    more than 512 does not get the registers it needs)."""
    per_load = 8 if dtype == torch.bfloat16 else 4
    if dim % per_load or not 1 <= n_rep <= MAX_REP:
        return None
    chunks = dim // per_load
    fixed = n_rep * slots + n_rep * dim + n_rep
    budget = 44 * 1024 // 4 - fixed
    if chunks > threads:
        return None
    groups = min(slots, threads // chunks, budget // (n_rep * dim))
    if groups < 1 or chunks * n_rep * slots > budget:
        return None
    # Whole warps (the reductions are over a warp), one for each query head at least.
    used = -(-chunks * groups // 32) * 32
    if used > threads or used < 32 * n_rep:
        return None
    return used, groups, 4 * (fixed + max(chunks * n_rep * slots, groups * n_rep * dim))


def unfit(
    q: Any, k: Any, v: Any, mask: Any, n_rep: int, threads: int = 512
) -> str | None:
    """Why the kernel does not take this attention whatever the device and
    dtype (the sizes are the graph's), or None."""
    if q.dim() != 4 or k.dim() != 4 or mask.dim() != 4:
        return "tensors that are not [batch, heads, positions, size]"
    if q.shape[2] != 1:
        return (
            f"{q.shape[2]} query positions, and the kernel is for one (a decode step)"
        )
    if k.shape != v.shape or q.shape[0] != k.shape[0] or q.shape[3] != k.shape[3]:
        return "keys, values and a query whose sizes do not go together"
    if not 1 <= n_rep <= MAX_REP or q.shape[1] != k.shape[1] * n_rep:
        return f"{q.shape[1]} query heads over {k.shape[1]} key-value heads, and the kernel takes 1 to {MAX_REP} to one"
    if mask.dtype != torch.bool:
        return "a mask that is not boolean"
    if tuple(mask.shape[1:]) != (1, 1, k.shape[2]) or mask.shape[0] not in (
        1,
        k.shape[0],
    ):
        return "a mask that is not [batch or 1, 1, 1, slots] (one for every head)"
    if k.numel() == 0:
        return "an empty cache"
    dtype = q.dtype if q.dtype in (torch.bfloat16, torch.float32) else torch.float32
    for rep in {n_rep, 1}:
        if layout(dtype, rep, k.shape[2], k.shape[3], threads) is None:
            return f"a cache row of {k.shape[3]} elements over {k.shape[2]} slots, for which the kernel has no layout in a block of {threads} threads (threads) and 44 KB of shared memory"
    return None


def on_device(q: Any, k: Any, v: Any) -> str | None:
    """Why the kernel does not launch for these tensors, or None."""
    if not q.is_cuda:
        return "not on CUDA"
    if (
        q.dtype not in (torch.bfloat16, torch.float32)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
    ):
        return f"{q.dtype}, and the kernel is written for bfloat16 and float32"
    return None


def launch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor,
    n_rep: int,
    scale: float,
    loads: int,
    threads: int,
) -> Any:
    """The kernel's result, or None where it does not launch."""
    if (
        unfit(q, k, v, mask, n_rep, threads) is not None
        or on_device(q, k, v) is not None
    ):
        return None
    batch, kv_heads, slots, dim = k.shape
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    if k.data_ptr() % 16 or v.data_ptr() % 16:
        return None
    if mask.stride(3) != 1:
        mask = mask.contiguous()
    mask_stride = mask.stride(0) if mask.shape[0] == batch else 0
    out = torch.empty((batch, kv_heads * n_rep, 1, dim), dtype=q.dtype, device=q.device)
    # Fewer blocks than the device has processors: one block per query head, so that all of them work.
    processors = torch.cuda.get_device_properties(q.device).multi_processor_count
    split = n_rep > 1 and batch * kv_heads < processors
    used, groups, shared = layout(q.dtype, 1 if split else n_rep, slots, dim, threads)
    try:
        kernel = _kernels.get((q.dtype, loads))
        if kernel is None:
            source = _SOURCE.replace(
                "DTYPE_BF16", "1" if q.dtype == torch.bfloat16 else "0"
            )
            source = source.replace("LOADS", str(loads))
            kernel = _kernels[(q.dtype, loads)] = torch.cuda._compile_kernel(
                source, "decode_attention"
            )
        kernel(
            grid=(batch * kv_heads * (n_rep if split else 1), 1, 1),
            block=(used, 1, 1),
            args=[
                q,
                k,
                v,
                mask,
                out,
                kv_heads,
                n_rep,
                slots,
                dim,
                mask_stride,
                groups,
                int(split),
                float(scale),
            ],
            shared_mem=shared,
        )
    except RuntimeError:
        # A launch the device turns down (its limits are not the ones the layout assumed) launched nothing.
        return None
    return out


@torch.library.custom_op("vmlibrary::cache_attention", mutates_args=())
def cache_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor,
    n_rep: int,
    scale: float,
    loads: int,
    threads: int,
) -> torch.Tensor:
    out = launch(q, k, v, mask, n_rep, scale, loads, threads)
    _shared.count("cache_attention" if out is not None else "cache_attention_plain")
    return out if out is not None else plain(q, k, v, mask, n_rep, scale)


@cache_attention.register_fake
def _(q, k, v, mask, n_rep, scale, loads, threads):
    return torch.empty(
        (q.shape[0], q.shape[1], 1, q.shape[3]), dtype=q.dtype, device=q.device
    )


@torch.library.custom_op("vmlibrary::materialized", mutates_args=())
def materialized(x: torch.Tensor) -> torch.Tensor:
    """``x`` in memory of its own. A pass puts it where one value feeds many
    calls of an operator, so that a compiler which would compute the value
    again in front of each call computes it once."""
    return x.clone(memory_format=torch.contiguous_format)


@materialized.register_fake
def _(x):
    return torch.empty(tuple(x.shape), dtype=x.dtype, device=x.device)


def made_mask(g: torch.Generator, mv: Any, like: torch.Tensor) -> torch.Tensor:
    """A boolean mask like ``mv`` for a comparison: about three slots of
    four attended, the first always."""
    mask = torch.rand(tuple(mv.shape), generator=g) < 0.75
    mask[..., 0] = True
    return mask.to(like.device)


def proved(
    qv: Any, kv: Any, vv: Any, mv: Any, n_rep: int, loads: int, threads: int
) -> str | None:
    """Why the kernel is not the attention for tensors like these (launched
    once per combination on tensors of the pass's own), or None."""
    if on_device(qv, kv, vv) is not None:
        return NO_LAUNCH
    scale = 1.0 / math.sqrt(qv.shape[-1])

    def make(g: torch.Generator) -> tuple[Any, ...]:
        q, k, v = (_shared.drawn(g, t.shape, t) for t in (qv, kv, vv))
        return (q, k, v, made_mask(g, mv, q))

    return _shared.launch_checked(
        ("cache_attention", _shared.signature(qv, kv, mv), n_rep, loads, threads),
        make,
        lambda q, k, v, m: launch(q, k, v, m, n_rep, scale, loads, threads),
        lambda q, k, v, m: plain(q, k, v, m, n_rep, scale),
        dtype=qv.dtype,
    )


def repeated(node: torch.fx.Node) -> tuple[torch.fx.Node, int]:
    """(source, n_rep) if ``node`` is ``source`` with each head repeated
    n_rep times (unsqueeze(2), expand, [clone,] view), else (node, 1)."""
    aten = torch.ops.aten
    views = (aten._unsafe_view.default, aten.view.default, aten.reshape.default)
    if not calls(node, *views) or val(node) is None:
        return node, 1
    inner = node.args[0]
    if calls(inner, aten.clone.default):
        inner = inner.args[0]
    if not calls(inner, aten.expand.default) or val(inner) is None:
        return node, 1
    unsqueezed = inner.args[0]
    if not calls(unsqueezed, aten.unsqueeze.default) or unsqueezed.args[1] != 2:
        return node, 1
    source = unsqueezed.args[0]
    if val(source) is None:
        return node, 1
    shape, wide, out = val(source).shape, val(inner).shape, val(node).shape
    if len(shape) != 4 or len(wide) != 5 or len(out) != 4:
        return node, 1
    b, h, s, d = shape
    n_rep = wide[2]
    if tuple(wide) != (b, h, n_rep, s, d) or tuple(out) != (b, h * n_rep, s, d):
        return node, 1
    return source, n_rep


def keep_mask(node: Any) -> Any:
    """The boolean mask ``m`` if ``node`` is where(m, 0, -inf) (how a
    boolean attention mask reaches the attention operators), else None."""
    aten = torch.ops.aten
    if not calls(node, aten.where.self):
        return None
    cond, kept, dropped = node.args

    def scalar(n: Any, want: float) -> bool:
        if isinstance(n, (int, float)):
            return float(n) == want
        if calls(n, aten.scalar_tensor.default):
            return float(n.args[0]) == want
        if calls(n, aten.full.default):
            return list(n.args[0]) == [] and float(n.args[1]) == want
        return False

    if not (scalar(kept, 0.0) and scalar(dropped, -math.inf)):
        return None
    found = cond.meta.get("val") if isinstance(cond, torch.fx.Node) else None
    if not isinstance(found, torch.Tensor) or found.dtype != torch.bool:
        return None
    return cond


def attention_operators() -> dict[Any, Any]:
    """The attention operators a graph has, each with where its mask is
    (the position among the arguments, or the keyword)."""
    kinds = {}
    for name, mask_at in (
        ("_scaled_dot_product_cudnn_attention", 3),
        ("_scaled_dot_product_efficient_attention", 3),
        ("_scaled_dot_product_flash_attention_for_cpu", "attn_mask"),
    ):
        packet = getattr(torch.ops.aten, name, None)
        if packet is not None:
            kinds[packet.default] = mask_at
    return kinds


class FuseCacheAttention(Pass):
    """The block pass ``fuse_cache_attention`` returns."""

    name = "fuse_cache_attention"

    def __init__(
        self,
        loads: int = 4,
        threads: int = 512,
        share_mask: bool = True,
        fallback: bool = False,
    ) -> None:
        self.loads = between("loads", loads, 1, 8)
        self.threads = between("threads", threads, 32, 1024)
        if threads % 32:
            raise ValueError(
                f"threads={threads!r}: threads is a multiple of 32 from 32 to 1024"
            )
        self.share_mask = yes_or_no("share_mask", share_mask)
        self.fallback = yes_or_no("fallback", fallback)
        super().__init__(
            loads=loads, threads=threads, share_mask=share_mask, fallback=fallback
        )

    def _found(self, node: torch.fx.Node, mask_at: Any) -> Any:
        """(the result's node, q, k, v, mask, n_rep, scale), or why not."""
        schema = node.target._schema
        bound = {
            a.name: a.default_value for a in schema.arguments if a.has_default_value()
        }
        bound.update({a.name: x for a, x in zip(schema.arguments, node.args)})
        bound.update(node.kwargs)
        mask_node = bound.get("attn_bias" if mask_at == 3 else "attn_mask")
        if bound.get("dropout_p", 0.0) != 0.0:
            return "dropout (a model in training mode), and the kernel is for eval mode"
        if bound.get("is_causal", False) or bound.get("compute_log_sumexp", False):
            return "a causal attention, and the kernel takes a boolean mask"
        users = list(node.users)
        if (
            len(users) != 1
            or users[0].target is not operator.getitem
            or users[0].args[1] != 0
        ):
            return "a form the pass does not know"
        q, key, value = bound["query"], bound["key"], bound["value"]
        mask = keep_mask(mask_node)
        if mask is None:
            return "no boolean mask handed on as where(mask, 0, -inf)"
        if any(val(n) is None for n in (q, key, value, mask)):
            return "tensors without known sizes"
        k, k_rep = repeated(key)
        v, v_rep = repeated(value)
        if k_rep != v_rep:
            k, v, k_rep = key, value, 1
        qv, kv, vv, mv = val(q), val(k), val(v), val(mask)
        if qv.requires_grad or kv.requires_grad or vv.requires_grad:
            return "a tensor that needs gradients, and the kernel has no derivative"
        why = unfit(qv, kv, vv, mv, k_rep, self.threads)
        if why is None and not self.fallback:
            why = on_device(qv, kv, vv)
        if why is not None:
            return why
        scale = bound.get("scale")
        if scale is None:
            scale = 1.0 / math.sqrt(qv.shape[-1])
        if not isinstance(scale, float):
            return "a scale that is no number"
        why = proved(qv, kv, vv, mv, k_rep, self.loads, self.threads)
        if why is not None and not (why is NO_LAUNCH and self.fallback):
            return why
        return users[0], q, k, v, mask, k_rep, scale

    def __call__(
        self, gm: torch.fx.GraphModule, input_types: list[Any]
    ) -> torch.fx.GraphModule:
        kinds = attention_operators()
        nodes = [n for n in gm.graph.nodes if calls(n, *kinds)]
        if not nodes:
            return gm
        on_cuda = any(
            isinstance(a, torch.fx.Node) and val(a) is not None and val(a).is_cuda
            for n in nodes
            for a in n.args[:1]
        )
        why = _shared.whole_graph(gm, on_cuda, self.fallback)
        if why is not None:
            self.say(gm, f"the graph is left as it is: {why}")
            return gm
        left = Left("attention(s)")
        found = []
        for node in nodes:
            made = self._found(node, kinds[node.target])
            if isinstance(made, str):
                left.add(made, node)
            else:
                found.append(made)
        # A mask that several attentions read is put in memory once (a
        # compiler that inlines small values computes it again for every
        # operator that reads it).
        uses: dict[torch.fx.Node, int] = {}
        for item in found:
            uses[item[4]] = uses.get(item[4], 0) + 1
        shared: dict[torch.fx.Node, torch.fx.Node] = {}
        for mask, n in uses.items():
            if n > 1 and self.share_mask:
                with gm.graph.inserting_after(mask):
                    kept = gm.graph.call_function(materialized._opoverload, (mask,))
                kept.meta["val"] = _shared.empty(gm, val(mask).shape, val(mask))
                shared[mask] = kept
        kernels = []
        for last, q, k, v, mask, n_rep, scale in found:
            args = (
                q,
                k,
                v,
                shared.get(mask, mask),
                n_rep,
                scale,
                self.loads,
                self.threads,
            )
            nodes_of = _shared.run_of(last, (q, k, v, mask))
            kernels.append(Kernel(nodes_of, cache_attention._opoverload, args))
        put = _shared.swap(gm, kernels, self)
        if shared:
            _shared.sweep(gm.graph)
            gm.graph.lint()
            gm.recompile()
        left.say(gm)
        done = sum(new is not None for new in put)
        self.say(gm, f"{done} attention(s) are one launch of cache_attention each")
        return gm


def fuse_cache_attention(
    loads: int = 4, threads: int = 512, share_mask: bool = True, fallback: bool = False
) -> FuseCacheAttention:
    """The block pass that puts ``cache_attention`` in the place of the
    attention of one query position over a key-value cache (see the
    module)."""
    return FuseCacheAttention(loads, threads, share_mask, fallback)


CATALOG = _shared.catalog(
    [
        {
            "name": "torch.vm.library.cache_attention.fuse_cache_attention",
            "needs": "kernels for a regime: an attention step over a static cache (one query position; the cache read where it is, repeated heads never copied)",
            "knobs": {
                "loads": "slots of the cache a thread asks for at a time, 1 to 8 (default 4)",
                "threads": "most threads of a block, a multiple of 32 from 32 to 1024 (default 512)",
                "share_mask": "put a mask that several attentions read in memory once (default True)",
                "fallback": "put the operator in where its kernel does not launch too; it then runs the attention operators (default False)",
            },
            "regime": "bfloat16 or float32 on CUDA, one query position, 1 to 8 query heads per key-value head; measured on an H100 in the decode_step recipe (28 layers, hidden size 1024, bfloat16, 8 sequences, 128 slots; the step 995 us): 28 attentions as cache_attention, without attention_step over them, 1,263 us a step",
            "guard": "refuses dropout (training mode), a causal, float or missing mask, more than one query position, more than 8 query heads to a key-value head, gradients; the kernel is launched once per combination against the operators, and through vm.swap_checked where the traced values can be computed again; measured by torch.vm.trial of this pass alone on a 28-layer model in bfloat16 (8 entries, against a float64 run): largest error at most 1.4 x the operators' on the logits and 2.9 x on a new cache row (1 of 8 entries), median 1.0",
            "example": "library_decode cache_attention",
        }
    ]
)
