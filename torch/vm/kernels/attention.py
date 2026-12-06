"""Attention over a key/value cache as one CUDA kernel, and the block pass
that puts it in the place of a graph's scaled dot product attention.

``grouped_attention(q, k, v, mask, scale)`` is

    softmax(q @ repeat(k).mT * scale + mask) @ repeat(v)

for ``q`` [B, H, Q, D] and ``k``, ``v`` [B, G, S, D] with H a multiple of G
(``repeat``: each of the G heads H / G times, as grouped-query attention
has it). PyTorch's attention kernels want the repeated heads in memory: a
decode step copies the whole cache of a layer twice before it attends. The
kernel reads the G heads where they are, accumulates in float32 and rounds
once.

What ``fuse_attention`` matches (a node and what only that node reads)

  ==========  ==========================================================
  the node    ``aten._scaled_dot_product_cudnn_attention``,
              ``_efficient_attention``, ``_flash_attention`` or
              ``_flash_attention_for_cpu``, its first result the only
              one used, by one ``getitem``
  query       [B, H, Q, D], bfloat16 on CUDA, D 64, 128 or 256
  key, value  [B, G, S, D] of the query's dtype, the same shape; or the
              repeat of such heads written ``unsqueeze(2)`` ->
              ``expand`` -> [``clone``] -> view to [B, H, S, D] that
              only the attention reads (the kernel is handed the
              tensor before the repeat; a repeat something else reads
              stays, and the kernel is handed the repeated tensor)
  mask        none; ``where(m, 0, -inf)`` of a boolean ``m`` (handed
              ``m``); an additive mask of the query's dtype; each of
              shape [B or 1, 1, Q or 1, S]
  dropout_p   0.0
  is_causal   False
  scale       None (1 / sqrt(D)) or a float
  ==========  ==========================================================

What it refuses, with a row in ``torch.vm.explain`` (the nodes stay):
another dtype or device, other shapes or head sizes, more slots than a
block's shared memory holds, a mask in another form, dropout, a causal
flag, a second result that is used, a node that writes between the first
node the kernel replaces and the attention (the kernel reads the cache
where the attention was, not where the model copied it), and, for the
whole graph, gradients enabled (the kernel has no derivative) or no
attention on CUDA.

What it keeps between calls: the compiled kernel per (device, D), nothing
of a tensor. The query, the cache and the mask are read where they are on
every call, so a write to them (in place, through ``.data``, a module
replaced) is followed without a guard; ``scale``, ``dropout_p`` and the
shapes are the graph's constants, which the region's own checks hold.
"""

import math
import operator
from typing import Any

import torch
import torch.fx
from torch.vm import _cudnn
from torch.vm._graph import Kernel, note, swap_checked
from torch.vm.kernels._shared import BF16, calls, laid_out, val, written_between


THREADS = 256
# The rows of key or value a thread asks for before it computes.
_ROWS = 2048 // THREADS
# A block's dynamic shared memory without a request to the driver for more.
_SHARED = 48 * 1024
_SOURCE = (
    BF16
    + r"""
#define LO(v) __uint_as_float((v) << 16)
#define HI(v) __uint_as_float((v) & 0xffff0000u)
#define R (NT / LPR)
// One block of NT threads per (batch, head, query position), J rows at a time per thread. A row of key or value is
// LPR = D / 8 chunks of 16 bytes; thread t owns chunk c = t % LPR of the rows s = r + R * i, r = t / LPR, so a warp's
// load is whole rows, and the loads of J rows are issued before they are used. Shared memory: the query as float32
// [D], the scores [S, rounded up to 4], 32 per-warp partials, NT * 8 partial sums of the output.
// kind: 0 no mask, 1 an additive bfloat16 mask, 2 a boolean one (true: attend); a row of it for (b, qi) starts
// MB * b + MQ * qi elements in.
extern "C" __global__ void vm_grouped_attention(const u16* __restrict__ q, const u16* __restrict__ k, const u16* __restrict__ v,
                                                const unsigned char* __restrict__ mask, u16* __restrict__ out,
                                                int H, int G, int Q, int S, int D, int kind, int MB, int MQ, float scale)
{
    extern __shared__ float sm[];
    float* qf = sm;
    float* p = qf + D;
    float* red = p + ((S + 3) & ~3);
    float* part = red + 32;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int c = tid % LPR, r = tid / LPR;
    const int idx = blockIdx.x;
    const int qi = idx % Q, h = (idx / Q) % H, b = idx / (Q * H);
    const int g = h / (H / G);
    const float ninf = __uint_as_float(0xff800000u);
    const u16* qp = q + (size_t)idx * D;
    if (tid < LPR) {
        const uint4 u = *reinterpret_cast<const uint4*>(qp + tid * 8);
        *reinterpret_cast<float4*>(qf + tid * 8) = make_float4(LO(u.x), HI(u.x), LO(u.y), HI(u.y));
        *reinterpret_cast<float4*>(qf + tid * 8 + 4) = make_float4(LO(u.z), HI(u.z), LO(u.w), HI(u.w));
    }
    __syncthreads();
    const float4 qa = *reinterpret_cast<const float4*>(qf + c * 8);
    const float4 qb = *reinterpret_cast<const float4*>(qf + c * 8 + 4);
    const u16* kp = k + (size_t)(b * G + g) * S * D + c * 8;
    const u16* vp = v + (size_t)(b * G + g) * S * D + c * 8;
    const unsigned char* mp = mask + ((size_t)b * MB + (size_t)qi * MQ) * (kind == 1 ? 2 : 1);
    #define MASK(s) (kind == 1 ? bf2f(reinterpret_cast<const u16*>(mp)[s]) : (kind == 2 ? (mp[s] ? 0.f : ninf) : 0.f))
    // With at most J rows per thread, the rows of key and of value are all requested before anything is computed.
    const bool one = S <= R * J;
    uint4 kb[J], vb[J];
    float mk[J];
    if (one) {
        #pragma unroll
        for (int j = 0; j < J; j++) {
            const int s = r + j * R;
            kb[j] = s < S ? *reinterpret_cast<const uint4*>(kp + (size_t)s * D) : make_uint4(0, 0, 0, 0);
            vb[j] = s < S ? *reinterpret_cast<const uint4*>(vp + (size_t)s * D) : make_uint4(0, 0, 0, 0);
            mk[j] = (c == 0 && s < S) ? MASK(s) : 0.f;
        }
    }
    for (int base = 0; base < S; base += R * J) {
        if (!one) {
            #pragma unroll
            for (int j = 0; j < J; j++) {
                const int s = base + r + j * R;
                kb[j] = s < S ? *reinterpret_cast<const uint4*>(kp + (size_t)s * D) : make_uint4(0, 0, 0, 0);
                mk[j] = (c == 0 && s < S) ? MASK(s) : 0.f;
            }
        }
        // J independent sums, one step of each at a time: a warp runs in order, and a sum's next step waits for
        // its last.
        float a[J];
        #pragma unroll
        for (int j = 0; j < J; j++) a[j] = qa.x * LO(kb[j].x);
        #pragma unroll
        for (int j = 0; j < J; j++) a[j] += qa.y * HI(kb[j].x);
        #pragma unroll
        for (int j = 0; j < J; j++) a[j] += qa.z * LO(kb[j].y);
        #pragma unroll
        for (int j = 0; j < J; j++) a[j] += qa.w * HI(kb[j].y);
        #pragma unroll
        for (int j = 0; j < J; j++) a[j] += qb.x * LO(kb[j].z);
        #pragma unroll
        for (int j = 0; j < J; j++) a[j] += qb.y * HI(kb[j].z);
        #pragma unroll
        for (int j = 0; j < J; j++) a[j] += qb.z * LO(kb[j].w);
        #pragma unroll
        for (int j = 0; j < J; j++) a[j] += qb.w * HI(kb[j].w);
        #pragma unroll
        for (int o = LPR / 2; o > 0; o >>= 1) {
            #pragma unroll
            for (int j = 0; j < J; j++) a[j] += __shfl_xor_sync(0xffffffffu, a[j], o);
        }
        #pragma unroll
        for (int j = 0; j < J; j++) {
            const int s = base + r + j * R;
            if (c == 0 && s < S) p[s] = a[j] * scale + mk[j];
        }
    }
    __syncthreads();
    float m = ninf;
    for (int s = tid; s < S; s += NT) m = fmaxf(m, p[s]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = red[0];
    #pragma unroll
    for (int w = 1; w < NT / 32; w++) m = fmaxf(m, red[w]);
    float e = 0.f;
    for (int s = tid; s < S; s += NT) {
        const float t = __expf(p[s] - m);
        p[s] = t;
        e += t;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    __syncthreads();
    if (lane == 0) red[warp] = e;
    __syncthreads();
    float total = red[0];
    #pragma unroll
    for (int w = 1; w < NT / 32; w++) total += red[w];
    const float inv = 1.f / total;
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.f;
    for (int base = 0; base < S; base += R * J) {
        float pw[J];
        #pragma unroll
        for (int j = 0; j < J; j++) {
            const int s = base + r + j * R;
            if (!one) vb[j] = s < S ? *reinterpret_cast<const uint4*>(vp + (size_t)s * D) : make_uint4(0, 0, 0, 0);
            pw[j] = s < S ? p[s] : 0.f;
        }
        #pragma unroll
        for (int j = 0; j < J; j++) {
            acc[0] += pw[j] * LO(vb[j].x); acc[1] += pw[j] * HI(vb[j].x);
            acc[2] += pw[j] * LO(vb[j].y); acc[3] += pw[j] * HI(vb[j].y);
            acc[4] += pw[j] * LO(vb[j].z); acc[5] += pw[j] * HI(vb[j].z);
            acc[6] += pw[j] * LO(vb[j].w); acc[7] += pw[j] * HI(vb[j].w);
        }
    }
    *reinterpret_cast<float4*>(part + tid * 8) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(part + tid * 8 + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    __syncthreads();
    for (int d = tid; d < D; d += NT) {
        float t[R];
        #pragma unroll
        for (int i = 0; i < R; i++) t[i] = part[(i * LPR + d / 8) * 8 + d % 8];
        float a = 0.f;
        #pragma unroll
        for (int i = 0; i < R; i++) a += t[i];
        out[(size_t)idx * D + d] = f2bf(a * inv);
    }
}
"""
)
# The compiled kernel per (device, D).
_made: dict[tuple[int, int], Any] = {}


def _shared(d: int, slots: int) -> int:
    return 4 * (d + (slots + 3) // 4 * 4 + 32 + THREADS * 8)


def _unfit(q: Any, k: Any, v: Any, mask: Any) -> str | None:
    """Why the kernel is not for these tensors (or what a graph knows of
    them), or None."""
    if q.device.type != "cuda" or k.device != q.device or v.device != q.device:
        return f"on {q.device.type}"
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        return f"{q.dtype}"
    if q.dim() != 4 or k.dim() != 4 or k.shape != v.shape:
        return (
            "a query, a key and a value that are not [B, H, Q, D] and two [B, G, S, D]"
        )
    (b, h, rows, d), (_, groups, slots, _) = q.shape, k.shape
    if k.shape[0] != b or k.shape[3] != d or groups == 0 or h % groups:
        return f"a query {tuple(q.shape)} over keys {tuple(k.shape)}"
    if d not in (64, 128, 256):
        return f"heads of {d} elements (the kernel has 64, 128 and 256)"
    if b * h * rows == 0 or slots == 0 or _shared(d, slots) > _SHARED:
        return f"{slots} slots (none, or more than a block's shared memory holds)"
    if mask is not None:
        if mask.dtype not in (torch.bool, q.dtype) or mask.device != q.device:
            return f"a mask of {mask.dtype}"
        fits = mask.dim() == 4 and mask.shape[1] == 1 and mask.shape[3] == slots
        if not fits or mask.shape[0] not in (1, b) or mask.shape[2] not in (1, rows):
            return f"a mask {tuple(mask.shape)}"
    return None


@torch.library.custom_op("vmkernels::grouped_attention", mutates_args=())
def grouped_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """``softmax(q @ k.mT * scale + mask) @ v`` with each head of ``k`` and
    ``v`` [B, G, S, D] serving H / G heads of ``q`` [B, H, Q, D]; ``mask``
    [B or 1, 1, Q or 1, S]: boolean (True: attend) or additive. One launch;
    a tensor in another layout is copied first, on every call."""
    why = _unfit(q, k, v, mask)
    if why is not None:
        raise ValueError(f"grouped_attention has no kernel for {why}")
    (b, h, rows, d), (_, groups, slots, _) = q.shape, k.shape
    kind = per_batch = per_row = 0
    if mask is not None:
        kind = 2 if mask.dtype == torch.bool else 1
        per_batch = mask.shape[2] * slots if mask.shape[0] != 1 else 0
        per_row = slots if mask.shape[2] != 1 else 0
        mask = laid_out(mask)
    q, k, v = laid_out(q), laid_out(k), laid_out(v)
    out = torch.empty((b, h, rows, d), dtype=q.dtype, device=q.device)
    index = q.device.index
    with torch.cuda.device(index):
        made = _made.get((index, d))
        if made is None:
            sizes = f"#define LPR {d // 8}\n#define NT {THREADS}\n#define J {_ROWS}\n"
            made = _cudnn.compiled(sizes + _SOURCE, "vm_grouped_attention")
            _made[index, d] = made
        tensors = [q, k, v, q if mask is None else mask, out]
        ints = [h, groups, rows, slots, d, kind, per_batch, per_row]
        _cudnn.launch(
            made,
            b * h * rows,
            THREADS,
            [_cudnn.address(t) for t in tensors],
            ints,
            [scale],
            _shared(d, slots),
        )
    return out


@grouped_attention.register_fake
def _(q, k, v, mask, scale):
    return torch.empty(tuple(q.shape), dtype=q.dtype, device=q.device)


def _unrepeated(node: torch.fx.Node) -> tuple[torch.fx.Node, list[torch.fx.Node]]:
    """(the tensor before the repeat, the repeat's nodes) where ``node`` is
    a [B, G, S, D] tensor with each head repeated (see the module); else
    (node, [])."""
    aten = torch.ops.aten
    views = (aten._unsafe_view.default, aten.view.default, aten.reshape.default)
    chain = [node]
    if not calls(node, *views):
        return node, []
    inner = node.args[0]
    if calls(inner, aten.clone.default):
        chain.append(inner)
        inner = inner.args[0]
    if not calls(inner, aten.expand.default):
        return node, []
    first = inner.args[0]
    if not calls(first, aten.unsqueeze.default) or first.args[1] != 2:
        return node, []
    source = first.args[0]
    before, wide, after = val(source), val(inner), val(node)
    if before is None or wide is None or after is None or before.dim() != 4:
        return node, []
    b, g, s, d = before.shape
    n = wide.shape[2] if wide.dim() == 5 else 0
    if tuple(wide.shape) != (b, g, n, s, d) or tuple(after.shape) != (b, g * n, s, d):
        return node, []
    return source, [*chain, inner, first]


def _kept(mask: torch.fx.Node) -> tuple[torch.fx.Node, list[torch.fx.Node]] | None:
    """(m, the nodes that make the mask of it) where ``mask`` is
    ``where(m, 0, -inf)`` of a boolean ``m``."""
    aten = torch.ops.aten
    if not calls(mask, aten.where.self) or len(mask.args) != 3 or mask.kwargs:
        return None
    cond, kept, dropped = mask.args
    made = []

    def scalar(n: Any, want: float) -> bool:
        if type(n) in (int, float):
            return float(n) == want
        if calls(n, aten.scalar_tensor.default):
            made.append(n)
            return type(n.args[0]) in (int, float) and float(n.args[0]) == want
        return False

    known = val(cond)
    if known is None or known.dtype != torch.bool:
        return None
    if not (scalar(kept, 0.0) and scalar(dropped, -math.inf)):
        return None
    return cond, [mask, *made]


def _attention(gm: torch.fx.GraphModule, node: torch.fx.Node) -> Kernel | str:
    """The kernel for an attention node and what only it reads, or why
    there is none."""
    schema = node.target._schema
    given = {a.name: a.default_value for a in schema.arguments if a.has_default_value()}
    given.update({a.name: x for a, x in zip(schema.arguments, node.args)})
    given.update(node.kwargs)
    if given.get("dropout_p", 0.0) != 0.0:
        return f"dropout of {given['dropout_p']}"
    if given.get("is_causal", False):
        return "a causal flag"
    users = list(node.users)
    first = len(users) == 1 and calls(users[0], operator.getitem)
    if not first or users[0].args[1] != 0 or given.get("compute_log_sumexp", False):
        return "a result besides the first is used"
    q, key, value = given["query"], given["key"], given["value"]
    mask = given.get("attn_bias", given.get("attn_mask"))
    k, k_nodes = _unrepeated(key)
    v, v_nodes = _unrepeated(value)
    m, m_nodes = mask, []
    found = None if mask is None else _kept(mask)
    if found is not None:
        m, m_nodes = found

    def owned(chain: list[torch.fx.Node]) -> bool:
        # Read by the attention alone, each node by the one before it.
        seen = {node}
        for n in chain:
            if any(u not in seen for u in n.users):
                return False
            seen.add(n)
        return True

    # A repeat (or a mask) that something else reads stays, and the kernel
    # is handed what the attention was: it then reads nothing from before
    # the first node it replaces.
    if (k is key) != (v is value) or not (owned(k_nodes) and owned(v_nodes)):
        k, v, k_nodes, v_nodes = key, value, [], []
    if not owned(m_nodes):
        m, m_nodes = mask, []
    qv, kv, vv = val(q), val(k), val(v)
    if qv is None or kv is None or vv is None:
        return "tensors without known sizes"
    if m is not None and val(m) is None:
        return "a mask without known sizes"
    why = _unfit(qv, kv, vv, None if m is None else val(m))
    if why is not None:
        return why
    scale = given.get("scale")
    if scale is None:
        scale = 1.0 / math.sqrt(qv.shape[-1])
    if type(scale) is not float:
        return f"a scale that is {scale!r}"
    inside = {node, users[0], *k_nodes, *v_nodes, *m_nodes}
    nodes = [n for n in gm.graph.nodes if n in inside]
    why = written_between(gm, nodes)
    if why is not None:
        return why
    return Kernel(nodes, grouped_attention._opoverload, (q, k, v, m, scale))


def fuse_attention(
    gm: torch.fx.GraphModule, input_types: list[Any]
) -> torch.fx.GraphModule:
    """Puts ``grouped_attention`` in the place of each attention of the
    graph it can stand for (see the module), checked against the nodes it
    replaces; ``torch.vm.explain`` has a row for what stays as traced."""
    aten = torch.ops.aten
    names = ("cudnn_attention", "efficient_attention", "flash_attention")
    targets = [
        getattr(aten, "_scaled_dot_product_" + name).default
        for name in (*names, "flash_attention_for_cpu")
        if hasattr(aten, "_scaled_dot_product_" + name)
    ]
    found = [n for n in gm.graph.nodes if calls(n, *targets)]
    if not found:
        return gm
    why = None
    if gm.meta.get("vm_stage", "forward") != "forward" or torch.is_grad_enabled():
        why = "gradients are enabled, and the kernel has no derivative"
    elif not any(
        isinstance(n.meta.get("val"), (tuple, list))
        and n.meta["val"][0].device.type == "cuda"
        for n in found
    ):
        why = "no attention of it is on CUDA, and the kernel is a CUDA kernel"
    if why is not None:
        note(gm, f"the graph is left as it is: {why}")
        return gm
    kernels, left = [], {}
    for node in found:
        made = _attention(gm, node)
        if isinstance(made, Kernel):
            kernels.append(made)
        else:
            left.setdefault(made, []).append(node.name)
    for reason, where in left.items():
        shown = ", ".join(where[:5]) + (" ..." if len(where) > 5 else "")
        note(gm, f"{len(where)} attention(s) stay as traced ({reason}): {shown}")
    swap_checked(gm, kernels)
    return gm
