"""The matrix products of a few rows as one tensor-core kernel, and the
block pass that puts it in the place of a graph's ``mm``.

A decode step of a language model is a product of ``x`` [rows, K], rows the
batch, with each weight [N, K] of a layer. The library's kernel for such a
product takes a few microseconds whatever the weight's size, and a layer
applies several weights to one ``x`` one after the other. Here one launch
reads up to three weights at the same time: a block per 16 output columns,
a warp per 128 inner positions, every load requested before the first
product (``mma.sync``, float32 accumulation, rounded once).

``small_linears(x, weights)`` is ``cat([x @ w.T for w in weights], 1)``;
``small_swiglu(x, gate, up, shape)`` is ``silu(x @ gate.T) * (x @ up.T)``
in ``shape``, the gate of a SwiGLU MLP, in one launch.

What ``fuse_linears`` matches

  ============  ========================================================
  a product     ``aten.mm(x, w')``, ``w'`` one of ``aten.t(w)``,
                ``permute(w, [1, 0])``, ``transpose(w, 0, 1)``
  x             [rows, K], 1 to 8 rows, K a multiple of 128 up to 4096,
                bfloat16 on CUDA
  w             [N, K] of the same dtype and device, N * K at most
                ``MAX_WEIGHT`` (above it the library's kernel is at the
                memory's bandwidth and stays)
  one launch    the products of one ``x`` (the same node, or equal views
                of one node that no node of the graph writes), three at
                a time, whose weights are inputs of the graph that no
                node of the graph writes, directly or through a view
  the gate      ``mul(silu(P), P')`` of two such products of one ``x``,
                through views, weights of one shape, K at most 2048,
                each value read by the next node only
  ============  ========================================================

What it refuses, with a row in ``torch.vm.explain`` (the nodes stay):
another dtype or device, more rows, another K, a larger weight, and, for
the whole graph, gradients enabled (the kernel has no derivative) or no
product on CUDA. A product whose weight the graph writes, or is no input
of the graph, is not grouped: its kernel reads where the product was. A
group the graph writes inside (between its first node and its last) is
taken product by product.

What it keeps between calls: the two compiled kernels per device, nothing
of a tensor. A weight is read where it is on every call, so a write to it
(in place, through ``.data``, ``load_state_dict``, a module replaced) is
followed without a guard; which tensors are multiplied and their shapes
are the graph's, which the region's own checks hold.
"""

from typing import Any

import torch
import torch.fx
from torch.vm import _cudnn
from torch.vm._graph import Kernel, note, swap_checked
from torch.vm.kernels._shared import (
    BF16,
    calls,
    laid_out,
    val,
    written,
    written_between,
)


MAX_ROWS = 8
MAX_WEIGHT = 16 * 1024 * 1024
_SOURCE = (
    BF16
    + r"""
#define SEGB 4
// D (16 x 8, float32) += A (16 x 16, bfloat16, by rows) * B (16 x 8, bfloat16, by columns), one warp.
__device__ __forceinline__ void mma(float& c0, float& c1, float& c2, float& c3,
                                    unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1)
{
    float d0, d1, d2, d3;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
    c0 = d0; c1 = d1; c2 = d2; c3 = d3;
}
// Both products rounded to bfloat16 as the two operators would leave them, silu in float32, rounded, times the other.
__device__ __forceinline__ float glu(float a, float b) {
    a = bf2f(f2bf(a));
    b = bf2f(f2bf(b));
    return bf2f(f2bf(a / (1.f + __expf(-a)))) * b;
}
// One block per 16 output columns (a tile of 16 rows of one weight), one warp per SEGB * 32 inner positions. In a
// warp, lane (g, t) = (lane / 4, lane % 4) holds rows g and g + 8 of the tile and row g of x, 8 inner positions
// each per 32: the products of a step only need A and B to agree on which inner position is which.
// out is [B, LD]: the columns of w0, then of w1, then of w2. zero is 0.
extern "C" __global__ void vm_small_linears(const u16* __restrict__ x, const u16* __restrict__ w0, const u16* __restrict__ w1,
                                            const u16* __restrict__ w2, u16* __restrict__ out,
                                            int N0, int N1, int N2, int K, int B, int LD, int zero)
{
    extern __shared__ float part[];
    const int tid = threadIdx.x, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    int tile = blockIdx.x;
#ifdef GLU
    // out = silu(x @ w0.T) * (x @ w1.T): the first half of the block's warps has w0's tile, the second half w1's.
    const int nseg = blockDim.x >> 6;
    const int seg = (tid >> 5) % nseg;
    const u16* w = (tid >> 5) < nseg ? w0 : w1;
    u16* y = out;
    const int N = N0;
#else
    const int nseg = blockDim.x >> 5;
    const int seg = tid >> 5;
    const int T0 = (N0 + 15) >> 4, T1 = (N1 + 15) >> 4;
    const u16* w = w0;
    u16* y = out;
    int N = N0;
    if (tile >= T0 + T1) { w = w2; y = out + N0 + N1; N = N2; tile -= T0 + T1; }
    else if (tile >= T0) { w = w1; y = out + N0; N = N1; tile -= T0; }
#endif
    const int r0 = tile * 16 + g, r1 = r0 + 8;
    const int kb = seg * (SEGB * 32) + t * 8;
    uint4 A0[SEGB], A1[SEGB], X[SEGB];
    #pragma unroll
    for (int i = 0; i < SEGB; i++) {
        A0[i] = r0 < N ? *reinterpret_cast<const uint4*>(w + (size_t)r0 * K + kb + i * 32) : make_uint4(0, 0, 0, 0);
        A1[i] = r1 < N ? *reinterpret_cast<const uint4*>(w + (size_t)r1 * K + kb + i * 32) : make_uint4(0, 0, 0, 0);
        X[i] = g < B ? *reinterpret_cast<const uint4*>(x + (size_t)g * K + kb + i * 32) : make_uint4(0, 0, 0, 0);
    }
    // Every load is to be requested before the first product: the compiler would otherwise move each load down
    // to its product, and a warp runs in order, so every product would wait for memory by itself. zero is 0, which
    // the compiler cannot know: the first product of either chain now needs all that was loaded.
    unsigned all = 0;
    #pragma unroll
    for (int i = 0; i < SEGB; i++)
        all |= A0[i].x | A0[i].y | A0[i].z | A0[i].w | A1[i].x | A1[i].y | A1[i].z | A1[i].w | X[i].x | X[i].y | X[i].z | X[i].w;
    all &= (unsigned)zero;
    X[0].x ^= all;
    X[0].z ^= all;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f, e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
    #pragma unroll
    for (int i = 0; i < SEGB; i++) {
        mma(c0, c1, c2, c3, A0[i].x, A1[i].x, A0[i].y, A1[i].y, X[i].x, X[i].y);
        mma(e0, e1, e2, e3, A0[i].z, A1[i].z, A0[i].w, A1[i].w, X[i].z, X[i].w);
    }
    *reinterpret_cast<float4*>(part + tid * 4) = make_float4(c0 + e0, c1 + e1, c2 + e2, c3 + e3);
    __syncthreads();
    if (tid >= 32) return;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int i = 0; i < nseg; i++) {
        const float4 p = *reinterpret_cast<const float4*>(part + (i * 32 + lane) * 4);
        s.x += p.x; s.y += p.y; s.z += p.z; s.w += p.w;
    }
#ifdef GLU
    float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int i = nseg; i < 2 * nseg; i++) {
        const float4 p = *reinterpret_cast<const float4*>(part + (i * 32 + lane) * 4);
        u.x += p.x; u.y += p.y; u.z += p.z; u.w += p.w;
    }
    s.x = glu(s.x, u.x); s.y = glu(s.y, u.y); s.z = glu(s.z, u.z); s.w = glu(s.w, u.w);
#endif
    const int b0 = 2 * t, b1 = b0 + 1;
    if (r0 < N) {
        if (b0 < B) y[(size_t)b0 * LD + r0] = f2bf(s.x);
        if (b1 < B) y[(size_t)b1 * LD + r0] = f2bf(s.y);
    }
    if (r1 < N) {
        if (b0 < B) y[(size_t)b0 * LD + r1] = f2bf(s.z);
        if (b1 < B) y[(size_t)b1 * LD + r1] = f2bf(s.w);
    }
}
"""
)
# The compiled kernel per (device, with the gate or without).
_made: dict[tuple[int, bool], Any] = {}


def _unfit(x: Any, weights: list[Any], gate: bool = False) -> str | None:
    """Why the kernel is not for these tensors (or what a graph knows of
    them), or None. ``gate``: the two weights are a SwiGLU's."""
    if x.device.type != "cuda":
        return f"on {x.device.type}"
    if x.dtype != torch.bfloat16:
        return f"{x.dtype}"
    if x.dim() != 2 or not 1 <= x.shape[0] <= MAX_ROWS:
        return f"an input {tuple(x.shape)} (the kernel has 1 to {MAX_ROWS} rows)"
    k = x.shape[1]
    if k % 128 or not 0 < (2 if gate else 1) * k // 128 <= 32:
        return f"{k} inner positions"
    if not 1 <= len(weights) <= 3:
        return f"{len(weights)} weights"
    for w in weights:
        if w.dtype != x.dtype or w.device != x.device:
            return f"a weight of {w.dtype} on {w.device}"
        if w.dim() != 2 or w.shape[1] != k or w.shape[0] == 0:
            return f"a weight {tuple(w.shape)} for an input {tuple(x.shape)}"
        if w.numel() > MAX_WEIGHT:
            return f"a weight of {w.numel()} elements (the library's kernel is at the memory's bandwidth)"
    if gate and weights[0].shape != weights[1].shape:
        return "a gate and an up of two shapes"
    return None


def _launch(x: torch.Tensor, weights: list[torch.Tensor], gate: bool) -> torch.Tensor:
    why = _unfit(x, weights, gate)
    if why is not None:
        raise ValueError(f"the small-batch linear kernel is not for {why}")
    rows, k = x.shape
    sizes = [w.shape[0] for w in weights]
    wide = sizes[0] if gate else sum(sizes)
    x, weights = laid_out(x), [laid_out(w) for w in weights]
    out = torch.empty((rows, wide), dtype=x.dtype, device=x.device)
    index = x.device.index
    with torch.cuda.device(index):
        made = _made.get((index, gate))
        if made is None:
            source = ("#define GLU\n" if gate else "") + _SOURCE
            made = _made[index, gate] = _cudnn.compiled(source, "vm_small_linears")
        warps = (2 if gate else 1) * (k // 128)
        tiles = (sizes[0] + 15) // 16 if gate else sum((n + 15) // 16 for n in sizes)
        three = [*weights, *[weights[0]] * (3 - len(weights))]
        ints = [*sizes, *[0] * (3 - len(sizes)), k, rows, wide, 0]
        pointers = [_cudnn.address(t) for t in (x, *three, out)]
        _cudnn.launch(made, tiles, warps * 32, pointers, ints, [], warps * 32 * 16)
    return out


@torch.library.custom_op("vmkernels::small_linears", mutates_args=())
def small_linears(x: torch.Tensor, weights: list[torch.Tensor]) -> torch.Tensor:
    """``cat([x @ w.T for w in weights], 1)`` for ``x`` [rows, K] of at
    most 8 rows and one to three weights [N, K]: one launch. A tensor in
    another layout is copied first, on every call."""
    return _launch(x, list(weights), False)


@small_linears.register_fake
def _(x, weights):
    wide = sum(w.shape[0] for w in weights)
    return torch.empty((x.shape[0], wide), dtype=x.dtype, device=x.device)


@torch.library.custom_op("vmkernels::small_swiglu", mutates_args=())
def small_swiglu(
    x: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, shape: list[int]
) -> torch.Tensor:
    """``silu(x @ gate.T) * (x @ up.T)`` in ``shape``, for ``x`` [rows, K]
    of at most 8 rows and two weights [N, K]: one launch."""
    return _launch(x, [gate, up], True).reshape(shape)


@small_swiglu.register_fake
def _(x, gate, up, shape):
    return torch.empty(tuple(shape), dtype=x.dtype, device=x.device)


class _Product:
    """``mm(x, w')`` the kernel covers: its nodes and what it multiplies."""

    def __init__(self, mm: torch.fx.Node, turned: torch.fx.Node, w: torch.fx.Node):
        self.mm, self.turned, self.w = mm, turned, w
        self.x: torch.fx.Node = mm.args[0]
        # The weight is where it was before the first product of its x.
        self.settled = w.op == "placeholder" and not written(w)
        # Equal views of one node nothing writes are one input.
        self.source: Any = (self.x, None)
        views = (torch.ops.aten.view.default, torch.ops.aten.reshape.default)
        if calls(self.x, *views) and isinstance(self.x.args[0], torch.fx.Node):
            if not written(self.x.args[0]):
                self.source = (self.x.args[0], tuple(val(self.x).shape))

    def nodes(self, first: bool) -> list[torch.fx.Node]:
        """Its nodes that go with it: the turned weight, and the view of
        its input (unless it is the group's first, whose view the kernel
        is handed), where nothing else reads them."""
        own = [self.turned] if len(self.turned.users) == 1 else []
        if not first and self.source[1] is not None and len(self.x.users) == 1:
            own.append(self.x)
        return [*own, self.mm]


def _product(mm: torch.fx.Node) -> _Product | str:
    aten = torch.ops.aten
    if len(mm.args) != 2 or mm.kwargs:
        return "a form the pass does not know"
    x, turned = mm.args
    if calls(turned, aten.t.default):
        pass
    elif calls(turned, aten.permute.default) and list(turned.args[1]) == [1, 0]:
        pass
    elif calls(turned, aten.transpose.int) and sorted(turned.args[1:]) == [0, 1]:
        pass
    else:
        return "no product with a transposed weight"
    w = turned.args[0]
    xv, wv = val(x), val(w)
    if xv is None or wv is None or val(mm) is None:
        return "tensors without known sizes"
    why = _unfit(xv, [wv])
    return _Product(mm, turned, w) if why is None else why


def _through_views(node: Any) -> tuple[list[torch.fx.Node], Any]:
    """(the views from ``node`` down, what they are views of), each read
    by the next only."""
    aten = torch.ops.aten
    views = (aten.view.default, aten.reshape.default, aten._unsafe_view.default)
    chain = []
    while calls(node, *views) and len(node.users) == 1:
        chain.append(node)
        node = node.args[0]
    return chain, node


def _ordered(gm: torch.fx.GraphModule, nodes: list[torch.fx.Node]) -> list[Any]:
    inside = set(nodes)
    return [n for n in gm.graph.nodes if n in inside]


def _gates(
    gm: torch.fx.GraphModule, products: dict[torch.fx.Node, _Product]
) -> list[Kernel]:
    """The kernels of ``mul(silu(P), P')`` (see the module); their products
    leave ``products``."""
    aten = torch.ops.aten
    found = []
    for mul in gm.graph.nodes:
        if not calls(mul, aten.mul.Tensor) or len(mul.args) != 2 or mul.kwargs:
            continue
        for act, other in (mul.args, mul.args[::-1]):
            if not calls(act, aten.silu.default) or len(act.users) != 1:
                continue
            gate_views, gate_mm = _through_views(act.args[0])
            up_views, up_mm = _through_views(other)
            gate, up = products.get(gate_mm), products.get(up_mm)
            if gate is None or up is None or gate is up:
                continue
            if len(gate_mm.users) != 1 or len(up_mm.users) != 1:
                continue
            shape = val(mul)
            alike = gate.source == up.source and gate.settled and up.settled
            if not alike or shape is None:
                continue
            if _unfit(val(gate.x), [val(gate.w), val(up.w)], True) is not None:
                continue
            early = next(n for n in gm.graph.nodes if n in (gate.mm, up.mm))
            first = gate if early is gate.mm else up
            other_nodes = (up if first is gate else gate).nodes(False)
            nodes = _ordered(
                gm,
                [*first.nodes(True), *other_nodes, *gate_views, *up_views, act, mul],
            )
            if nodes[-1] is not mul or written_between(gm, nodes) is not None:
                continue
            args = (first.x, gate.w, up.w, list(shape.shape))
            found.append(Kernel(nodes, small_swiglu._opoverload, args))
            del products[gate_mm], products[up_mm]
            break
    return found


def _together(
    gm: torch.fx.GraphModule, group: list[_Product]
) -> tuple[Kernel, list[Any]] | None:
    """Moves the products of ``group`` (two or three of one input, in the
    graph's order) behind its first, concatenates them there and hands
    each product's users its columns: the kernel for the concatenation,
    and (the concatenation, [(columns, product)]) to take that back with.
    None where the graph writes inside the group."""
    aten = torch.ops.aten
    head = group[0]
    spans = _ordered(gm, [n for p in group for n in p.nodes(p is head)])
    if written_between(gm, spans) is not None:
        return None
    at, placed = head.mm, {head.x, head.turned}
    for p in group[1:]:
        for n in _ordered(gm, [p.turned, p.x, p.mm]):
            if n not in placed:
                at.append(n)
                placed.add(n)
                at = n
    with gm.graph.inserting_after(at):
        cat = gm.graph.call_function(aten.cat.default, ([p.mm for p in group], 1))
    rows = val(head.mm).shape[0]
    sizes = [val(p.mm).shape[1] for p in group]
    with val(head.mm).fake_mode:
        device = val(head.mm).device
        cat.meta["val"] = torch.empty(
            (rows, sum(sizes)), dtype=torch.bfloat16, device=device
        )
    pieces, column, last = [], 0, cat
    for p, n in zip(group, sizes):
        with gm.graph.inserting_after(last):
            piece = gm.graph.call_function(
                aten.slice.Tensor, (cat, 1, column, column + n)
            )
        piece.meta = dict(p.mm.meta)
        p.mm.replace_all_uses_with(piece, delete_user_cb=lambda user: user is not cat)
        pieces.append((piece, p.mm))
        column, last = column + n, piece
    nodes = _ordered(gm, [n for p in group for n in p.nodes(p is head)])
    args = (head.x, [p.w for p in group])
    return Kernel([*nodes, cat], small_linears._opoverload, args), [cat, pieces]


def fuse_linears(
    gm: torch.fx.GraphModule, input_types: list[Any]
) -> torch.fx.GraphModule:
    """Puts ``small_linears`` and ``small_swiglu`` in the place of the
    products of the graph they can stand for (see the module), each
    checked against the nodes it replaces; ``torch.vm.explain`` has a row
    for what stays as traced."""
    aten = torch.ops.aten
    found = [n for n in gm.graph.nodes if calls(n, aten.mm.default)]
    if not found:
        return gm
    why = None
    if gm.meta.get("vm_stage", "forward") != "forward" or torch.is_grad_enabled():
        why = "gradients are enabled, and the kernel has no derivative"
    elif not any(val(n) is not None and val(n).device.type == "cuda" for n in found):
        why = "no product of it is on CUDA, and the kernel is a CUDA kernel"
    if why is not None:
        note(gm, f"the graph is left as it is: {why}")
        return gm
    products: dict[torch.fx.Node, _Product] = {}
    left: dict[str, list[str]] = {}
    for mm in found:
        made = _product(mm)
        if isinstance(made, _Product):
            products[mm] = made
        else:
            left.setdefault(made, []).append(mm.name)
    for reason, where in left.items():
        shown = ", ".join(where[:5]) + (" ..." if len(where) > 5 else "")
        note(gm, f"{len(where)} product(s) stay as traced ({reason}): {shown}")
    kernels = _gates(gm, products)
    groups: dict[Any, list[_Product]] = {}
    for p in products.values():
        groups.setdefault(p.source if p.settled else (p.mm, None), []).append(p)
    undo = {}
    for group in groups.values():
        for i in range(0, len(group), 3):
            some = group[i : i + 3]
            both = _together(gm, some) if len(some) > 1 else None
            if both is not None:
                undo[len(kernels)] = both[1]
                kernels.append(both[0])
                continue
            for p in some:
                nodes = p.nodes(True)
                if written_between(gm, nodes) is None:
                    target = small_linears._opoverload
                    kernels.append(Kernel(nodes, target, (p.x, [p.w])))
                else:
                    note(
                        gm,
                        f"1 product(s) stay as traced (the graph writes between a weight's turn and its product): {p.mm.name}",
                    )
    for i, new in enumerate(swap_checked(gm, kernels)):
        if new is None and i in undo:
            cat, pieces = undo[i]
            for piece, mm in pieces:
                piece.replace_all_uses_with(mm)
                gm.graph.erase_node(piece)
            gm.graph.erase_node(cat)
    if undo:
        gm.graph.lint()
        gm.recompile()
    return gm
