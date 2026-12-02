"""Linear layers on a few rows (a decode step: one position for a small
batch) as one tensor-core kernel, and the block pass that puts it in the
place of a graph's matrix products.

``multi_linear(x, weights, warps)`` is ``cat([x @ w.T for w in weights], 1)``
for ``x`` [M, K] and weights [N_i, K]: the projections of one input by up to
four weights (query, key and value; gate and up) in one launch. On CUDA with
bfloat16, M at most 8, K a multiple of 32 and every N_i a multiple of 16,
one kernel does it with the tensor cores (``mma.m16n8k16``: 16 output
features by 8 rows per instruction, float32 accumulation, rounded once),
reading every weight where it is. Everything else runs ``torch.mm``.

    from torch.vm.library import skinny_linear
    passes = (*vm.DEFAULT_PASSES, skinny_linear.fuse_skinny_linear(max_rows=4))

What ``fuse_skinny_linear`` matches: ``mm(x, t(w))`` with sizes the graph
knows. Products of one ``x`` (the same node, or equal views of one node
that nothing writes) whose weights are inputs of the graph that nothing
in it writes share a launch, ``group`` at a time.

What it leaves, each with a row in ``torch.vm.explain``: more rows than
``max_rows``; another K or N; another dtype or device (unless
``fallback``); a product alone with more than ``alone_up_to`` output
features (the library's kernel is at the memory's rate there); tensors
that need gradients; a group the graph writes inside; and a combination
for which the kernel, launched once on tensors of those shapes, does not
give what ``torch.mm`` gives.

It keeps nothing of a tensor between calls: a weight is read where it is
on every call, so a write to it is followed without a guard.
"""

from typing import Any

import torch
import torch.fx
from torch.vm._graph import Kernel
from torch.vm.kernels._shared import calls, val, written, written_between
from torch.vm.library import _shared
from torch.vm.library._shared import between, Left, NO_LAUNCH, Pass, yes_or_no


MAX_ROWS = 8
MAX_WEIGHTS = 4
_SOURCE = r"""
typedef unsigned short elem_t;
__device__ __forceinline__ elem_t st(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (elem_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (elem_t)(u >> 16);
}
#define MMA(A0, A1, A2, A3, B0, B1) { float d0, d1, d2, d3; \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n" \
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) : "r"(A0), "r"(A1), "r"(A2), "r"(A3), "r"(B0), "r"(B1), "f"(c0), "f"(c1), "f"(c2), "f"(c3)); \
    c0 = d0; c1 = d1; c2 = d2; c3 = d3; }

// One block per 16 output features of one weight; its warps split K among them and add up at the end.
// The fragments of mma.m16n8k16 (lane = 4 * g + t): A is 16 x 16 (output feature, k), a lane holds rows g and
// g + 8 at k = 2t, 2t + 1, 2t + 8, 2t + 9; B is 16 x 8 (k, row of x), a lane holds column g at the same k; the
// result is 16 x 8, a lane holds rows g and g + 8 at columns 2t and 2t + 1. Which column of the weight is which
// k of a product does not matter as long as A and B agree, so a lane takes the 16 bytes (8 columns) at 16t of
// each 64 bytes of a row in one load, for two products: the columns 8t .. 8t + 3 of the 32 are the k of the
// first, 8t + 4 .. 8t + 7 those of the second.
extern "C" __global__ void multi_linear(const elem_t* x, const elem_t* w0, const elem_t* w1, const elem_t* w2,
                                        const elem_t* w3, elem_t* out, int M, int K, int N0, int N1, int N2, int N3) {
    extern __shared__ float shared[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    int tile = blockIdx.x;
    const elem_t* w = w0;
    int column = 0;
    if (tile >= N0 / 16) { tile -= N0 / 16; column += N0; w = w1;
        if (tile >= N1 / 16) { tile -= N1 / 16; column += N1; w = w2;
            if (tile >= N2 / 16) { tile -= N2 / 16; column += N2; w = w3; } } }
    const int total = N0 + N1 + N2 + N3;
    const int n0 = tile * 16;
    const int pairs = K >> 5;            // 32 columns (64 bytes of a row) each: two products
    const int per = (pairs + warps - 1) / warps;
    const int first = warp * per;
    const int last = min(pairs, first + per);
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    const uint4* wa = (const uint4*)(w + (size_t)(n0 + g) * K) + t;
    const uint4* wb = (const uint4*)(w + (size_t)(n0 + g + 8) * K) + t;
    const uint4* xr = (const uint4*)(x + (size_t)(g < M ? g : 0) * K) + t;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    // UNROLL pairs at a time: every load of them is issued before the first product waits for one.
    for (int s = first; s < last; s += UNROLL) {
        uint4 a[UNROLL], b[UNROLL], xx[UNROLL];
        for (int j = 0; j < UNROLL; ++j) {
            const bool on = s + j < last;
            const int o = on ? (s + j) * 4 : first * 4;
            a[j] = on ? wa[o] : zero; b[j] = on ? wb[o] : zero; xx[j] = (on && g < M) ? xr[o] : zero;
        }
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
        for (int i = 0; i < warps; ++i) {
            const float* p = shared + (i * 32 + lane) * 4;
            r0 += p[0]; r1 += p[1]; r2 += p[2]; r3 += p[3];
        }
        const size_t col = (size_t)column + n0 + g;
        if (2 * t < M) {
            out[(size_t)(2 * t) * total + col] = st(r0);
            out[(size_t)(2 * t) * total + col + 8] = st(r2);
        }
        if (2 * t + 1 < M) {
            out[(size_t)(2 * t + 1) * total + col] = st(r1);
            out[(size_t)(2 * t + 1) * total + col + 8] = st(r3);
        }
    }
}
"""

_kernels: dict[int, Any] = {}


def plain(x: torch.Tensor, weights: list[torch.Tensor]) -> torch.Tensor:
    """The operators the kernel stands for."""
    outs = [torch.mm(x, w.t()) for w in weights]
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)


def unfit(x: Any, weights: list[Any], max_rows: int = MAX_ROWS) -> str | None:
    """Why the kernel does not take this product whatever the device and
    dtype (the sizes are the graph's), or None."""
    if x.dim() != 2 or any(w.dim() != 2 for w in weights):
        return "not a product of two matrices"
    rows, k = x.shape
    if not 1 <= rows <= max_rows:
        return f"{rows} rows, and the kernel is put in for 1 to {max_rows} (max_rows; the instruction has {MAX_ROWS} columns)"
    if k < 32 or k % 32:
        return f"{k} input features, and the kernel takes a multiple of 32"
    if not 1 <= len(weights) <= MAX_WEIGHTS or any(w.shape[1] != k for w in weights):
        return "weights the kernel has no place for"
    if any(w.shape[0] < 16 or w.shape[0] % 16 for w in weights):
        return "output features that are no multiple of 16"
    return None


def on_device(x: Any, weights: list[Any]) -> str | None:
    """Why the kernel does not launch for these tensors, or None."""
    if not x.is_cuda or any(not w.is_cuda for w in weights):
        return "not on CUDA"
    if x.dtype != torch.bfloat16 or any(w.dtype != x.dtype for w in weights):
        return f"{x.dtype}, and the kernel is written for bfloat16"
    return None


def launch_shape(k: int, tiles: int, warps: int) -> tuple[int, int]:
    """(warps per block, pairs of products a warp loads at a time). The
    warps of a block split K; measured best is about as many warps in all
    as the device runs at a time (``warps``: two to three thousand on an
    H100), each with a few pairs (K 1024 in 256 blocks: 5.0 us with 8
    warps of 4 pairs, 5.2 with 16 of 2; in 384 blocks 8 warps)."""
    pairs = k // 32
    per_block = 1
    while per_block < 32 and per_block < pairs and per_block * tiles < warps:
        per_block *= 2
    per = -(-pairs // per_block)
    return per_block, 4 if per >= 4 else 2 if per >= 2 else 1


def launch(x: torch.Tensor, weights: list[torch.Tensor], warps: int) -> Any:
    """The kernel's result, or None where it does not launch."""
    if unfit(x, weights) is not None or on_device(x, weights) is not None:
        return None
    x = x.contiguous()
    weights = [w.contiguous() for w in weights]
    if x.data_ptr() % 16 or any(w.data_ptr() % 16 for w in weights):
        return None
    rows, k = x.shape
    sizes = [w.shape[0] for w in weights] + [0] * (MAX_WEIGHTS - len(weights))
    pointers = list(weights) + [weights[0]] * (MAX_WEIGHTS - len(weights))
    out = torch.empty((rows, sum(sizes)), dtype=x.dtype, device=x.device)
    tiles = sum(sizes) // 16
    block_warps, unroll = launch_shape(k, tiles, warps)
    try:
        kernel = _kernels.get(unroll)
        if kernel is None:
            source = _SOURCE.replace("UNROLL", str(unroll))
            kernel = _kernels[unroll] = torch.cuda._compile_kernel(
                source, "multi_linear"
            )
        kernel(
            grid=(tiles, 1, 1),
            block=(32 * block_warps, 1, 1),
            args=[x, *pointers, out, rows, k, *sizes],
            shared_mem=block_warps * 32 * 4 * 4,
        )
    except RuntimeError:
        # A launch the device turns down launched nothing.
        return None
    return out


@torch.library.custom_op("vmlibrary::multi_linear", mutates_args=())
def multi_linear(
    x: torch.Tensor, weights: list[torch.Tensor], warps: int
) -> torch.Tensor:
    out = launch(x, weights, warps)
    _shared.count("multi_linear" if out is not None else "multi_linear_plain")
    return out if out is not None else plain(x, weights)


@multi_linear.register_fake
def _(x, weights, warps):
    wide = sum(w.shape[0] for w in weights)
    return torch.empty((x.shape[0], wide), dtype=x.dtype, device=x.device)


def proved(xv: Any, wvs: list[Any], warps: int) -> str | None:
    """Why the kernel is not ``torch.mm`` for tensors like these (launched
    once per combination on tensors of the pass's own), or None."""
    if on_device(xv, wvs) is not None:
        return NO_LAUNCH

    def make(g: torch.Generator) -> tuple[Any, ...]:
        x = _shared.drawn(g, xv.shape, xv)
        return (x, [_shared.drawn(g, w.shape, w, 0.05) for w in wvs])

    return _shared.launch_checked(
        ("multi_linear", _shared.signature(xv, wvs), warps),
        make,
        lambda x, ws: launch(x, ws, warps),
        plain,
        dtype=xv.dtype,
    )


class _Product:
    """``mm(x, t(w))``: its nodes and what it multiplies."""

    def __init__(self, mm: torch.fx.Node) -> None:
        self.mm = mm
        self.x: torch.fx.Node = mm.args[0]
        self.turned: torch.fx.Node = mm.args[1]
        self.w: torch.fx.Node = self.turned.args[0]
        # The weight is where it was before the first product of its x.
        self.settled = self.w.op == "placeholder" and not written(self.w)
        # Equal views of one node nothing writes are one input.
        self.source: Any = (self.x, None)
        aten = torch.ops.aten
        views = (aten.view.default, aten._unsafe_view.default, aten.reshape.default)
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


def _ordered(gm: torch.fx.GraphModule, nodes: list[torch.fx.Node]) -> list[Any]:
    inside = set(nodes)
    return [n for n in gm.graph.nodes if n in inside]


class FuseSkinnyLinear(Pass):
    """The block pass ``fuse_skinny_linear`` returns."""

    name = "fuse_skinny_linear"

    def __init__(
        self,
        max_rows: int = MAX_ROWS,
        group: int = MAX_WEIGHTS,
        alone_up_to: int = 4096,
        warps: int = 2048,
        fallback: bool = False,
    ) -> None:
        self.max_rows = between("max_rows", max_rows, 1, MAX_ROWS)
        self.group = between("group", group, 1, MAX_WEIGHTS)
        self.alone_up_to = between("alone_up_to", alone_up_to, 16, 1 << 20)
        self.warps = between("warps", warps, 32, 8192)
        self.fallback = yes_or_no("fallback", fallback)
        super().__init__(
            max_rows=max_rows,
            group=group,
            alone_up_to=alone_up_to,
            warps=warps,
            fallback=fallback,
        )

    def _product(self, mm: torch.fx.Node) -> _Product | str:
        if len(mm.args) != 2 or mm.kwargs:
            return "a form the pass does not know"
        x, turned = mm.args
        if not calls(turned, torch.ops.aten.t.default):
            return "no product with a transposed weight"
        xv, wv = val(x), val(turned.args[0])
        if xv is None or wv is None or val(mm) is None:
            return "tensors without known sizes"
        if xv.requires_grad or wv.requires_grad:
            return "a tensor that needs gradients, and the kernel has no derivative"
        why = unfit(xv, [wv], self.max_rows)
        if why is None and not self.fallback:
            why = on_device(xv, [wv])
        return _Product(mm) if why is None else why

    def _together(
        self, gm: torch.fx.GraphModule, group: list[_Product]
    ) -> tuple[Kernel, list[Any]] | None:
        """Moves the products of ``group`` (of one input, in the graph's
        order) behind its first, concatenates them there and hands each
        product's readers its columns: the kernel for the concatenation,
        and (the concatenation, [(columns, product)]) to take that back
        with. None where the graph writes inside the group."""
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
        cat.meta["val"] = _shared.empty(gm, (rows, sum(sizes)), val(head.mm))
        pieces, column, last = [], 0, cat
        for p, n in zip(group, sizes):
            with gm.graph.inserting_after(last):
                piece = gm.graph.call_function(
                    aten.slice.Tensor, (cat, 1, column, column + n)
                )
            piece.meta = dict(p.mm.meta)
            p.mm.replace_all_uses_with(
                piece, delete_user_cb=lambda user: user is not cat
            )
            pieces.append((piece, p.mm))
            column, last = column + n, piece
        nodes = _ordered(gm, [n for p in group for n in p.nodes(p is head)])
        args = (head.x, [p.w for p in group], self.warps)
        return Kernel([*nodes, cat], multi_linear._opoverload, args), [cat, pieces]

    def __call__(
        self, gm: torch.fx.GraphModule, input_types: list[Any]
    ) -> torch.fx.GraphModule:
        aten = torch.ops.aten
        found = [n for n in gm.graph.nodes if calls(n, aten.mm.default)]
        if not found:
            return gm
        on_cuda = any(val(n) is not None and val(n).is_cuda for n in found)
        why = _shared.whole_graph(gm, on_cuda, self.fallback)
        if why is not None:
            self.say(gm, f"the graph is left as it is: {why}")
            return gm
        left = Left("product(s)")
        groups: dict[Any, list[_Product]] = {}
        for mm in found:
            made = self._product(mm)
            if isinstance(made, str):
                left.add(made, mm)
                continue
            why = proved(val(made.x), [val(made.w)], self.warps)
            if why is not None and not (why is NO_LAUNCH and self.fallback):
                left.add(why, mm)
                continue
            groups.setdefault(made.source if made.settled else (mm, None), []).append(
                made
            )
        kernels: list[Kernel] = []
        undo: dict[int, Any] = {}
        sizes: list[int] = []
        for members in groups.values():
            for i in range(0, len(members), self.group):
                some = members[i : i + self.group]
                wide = val(some[0].w).shape[0]
                if len(some) == 1 and wide > self.alone_up_to:
                    left.add(
                        f"alone with more than {self.alone_up_to} output features (alone_up_to), where the library's kernel stays",
                        some[0].mm,
                    )
                    continue
                both = None
                if len(some) > 1:
                    why = proved(val(some[0].x), [val(p.w) for p in some], self.warps)
                    if why is None or (why is NO_LAUNCH and self.fallback):
                        both = self._together(gm, some)
                if both is not None:
                    undo[len(kernels)] = both[1]
                    kernels.append(both[0])
                    sizes.append(len(some))
                    continue
                for p in some:
                    nodes = p.nodes(True)
                    if written_between(gm, nodes) is not None:
                        left.add(
                            "the graph writes between a weight's turn and its product",
                            p.mm,
                        )
                        continue
                    target = multi_linear._opoverload
                    kernels.append(Kernel(nodes, target, (p.x, [p.w], self.warps)))
                    sizes.append(1)
        put = _shared.swap(gm, kernels, self)
        for i, new in enumerate(put):
            if new is None and i in undo:
                cat, pieces = undo[i]
                for piece, mm in pieces:
                    piece.replace_all_uses_with(mm)
                    gm.graph.erase_node(piece)
                gm.graph.erase_node(cat)
        if undo:
            gm.graph.lint()
            gm.recompile()
        left.say(gm)
        done = [n for n, new in zip(sizes, put) if new is not None]
        self.say(
            gm, f"{sum(done)} product(s) are {len(done)} launch(es) of multi_linear"
        )
        return gm


def fuse_skinny_linear(
    max_rows: int = MAX_ROWS,
    group: int = MAX_WEIGHTS,
    alone_up_to: int = 4096,
    warps: int = 2048,
    fallback: bool = False,
) -> FuseSkinnyLinear:
    """The block pass that puts ``multi_linear`` in the place of the
    products ``mm(x, t(w))`` of a few rows (see the module)."""
    return FuseSkinnyLinear(max_rows, group, alone_up_to, warps, fallback)


CATALOG = _shared.catalog(
    [
        {
            "name": "torch.vm.library.skinny_linear.fuse_skinny_linear",
            "needs": "kernels for a regime: few rows (the products of a decode step, those of one input in one launch)",
            "knobs": {
                "max_rows": "most rows of x the kernel is put in for, 1 to 8 (default 8)",
                "group": "products of one input that share a launch, 1 to 4 (default 4)",
                "alone_up_to": "output features up to which a product alone goes to the kernel, 16 to 1048576 (default 4096)",
                "warps": "about how many warps a launch has in all, 32 to 8192 (default 2048)",
                "fallback": "put the operator in where its kernel does not launch too; it then runs torch.mm (default False)",
            },
            "regime": "bfloat16 on CUDA, 1 to 8 rows, K a multiple of 32, N of 16; measured on an H100 in the decode_step recipe (28 layers, hidden size 1024, bfloat16, 8 sequences, 128 slots; the step 995 us): the products of one input in one launch 995 us a step, every product a launch of its own (group=1) 1,262 us; a launch is about 3.2 us + 0.285 us per MB of weights (K 1024, three weights in 256 blocks: 5.0 us with 8 warps of 4 pairs)",
            "guard": "refuses more rows than max_rows, other sizes, dtypes and devices, gradients, a group the graph writes inside; the kernel is launched once per combination against torch.mm, and through vm.swap_checked where the traced values can be computed again; measured by torch.vm.trial of this pass alone on a 28-layer model in bfloat16 (8 entries, against a float64 run): largest error at most 2.7 x the operators' on the logits and 4.2 x on a new cache row (1 of 8 entries), median 1.0",
            "example": "library_decode skinny_linear",
        }
    ]
)
