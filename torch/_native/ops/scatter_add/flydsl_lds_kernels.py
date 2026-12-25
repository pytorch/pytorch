"""FlyDSL row scatter-add for small destinations, summed per workgroup in LDS.

``dst[idx[i], :] += src[i, :]`` for N source rows, M destination rows and F
features, where M is small and N large. Each workgroup sums a slice of the source
rows into its own fp64 copy of the destination in LDS and adds that copy once to
an fp64 workspace. An epilogue then rounds the workspace into the output. Updates
of one row therefore meet in registers and LDS instead of contending for the same
global address.

Geometry. The grid is ``(slices, tiles)``. Workgroup ``(g, t)`` owns source rows
``[g * N // slices, (g + 1) * N // slices)`` and the ``FT`` features from
``t * FT``. ``LPR`` consecutive lanes form a row group, which reads one row's tile
with ``UV`` loads of ``P`` elements per lane, so ``FT = LPR * P * UV``. A
workgroup has ``RG = BLOCK // LPR`` row groups.

Accumulation. A slice is cut into chunks of ``C`` rows. The keys of a chunk are
counted and ranked with LDS integer atomics, the counts are scanned into offsets,
and the row positions are grouped by key. The row groups then walk the grouped
order and sum consecutive rows of one key in registers, so a key's rows in a chunk
cost at most one LDS add per feature and row group. After its last chunk the
workgroup adds the rows it touched to the workspace with fp64 atomics.

LDS layout. ``acc`` holds ``M_CAP`` rows of ``FT + PAD`` fp64 words. Element ``c``
of vector ``q`` lives at word ``c * (FT // P) + q``, so the lanes of a row group
add to consecutive words. ``PAD`` shifts consecutive rows, which spreads the bank
accesses of row groups that share a wave.

Numerics. Values are widened to fp64 on load, and every partial sum is fp64: in
registers, in LDS and in the workspace. With ``N < 2**24`` terms of magnitude at
most ``2**128`` no partial sum overflows, and subnormals of the input dtypes keep
all their bits. In place, the workspace starts at -0.0, the additive identity. The
epilogue rounds the exact value of ``dst + ws`` once and skips elements that are
still -0.0, so untouched elements keep their bits. Embedding backward starts from
zero and writes ``round(ws)``.

Accepted error. Only the workspace carries error. It differs from the exact sum of
an element's n source rows by at most ``E = g * sum(|x_i|)``, where
``g = n * 2**-53 / (1 - n * 2**-53)``, whatever the order of the additions. If
every partial sum is an fp64 number, the result is the correctly rounded sum. Two
kinds of finite input can show the difference:

* Severe cancellation. E is relative to the sum of magnitudes, so small terms can
  be lost: ``{-2**60, 2**60, 1}`` can give 0, as it can in ATen.
* Sums at the overflow threshold T, the midpoint between the dtype's largest finite
  value and the next power of two. An exact sum within E of T or -T can land on
  either side of it, so a finite sum can become infinite and an overflowing one the
  largest finite value. ATen can be right where this kernel is not, because its
  fp32 additions drop small terms next to a huge one. Further than E from T a
  result is infinite exactly when the correctly rounded sum is.

Indices. Each key is checked at full width before it addresses LDS or global
memory. A key outside ``[0, M)`` traps the wave, like ATen's device assert. In
embedding backward keys equal to ``padding_idx`` are skipped first, whatever its
value.

The caller checks the limits (``flydsl_lds_impl``): contiguous operands with byte
spans below 2**31, because buffer offsets are 32-bit, and ``N < 2**24``.
"""

import contextlib
import functools
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, gpu, range_constexpr

import torch
from torch._native.flydsl.compile_args import make_compile_arg
from torch._native.flydsl.intrinsics import atomic_add
from torch._native.flydsl_utils import _get_flydsl_device_arch
from torch._native.instrumentation import instrumented_flydsl_cache


BLOCK = 256
WAVE = 64
UNROLL = 4  # rows in flight per row group
WORKGROUPS_PER_CU = 2
LDS_BUDGET = 80 * 1024  # per workgroup: half of the LDS of a gfx950 CU
_ELEM = {
    torch.float32: (fx.Float32, 32),
    torch.float16: (fx.Float16, 16),
    torch.bfloat16: (fx.BFloat16, 16),
}

_device_trap = getattr(llvm, "intr_trap", None)
HAS_DEVICE_TRAP = _device_trap is not None


def compile_target_arch() -> str | None:
    """The architecture FlyDSL compiles for, which its environment can override."""
    try:
        from flydsl.compiler.backends import current_target

        return str(current_target().arch).split(":", 1)[0].lower()
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Geometry


@dataclass(frozen=True)
class Geometry:
    p: int  # elements per load
    lpr: int  # lanes per row group
    uv: int  # loads per lane and row
    m_cap: int  # rows of the LDS copy
    pad: int  # unused words after each of them
    chunk: int  # source rows grouped at a time

    @property
    def ft(self) -> int:
        return self.lpr * self.p * self.uv

    @property
    def row_groups(self) -> int:
        return BLOCK // self.lpr

    def lds_bytes(self) -> int:
        """The size of the kernel's LDS arrays, each aligned to 16 bytes."""
        acc = 8 * self.m_cap * (self.ft + self.pad)
        return acc + _index_lds_bytes(self.m_cap, self.chunk)


def _index_lds_bytes(m_cap: int, chunk: int) -> int:
    # touched, counts, pos, keys, total
    words = (m_cap, m_cap + 1, chunk, chunk, BLOCK + 1)
    return sum(-(-4 * w // 16) * 16 for w in words)


def _pow2_floor(x: int) -> int:
    return 1 << (x.bit_length() - 1)


def _pow2_ceil(x: int) -> int:
    return 1 << (x - 1).bit_length()


def vector_width(src: torch.Tensor, f: int) -> int:
    """Elements per load: the widest vector of at most 16 bytes that divides both a
    row of ``f`` elements and the address of ``src``."""
    itemsize = src.element_size()
    bits = f * itemsize | src.const_data_ptr()
    return min(16, bits & -bits) // itemsize


@functools.lru_cache(maxsize=4096)
def geometry(m: int, f: int, p: int) -> Geometry | None:
    """The widest tile whose LDS copy of ``m`` rows fits the budget, or None. ``p``
    divides ``f``."""
    m_cap = max(8, _pow2_ceil(m))
    chunk = 1024 if m <= 32 else 2048 if m <= 256 else 4096
    while True:
        room = (LDS_BUDGET - _index_lds_bytes(m_cap, chunk)) // (8 * m_cap)
        if room >= p:
            tile = min(_pow2_ceil(f), _pow2_floor(room), 4 * WAVE * p)
            lpr = min(WAVE, tile // p)
            pad = lpr if lpr < WAVE else 0
            geo = Geometry(p, lpr, tile // (lpr * p), m_cap, pad, chunk)
            if geo.lds_bytes() > LDS_BUDGET:
                geo = Geometry(p, lpr, tile // (lpr * p), m_cap, 0, chunk)
            return geo
        if chunk == 1024:
            return None
        chunk //= 2


def choose_slices(n: int, m: int, tiles: int, geo: Geometry, cus: int) -> int:
    """Enough workgroups to fill the GPU, while each keeps at least ``4 * m`` rows,
    so that it reads four rows per row it can flush, and eight per row group."""
    floor = max(4 * m, 8 * geo.row_groups)
    return max(1, min(cus * WORKGROUPS_PER_CU // tiles, n // floor))


# --------------------------------------------------------------------------- #
# Kernels


def _load_vec(buf, base, n: int, ty, ty_bits: int):
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy(n * ty_bits), ty_bits)
    r = fx.make_rmem_tensor(n, ty)
    fx.copy_atom_call(
        atom, fx.make_view(fx.get_iter(buf) + base, fx.make_layout(n, 1)), r
    )
    return r.load()


def _atomic_add_f64(buf, off, val):
    atom = fx.make_copy_atom(fx.rocdl.BufferAtomicAdd(fx.Float64), fx.Float64)
    frag = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float64)
    frag.store(fx.Vector.from_elements([val], fx.Float64))
    fx.copy_atom_call(
        atom, frag, fx.make_view(fx.get_iter(buf) + off, fx.make_layout(1, 1))
    )


def _make_storage(n_words: int, n_rows: int, n_chunk: int):
    # Field names must not shadow these parameters (class-body scoping).
    @fx.struct
    class Storage:
        acc: fx.Array[fx.Float64, n_words, 16]
        touched: fx.Array[fx.Int32, n_rows, 16]
        counts: fx.Array[fx.Int32, n_rows + 1, 16]
        pos: fx.Array[fx.Int32, n_chunk, 16]
        keys: fx.Array[fx.Int32, n_chunk, 16]
        total: fx.Array[fx.Int32, BLOCK + 1, 16]

    return Storage


def _build_accumulate(dtype: torch.dtype, padding: bool, geo: Geometry):
    """The launcher of ``ws[idx[i], :] += src[i, :]`` for an fp64 ``ws``."""
    elem_ty, elem_bits = _ELEM[dtype]
    # FlyDSL 0.3 keys its JIT cache on scalar closure values and not on dataclass
    # fields, so every static choice is a plain local.
    P, LPR, UV, M_CAP, C = geo.p, geo.lpr, geo.uv, geo.m_cap, geo.chunk
    FT = geo.ft
    QN = FT // P  # vectors per tile
    S = FT + geo.pad
    RG = geo.row_groups
    PADDING = bool(padding)
    Storage = _make_storage(M_CAP * S, M_CAP, C)

    @ASTRewriter.transform
    def load_key(idx_buf, i, m, pad_idx):
        """(valid, key) of row i. Padding is skipped before the range check."""
        k = fx.Int64(idx_buf[i])
        oob = (k < fx.Int64(0)) | (k >= fx.Int64(m))
        if const_expr(PADDING):
            is_pad = k == fx.Int64(pad_idx)
            oob = oob & (~is_pad)
            valid = (~oob) & (~is_pad)
        else:
            valid = ~oob
        if oob:
            _device_trap()  # pyrefly: ignore[not-callable]
        return valid, valid.select(fx.Int32(k), fx.Int32(0))

    @ASTRewriter.transform
    def group_chunk(
        counts_ptr, counts, pos, keys, total, idx_buf, tid, c0, c1, m, pad_idx
    ):
        """Groups rows [c0, c1) by key into ``pos`` and returns how many are valid."""
        for k in range(tid, m, fx.Int32(BLOCK)):
            fx.memref_store(fx.Int32(0), counts, k)
        gpu.barrier()
        ranks = []
        locs = []
        for j in range_constexpr(C // BLOCK):
            local = fx.Int32(j * BLOCK) + tid
            i = c0 + local
            ok = i < c1
            valid, key = load_key(idx_buf, ok.select(i, c0), m, pad_idx)
            valid = valid & ok
            # Other rows count into a slot past the live counters.
            r = atomic_add(counts_ptr + valid.select(key, fx.Int32(M_CAP)), 1)
            ranks.append(valid.select(r, fx.Int32(-1)))
            fx.memref_store(key, keys, local)
            locs.append(local)
        gpu.barrier()
        # Wave 0 turns counts[0, m) into offsets: each lane scans a contiguous
        # part and a shuffle scan combines the lanes.
        if tid < fx.Int32(WAVE):
            per = (m + fx.Int32(WAVE - 1)) // fx.Int32(WAVE)
            b0 = tid * per
            b0 = (b0 < m).select(b0, m)
            b1 = (b0 + per < m).select(b0 + per, m)
            s = fx.Int32(0)
            for k in range(b0, b1, fx.Int32(1)):
                s = s + counts[k]
            incl = s
            for sh in range_constexpr(6):
                d = const_expr(1 << sh)
                remote = gpu.shuffle_up(incl, d, WAVE)
                incl = (tid >= fx.Int32(d)).select(incl + remote, incl)
            run = incl - s
            for k in range(b0, b1, fx.Int32(1)):
                cnt = counts[k]
                fx.memref_store(run, counts, k)
                run = run + cnt
            if tid == fx.Int32(WAVE - 1):
                fx.memref_store(incl, total, fx.Int32(0))
        gpu.barrier()
        n_valid = total[fx.Int32(0)]
        for j in range_constexpr(C // BLOCK):
            if ranks[j] >= fx.Int32(0):
                key = keys[locs[j]]
                fx.memref_store(locs[j], pos, counts[key] + ranks[j])
        gpu.barrier()
        return n_valid

    @ASTRewriter.transform
    def add_run(acc_ptr, touched_ptr, key, lane_g, valid_u, run):
        base = key * fx.Int32(S) + lane_g
        for u in range_constexpr(UV):
            if valid_u[u]:
                for c in range_constexpr(P):
                    atomic_add(acc_ptr + (base + fx.Int32(c * QN + u * LPR)), run[u][c])
        if lane_g == fx.Int32(0):
            atomic_add(touched_ptr + key, 1)

    @ASTRewriter.transform
    def walk(
        acc_ptr, touched_ptr, src_buf, pos, keys, lo, hi, f, lane_g, valid_u, safe, c0
    ):
        """Sums each run of one key over positions [lo, hi) of the grouped order."""
        cur = fx.Int32(-1)
        run = [fx.Vector.filled(P, 0.0, fx.Float64) for _ in range(UV)]
        for base in range(lo, hi, fx.Int32(UNROLL)):
            oks = []
            row_keys = []
            vals = []
            for u in range_constexpr(UNROLL):
                i = base + fx.Int32(u)
                ok = i < hi
                local = pos[ok.select(i, lo)]
                oks.append(ok)
                row_keys.append(keys[local])
                row = (c0 + local) * f
                vals.append(
                    [
                        _load_vec(src_buf, row + safe[v], P, elem_ty, elem_bits).to(
                            fx.Float64
                        )
                        for v in range(UV)
                    ]
                )
            for u in range_constexpr(UNROLL):
                changed = oks[u] & (row_keys[u] != cur)
                if changed & (cur >= fx.Int32(0)):
                    add_run(acc_ptr, touched_ptr, cur, lane_g, valid_u, run)
                run = [
                    changed.select(v, oks[u].select(a + v, a))
                    for a, v in zip(run, vals[u])
                ]
                cur = changed.select(row_keys[u], cur)
        if cur >= fx.Int32(0):
            add_run(acc_ptr, touched_ptr, cur, lane_g, valid_u, run)

    @flyc.kernel(known_block_size=[BLOCK, 1, 1])
    def lds_scatter_add_kernel(
        ws: fx.Tensor,
        src: fx.Tensor,
        idx: fx.Tensor,
        n: fx.Int32,
        m: fx.Int32,
        f: fx.Int32,
        slices: fx.Int32,
        pad_idx: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        g = fx.Int32(fx.block_idx.x)
        lane_g = tid % fx.Int32(LPR)
        grp = tid // fx.Int32(LPR)
        f0 = fx.Int32(fx.block_idx.y) * fx.Int32(FT)
        ws_buf = fx.rocdl.make_buffer_tensor(ws)
        src_buf = fx.rocdl.make_buffer_tensor(src)
        idx_buf = fx.rocdl.make_buffer_tensor(idx)
        lds = fx.SharedAllocator().allocate(Storage).peek()
        acc = lds.acc.view(fx.make_layout(M_CAP * S, 1))
        touched = lds.touched.view(fx.make_layout(M_CAP, 1))
        counts = lds.counts.view(fx.make_layout(M_CAP + 1, 1))
        pos = lds.pos.view(fx.make_layout(C, 1))
        keys = lds.keys.view(fx.make_layout(C, 1))
        total = lds.total.view(fx.make_layout(BLOCK + 1, 1))
        acc_ptr = fx.get_iter(acc)
        touched_ptr = fx.get_iter(touched)
        counts_ptr = fx.get_iter(counts)

        # The first feature of each of this lane's loads.
        cols = [f0 + fx.Int32(u * LPR * P) + lane_g * fx.Int32(P) for u in range(UV)]
        valid_u = [c < f for c in cols]
        safe = [v.select(c, fx.Int32(0)) for v, c in zip(valid_u, cols)]

        for w in range(tid, m * fx.Int32(S), fx.Int32(BLOCK)):
            fx.memref_store(fx.Float64(-0.0), acc, w)
        for r in range(tid, m, fx.Int32(BLOCK)):
            fx.memref_store(fx.Int32(0), touched, r)
        gpu.barrier()

        r0 = fx.Int32((fx.Int64(g) * fx.Int64(n)) // fx.Int64(slices))
        r1 = fx.Int32(((fx.Int64(g) + fx.Int64(1)) * fx.Int64(n)) // fx.Int64(slices))
        for c0 in range(r0, r1, fx.Int32(C)):
            c1 = (c0 + fx.Int32(C) < r1).select(c0 + fx.Int32(C), r1)
            n_valid = group_chunk(
                counts_ptr, counts, pos, keys, total, idx_buf, tid, c0, c1, m, pad_idx
            )
            per = (n_valid + fx.Int32(RG - 1)) // fx.Int32(RG)
            lo = grp * per
            hi = (lo + per < n_valid).select(lo + per, n_valid)
            walk(
                acc_ptr,
                touched_ptr,
                src_buf,
                pos,
                keys,
                lo,
                hi,
                f,
                lane_g,
                valid_u,
                safe,
                c0,
            )
            gpu.barrier()

        for e in range(tid, m * fx.Int32(FT), fx.Int32(BLOCK)):
            r = e // fx.Int32(FT)
            j = e % fx.Int32(FT)
            feat = f0 + j
            if (touched[r] != fx.Int32(0)) & (feat < f):
                word = (
                    r * fx.Int32(S)
                    + (j % fx.Int32(P)) * fx.Int32(QN)
                    + j // fx.Int32(P)
                )
                _atomic_add_f64(ws_buf, r * f + feat, acc[word])

    @flyc.jit
    def launch(
        ws: fx.Tensor,
        src: fx.Tensor,
        idx: fx.Tensor,
        n: fx.Int32,
        m: fx.Int32,
        f: fx.Int32,
        slices: fx.Int32,
        tiles: fx.Int32,
        pad_idx: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        lds_scatter_add_kernel(ws, src, idx, n, m, f, slices, pad_idx).launch(
            grid=(slices, tiles, 1), block=(BLOCK, 1, 1), stream=stream
        )

    return launch


def _add_to_odd(a, b):
    """``a + b`` in fp64, rounded so that converting the result to a narrower format
    rounds the exact sum once: an inexact sum whose last bit is even moves one step
    toward the exact value ("round to odd"). Infinities and NaN pass through."""
    v = a + b
    bv = v - a
    err = (a - (v - bv)) + (b - bv)  # exactly a + b - v (Knuth's TwoSum)
    zero = fx.Float64(0.0)
    inexact = (err > zero) | (err < zero)  # false for NaN
    bits = v.bitcast(fx.Int64)
    even = (bits & fx.Int64(1)) == fx.Int64(0)
    away = (err > zero) == (v > zero)
    odd = away.select(bits + fx.Int64(1), bits - fx.Int64(1))
    return (inexact & even).select(odd, bits).bitcast(fx.Float64)


def _build_epilogue(dtype: torch.dtype, inplace: bool):
    """The launcher of ``out = round(out + ws)`` in place, skipping elements whose
    workspace is still -0.0, or of ``out = round(ws)``."""
    elem_ty, _ = _ELEM[dtype]
    INPLACE = bool(inplace)
    NEG_ZERO = -(2**63)  # the bits of -0.0

    @flyc.kernel(known_block_size=[BLOCK, 1, 1])
    def lds_scatter_add_epilogue_kernel(out: fx.Tensor, ws: fx.Tensor, numel: fx.Int32):
        e = fx.Int32(fx.block_idx.x) * fx.Int32(BLOCK) + fx.Int32(fx.thread_idx.x)
        out_buf = fx.rocdl.make_buffer_tensor(out)
        ws_buf = fx.rocdl.make_buffer_tensor(ws)
        if e < numel:
            s = ws_buf[e]
            if const_expr(INPLACE):
                if s.bitcast(fx.Int64) != fx.Int64(NEG_ZERO):
                    d = out_buf[e].to(fx.Float32).to(fx.Float64)
                    out_buf[e] = _add_to_odd(d, s).to(elem_ty)
            else:
                out_buf[e] = s.to(elem_ty)

    @flyc.jit
    def launch(
        out: fx.Tensor,
        ws: fx.Tensor,
        numel: fx.Int32,
        blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        lds_scatter_add_epilogue_kernel(out, ws, numel).launch(
            grid=(blocks, 1, 1), block=(BLOCK, 1, 1), stream=stream
        )

    return launch


# --------------------------------------------------------------------------- #
# Host side
#
# ``arch``, ``backend`` and ``device_index`` are cache keys only: FlyDSL reads the
# backend from its environment, and the compiled callable holds handles of the
# device it was loaded on. ``flyc.compile`` runs a sample launch, so it gets
# disposable operands (``compile_args`` makes them, on a miss only).


@instrumented_flydsl_cache(
    "torch._native::lds_scatter_add",
    key_fn=lambda dtype, index_dtype, padding, geo, arch, backend, device, **kw: (
        f"accumulate {dtype} {index_dtype} padding={padding} {geo} {arch} "
        f"backend={backend} device={device}"
    ),
)
def _compile_accumulate(
    dtype: torch.dtype,
    index_dtype: torch.dtype,
    padding: bool,
    geo: Geometry,
    arch: str,
    backend: str,
    device_index: int,
    *,
    compile_args,
) -> flyc.CompiledFunction:
    del index_dtype, arch, backend, device_index
    return flyc.compile(_build_accumulate(dtype, padding, geo), *compile_args())


@instrumented_flydsl_cache(
    "torch._native::lds_scatter_add",
    key_fn=lambda dtype, inplace, arch, backend, device, **kw: (
        f"epilogue {dtype} inplace={inplace} {arch} backend={backend} device={device}"
    ),
)
def _compile_epilogue(
    dtype: torch.dtype,
    inplace: bool,
    arch: str,
    backend: str,
    device_index: int,
    *,
    compile_args,
) -> flyc.CompiledFunction:
    del arch, backend, device_index
    return flyc.compile(_build_epilogue(dtype, inplace), *compile_args())


@functools.cache
def _compute_units(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _on_device(device: torch.device):
    """FlyDSL loads modules into, and launches on, the current device."""
    if device.index == torch.cuda.current_device():
        return contextlib.nullcontext()
    return torch.cuda.device(device)


def _accumulate(ws, idx, src2d, padding_idx=None) -> None:
    """``ws[idx[i]] += src2d[i]`` for a contiguous fp64 [M, F] workspace, without
    the rows whose key is ``padding_idx``."""
    device = src2d.device
    (n, f), m = src2d.shape, ws.shape[0]
    geo = geometry(m, f, vector_width(src2d, f))
    if geo is None:
        raise RuntimeError(f"no LDS geometry for M={m}, F={f}")
    tiles = -(-f // geo.ft)
    stream = torch.cuda.current_stream(device)

    def compile_args():
        # One source row of zeros, added to one row by key 0.
        sums = torch.zeros(f, dtype=ws.dtype, device=device)
        row = torch.zeros(f, dtype=src2d.dtype, device=device)
        key = torch.zeros(1, dtype=idx.dtype, device=device)
        operands = map(make_compile_arg, (sums, row, key))
        return *operands, 1, 1, f, 1, tiles, -1, stream

    launch = _compile_accumulate(
        src2d.dtype,
        idx.dtype,
        padding_idx is not None,
        geo,
        _get_flydsl_device_arch(device.index),
        flyc.compile_backend_name(),
        device.index,
        compile_args=compile_args,
    )
    slices = choose_slices(n, m, tiles, geo, _compute_units(device.index))
    pad = -1 if padding_idx is None else padding_idx
    launch(ws.view(-1), src2d.view(-1), idx, n, m, f, slices, tiles, pad, stream)


def _epilogue(out2d, ws, *, inplace: bool):
    """A callable that rounds ``ws`` into ``out2d`` (in place: ``out2d + ws``).

    Get it before the accumulation is launched: the compile runs a sample launch,
    and after a trap in the accumulation that left the process hanging at exit on
    MI355X."""
    device = out2d.device
    stream = torch.cuda.current_stream(device)

    def compile_args():
        out = torch.zeros(1, dtype=out2d.dtype, device=device)
        zero = torch.zeros(1, dtype=ws.dtype, device=device)
        return make_compile_arg(out), make_compile_arg(zero), 1, 1, stream

    launch = _compile_epilogue(
        out2d.dtype,
        inplace,
        _get_flydsl_device_arch(device.index),
        flyc.compile_backend_name(),
        device.index,
        compile_args=compile_args,
    )
    numel = out2d.numel()
    return lambda: launch(
        out2d.view(-1), ws.view(-1), numel, -(-numel // BLOCK), stream
    )


def row_scatter_add_(
    dst2d: torch.Tensor, idx: torch.Tensor, src2d: torch.Tensor
) -> None:
    """``dst2d[idx[i]] += src2d[i]`` in place."""
    with _on_device(dst2d.device):
        ws = torch.full(dst2d.shape, -0.0, dtype=torch.float64, device=dst2d.device)
        finish = _epilogue(dst2d, ws, inplace=True)
        _accumulate(ws, idx, src2d)
        finish()


def embedding_backward(
    grad2d: torch.Tensor, idx: torch.Tensor, num_weights: int, padding_idx: int
) -> torch.Tensor:
    """The gradient of an embedding weight with ``num_weights`` rows. Keys equal to
    ``padding_idx`` are skipped whatever its value, as in ATen."""
    shape, device = (num_weights, grad2d.shape[1]), grad2d.device
    with _on_device(device):
        ws = torch.zeros(shape, dtype=torch.float64, device=device)
        out = torch.empty(shape, dtype=grad2d.dtype, device=device)
        finish = _epilogue(out, ws, inplace=False)
        _accumulate(ws, idx, grad2d, padding_idx)
        finish()
    return out


def cache_clear() -> None:
    for compiler in (_compile_accumulate, _compile_epilogue):
        compiler.cache_clear()  # pyrefly: ignore[missing-attribute]
