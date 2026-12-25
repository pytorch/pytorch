"""Inductor lowerings for a matched three-stream QKV training graph.

Each packed input is [tokens, 3 * heads * 128]. Q and K use FP32 RMSNorm,
BF16 rounding, and an interleaved FP32 rotary transform. The outputs follow
cat(..., dim=0).index_select(0, order), including repeated and omitted rows.
The joint graph pass supplies static sizes and checks the layout contract.
"""

import functools

import torch
from torch._inductor.ir import ExternKernel, FixedLayout
from torch._inductor.lowering import empty_strided, full
from torch._inductor.select_algorithm import SymbolicGridFn, TritonTemplate
from torch._subclasses.fake_tensor import is_fake


_BLOCK = 8


@SymbolicGridFn
def _forward_grid(total, heads, meta, *, cdiv):
    return (total * cdiv(heads, 8), 1, 1)


@SymbolicGridFn
def _link_grid(total, meta, *, cdiv):
    return (cdiv(total, 256), 1, 1)


@SymbolicGridFn
def _projection_grid(ctas, meta):
    return (ctas, 1, 1)


@SymbolicGridFn
def _gamma_grid(ctas, meta):
    return (3, 8, 1)


_FORWARD = """
{{def_kernel("A","B","C","QA","QB","QC","KA","KB","KC","FA","FB","FC","INDEX","OUTK","OUTV","STAT")}}
    # One destination token and BLOCK adjacent heads per program.
    n0 = {{size("A", 0)}}
    n1 = {{size("B", 0)}}
    n2 = {{size("C", 0)}}
    total = n0 + n1 + n2
    pid = tl.program_id(0)
    groups = HEADS // BLOCK
    dest = pid // groups
    head = (pid % groups) * BLOCK + tl.arange(0, BLOCK)
    d = tl.arange(0, 128)
    h = head[:, None]
    col = d[None, :]
    ix = tl.load(INDEX + dest)
    valid = (ix >= 0) & (ix < total)
    tl.device_assert(valid, "index_select source index out of bounds")
    src = tl.where(valid, ix, 0).to(tl.int32)
    first = src < n0
    front = src < n0 + n1
    row = src - tl.where(first, 0, tl.where(front, n0, n0 + n1))
    x = tl.where(first, A, tl.where(front, B, C))
    freq = tl.where(first, FA, tl.where(front, FB, FC))
    w_q = tl.where(first, QA, tl.where(front, QB, QC))
    w_k = tl.where(first, KA, tl.where(front, KB, KC))
    offset = (row * (3 * HEADS) + h) * 128 + col
    target = (dest * HEADS + h) * 128 + col
    fr = tl.load(freq + row * 128 + d)
    c, s = tl.split(tl.reshape(fr, (64, 2)))
    cos = c[None, :]
    sin = s[None, :]
{% for side in ("q", "k") %}
    z_{{side}} = tl.load(x + offset + {{loop.index0}} * HEADS * 128).to(tl.float32)
    ss_{{side}} = tl.sum(z_{{side}} * z_{{side}}, 1)
    rs_{{side}} = tl.rsqrt(ss_{{side}} * (1.0 / 128.0) + 1.0e-6)
    tl.store(STAT + ({{loop.index0}} * total + dest) * HEADS + head, rs_{{side}})
    scale_{{side}} = tl.load(w_{{side}} + d).to(tl.float32)
    norm_{{side}} = (z_{{side}} * rs_{{side}}[:, None] * scale_{{side}}[None, :]).to(tl.bfloat16)
    re_{{side}}, im_{{side}} = tl.split(tl.reshape(norm_{{side}}.to(tl.float32), (BLOCK, 64, 2)))
    a_{{side}} = re_{{side}} * cos - im_{{side}} * sin
    b_{{side}} = re_{{side}} * sin + im_{{side}} * cos
    rot_{{side}} = tl.reshape(tl.join(a_{{side}}, b_{{side}}), (BLOCK, 128)).to(tl.bfloat16)
{% endfor %}
    v = tl.load(x + offset + 2 * HEADS * 128)
    tl.store(OUTK + target, rot_k)
    tl.store(OUTV + target, v)
    mask = (h < HEADS) & (col < 128)
    {{store_output(("dest", "h", "col"), "rot_q", "mask", val_shape=("BLOCK", "128"))}}
"""


# The gather index can be many-to-one. Push each destination onto the list
# for its source. All list reads occur after this kernel has completed.
_LINK = """
{{def_kernel("INDEX", "HEAD")}}
    total = {{size("INDEX", 0)}}
    dest = tl.program_id(0) * 256 + tl.arange(0, 256)
    valid = dest < total
    src = tl.load(INDEX + dest, valid, 0)
    ok = valid & (src >= 0) & (src < total)
    tl.device_assert((~valid) | ok, "index_select source index out of bounds")
    offset = tl.where(ok, src, 0)
    link = tl.atomic_xchg(HEAD + offset, dest, mask=ok, sem="relaxed")
    {{store_output(("dest",), "link", "valid", val_shape=("256",))}}
"""


# Each program owns disjoint input rows and accumulates FP32 weight-gradient
# partials. All heads in a tile share the same destination list. For repeated
# rows, the gather VJP accumulates in BF16 before the rotary VJP. As with CUDA
# index_add, duplicate accumulation order is unspecified.
_PROJECTION = """
{{def_kernel("A","B","C","QA","QB","QC","KA","KB","KC","FA","FB","FC","REVERSE","NEXT","STATS","GQ","GK","GV","DA","DB","DC")}}
    n0 = {{size("A", 0)}}
    n1 = {{size("B", 0)}}
    n2 = {{size("C", 0)}}
    total = n0 + n1 + n2
    pid = tl.program_id(0)
    d = tl.arange(0, 128)
    col = d[None, :]
    groups = HEADS // BLOCK
    for stream in range(3):
        n = tl.where(stream == 0, n0, tl.where(stream == 1, n1, n2))
        base = tl.where(stream == 0, 0, tl.where(stream == 1, n0, n0 + n1))
        x = tl.where(stream == 0, A, tl.where(stream == 1, B, C))
        out = tl.where(stream == 0, DA, tl.where(stream == 1, DB, DC))
        freq = tl.where(stream == 0, FA, tl.where(stream == 1, FB, FC))
        w_q = tl.load(tl.where(stream == 0, QA, tl.where(stream == 1, QB, QC)) + d).to(tl.float32)
        w_k = tl.load(tl.where(stream == 0, KA, tl.where(stream == 1, KB, KC)) + d).to(tl.float32)
        acc_q = tl.zeros((BLOCK, 128), tl.float32)
        acc_k = tl.zeros((BLOCK, 128), tl.float32)
        for block in range(pid, n * groups, CTAS):
            row = block // groups
            head = (block % groups) * BLOCK + tl.arange(0, BLOCK)
            mapped = tl.load(REVERSE + base + row)
            live = mapped >= 0
            dst = tl.where(live, mapped, 0)
            fr = tl.load(freq + row * 128 + d)
            c, s = tl.split(tl.reshape(fr, (64, 2)))
            cos = c[None, :]
            sin = s[None, :]
            src = (row * (3 * HEADS) + head)[:, None] * 128 + col
            raw_q = tl.load(x + src).to(tl.float32)
            raw_k = tl.load(x + src + HEADS * 128).to(tl.float32)
            pos = dst * HEADS + head
            slot = pos[:, None] * 128 + col
            gq = tl.load(GQ + slot)
            gk = tl.load(GK + slot)
            gv = tl.load(GV + slot)
            # Identical source rows have identical saved RMS statistics.
            rs_q = tl.load(STATS + pos)
            rs_k = tl.load(STATS + total * HEADS + pos)
            later = tl.load(NEXT + dst, live, -1)
            while later >= 0:
                extra = (later * HEADS + head)[:, None] * 128 + col
{% for side in ("q", "k", "v") %}
                other_{{side}} = tl.load(G{{side|upper}} + extra)
                g{{side}} = (g{{side}}.to(tl.float32) + other_{{side}}.to(tl.float32)).to(tl.bfloat16)
{% endfor %}
                later = tl.load(NEXT + later)
            tl.store(out + src + 2 * HEADS * 128, tl.where(live, gv, 0.0).to(tl.bfloat16))
{% for side in ("q", "k") %}
            re_{{side}}, im_{{side}} = tl.split(tl.reshape(g{{side}}.to(tl.float32), (BLOCK, 64, 2)))
            a_{{side}} = im_{{side}} * sin + re_{{side}} * cos
            b_{{side}} = im_{{side}} * cos + (-re_{{side}}) * sin
            # Reverse the BF16 cast between normalization and RoPE.
            rot_{{side}} = tl.reshape(tl.join(a_{{side}}, b_{{side}}), (BLOCK, 128)).to(tl.bfloat16).to(tl.float32)
            norm_{{side}} = raw_{{side}} * rs_{{side}}[:, None]
            weighted_{{side}} = rot_{{side}} * w_{{side}}[None, :]
            # Mirror the shared FP32 cast and the VJP of rsqrt(mean(z**2)+eps).
            dr_{{side}} = tl.sum(weighted_{{side}} * raw_{{side}}, 1)
            cube_{{side}} = rs_{{side}} * rs_{{side}} * rs_{{side}}
            ds_{{side}} = (dr_{{side}} * -0.5) * cube_{{side}} * (1.0 / 128.0)
            dx_{{side}} = weighted_{{side}} * rs_{{side}}[:, None] + ds_{{side}}[:, None] * (raw_{{side}} * 2.0)
            off_{{side}} = src + {{loop.index0}} * HEADS * 128
            tl.store(out + off_{{side}}, tl.where(live, dx_{{side}}, 0.0).to(tl.bfloat16))
            acc_{{side}} += tl.where(live, rot_{{side}} * norm_{{side}}, 0.0)
{% endfor %}
        planes = stream + 3 * tl.arange(0, 2)[:, None]
        values = tl.trans(tl.join(tl.sum(acc_q, 0), tl.sum(acc_k, 0)), 1, 0)
        xmask = (planes < 6) & (col < 128)
        {{store_output(("planes", "pid", "col"), "values", "xmask", indent_width=8, val_shape=("2", "128"))}}
"""


_GAMMA = """
{{def_kernel("PART", "DQB", "DQC", "DKA", "DKB", "DKC")}}
    stream = tl.program_id(0)
    col = tl.program_id(1) * 16 + tl.arange(0, 16)
    r = tl.arange(0, ROWS)
    ix = (stream * CTAS + r[:, None]) * 128 + col[None, :]
    q = tl.sum(tl.load(PART + ix, r[:, None] < CTAS, 0), 0)
    k = tl.sum(tl.load(PART + 3 * CTAS * 128 + ix, r[:, None] < CTAS, 0), 0)
    kp = tl.where(stream == 0, DKA, tl.where(stream == 1, DKB, DKC))
    tl.store(kp + col, k)
    xmask = col < 128
    if stream == 0:
        {{store_output(("col",), "q", "xmask", indent_width=8, val_shape=("16",))}}
    else:
        qp = tl.where(stream == 1, DQB, DQC)
        tl.store(qp + col, q)
"""


@functools.cache
def _template(kind):
    grid, source = {
        "forward": (_forward_grid, _FORWARD),
        "link": (_link_grid, _LINK),
        "projection": (_projection_grid, _PROJECTION),
        "gamma": (_gamma_grid, _GAMMA),
    }[kind]
    return TritonTemplate(
        name=f"multi_stream_qkv_{kind}",
        grid=grid,
        source=source,
        always_freeze_layout=True,
    )


def _emit(kind, inputs, side, layout, sizes, warps, **meta):
    choices = []
    error = _template(kind).maybe_append_choice(
        choices=choices,
        input_nodes=[*inputs, *side],
        mutated_inputs=side,
        layout=layout,
        call_sizes=sizes,
        num_stages=1,
        num_warps=warps,
        triton_meta={"enable_fp_fusion": False},
        **meta,
    )
    if error:
        raise error
    (choice,) = choices
    return choice.output_node()


def _prepare(args):
    # Producers can have flexible layouts even after the FX match. The
    # templates address packed tensors, including non-contiguous tangents.
    args = [ExternKernel.require_contiguous(x) for x in args]
    for x in args:
        x.realize()
    total = sum(int(x.get_size()[0]) for x in args[:3])
    width = int(args[0].get_size()[1])
    if (
        width <= 0
        or width % (3 * 128 * _BLOCK)
        or total != int(args[12].get_size()[0])
        or total * width >= 2**31
    ):
        raise ValueError("Unsupported multi-stream QKV tile or index domain")
    return args, args[0].get_device(), total, width // (3 * 128)


def _metadata_only(x):
    if not isinstance(x, torch.Tensor):
        return False
    if x.is_meta or is_fake(x):
        return True
    raise RuntimeError(
        "multi_stream_qkv requires Inductor lowering or fake propagation"
    )


def forward(*args):
    """Lower three X, three Q scales, three K scales, three tables and order."""
    if _metadata_only(args[0]):
        # Fake propagation through the joint graph, before IR lowering.
        total = args[12].shape[0]
        heads = args[0].shape[1] // (3 * 128)
        return (
            *(args[0].new_empty((total, heads, 128)) for _ in range(3)),
            args[0].new_empty((2, total, heads), dtype=torch.float32),
        )
    args, device, total, heads = _prepare(args)
    shape = [total, heads, 128]
    stride = [heads * 128, 128, 1]
    side = [
        empty_strided(shape, stride, dtype=torch.bfloat16, device=device),
        empty_strided(shape, stride, dtype=torch.bfloat16, device=device),
        empty_strided([2, total, heads], None, dtype=torch.float32, device=device),
    ]
    q = _emit(
        "forward",
        args,
        side,
        FixedLayout(device, torch.bfloat16, shape, stride),
        [total, heads],
        8,
        BLOCK=_BLOCK,
        HEADS=heads,
    )
    return (q, *side)


def backward(*args):
    """Lower the forward inputs, saved inverse RMS, and dQ, dK, dV."""
    if _metadata_only(args[0]):
        return tuple(torch.empty_like(x) for x in args[:9])
    args, device, total, heads = _prepare(args)
    reverse = full([total], -1, dtype=torch.int32, device=device)
    reverse.realize()
    nxt = _emit(
        "link",
        [args[12]],
        [reverse],
        FixedLayout(device, torch.int32, [total], [1]),
        [total],
        4,
    )
    nxt.realize()
    ctas = 4 * torch.cuda.get_device_properties(device).multi_processor_count
    dx = [
        empty_strided(x.get_size(), None, dtype=torch.bfloat16, device=device)
        for x in args[:3]
    ]
    partial = _emit(
        "projection",
        [*args[:12], reverse, nxt, *args[13:]],
        dx,
        FixedLayout(device, torch.float32, [6, ctas, 128], [ctas * 128, 128, 1]),
        [ctas],
        8,
        BLOCK=_BLOCK,
        HEADS=heads,
        CTAS=ctas,
    )
    partial.realize()
    dw = [
        empty_strided([128], None, dtype=torch.bfloat16, device=device)
        for _ in range(5)
    ]
    first = _emit(
        "gamma",
        [partial],
        dw,
        FixedLayout(device, torch.bfloat16, [128], [1]),
        [ctas],
        4,
        CTAS=ctas,
        ROWS=1 << (ctas - 1).bit_length(),
    )
    return (*dx, first, *dw)


forward._inductor_lowering_function = True  # type: ignore[attr-defined]
backward._inductor_lowering_function = True  # type: ignore[attr-defined]
