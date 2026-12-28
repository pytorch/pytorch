"""Compact reverse index and segmented reduction for wide index_select gradients."""

import functools
import math

import torch
from torch._inductor.ir import ExternKernel, FixedLayout
from torch._inductor.lowering import empty_strided, full, view
from torch._inductor.select_algorithm import SymbolicGridFn, TritonTemplate
from torch._subclasses.fake_tensor import is_fake


# Complete groups can run concurrently even when the entire index points
# to one row. Their FP32 scratch is bounded by 1/64 of the BF16 gradient
# size for count >= 128. Use a single dummy slot for smaller test shapes.
_GROUP = 128
_PARTIAL_COLS = 512
_COLS = 1024


@SymbolicGridFn
def _index_grid(n, meta, *, cdiv):
    return (cdiv(n, 256), 1, 1)


@SymbolicGridFn
def _partial_grid(rows, width, meta, *, cdiv):
    return (rows * cdiv(width, _PARTIAL_COLS), 1, 1)


@SymbolicGridFn
def _row_grid(rows, width, meta, *, cdiv):
    return (rows * cdiv(width, _COLS), 1, 1)


# Count incoming gradients and assign each occurrence a distinct rank.
# Only this integer bookkeeping depends on the insertion order.
_COUNT = """
{{def_kernel("INDEX", "COUNTS")}}
    total = {{size("INDEX", 0)}}
    dest = tl.program_id(0) * 256 + tl.arange(0, 256)
    valid = dest < total
    src = tl.load(INDEX + dest, valid, 0)
    ok = valid & (src >= 0) & (src < ROWS)
    tl.device_assert((~valid) | ok, "index_select source index out of bounds")
    row = tl.where(ok, src, 0).to(tl.int32)
    ones = tl.full((256,), 1, tl.int32)
    rank = tl.atomic_add(COUNTS + row, ones, mask=ok, sem="relaxed")
    {{store_output(("dest",), "rank", "valid", val_shape=("256",))}}
"""


# Reserve two disjoint intervals per row: one for all the occurrences,
# one for the complete groups. The order between CTAs does not matter.
# The sum of floor(degree / GROUP) cannot exceed floor(count / GROUP).
_OFFSETS = """
{{def_kernel("COUNTS", "CURSOR", "FIRST")}}
    rows = {{size("COUNTS", 0)}}
    row = tl.program_id(0) * 256 + tl.arange(0, 256)
    valid = row < rows
    n = tl.load(COUNTS + row, valid, 0)
    groups = n // GROUP
    base = tl.atomic_add(CURSOR, tl.sum(n, 0), sem="relaxed")
    task_base = tl.atomic_add(CURSOR + 1, tl.sum(groups, 0), sem="relaxed")
    start = base + tl.cumsum(n, 0) - n
    first = task_base + tl.cumsum(groups, 0) - groups
    tl.store(FIRST + row, first, valid)
    {{store_output(("row",), "start", "valid", val_shape=("256",))}}
"""


# Compact the reverse map. One thread per complete group records where
# to read that group's consecutive positions in the map.
_PACK = """
{{def_kernel("INDEX", "RANK", "COUNTS", "START", "FIRST", "TASKS")}}
    total = {{size("INDEX", 0)}}
    rows = {{size("COUNTS", 0)}}
    dest = tl.program_id(0) * 256 + tl.arange(0, 256)
    src = tl.load(INDEX + dest, dest < total, 0)
    valid = (dest < total) & (src >= 0) & (src < rows)
    row = tl.where(valid, src, 0).to(tl.int32)
    rank = tl.load(RANK + dest, valid, 0)
    n = tl.load(COUNTS + row)
    pos = tl.load(START + row) + rank
    leader = valid & (rank % GROUP == 0) & (rank + GROUP <= n)
    task = tl.load(FIRST + row, leader, 0) + rank // GROUP
    tl.store(TASKS + task, pos, leader)
    {{store_output(("pos",), "dest", "valid", val_shape=("256",))}}
"""


# CTAs for unused slots do no gradient loads or stores. Only the integer
# table is shared among gradients. Each gradient has its own FP32 partials.
_PARTIAL = """
{{def_kernel("CURSOR", "TASKS", "ORDER", "GRAD")}}
    pid = tl.program_id(0)
    task = pid // tl.cdiv(WIDTH, COLS)
    col = pid % tl.cdiv(WIDTH, COLS) * COLS + tl.arange(0, COLS)
    live = task < tl.load(CURSOR + 1)
    if live:
        # Keep the lanes on contiguous columns as we walk the group.
        start = tl.load(TASKS + task)
        value = tl.zeros((COLS,), tl.float32)
        for j in tl.range(0, GROUP, loop_unroll_factor=4):
            dest = tl.load(ORDER + start + j)
            value += tl.load(GRAD + dest * WIDTH + col, col < WIDTH, 0.0).to(tl.float32)
    else:
        value = tl.zeros((COLS,), tl.float32)
    offset = task * WIDTH + col
    mask = live & (col < WIDTH)
    {{store_output(("offset",), "value", "mask", val_shape=("COLS",))}}
"""


# Reduce the remaining positions and the already-reduced groups. The
# common singleton path needs only one gradient load. Missing rows write
# zeros. Cast once, after summing both parts, before any fused consumer.
_REDUCE = """
{{def_kernel("COUNTS", "START", "FIRST", "ORDER", "GRAD", "PARTIAL")}}
    pid = tl.program_id(0)
    row = pid // tl.cdiv(WIDTH, COLS)
    col = pid % tl.cdiv(WIDTH, COLS) * COLS + tl.arange(0, COLS)
    mask = col < WIDTH
    n = tl.load(COUNTS + row)
    start = tl.load(START + row)
    acc = tl.zeros((COLS,), tl.float32)
    groups = n // GROUP
    tail = n % GROUP
    for j in range(0, tail):
        dest = tl.load(ORDER + start + groups * GROUP + j)
        acc += tl.load(GRAD + dest * WIDTH + col, mask, 0.0).to(tl.float32)
    if groups > 0:
        first = tl.load(FIRST + row)
        for j in range(0, groups):
            acc += tl.load(PARTIAL + (first + j) * WIDTH + col, mask, 0.0)
    result = acc.to(tl.bfloat16)
    offset = row * WIDTH + col
    {{store_output(("offset",), "result", "mask", val_shape=("COLS",))}}
"""


@functools.cache
def _template(kind):
    grid, source = {
        "count": (_index_grid, _COUNT),
        "offsets": (_index_grid, _OFFSETS),
        "pack": (_index_grid, _PACK),
        "partial": (_partial_grid, _PARTIAL),
        "reduce": (_row_grid, _REDUCE),
    }[kind]
    return TritonTemplate(
        name=f"index_select_backward_{kind}",
        grid=grid,
        source=source,
        always_freeze_layout=True,
    )


def _emit(kind, inputs, length, sizes, dtype=torch.int32, mutated=(), **meta):
    choices = []
    layout = FixedLayout(inputs[0].get_device(), dtype, [length], [1])
    error = _template(kind).maybe_append_choice(
        choices=choices,
        input_nodes=[*inputs, *mutated],
        mutated_inputs=list(mutated),
        layout=layout,
        call_sizes=sizes,
        num_stages=1,
        num_warps=4,
        **meta,
    )
    if error:
        raise error
    (choice,) = choices
    return choice.output_node()


def _metadata(x):
    if not isinstance(x, torch.Tensor):
        return False
    if x.is_meta or is_fake(x):
        return True
    raise RuntimeError("index_select backward requires an Inductor lowering")


def _capacity(count):
    return max(1, count // _GROUP)


def reverse_index_meta(index, rows):
    count = index.numel()
    return tuple(
        index.new_empty((n,), dtype=torch.int32)
        for n in (rows, rows, rows, count, 2, _capacity(count))
    )


def reverse_index(index, rows):
    if _metadata(index):
        return reverse_index_meta(index, rows)
    device = index.get_device()
    index = ExternKernel.require_contiguous(index)
    index.realize()
    count = int(index.get_size()[0])
    counts = full([rows], 0, dtype=torch.int32, device=device)
    cursor = full([2], 0, dtype=torch.int32, device=device)
    counts.realize()
    cursor.realize()
    rank = _emit("count", [index], count, [count], mutated=[counts], ROWS=rows)
    rank.realize()
    first = empty_strided([rows], None, dtype=torch.int32, device=device)
    start = _emit(
        "offsets", [counts], rows, [rows], mutated=[cursor, first], GROUP=_GROUP
    )
    start.realize()
    tasks = empty_strided([_capacity(count)], None, dtype=torch.int32, device=device)
    order = _emit(
        "pack",
        [index, rank, counts, start, first],
        count,
        [count],
        mutated=[tasks],
        GROUP=_GROUP,
    )
    order.realize()
    return counts, start, first, order, cursor, tasks


def gather_reduce(counts, start, first, order, cursor, tasks, grad):
    if _metadata(grad):
        return grad.new_empty((counts.shape[0], *grad.shape[1:]))
    grad = ExternKernel.require_contiguous(grad)
    grad.realize()
    rows = int(counts.get_size()[0])
    cap = int(tasks.get_size()[0])
    shape = [rows, *grad.get_size()[1:]]
    width = int(math.prod(shape[1:]))
    partial = _emit(
        "partial",
        [cursor, tasks, order, grad],
        cap * width,
        [cap, width],
        dtype=torch.float32,
        WIDTH=width,
        COLS=_PARTIAL_COLS,
        GROUP=_GROUP,
    )
    partial.realize()
    flat = _emit(
        "reduce",
        [counts, start, first, order, grad, partial],
        rows * width,
        [rows, width],
        dtype=torch.bfloat16,
        WIDTH=width,
        COLS=_COLS,
        GROUP=_GROUP,
    )
    return view(flat, shape)


reverse_index._inductor_lowering_function = True  # type: ignore[attr-defined]
gather_reduce._inductor_lowering_function = True  # type: ignore[attr-defined]
