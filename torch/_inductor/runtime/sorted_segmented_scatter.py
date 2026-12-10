# mypy: allow-untyped-defs
"""Runtime for the experimental sorted row-scatter rewrite."""

import torch
import triton
import triton.language as tl


@triton.jit
def _flush(out_ptr, key, cols, acc, WIDTH: tl.constexpr, shared):
    ptrs = out_ptr + key.to(tl.int64) * WIDTH + cols
    if shared:
        tl.atomic_add(ptrs, acc, sem="relaxed")
    else:
        tl.store(ptrs, acc)


@triton.jit
def _sorted_row_sum(
    sorted_keys,
    permutation,
    rows,
    out,
    n,
    row_stride,
    WIDTH: tl.constexpr,
    CHUNK: tl.constexpr,
    TILE: tl.constexpr,
):
    start = tl.program_id(0).to(tl.int64) * CHUNK
    end = tl.minimum(start + CHUNK, n)
    cols = tl.arange(0, WIDTH)
    tile_rows = tl.arange(0, TILE)
    key = tl.load(sorted_keys + start)
    prev = tl.load(sorted_keys + start - 1, mask=start > 0, other=-1)
    shared = (start > 0) & (prev == key)
    acc = tl.full((WIDTH,), 0.0, tl.float32)
    for first in range(start, end, TILE):
        last = tl.minimum(first + TILE, end) - 1
        if tl.load(sorted_keys + last) == key:
            offsets = first + tile_rows
            valid = offsets <= last
            pos = tl.load(permutation + offsets, valid, other=0).to(tl.int64)
            vals = tl.load(
                rows + pos[:, None] * row_stride + cols[None, :],
                valid[:, None],
                other=0.0,
            )
            acc += tl.sum(vals.to(tl.float32), 0)
        else:
            for i in range(first, last + 1):
                next_key = tl.load(sorted_keys + i)
                if next_key != key:
                    _flush(out, key, cols, acc, WIDTH, shared)
                    acc = tl.full((WIDTH,), 0.0, tl.float32)
                    key = next_key
                    shared = tl.full((), False, tl.int1)
                pos = tl.load(permutation + i).to(tl.int64)
                acc += tl.load(rows + pos * row_stride + cols).to(tl.float32)
    nxt = tl.load(sorted_keys + end, mask=end < n, other=-1)
    _flush(out, key, cols, acc, WIDTH, shared | ((end < n) & (nxt == key)))


@torch.library.custom_op(
    "inductor::_sorted_segment_sum", mutates_args=(), device_types="cuda"
)
def sorted_segment_sum(
    rows: torch.Tensor, index: torch.Tensor, num_rows: int, wrap_negative: bool
) -> torch.Tensor:
    width = rows.shape[1]
    out = rows.new_zeros((num_rows, width), dtype=torch.float32)
    if index.numel() == 0:
        return out
    if num_rows == 0:
        raise IndexError("cannot accumulate into an empty row table")
    low = -num_rows if wrap_negative else 0
    torch._assert_async(
        ((index >= low) & (index < num_rows)).all(), "row scatter index out of bounds"
    )
    if wrap_negative:
        index = torch.where(index < 0, index + num_rows, index)
    if rows.stride(1) != 1:
        rows = rows.contiguous()
    keys = index.to(torch.int32) if num_rows < 2**31 else index.to(torch.int64)
    sorted_keys, permutation = torch.sort(keys)
    chunk = 128
    _sorted_row_sum[(triton.cdiv(index.numel(), chunk),)](
        sorted_keys,
        permutation,
        rows,
        out,
        index.numel(),
        rows.stride(0),
        WIDTH=width,
        CHUNK=chunk,
        TILE=32,
        num_warps=1,
    )
    return out


@sorted_segment_sum.register_fake
def _(
    rows: torch.Tensor, index: torch.Tensor, num_rows: int, wrap_negative: bool
) -> torch.Tensor:
    return rows.new_empty((num_rows, rows.shape[1]), dtype=torch.float32)
