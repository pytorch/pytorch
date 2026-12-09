"""Second stage of a mix-order reduction.

A mix-order reduction kernel leaves one row of fp32 partials per split for each
reduced output in a workspace laid out as [num_outputs, nsplit, rnumel]. The
outputs are the column reductions of those partials. Reducing them here takes
one launch for up to four outputs and casts on the store, instead of one ATen
reduction plus one cast per output.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton
import triton.language as tl


if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch


_MAX_OUTPUTS = 4
_XBLOCK = 8


@triton.jit(do_not_specialize=["nsplit", "rows_per_program"])
def _mix_order_finish_kernel(
    ws_ptr,
    out_ptr0,
    out_ptr1,
    out_ptr2,
    out_ptr3,
    off0,
    off1,
    off2,
    off3,
    nsplit,
    rnumel,
    rows_per_program,
    NUM_OUTPUTS: tl.constexpr,
    IS_PROD: tl.constexpr,
    XBLOCK: tl.constexpr,
    RBLOCK: tl.constexpr,
):
    xindex = tl.program_id(0).to(tl.int64) * XBLOCK + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < rnumel
    # Grid axis 1 splits the rows; each chunk's result is a row of the output.
    rstart = tl.program_id(1) * rows_per_program
    rend = tl.minimum(rstart + rows_per_program, nsplit)
    out_offset = tl.program_id(1).to(tl.int64) * rnumel
    rbase = tl.arange(0, RBLOCK)[:, None]
    init = 1.0 if IS_PROD else 0.0
    acc0 = tl.full([RBLOCK, XBLOCK], init, tl.float32)
    acc1 = tl.full([RBLOCK, XBLOCK], init, tl.float32)
    acc2 = tl.full([RBLOCK, XBLOCK], init, tl.float32)
    acc3 = tl.full([RBLOCK, XBLOCK], init, tl.float32)
    # Load all outputs' partials in the same row loop so their loads overlap.
    for roffset in range(rstart, rend, RBLOCK):
        rindex = roffset + rbase
        mask = (rindex < rend) & xmask
        index = rindex.to(tl.int64) * rnumel + xindex
        v0 = tl.load(ws_ptr + off0 + index, mask, other=init)
        acc0 = acc0 * v0 if IS_PROD else acc0 + v0
        if NUM_OUTPUTS > 1:
            v1 = tl.load(ws_ptr + off1 + index, mask, other=init)
            acc1 = acc1 * v1 if IS_PROD else acc1 + v1
        if NUM_OUTPUTS > 2:
            v2 = tl.load(ws_ptr + off2 + index, mask, other=init)
            acc2 = acc2 * v2 if IS_PROD else acc2 + v2
        if NUM_OUTPUTS > 3:
            v3 = tl.load(ws_ptr + off3 + index, mask, other=init)
            acc3 = acc3 * v3 if IS_PROD else acc3 + v3
    if IS_PROD:
        tl.store(
            out_ptr0 + out_offset + xindex, tl.reduce(acc0, 0, _mul)[None, :], xmask
        )
        if NUM_OUTPUTS > 1:
            tl.store(
                out_ptr1 + out_offset + xindex, tl.reduce(acc1, 0, _mul)[None, :], xmask
            )
        if NUM_OUTPUTS > 2:
            tl.store(
                out_ptr2 + out_offset + xindex, tl.reduce(acc2, 0, _mul)[None, :], xmask
            )
        if NUM_OUTPUTS > 3:
            tl.store(
                out_ptr3 + out_offset + xindex, tl.reduce(acc3, 0, _mul)[None, :], xmask
            )
    else:
        tl.store(out_ptr0 + out_offset + xindex, tl.sum(acc0, 0)[None, :], xmask)
        if NUM_OUTPUTS > 1:
            tl.store(out_ptr1 + out_offset + xindex, tl.sum(acc1, 0)[None, :], xmask)
        if NUM_OUTPUTS > 2:
            tl.store(out_ptr2 + out_offset + xindex, tl.sum(acc2, 0)[None, :], xmask)
        if NUM_OUTPUTS > 3:
            tl.store(out_ptr3 + out_offset + xindex, tl.sum(acc3, 0)[None, :], xmask)


@triton.jit
def _mul(a, b):
    return a * b


def mix_order_finish(
    ws: torch.Tensor,
    outputs: Sequence[tuple[int, torch.Tensor]],
    nsplit: int,
    rnumel: int,
    reduction_type: str,
) -> None:
    """Reduce mix-order partials into ``outputs``.

    ``outputs`` holds ``(partial_index, out)`` pairs: partial ``i`` occupies
    ``ws[i * nsplit * rnumel : (i + 1) * nsplit * rnumel]`` as an
    ``[nsplit, rnumel]`` fp32 matrix, and ``out`` is a contiguous tensor of
    ``rnumel`` elements that receives its column reduction in ``out.dtype``.
    """
    if reduction_type not in ("sum", "prod"):
        raise AssertionError(f"unsupported mix-order reduction {reduction_type}")
    if rnumel == 0:
        return
    import torch

    xprograms = triton.cdiv(rnumel, _XBLOCK)
    num_sms = torch.cuda.get_device_properties(ws.device).multi_processor_count
    # Few columns and many splits leave most SMs idle: reduce row chunks into
    # an fp32 scratch first, then finish from those chunk rows.
    chunks = 1
    if xprograms < num_sms and nsplit > 2048:
        chunks = min(triton.cdiv(2 * num_sms, xprograms), triton.cdiv(nsplit, 512))
    for start in range(0, len(outputs), _MAX_OUTPUTS):
        group = list(outputs[start : start + _MAX_OUTPUTS])
        outs = [out for _, out in group]
        if chunks == 1:
            _launch(ws, group, outs, nsplit, rnumel, 1, reduction_type, num_sms)
            continue
        scratch = torch.empty(
            len(group) * chunks * rnumel, dtype=torch.float32, device=ws.device
        )
        scratch_outs = list(scratch.view(len(group), chunks * rnumel).unbind())
        _launch(
            ws, group, scratch_outs, nsplit, rnumel, chunks, reduction_type, num_sms
        )
        scratch_group = list(enumerate(outs))
        _launch(
            scratch, scratch_group, outs, chunks, rnumel, 1, reduction_type, num_sms
        )


def _launch(ws, chunk, outs, nsplit, rnumel, chunks, reduction_type, num_sms):
    rows_per_program = triton.cdiv(nsplit, chunks)
    # With a wave of column programs, a smaller row block keeps registers low
    # enough for several blocks per SM; with few columns, cover the rows in
    # fewer, wider iterations.
    xprograms = triton.cdiv(rnumel, _XBLOCK)
    max_rblock = 256 if xprograms >= num_sms else 1024
    rblock = min(triton.next_power_of_2(max(rows_per_program, 1)), max_rblock)
    stride = nsplit * rnumel
    offs = [idx * stride for idx, _ in chunk]
    outs = list(outs) + [outs[0]] * (_MAX_OUTPUTS - len(outs))
    offs += [0] * (_MAX_OUTPUTS - len(offs))
    _mix_order_finish_kernel[(xprograms, chunks)](
        ws,
        *outs,
        *offs,
        nsplit,
        rnumel,
        rows_per_program,
        NUM_OUTPUTS=len(chunk),
        IS_PROD=reduction_type == "prod",
        XBLOCK=_XBLOCK,
        RBLOCK=rblock,
        num_warps=8,
    )
