import functools

import triton
import triton.language as tl

import torch
from torch._native.instrumentation import instrumented_triton_cache
from torch._native.triton import rounding
from torch._native.triton.ptx_cvt import (
    cvt_inline_asm,
    overflow,
    plan,
    saturation,
    Step,
    UNSIGNED,
)

from ...triton import ConstTensorWrapper


_BLOCK = 1024
_NUM_WARPS = 4

# Stored through uint8 views: Triton has no float8_e8m0fnu or float8_e5m3fnu type.
_TL_DTYPES = {
    torch.float64: tl.float64,
    torch.float32: tl.float32,
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float8_e4m3fn: tl.float8e4nv,
    torch.float8_e5m2: tl.float8e5,
    torch.float8_e8m0fnu: tl.uint8,
    torch.float8_e5m3fnu: tl.uint8,
}


def _constexpr(step: Step) -> tuple:
    dtype = _TL_DTYPES[step.dtype]
    if step.adjusted:
        return ("round_toward", dtype, step.rounding, saturation(step.dtype))
    asm, constraints = cvt_inline_asm(step)
    return ("cvt", dtype, step.rounding, asm, constraints, step.cvt.pack)


@functools.cache
def _constexprs(src: torch.dtype, dst: torch.dtype, mode: str, ccs: tuple):
    """The kernel's WIDEN, STEPS and OVERFLOW."""
    steps = plan(src, dst, mode, ccs)
    if steps is None:
        raise AssertionError(f"no plan for {src} -> {dst} {mode} on {ccs}")
    # From float16 or bfloat16, the steps can start from float32 values.
    widen = steps[0].src != src
    return widen, tuple(map(_constexpr, steps)), overflow(steps[-1]) or ()


def _log_key(x, out, n, **kwargs) -> str:
    return f"to_dtype_rounded {x.dtype} -> {kwargs['DST']} {kwargs['MODE']} n={n}"


@instrumented_triton_cache("aten::_to_dtype_rounded.out", key_fn=_log_key)
def _to_dtype_rounded_kernel(
    x_ptr,
    out_ptr,
    n,
    DST: tl.constexpr,
    MODE: tl.constexpr,
    WIDEN: tl.constexpr,
    STEPS: tl.constexpr,
    ABS: tl.constexpr,
    OVERFLOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    if WIDEN:
        x = x.to(tl.float32)
    if ABS:
        x = tl.abs(x)
    y = x
    for i in tl.static_range(len(STEPS)):
        if STEPS[i][0] == "cvt":
            # inline_asm_elementwise doesn't unwrap a constexpr dtype.
            y = tl.inline_asm_elementwise(
                STEPS[i][3],
                STEPS[i][4],
                [y],
                dtype=STEPS[i][1].value,
                is_pure=True,
                pack=STEPS[i][5],
            )
        else:
            y = rounding.round_toward(y, STEPS[i][1], STEPS[i][2], STEPS[i][3])
    if len(OVERFLOW) > 0:
        y = rounding.round_overflow(x, y, MODE, OVERFLOW[0], OVERFLOW[1], OVERFLOW[2])
    tl.store(out_ptr + offsets, y, mask=mask)


def to_dtype_rounded(x: torch.Tensor, out: torch.Tensor, mode: str, ccs: tuple):
    """Converts x into out of the same shape, for which plan(x.dtype, out.dtype,
    mode, ccs) has steps, in memory order: both dense, with the same strides
    where they matter (sizes above 1)."""
    widen, steps, overflow_constants = _constexprs(x.dtype, out.dtype, mode, ccs)
    n = x.numel()
    _to_dtype_rounded_kernel[(triton.cdiv(n, _BLOCK),)](
        ConstTensorWrapper(x),
        out.view(torch.uint8) if _TL_DTYPES[out.dtype] == tl.uint8 else out,
        n,
        # For the log: out is a uint8 view for dtypes that Triton lacks.
        DST=str(out.dtype),
        MODE=mode,
        WIDEN=widen,
        STEPS=steps,
        ABS=out.dtype in UNSIGNED,
        OVERFLOW=overflow_constants,
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
    )
