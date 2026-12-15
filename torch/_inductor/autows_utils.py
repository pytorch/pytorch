"""Utils for Meta Triton autoWS."""

from __future__ import annotations

import functools
import inspect


@functools.cache
def has_meta_ws() -> bool:
    """Whether Meta Triton autoWS is available."""
    try:
        from triton import knobs
    except ImportError:
        return False
    return hasattr(getattr(knobs, "nvidia", None), "use_meta_ws")


def meta_ws_enabled() -> bool:
    """Whether Meta Triton autoWS is available and enabled via its knob."""
    if not has_meta_ws():
        return False
    from triton import knobs

    return bool(knobs.nvidia.use_meta_ws)


@functools.cache
def has_two_ctas() -> bool:
    try:
        import triton.language as tl
    except ImportError:
        return False
    return "two_ctas" in inspect.signature(tl.dot).parameters


@functools.cache
def has_autows_ses() -> bool:
    """Whether Meta Triton makes separate_epilogue_store (SES) safe and not
    slower by default: a register value feeding several partitions falls back
    to non-WS instead of computing a wrong result, and under a CLC tile loop the
    SES epilogue no longer spills (triton.language.clc.AUTOWS_SES_REVISION >= 1).
    """
    try:
        from triton.language import clc
    except ImportError:
        return False
    return getattr(clc, "AUTOWS_SES_REVISION", 0) >= 1
