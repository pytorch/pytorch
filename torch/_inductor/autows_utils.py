"""Utils for Meta Triton autoWS."""

from __future__ import annotations

import dataclasses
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
def has_smem_operand_ring_first() -> bool:
    """Whether Meta Triton autoWS loops accept ``smem_operand_ring_first``
    (grow the MMA operand ring before the epilogue staging ring)."""
    try:
        import triton.language as tl
    except ImportError:
        return False
    loop = getattr(tl, "range", None)
    if dataclasses.is_dataclass(loop):
        return any(
            f.name == "smem_operand_ring_first" for f in dataclasses.fields(loop)
        )
    try:
        return "smem_operand_ring_first" in inspect.signature(loop).parameters
    except (TypeError, ValueError):
        return False


@functools.cache
def has_clc_tile_scheduler() -> bool:
    """Whether Triton provides the CLC tile scheduler (``tl.clc_tile_scheduler``)."""
    try:
        import triton.language as tl
    except ImportError:
        return False
    return hasattr(tl, "clc_tile_scheduler")
