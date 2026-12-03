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
def _has_autows_loop_option(name: str) -> bool:
    try:
        import triton.language as tl
    except ImportError:
        return False
    loop = getattr(tl, "range", None)
    if loop is None:
        return False
    if dataclasses.is_dataclass(loop):
        return any(f.name == name for f in dataclasses.fields(loop))
    try:
        return name in inspect.signature(loop).parameters
    except (TypeError, ValueError):
        return False


def has_smem_operand_ring_first() -> bool:
    """Whether Meta Triton autoWS loops accept ``smem_operand_ring_first``
    (grow the MMA operand ring before the epilogue staging ring)."""
    return _has_autows_loop_option("smem_operand_ring_first")


def has_tile_prefetch_depth() -> bool:
    """Whether Meta Triton autoWS loops accept ``tile_prefetch_depth`` (how many
    tile ids a dynamic persistent loop's owner partition publishes ahead)."""
    return _has_autows_loop_option("tile_prefetch_depth")


@functools.cache
def has_clc_tile_scheduler() -> bool:
    """Whether Triton provides the CLC tile scheduler (``tl.clc_tile_scheduler``)."""
    try:
        import triton.language as tl
    except ImportError:
        return False
    return hasattr(tl, "clc_tile_scheduler")
