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


def use_tma_load_for_template_epilogue() -> bool:
    """config.triton.enable_tma_load_for_template_epilogue if set, otherwise
    whether Meta Triton autoWS is enabled, which schedules TMA-loaded epilogue
    inputs with the accumulator. Without that scheduling, TMA epilogue loads
    slow fused epilogues down."""
    from . import config

    if config.triton.enable_tma_load_for_template_epilogue is not None:
        return config.triton.enable_tma_load_for_template_epilogue
    return meta_ws_enabled()


@functools.cache
def has_two_ctas() -> bool:
    try:
        import triton.language as tl
    except ImportError:
        return False
    return "two_ctas" in inspect.signature(tl.dot).parameters
