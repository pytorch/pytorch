"""Utils for Meta Triton autoWS."""

from __future__ import annotations

import dataclasses
import functools
import inspect
import logging


log = logging.getLogger(__name__)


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
        found = any(f.name == name for f in dataclasses.fields(loop))
    else:
        try:
            found = name in inspect.signature(loop).parameters
        except (TypeError, ValueError):
            found = False
    if not found and has_meta_ws():
        # Inductor still guards this option; flag it so the guard (or the
        # option's use) can be cleaned up if autoWS dropped or renamed it.
        log.warning("Meta Triton autoWS loops do not accept %r; not using it", name)
    return found


def has_smem_operand_ring_first() -> bool:
    """Whether Meta Triton autoWS loops accept ``smem_operand_ring_first``
    (grow the MMA operand ring before the epilogue staging ring)."""
    return _has_autows_loop_option("smem_operand_ring_first")


def has_tile_prefetch_depth() -> bool:
    """Whether Meta Triton autoWS loops accept ``tile_prefetch_depth`` (how many
    tile ids a dynamic persistent loop's owner partition publishes ahead)."""
    return _has_autows_loop_option("tile_prefetch_depth")


@functools.cache
def has_cluster_barriers_init_at_entry() -> bool:
    """Whether Triton initializes the cross-CTA barriers of 2-CTA and clustered
    CLC loops in the kernel entry block (facebookexperimental/triton#5876).
    Without it, a 2-CTA CLC kernel whose loop follows an early return (e.g. a
    dynamic M) initializes them after the cluster rendezvous and can deadlock."""
    try:
        from triton.language import clc
    except ImportError:
        return False
    return getattr(clc, "CLUSTER_BARRIERS_INIT_AT_ENTRY", False) is True
