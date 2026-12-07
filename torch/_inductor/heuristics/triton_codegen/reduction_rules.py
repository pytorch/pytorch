"""R0_BLOCK group rule for Triton reduction kernels.

For a looped reduction, ``group_r0`` picks the R0_BLOCK group from the kernel's
row count and row length only. Under strict reduction ordering R0_BLOCK fixes
the summation order, so a kernel tuned inside one group keeps its bits.
XBLOCK and num_warps are left to the first-call race and to incremental
autotuning: ``group_starts`` gives a few configs inside the group to race
against Inductor's own candidates.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any


_STANDARD_CONSTEXPRS = ("XBLOCK", "R0_BLOCK", "RBLOCK", "xnumel", "r0_numel", "rnumel")
# Compute capabilities the rule was measured on: H100, B200/GB200 (CUDA cc);
# MI300X, MI350X (ROCm gcnArchName).
_VALIDATED_CC = (90, 100, "gfx942", "gfx950")

# One split on the row count; no per-GPU constants.
_GROUP_X_SPLIT = 2**15
_GROUP_R0_FEW_ROWS = 4096
_GROUP_R0_MANY_ROWS = 32
# In-group starts: a tile of this many elements at this many elements per lane,
# plus the same tile at each of the extra warp counts.
_GROUP_START_TILE = 2048
_GROUP_START_ELEMS_PER_LANE = 16
_GROUP_START_EXTRA_WARPS = (1, 16)


@dataclasses.dataclass(frozen=True)
class RankedConfig:
    XBLOCK: int
    R0_BLOCK: int | None  # None for persistent reductions
    num_warps: int


def _np2(n: int) -> int:
    # Caller guarantees n >= 1 (size hints are positive).
    return 1 << max(0, int(n - 1).bit_length())


def supported(
    size_hints: dict[str, int] | None, signature: dict[str, Any], cc: int | str
) -> bool:
    """Single-reduction-dim kernels without extra constexpr parameters, on a
    GPU the rule was measured on. Combo kernels with per-subkernel blocks have
    no size hints."""
    if size_hints is None or cc not in _VALIDATED_CC:
        return False
    if (
        "y" in size_hints
        or "r1_" in size_hints
        or "x" not in size_hints
        or "r0_" not in size_hints
        or size_hints["x"] <= 0
        or size_hints["r0_"] <= 0
    ):
        return False
    return not any(
        str(t) == "constexpr" and a not in _STANDARD_CONSTEXPRS
        for a, t in signature.items()
    )


def group_r0(xnumel: int, rnumel: int) -> int:
    """R0_BLOCK of the group a looped reduction should be tuned in."""
    r0 = _GROUP_R0_FEW_ROWS if xnumel <= _GROUP_X_SPLIT else _GROUP_R0_MANY_ROWS
    return min(r0, _np2(rnumel))


def group_starts(
    xnumel: int,
    rnumel: int,
    persistent: bool,
    warp_size: int = 32,
    extra_warps: tuple[int, ...] = _GROUP_START_EXTRA_WARPS,
) -> list[RankedConfig]:
    """Configs inside the group to race at the first call: a fixed-size tile at
    a few warp counts, each clamped to the legal range for that tile."""
    r0 = None if persistent else group_r0(xnumel, rnumel)
    rblock = r0 or _np2(rnumel)
    xb = max(1, min(_GROUP_START_TILE // rblock, 1024, _np2(xnumel)))
    block = xb * rblock
    lo = max(1, math.ceil(block / (warp_size * 256)))
    hi = max(1, max(block, warp_size) // warp_size)
    out: list[RankedConfig] = []
    base = block // (warp_size * _GROUP_START_ELEMS_PER_LANE)
    for w in (base, *extra_warps):
        cfg = RankedConfig(xb, r0, 1 << round(math.log2(min(max(w, lo), hi, 32))))
        if cfg not in out:
            out.append(cfg)
    return out
