"""Order template choices for epilogue-fusion benchmarking (opt-in, ``config.template_fusion_heuristic``).

Today Inductor benchmarks the epilogue fused into the top
``max_template_fusion_benchmarked_choices`` choices by raw (unfused) template time. The fastest raw config is
often not the fastest once the epilogue is fused. Some knobs make the fused kernel slow relative to its raw
GEMM, so this module ranks choices by ``raw_ms * penalty(knobs)``. It always keeps the raw-top choice first
(today's pick), so benchmarking the returned top-k is never worse than today.

The rules are simple and were measured offline on Blackwell autoWS / persistent TMA templates:
  - x1.30 for each of: DATA_PARTITION_FACTOR > 1, num_warps == 4, BLOCK_M == 256, EPILOGUE_SUBTILE >= 8,
    and a pointer (non-TMA) output store when the choice exposes it;
  - x0.95 for each of: BLOCK_M == 64, num_stages == 1.
"""

from __future__ import annotations

import ast
import re
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


FUSION_TAX = 1.30
CHEAP_TO_FUSE = 0.95

_KNOB_RE = re.compile(r"(\w+)=([^,]+)")


def parse_choice_knobs(description: str) -> dict[str, Any]:
    """Template kwargs from a TritonTemplateCaller description ("BLOCK_M=128, num_stages=3, ...")."""
    knobs: dict[str, Any] = {}
    for key, raw in _KNOB_RE.findall(description or ""):
        raw = raw.strip()
        try:
            knobs[key] = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            knobs[key] = raw
    return knobs


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def fusion_penalty(knobs: dict[str, Any]) -> float:
    """Multiplicative fused/raw time penalty for one config (1.0 = the epilogue fuses for free)."""
    penalty = 1.0
    block_m = _as_int(knobs.get("BLOCK_M"), 0)
    if _as_int(knobs.get("DATA_PARTITION_FACTOR"), 1) > 1:
        penalty *= FUSION_TAX
    if _as_int(knobs.get("num_warps"), 0) == 4:
        penalty *= FUSION_TAX
    if block_m == 256:
        penalty *= FUSION_TAX
    if _as_int(knobs.get("EPILOGUE_SUBTILE"), 1) >= 8:
        penalty *= FUSION_TAX
    for store_knob in ("USE_TMA_STORE", "TMA_STORE", "OUT_TMA"):
        if store_knob in knobs and not knobs[store_knob]:
            penalty *= FUSION_TAX
            break
    if block_m == 64:
        penalty *= CHEAP_TO_FUSE
    if _as_int(knobs.get("num_stages"), 0) == 1:
        penalty *= CHEAP_TO_FUSE
    return penalty


def choice_penalty(choice: Any) -> float:
    return fusion_penalty(parse_choice_knobs(getattr(choice, "description", "")))


def order_choices_for_fusion(
    choice_timings: Iterable[tuple[Any, float]],
    is_fusible: Callable[[Any], bool],
    penalty_fn: Callable[[Any], float] = choice_penalty,
) -> list[tuple[Any, float]]:
    """Fusible choices first: the raw-fastest one, then the rest by raw_ms * penalty. Non-fusible choices
    follow in their original order (callers skip them anyway)."""
    items = list(choice_timings)
    fusible = [(c, t) for c, t in items if is_fusible(c)]
    rest = [(c, t) for c, t in items if not is_fusible(c)]
    if not fusible:
        return items
    raw_top = min(fusible, key=lambda ct: ct[1])
    others = [ct for ct in fusible if ct[0] is not raw_top[0]]
    others.sort(key=lambda ct: ct[1] * penalty_fn(ct[0]))
    return [raw_top, *others, *rest]


def skip_fusion_by_gate(ms_template: float, ms_epilogue: float, gate: float) -> bool:
    """Optional gate: a fused kernel is never faster than its raw template, so when the best raw template
    alone is already >= ``gate`` x the unfused chain (template + epilogue), fusion can't pay off."""
    if gate <= 0:
        return False
    total = ms_template + ms_epilogue
    return total > 0 and ms_template >= gate * total
