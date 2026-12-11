"""Order template choices for epilogue-fusion benchmarking (opt-in, ``config.template_fusion_heuristic``).

Today Inductor benchmarks the epilogue fused into the top
``max_template_fusion_benchmarked_choices`` choices by raw (unfused) template time. The fastest raw config is
often not the fastest once the epilogue is fused. Some knobs make the fused kernel slow relative to its raw
GEMM, so this module ranks choices by ``raw_ms * penalty(knobs)``. It always keeps the raw-top choice first
(today's pick), so benchmarking the returned top-k is never worse than today.

Modes (``TORCHINDUCTOR_TEMPLATE_FUSION_HEURISTIC``; rules measured offline on Blackwell autoWS / persistent TMA
templates):
  - ``tax`` (alias ``1``): x1.30 for each of DATA_PARTITION_FACTOR > 1, num_warps == 4, BLOCK_M == 256,
    EPILOGUE_SUBTILE >= 8 and a pointer (non-TMA) output store when the choice exposes it; x0.95 for each of
    BLOCK_M == 64, num_stages == 1. No Inductor template exposes its store mode in the choice description yet
    (the TMA templates take it from ``config.triton.enable_template_tma_store``, the same for every choice),
    so the pointer-store tax doesn't fire today.
  - ``reg``: as ``tax``, but the DATA_PARTITION_FACTOR / num_warps / BLOCK_M taxes are replaced by one
    accumulator-register term, exp(0.3 * BLOCK_M * BLOCK_N / (num_warps * 32) / 255).
  - ``combined``: no knob taxes; register x memory x occupancy terms,
    exp(0.5 * BLOCK_M * BLOCK_N / (num_warps * 32) / 255)
    * (1 + c * epilogue tensors * tile bytes * active CTAs / raw time per tile / HBM BW)   (c = 1.0 pointer, 0.5 TMA store)
    * (1 + w * (1 - wave efficiency))                                                     (w = 0.35 persistent, 1.0 not)
  - ``spill`` / ``reg_spill`` / ``combined_spill``: ``tax`` / ``reg`` / ``combined``; if a top-k choice (compiled anyway to be benchmarked) spills
    >= ``template_fusion_heuristic_spill_trigger`` more than its raw kernel, also compile the next choices up to
    ``template_fusion_heuristic_spill_rerank`` in total and keep the raw-top plus the best (k - 1) by
    score * (1 + 0.3 * max(0, fused spills - raw spills) / 100).
TLX choices only enter the benchmarked set as the raw-top choice: their fused compile often fails.
"""

from __future__ import annotations

import ast
import dataclasses
import math
import re
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


FUSION_TAX = 1.30
CHEAP_TO_FUSE = 0.95
REG_A = 0.3
SPILL_A = 0.3
MODES = ("tax", "reg", "combined", "spill", "reg_spill", "combined_spill")
SPILL_MODES = ("spill", "reg_spill", "combined_spill")
COMBINED_A, COMBINED_C_PTR, COMBINED_C_TMA, COMBINED_W_PERS, COMBINED_W_NONPERS = (
    0.5,
    1.0,
    0.5,
    0.35,
    1.0,
)
HBM_BYTES_PER_S = 8e12


@dataclasses.dataclass
class FusionContext:
    """What the ``combined`` modes need besides the choice's knobs, all known at the fusion decision."""

    m: int
    n: int
    batch: int
    out_bytes: int
    epilogue_tensors: int
    num_sms: int
    tma_store: bool
    raw_ms: dict[Any, float]


_KNOB_RE = re.compile(r"(\w+)=([^,]+)")


def heuristic_mode(value: Any) -> str | None:
    """Normalize ``config.template_fusion_heuristic``: None when off, else one of MODES."""
    mode = str(value).strip().lower()
    if mode in ("", "0", "false", "off", "none"):
        return None
    if mode in ("1", "true"):
        return "tax"
    if mode not in MODES:
        raise ValueError(
            f"template_fusion_heuristic={value!r}: expected 0/off, 1, or one of {MODES}"
        )
    return mode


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


def combined_penalty(knobs: dict[str, Any], raw_ms: float, ctx: FusionContext) -> float:
    block_m, block_n = (
        _as_int(knobs.get("BLOCK_M"), 0),
        _as_int(knobs.get("BLOCK_N"), 0),
    )
    num_warps = _as_int(knobs.get("num_warps"), 0)
    if block_m <= 0 or block_n <= 0 or num_warps <= 0:
        return 1.0
    penalty = math.exp(COMBINED_A * block_m * block_n / (num_warps * 32) / 255)
    tiles = ctx.batch * math.ceil(ctx.m / block_m) * math.ceil(ctx.n / block_n)
    slots = max(1, ctx.num_sms // (2 if knobs.get("TWO_CTAS") else 1))
    tiles_per_sm = math.ceil(tiles / slots)
    active = min(tiles, slots)
    tile_s = raw_ms * 1e-3 / tiles_per_sm
    if tile_s > 0:
        io = (
            ctx.epilogue_tensors
            * block_m
            * block_n
            * ctx.out_bytes
            * active
            / tile_s
            / HBM_BYTES_PER_S
        )
        penalty *= 1.0 + (COMBINED_C_TMA if ctx.tma_store else COMBINED_C_PTR) * io
    persistent = "NUM_SMS" in knobs
    wave_eff = tiles / (tiles_per_sm * slots)
    penalty *= 1.0 + (COMBINED_W_PERS if persistent else COMBINED_W_NONPERS) * (
        1.0 - wave_eff
    )
    return penalty


def fusion_penalty(knobs: dict[str, Any], mode: str = "tax") -> float:
    """Multiplicative fused/raw time penalty for one config (1.0 = the epilogue fuses for free)."""
    penalty = 1.0
    block_m = _as_int(knobs.get("BLOCK_M"), 0)
    num_warps = _as_int(knobs.get("num_warps"), 0)
    if mode in ("reg", "reg_spill"):
        block_n = _as_int(knobs.get("BLOCK_N"), 0)
        if num_warps > 0:
            penalty *= math.exp(REG_A * block_m * block_n / (num_warps * 32) / 255)
    else:
        if _as_int(knobs.get("DATA_PARTITION_FACTOR"), 1) > 1:
            penalty *= FUSION_TAX
        if num_warps == 4:
            penalty *= FUSION_TAX
        if block_m == 256:
            penalty *= FUSION_TAX
    if _as_int(knobs.get("EPILOGUE_SUBTILE"), 1) >= 8:
        penalty *= FUSION_TAX
    # no Inductor template has a per-choice store knob yet, so this never fires today (see the module docstring)
    for store_knob in ("USE_TMA_STORE", "TMA_STORE", "OUT_TMA"):
        if store_knob in knobs and not knobs[store_knob]:
            penalty *= FUSION_TAX
            break
    if block_m == 64:
        penalty *= CHEAP_TO_FUSE
    if _as_int(knobs.get("num_stages"), 0) == 1:
        penalty *= CHEAP_TO_FUSE
    return penalty


def choice_penalty(
    choice: Any, mode: str = "tax", ctx: FusionContext | None = None
) -> float:
    knobs = parse_choice_knobs(getattr(choice, "description", ""))
    if mode in ("combined", "combined_spill"):
        if ctx is None or choice not in ctx.raw_ms:
            return 1.0
        return combined_penalty(knobs, ctx.raw_ms[choice], ctx)
    return fusion_penalty(knobs, mode)


def is_tlx_choice(choice: Any) -> bool:
    names = (
        getattr(choice, "name", ""),
        getattr(getattr(choice, "bmreq", None), "kernel_name", ""),
    )
    return any("tlx" in (n or "") for n in names)


def order_choices_for_fusion(
    choice_timings: Iterable[tuple[Any, float]],
    is_fusible: Callable[[Any], bool],
    penalty_fn: Callable[[Any], float] = choice_penalty,
) -> list[tuple[Any, float]]:
    """Fusible choices first: the raw-fastest one, then the rest by raw_ms * penalty, then TLX choices.
    Non-fusible choices follow in their original order (callers skip them anyway)."""
    items = list(choice_timings)
    fusible = [(c, t) for c, t in items if is_fusible(c)]
    rest = [(c, t) for c, t in items if not is_fusible(c)]
    if not fusible:
        return items
    raw_top = min(fusible, key=lambda ct: ct[1])
    others = [ct for ct in fusible if ct[0] is not raw_top[0]]
    others.sort(key=lambda ct: (is_tlx_choice(ct[0]), ct[1] * penalty_fn(ct[0])))
    return [raw_top, *others, *rest]


def skip_fusion_by_gate(ms_template: float, ms_epilogue: float, gate: float) -> bool:
    """Optional gate: a fused kernel is never faster than its raw template, so when the best raw template
    alone is already >= ``gate`` x the unfused chain (template + epilogue), fusion can't pay off."""
    if gate <= 0:
        return False
    total = ms_template + ms_epilogue
    return total > 0 and ms_template >= gate * total


def _fused_spills(future: Any, mod: Any) -> int | None:
    res = future.result() if future is not None else getattr(mod, "triton_", None)
    if future is None and res is not None:
        res.precompile()
    launchers = getattr(res, "launchers", None)
    return getattr(launchers[0], "n_spills", None) if launchers else None


def _raw_spills(choice: Any) -> int | None:
    bmreq = getattr(choice, "bmreq", None)
    if bmreq is not None and getattr(bmreq, "n_spills", None) is None:
        # benchmarked in a subprocess: load the cached raw module in-process to read its spills
        try:
            choice.precompile()
        except Exception:
            return None
    return getattr(bmreq, "n_spills", None)


def spill_excess(
    future_choices: list[tuple[Any, Any, Any]], cache: dict[int, int | None]
) -> list[int | None]:
    """max(0, fused spills - raw spills) per compiled choice (None if its fused compile failed); memoized by index."""
    out = []
    for i, (choice, future, mod) in enumerate(future_choices):
        if i not in cache:
            try:
                fused = _fused_spills(future, mod)
            except Exception:
                cache[i] = None
            else:
                cache[i] = max(0, (fused or 0) - (_raw_spills(choice) or 0))
        out.append(cache[i])
    return out


def spill_trigger(
    future_choices: list[tuple[Any, Any, Any]],
    threshold: int,
    cache: dict[int, int | None],
) -> bool:
    """Run the spill re-rank only if a choice that is benchmarked anyway spills >= threshold more than raw."""
    return any(
        e is not None and e >= threshold for e in spill_excess(future_choices, cache)
    )


def spill_rerank(
    future_choices: list[tuple[Any, Any, Any]],
    timings: dict[Any, float],
    k: int,
    penalty_fn: Callable[[Any], float] = choice_penalty,
    cache: dict[int, int | None] | None = None,
) -> list[tuple[Any, Any, Any]]:
    """Keep the first (raw-top) compiled choice plus the best (k - 1) others by
    raw_ms * penalty * (1 + SPILL_A * max(0, fused spills - raw spills) / 100). Failed fused compiles are dropped."""
    excess = spill_excess(future_choices, {} if cache is None else cache)
    scored = [
        (
            i,
            timings.get(fc[0], math.inf)
            * penalty_fn(fc[0])
            * (1.0 + SPILL_A * e / 100.0),
            fc,
        )
        for i, (fc, e) in enumerate(zip(future_choices, excess))
        if e is not None
    ]
    first = [x for x in scored if x[0] == 0]
    rest = sorted((x for x in scored if x[0] != 0), key=lambda x: x[1])
    return [x[2] for x in (first + rest)[:k]]
