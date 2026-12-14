# mypy: allow-untyped-defs
"""Inductor-owned QuACK GemmConfig search space for FlexGEMM autotuning.

QuACK decides which configs are legal for a generated epilogue; Inductor decides
which of them are worth benchmarking. The default search space is the measured
dense FlexGEMM preference order below, in priority order; the EXHAUSTIVE search
space benchmarks every legal config. Varlen-M (grouped_mm) calls use their own
measured order and default, since ragged per-group M and per-group B re-reads
favor smaller tiles than the dense default.
"""

from __future__ import annotations

from typing import Any

from torch._inductor import config as inductor_config


QuackConfigKey = tuple[tuple[str, Any], ...]

# Unranked legal sets (capabilities without a priority list, or constrained calls
# whose legal set misses it) benchmark at most this many configs.
_MAX_UNRANKED_CANDIDATES = 12


def _sm100_priority_rank(
    order: tuple[tuple[int, int, int, int, bool], ...],
    *,
    swap_ab: bool = False,
) -> dict[tuple[Any, ...], int]:
    # Keys are tile M/N, cluster M/N, pingpong, swap_ab, dynamic persistence,
    # and device capacity.
    return {
        (tile_m, tile_n, cluster_m, cluster_n, False, swap_ab, dynamic, 10): rank
        for rank, (tile_m, tile_n, cluster_m, cluster_n, dynamic) in enumerate(order)
    }


# Dense FlexGEMM preference order measured on B200 (SM100) with bf16 dense
# mm epilogues, square M=N=K in 256..1024 (#187108, 2026-06); re-tune there.
_PRIORITY_RANK = _sm100_priority_rank(
    (
        (128, 256, 2, 1, True),
        (128, 192, 2, 1, True),
        (256, 256, 2, 1, True),
        (256, 256, 2, 2, True),
        (256, 192, 2, 1, True),
        (128, 128, 1, 1, False),
        (128, 256, 1, 1, True),
        (128, 256, 1, 1, False),
        (128, 128, 2, 1, True),
        (256, 128, 2, 1, True),
        (128, 224, 1, 1, True),
        (128, 160, 1, 1, True),
    )
)

# Swapping puts skinny M on the 32-wide N tile. Measured on GB200 dense SiLU;
# keep these out of larger shapes, where the expanded search can regress.
_SKINNY_PRIORITY_RANK = _sm100_priority_rank(
    ((128, 32, 2, 1, True), (128, 32, 2, 2, False)), swap_ab=True
)
# 1-CTA M64 tiles: half the padded rows of M128 and twice the CTAs along N.
# Unswapped they are the only skinny tiles grouped-main (SwiGLU) stores accept.
# Measured on GB200 bf16 decode (M <= 64, N 4096..14336, K 4096).
_SKINNY_M64 = tuple(
    (64, tile_n, 1, cluster_n, dynamic)
    for tile_n, cluster_n in ((64, 1), (32, 1), (64, 4), (64, 2), (128, 1), (16, 1))
    for dynamic in (True, False)
)
_SKINNY_PRIORITY_RANK = {
    **_SKINNY_PRIORITY_RANK,
    **{
        key: rank + len(_SKINNY_PRIORITY_RANK)
        for key, rank in _sm100_priority_rank(_SKINNY_M64).items()
    },
    **{
        key: rank + len(_SKINNY_PRIORITY_RANK) + len(_SKINNY_M64)
        for key, rank in _sm100_priority_rank(_SKINNY_M64, swap_ab=True).items()
    },
}

# Measured varlen-M (grouped_mm) order on SM100 over DeepSeek-V3 16B/671B
# expert shapes (E in 8..256, balanced and skewed offs); the first entry is
# the untuned default for ordinary varlen calls. Grouped-main stores accept
# only cluster_n == 1 (and cluster_m == 1 at tile_m=128), so grouped SwiGLU
# defaults to 128x128 c1x1 (measured at E=64). The last three were measured on
# GB200 MoE GEMMs (T=8192, N=2816, K=2048, ragged offs): 256x256 c2x1 wins at
# ~1k rows per expert (E=8) and 128x256 c2x1 at ~128 (E=64), ~12% over the
# entries above.
_VARLEN_PRIORITY_RANK = _sm100_priority_rank(
    (
        (128, 128, 2, 1, True),
        (128, 256, 2, 2, False),
        (256, 256, 2, 2, False),
        (128, 128, 2, 1, False),
        (128, 128, 1, 1, True),
        (256, 128, 2, 1, True),
        (256, 256, 2, 1, True),
        (256, 256, 2, 1, False),
        (128, 256, 2, 1, True),
    )
)


# Untuned plain fp8 varlen-M default (TensorWise/RowWise scaled grouped_mm):
# 128x256 c2x1 beat the 128x128 c2x1 varlen default by 6-13% on each of the GB300
# MoE forward shapes (G, total_M, K, N) = (8, 16384, 7168, 2048),
# (64, 32768, 2048, 7168), (128, 8192, 4096, 1536) with uneven routing (2026-12,
# CUDA-graph timing of configs pinned through kernel_options["config"]).
(_FP8_VARLEN_DEFAULT,) = _sm100_priority_rank(((128, 256, 2, 1, True),))


def _rank_key(config: QuackConfigKey) -> tuple[Any, ...]:
    fields = dict(config)
    return (
        fields["tile_m"],
        fields["tile_n"],
        fields["cluster_m"],
        fields["cluster_n"],
        fields["pingpong"],
        fields["swap_ab"],
        fields["is_dynamic_persistent"],
        fields["device_capacity"],
    )


def _priority_rank(config: QuackConfigKey, *, varlen: bool) -> int | None:
    rank = _VARLEN_PRIORITY_RANK if varlen else _PRIORITY_RANK
    return rank.get(_rank_key(config))


# Untuned dense pick by shape hint (same measurement as _PRIORITY_RANK): ranks
# into _PRIORITY_RANK, tried in order, falling back to QuACK's default.
_DENSE_DEFAULT, _DENSE_SKINNY, _DENSE_LARGE_RECT, _DENSE_LARGE = range(4)


def _dense_default_ranks(m: int, n: int) -> tuple[int, ...]:
    min_dim, max_dim = min(m, n), max(m, n)
    if min_dim < 512 or (m == 1024 and n == 1024):
        return (_DENSE_SKINNY, _DENSE_DEFAULT)
    if max_dim >= 4096 and 768 <= min_dim < 1024:
        return (_DENSE_LARGE, _DENSE_DEFAULT)
    if max_dim >= 4096 and min_dim == 1024:
        return (_DENSE_LARGE_RECT, _DENSE_DEFAULT)
    if min_dim >= 2048:
        return (_DENSE_LARGE, _DENSE_DEFAULT)
    return (_DENSE_DEFAULT,)


def _prioritized(
    legal_configs: tuple[QuackConfigKey, ...], *, varlen: bool
) -> list[QuackConfigKey]:
    ranked = {
        config: rank
        for config in legal_configs
        if (rank := _priority_rank(config, varlen=varlen)) is not None
    }
    return sorted(ranked, key=ranked.__getitem__)


def flex_gemm_search_space(
    legal_configs: tuple[QuackConfigKey, ...],
    *,
    varlen: bool = False,
    dense_shape: tuple[int, int] | None = None,
) -> tuple[QuackConfigKey, ...]:
    """Return the legal configs Inductor benchmarks, best-known first.

    ``legal_configs`` comes from QuACK with its untuned default first. The
    default search space keeps that default plus the measured priority configs;
    EXHAUSTIVE keeps everything. Legal sets that miss the priority list
    entirely (other capabilities, or constrained calls such as pinned ``swap_ab``)
    benchmark QuACK's order, capped at ``_MAX_UNRANKED_CANDIDATES``. Varlen-M
    calls rank by the grouped_mm order and do not add QuACK's dense default
    unless the varlen order ranks it.
    Dense mm shape hints additionally admit two small-N swapped configs for M <= 128.
    """
    if inductor_config.max_autotune_gemm_search_space == "EXHAUSTIVE":
        return legal_configs
    prioritized = _prioritized(legal_configs, varlen=varlen)
    if not prioritized:
        return legal_configs[:_MAX_UNRANKED_CANDIDATES]
    if not varlen and dense_shape is not None and dense_shape[0] <= 128:
        skinny = {
            config: rank
            for config in legal_configs
            if (rank := _SKINNY_PRIORITY_RANK.get(_rank_key(config))) is not None
        }
        prioritized.extend(sorted(skinny, key=skinny.__getitem__))
    default = legal_configs[0]
    if default not in prioritized and not varlen:
        prioritized.insert(0, default)
    return tuple(prioritized)


def flex_gemm_default_config(
    legal_configs: tuple[QuackConfigKey, ...],
    *,
    varlen: bool = False,
    fp8: bool = False,
    dense_shape: tuple[int, int] | None = None,
) -> QuackConfigKey:
    """Return the config pinned when autotuning is off.

    ``dense_shape`` is the ``(M, N)`` optimization hint of a dense call; it picks
    from the measured dense table without guarding (a different runtime shape
    still runs a legal config). Varlen-M calls take the best-ranked legal
    grouped_mm config, or, with ``fp8`` (fp8 operands on a plain, not
    block-scaled, main loop), ``_FP8_VARLEN_DEFAULT`` when legal. Otherwise
    QuACK's untuned default (``legal_configs[0]``).
    """
    if varlen:
        if fp8:
            for config in legal_configs:
                if _rank_key(config) == _FP8_VARLEN_DEFAULT:
                    return config
        if prioritized := _prioritized(legal_configs, varlen=True):
            return prioritized[0]
        return legal_configs[0]
    if dense_shape is not None:
        by_rank = {_PRIORITY_RANK.get(_rank_key(c)): c for c in legal_configs}
        for rank in _dense_default_ranks(*dense_shape):
            if (config := by_rank.get(rank)) is not None:
                return config
    return legal_configs[0]
