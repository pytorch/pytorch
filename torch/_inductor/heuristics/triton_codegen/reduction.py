"""Codegen heuristics for Triton reduction kernel autotuning.

Contains the default (CUDA) heuristic and device-specific overrides for
ROCm/HIP and XPU.  Subclasses override only the methods that differ
from the base.
"""

from __future__ import annotations

import math
from typing import Any, TYPE_CHECKING

import torch
from torch._inductor.heuristics.registry import (
    CodegenConfigHeuristics,
    register_codegen_heuristic,
)
from torch._inductor.runtime.hints import (
    AutotuneHint,
    mix_order_reduction_max_num_stages,
    ReductionHint,
    TRITON_MAX_BLOCK,
    TRITON_MAX_MIX_ORDER_XBLOCK,
)
from torch._inductor.runtime.runtime_utils import last_power_of_2, next_power_of_2
from torch._inductor.runtime.tiling import (
    get_max_block,
    get_pointwise_prefixes,
    get_z_prefixes,
)
from torch._inductor.utils import prefix_is_reduction
from torch.utils._ordered_set import OrderedSet


if TYPE_CHECKING:
    from torch._inductor.runtime.triton_compat import Config


# ------------------------------------------------------------------
# Helpers (moved from triton_heuristics.py, only used by reduction)
# ------------------------------------------------------------------


def _get_tiling_scores(
    inductor_meta: dict[str, Any],
    size_hints: dict[str, int],
) -> dict[str, float]:
    """Retrieve tiling scores, providing suitable defaults if missing."""
    return inductor_meta.get("tiling_scores") or dict.fromkeys(size_hints, 1)


# Bytes the leading pointwise dim must span before the reduction block grows.
_COALESCE_BYTES = 64


_TRITON_PTR_ITEMSIZE = {
    "i1": 1,
    "i8": 1,
    "u8": 1,
    "fp8e4nv": 1,
    "fp8e5": 1,
    "fp8e4b15": 1,
}
_TRITON_PTR_ITEMSIZE |= {"i16": 2, "fp16": 2, "bf16": 2, "i64": 8, "fp64": 8}


def _coalesce_width(triton_meta: dict[str, Any] | None) -> int:
    """Elements of the narrowest loaded dtype that span _COALESCE_BYTES."""
    itemsizes = [
        _TRITON_PTR_ITEMSIZE.get(t[1:], 4)
        for t in (triton_meta or {}).get("signature", {}).values()
        if isinstance(t, str) and t.startswith("*")
    ]
    return max(_COALESCE_BYTES // min(itemsizes, default=4), 1)


def _match_target_block_product(
    size_hints,
    tiling_scores,
    target_block_product,
    min_block_size=1,
    min_red_block: int | None = 4,
    coalesce_width: int = 32,
):
    """
    Distribute block sizes across dimensions according to tiling scores,
    aiming to match a target product of block sizes.
    """
    min_red_block = (
        min_block_size if min_red_block is None else max(min_red_block, min_block_size)
    )
    total_score = sum(tiling_scores.values())
    if total_score == 0:
        min_block_size = 1
        tiling_scores = dict.fromkeys(tiling_scores.keys(), target_block_product)
        total_score = target_block_product * len(tiling_scores)

    block_sizes: dict[str, int] = {}
    relative_scores: dict[str, float] = {}
    curr_block_product = 1

    for dim, score in tiling_scores.items():
        if score == 0 and "r" not in dim:
            block_sizes[dim] = 1
            relative_scores[dim] = 0
            continue

        size = min_block_size if "r" not in dim else min_red_block
        block_sizes[dim] = size
        curr_block_product *= size
        relative_scores[dim] = score / total_score

    def dim_limit(dim: str) -> int:
        return min(get_max_block(dim, TRITON_MAX_BLOCK), size_hints[dim])

    # Coalescing only needs the best pointwise dim to be about one memory
    # transaction wide. Past that, prefer growing the reduction block: an
    # uncoalesced (outer) reduction dim scores 0 but still sets bytes in flight.
    pointwise_scores = {
        d: s for d, s in tiling_scores.items() if "r" not in d and s > 0
    }
    lead_dim = max(pointwise_scores, key=pointwise_scores.__getitem__, default=None)

    while curr_block_product < target_block_product and relative_scores:
        growable_red = [
            d for d in relative_scores if "r" in d and block_sizes[d] < dim_limit(d)
        ]
        lead_is_wide = lead_dim is None or block_sizes[lead_dim] >= min(
            coalesce_width, dim_limit(lead_dim)
        )
        if growable_red and lead_is_wide:
            dim = growable_red[0]
        else:
            dim, score = max(relative_scores.items(), key=lambda item: item[1])

        if block_sizes[dim] >= dim_limit(dim):
            del relative_scores[dim]
            continue

        block_sizes[dim] *= 2
        relative_scores[dim] /= 2
        curr_block_product *= 2

    return block_sizes


def _adapt_config_for_tiling(
    size_hints,
    tiling_scores,
    original_x,
    original_r,
    num_warps=None,
    num_stages=1,
    register_intensive=False,
    persistent_reduction=False,
    waves_per_eu=None,
    *,
    warp_size: int = 32,
    coalesce_width: int = 32,
) -> Config:
    """
    Create an adapted configuration based on tiling scores,
    redistributing the same total block size (x * r) according to tiling scores.
    """
    from torch._inductor.runtime.triton_heuristics import triton_config_tiled_reduction

    if not all(s in tiling_scores for s in size_hints):
        raise AssertionError(
            f"Missing size_hints in tiling_scores: {OrderedSet(size_hints) - OrderedSet(tiling_scores)}"
        )
    target_block_product = original_x * original_r
    block_sizes = _match_target_block_product(
        size_hints, tiling_scores, target_block_product, coalesce_width=coalesce_width
    )

    return triton_config_tiled_reduction(
        size_hints,
        block_sizes["x"],
        block_sizes["y"],
        block_sizes["r0_"],
        num_stages=num_stages,
        register_intensive=register_intensive,
        waves_per_eu=waves_per_eu,
        warp_size=warp_size,
        z=math.prod(block_sizes[p] for p in get_z_prefixes(block_sizes))
        if "z0_" in block_sizes
        else None,
    )


def _outer_config_opt(
    make_config, size_hints, rnumel, inductor_meta, num_dynamic, register_intensive
):
    """Optimized outer config for CUDA (non-HIP)."""
    max_x_block, x_block = 256, 64
    load_factor = inductor_meta.get("num_load", 0)
    x = size_hints["x"]
    num_warps = None

    if x <= 1024:
        x_block = max(min(x // 128, 8), 2)
        outer_r_block = min(rnumel, 64)
    elif x // 4096 <= 8:
        x_block = 16
        outer_r_block = 512 // x_block
    elif num_dynamic > 1:
        outer_r_block = max(min((rnumel // 64), 64), 8)
    elif num_dynamic == 1:
        if load_factor >= 3 and inductor_meta.get("sm100_outer_reduction_r0_block_8"):
            outer_r_block, num_warps = 8, 2
        else:
            outer_r_block = (
                1
                if load_factor >= 3
                else min(next_power_of_2(max(rnumel, 128) // 128), 8)
            )
    else:
        x_block = max(min(max_x_block, next_power_of_2(x // 4096)), x_block)
        if load_factor < 4 or rnumel <= 128:
            outer_r_block = 512 // x_block
        else:
            if rnumel >= 2048:
                outer_r_block = 64
            else:
                outer_r_block = 32
            x_block = min(x_block, 32)
            num_warps = 4

    return make_config(
        x_block,
        outer_r_block,
        num_warps=num_warps,
        register_intensive=register_intensive,
    )


# ------------------------------------------------------------------
# Default (CUDA) reduction heuristic
# ------------------------------------------------------------------


def _max_autotune_reduction_enabled(inductor_meta: dict[str, Any]) -> bool:
    # Kernels whose inductor_meta predates max_autotune_reduction carry only
    # max_autotune_pointwise, which used to cover reductions.
    return bool(
        inductor_meta.get("max_autotune")
        or inductor_meta.get(
            "max_autotune_reduction", inductor_meta.get("max_autotune_pointwise")
        )
    )


@register_codegen_heuristic("reduction")
class ReductionHeuristic(CodegenConfigHeuristics):
    """Default reduction autotuning configs (CUDA non-ROCm)."""

    def get_configs(
        self,
        *,
        size_hints: dict[str, int],
        inductor_meta: dict[str, Any],
        triton_meta: dict[str, Any],
        num_dynamic: int = 0,
    ) -> list[Config]:
        """Generate non-persistent reduction autotuning configs."""
        from torch._inductor.runtime.triton_heuristics import (
            get_total_reduction_numel,
            is_deterministic_mode,
            triton_config_reduction,
        )

        reduction_hint = inductor_meta.get("reduction_hint")
        rnumel = get_total_reduction_numel(size_hints)

        max_autotune_enabled = _max_autotune_reduction_enabled(inductor_meta)

        register_intensive = False
        loads_and_red = inductor_meta.get("num_load", 0) + inductor_meta.get(
            "num_reduction", 0
        )

        device_major = triton_meta["device"].major
        warp_size = triton_meta["device"].warp_size_or_default
        # Kernels with per-row accumulators have room for larger reduction
        # blocks than the contiguous default.
        scalar_accumulators = AutotuneHint.SCALAR_ACCUMULATORS in inductor_meta.get(
            "autotune_hints", ()
        )
        MAX_R0_BLOCK = self._max_r0_block(device_major)
        if size_hints["x"] >= 1024 and loads_and_red >= 10:
            MAX_R0_BLOCK = 1024
            register_intensive = True

        if triton_meta.get("native_matmul"):
            return self._get_native_matmul_configs(
                size_hints=size_hints,
                rnumel=rnumel,
                inductor_meta=inductor_meta,
                triton_meta=triton_meta,
                persistent=False,
            )

        def make_config(
            x,
            r,
            num_warps=None,
            num_stages=1,
            register_intensive=False,
            dynamic_scale_rblock=True,
            waves_per_eu=None,
        ):
            if "y" in size_hints:
                tiling_scores = _get_tiling_scores(inductor_meta, size_hints)
                return _adapt_config_for_tiling(
                    size_hints,
                    tiling_scores,
                    x,
                    r,
                    num_warps=num_warps,
                    num_stages=num_stages,
                    register_intensive=register_intensive,
                    waves_per_eu=waves_per_eu,
                    warp_size=warp_size,
                    coalesce_width=_coalesce_width(triton_meta),
                )
            else:
                return triton_config_reduction(
                    size_hints,
                    x,
                    r,
                    num_warps=num_warps,
                    num_stages=num_stages,
                    register_intensive=register_intensive,
                    waves_per_eu=waves_per_eu,
                    dynamic_scale_rblock=dynamic_scale_rblock,
                    reduction_hint=reduction_hint,
                    warp_size=warp_size,
                )

        contiguous_rblock = (
            4096 if scalar_accumulators and "y" in size_hints else MAX_R0_BLOCK
        )
        contiguous_config = make_config(
            # Default XBLOCK=2 launches too few programs to fill
            # the device. Prefer XBLOCK=1 so the autotuner has a candidate
            # that can saturate all CUs.
            (
                1
                if (torch.version.hip and size_hints.get("x", 0) <= 64)
                else (2 if rnumel <= 2048 else 1)
            ),
            min(rnumel, contiguous_rblock),
            register_intensive=register_intensive,
        )

        sm103_inner = (
            triton_meta["device"].cc == 103  # B300/GB300
            and reduction_hint == ReductionHint.INNER
            and rnumel >= 2048
            and not register_intensive
        )
        sm103_config = None
        if sm103_inner:
            # We found that sm_103 (b300/gb300) requires more memory level parallelism
            # than sm_100 (B200) or sm_90 (h100) to reach the same % of HBM peak BW.
            # At 4 elm/thread GB300 reaches 33% of peak HBM on GB300 where B200 reaches
            # 69%, leading to poor GB300 inductor kernel perf for memory bound kernels.
            # We also confirmed both GB300 & B200 have identical SASS therefore proving
            # the HBM BW issues are due to sm_103 HW behavior differences.
            # During testing we found 16 elm/thread (from 4 elm/thread) and 4096 R0
            # (from 1024) recovers HBM util and brings GB300 to ~70% HBM BW utilization
            # and on par or better performance with B200 for inductor reduction kernels.
            sm103_r0 = min(rnumel, 4096)
            sm103_config = make_config(
                1, sm103_r0, num_warps=max(sm103_r0 // (warp_size * 16), 1)
            )

        extra_configs: list[Config] = []
        if (
            triton_meta["device"].cc in (100, 103)  # B200/GB200, B300/GB300
            and "y" not in size_hints
            and not is_deterministic_mode(inductor_meta)
            and not inductor_meta.get("skip_extra_autotune_configs")
        ):
            # Autotuning config derived from comprehensively benchmarking inductor
            # kernels in 13 top ads models on GB300
            if reduction_hint == ReductionHint.INNER:
                extra_configs.append(make_config(8, 128, num_warps=8))
            elif reduction_hint == ReductionHint.OUTER:
                extra_configs.append(make_config(32, 32, num_warps=2))
            elif reduction_hint == ReductionHint.DEFAULT:
                extra_configs.append(make_config(8, 256, num_warps=2))

        tiny_config = make_config(
            2 * (256 // rnumel) if rnumel <= 256 else 1,
            min(rnumel, MAX_R0_BLOCK),
            register_intensive=register_intensive,
        )

        outer_config = self._get_outer_config(
            make_config,
            size_hints,
            rnumel,
            inductor_meta,
            num_dynamic,
            register_intensive,
        )

        scalar_acc_configs: list[Config] = []
        if scalar_accumulators and "y" not in size_hints:
            scalar_acc_configs = [
                make_config(1, min(rnumel, 4096)),
                make_config(1, min(rnumel, 8192), num_warps=4),
                make_config(1, min(rnumel, 16384), num_warps=8),
            ]

        configs: list[Config] = []

        if inductor_meta.get("add_persistent_rblock") and loads_and_red <= 8:
            xnumel = max(4096 // rnumel, 1)
            c = make_config(
                xnumel,
                min(rnumel, 32768),
                register_intensive=register_intensive,
                dynamic_scale_rblock=False,
            )
            configs.append(c)

        # Complex R<=2048 reductions can lose occupancy to the ordinary
        # XBLOCK=2/RBLOCK=1024 tile. Simpler deep reductions can reload
        # substantially more data with RBLOCK=1024 than with a larger tile.
        #
        # Use the measured alternative as the default contiguous config.  Under
        # max-autotune, retain the ordinary contiguous config and offer this as
        # one additional candidate instead.
        blackwell_inner = (
            reduction_hint == ReductionHint.INNER
            and triton_meta["device"].type == "cuda"
            and torch.version.hip is None
            and device_major is not None
            and device_major >= 10
            and size_hints["x"] >= 2048
        )
        blackwell_inner_config = None
        if (
            blackwell_inner
            and register_intensive
            and inductor_meta.get("num_reduction", 0) >= 4
            and 1024 <= rnumel <= 2048
        ):
            blackwell_inner_config = make_config(
                1,
                min(rnumel, 512),
                num_warps=4,
                register_intensive=True,
            )
        elif (
            blackwell_inner
            and not register_intensive
            and not scalar_accumulators
            and loads_and_red <= 9
            and rnumel >= 4096
            and (inductor_meta.get("num_load", 0) >= 7 or rnumel >= 32768)
        ):
            blackwell_inner_config = make_config(1, 2048, num_warps=8)

        if blackwell_inner_config is not None:
            if max_autotune_enabled:
                configs.append(blackwell_inner_config)
            else:
                contiguous_config = blackwell_inner_config

        # For 3d tiling, default to more autotuning initially
        if "y" in size_hints:
            pass
        elif max_autotune_enabled:
            pass
        elif reduction_hint == ReductionHint.INNER:
            configs.extend(
                self._get_inner_extra_configs(make_config, register_intensive)
            )
            inner_configs = scalar_acc_configs or [contiguous_config]
            if sm103_config is not None:
                # Adding B300/GB300 config as autotuning option
                inner_configs.append(sm103_config)
            return configs + inner_configs + extra_configs
        elif reduction_hint == ReductionHint.OUTER:
            return configs + [outer_config] + extra_configs
        elif reduction_hint == ReductionHint.OUTER_TINY:
            return configs + [tiny_config] + extra_configs

        result_configs = (
            configs
            + [
                contiguous_config,
                outer_config,
                tiny_config,
                make_config(64, 64),
                make_config(8, 512),
                make_config(64, 4, num_warps=8),
            ]
            + scalar_acc_configs
            + extra_configs
        )

        return self._finalize_configs(
            result_configs, make_config, size_hints, inductor_meta
        )

    def get_persistent_configs(
        self,
        *,
        size_hints: dict[str, int],
        reduction_hint: Any = False,
        inductor_meta: dict[str, Any],
        triton_meta: dict[str, Any],
    ) -> list[Config]:
        """Generate persistent reduction autotuning configs."""
        from torch._inductor.runtime.triton_heuristics import (
            get_total_reduction_numel,
            is_deterministic_mode,
            triton_config_reduction,
            triton_config_tiled_reduction,
            unique_configs,
        )

        inductor_meta = {} if inductor_meta is None else inductor_meta
        # Under deterministic mode, canonicalize the batch-dim hint so the
        # candidate-config branching below (e.g. xnumel // 8 < 128) doesn't pick
        # a different (XBLOCK, num_warps) for bs=N vs bs=N/2. Different picks
        # change the bf16 reduction order and break batch invariance in
        # persistent reductions like LayerNorm.
        if inductor_meta.get("batch_invariant"):
            size_hints = dict(size_hints)
            if "x" in size_hints:
                size_hints["x"] = max(size_hints["x"], 4096)

        xnumel = size_hints["x"]
        rnumel = get_total_reduction_numel(size_hints)

        MAX_PERSISTENT_BLOCK_NUMEL = 4096
        warp_size = triton_meta["device"].warp_size_or_default

        if triton_meta.get("native_matmul"):
            return self._get_native_matmul_configs(
                size_hints=size_hints,
                rnumel=rnumel,
                inductor_meta=inductor_meta,
                triton_meta=triton_meta,
                persistent=True,
            )

        max_autotune_enabled = _max_autotune_reduction_enabled(inductor_meta)

        xblock_vals = self._persistent_xblock_vals()

        if "y" not in size_hints:
            configs = [
                triton_config_reduction(
                    size_hints,
                    xblock,
                    rnumel,
                    register_intensive=True,
                    reduction_hint=reduction_hint,
                    warp_size=warp_size,
                )
                for xblock in xblock_vals
                if xblock == 1
                or (rnumel * xblock <= MAX_PERSISTENT_BLOCK_NUMEL and xblock <= xnumel)
            ]
        else:
            configs = []
            tiling_scores = _get_tiling_scores(inductor_meta, size_hints)
            pointwise_scores = {
                dim: tiling_scores[dim]
                for dim in reversed(get_pointwise_prefixes(size_hints))
            }
            for target_block_size in xblock_vals:
                if target_block_size * rnumel > MAX_PERSISTENT_BLOCK_NUMEL:
                    continue

                block_sizes = _match_target_block_product(
                    size_hints, pointwise_scores, target_block_size
                )
                configs.append(
                    triton_config_tiled_reduction(
                        size_hints,
                        block_sizes["x"],
                        block_sizes["y"],
                        rnumel,
                        warp_size=warp_size,
                        z=math.prod(block_sizes[p] for p in get_z_prefixes(block_sizes))
                        if "z0_" in block_sizes
                        else None,
                    )
                )

        tiny_configs = [
            triton_config_reduction(
                size_hints,
                2 * (256 // rnumel) if rnumel <= 256 else 1,
                rnumel,
                warp_size=warp_size,
            )
        ]

        # On huge grids, offer one body-specific alternative to avoid expensive
        # cross-warp reductions or to pack several simple rows per CTA. Keep
        # this max-autotune-only because similarly sized bodies can disagree.
        blackwell_huge_x_inner = (
            max_autotune_enabled
            and reduction_hint == ReductionHint.INNER
            and triton_meta["device"].type == "cuda"
            and torch.version.hip is None
            and triton_meta["device"].major is not None
            and triton_meta["device"].major >= 10
            and xnumel >= 262144
            and rnumel == 128
        )
        if blackwell_huge_x_inner:
            num_load = inductor_meta.get("num_load", 0)
            num_store = inductor_meta.get("num_store", 0)
            num_reduction = inductor_meta.get("num_reduction", 0)
            if num_reduction >= 8 and num_store >= 12:
                configs.append(
                    triton_config_reduction(
                        size_hints,
                        1,
                        rnumel,
                        register_intensive=True,
                        num_warps=1,
                        min_num_warps=1,
                        reduction_hint=reduction_hint,
                        warp_size=warp_size,
                    )
                )
            elif num_reduction == 1 and num_store <= 2 and num_load >= 13:
                configs.append(
                    triton_config_reduction(
                        size_hints,
                        4,
                        rnumel,
                        register_intensive=True,
                        num_warps=8,
                        reduction_hint=reduction_hint,
                        warp_size=warp_size,
                    )
                )
            elif num_reduction == 2 and num_store <= 2 and num_load <= 2:
                configs.append(
                    triton_config_reduction(
                        size_hints,
                        8,
                        rnumel,
                        register_intensive=True,
                        num_warps=4,
                        reduction_hint=reduction_hint,
                        warp_size=warp_size,
                    )
                )

        max_autotune_configs = list(configs)

        # Defer to more autotuning for 3d tiling
        if "y" in size_hints:
            pass
        elif reduction_hint == ReductionHint.INNER and rnumel >= 256:
            if rnumel > 1024 or xnumel // 8 < 128 or inductor_meta.get("RSPLIT_SIZE"):
                configs = configs[:1]
            else:
                configs = self._persistent_inner_config(
                    size_hints,
                    rnumel,
                    xnumel,
                    inductor_meta,
                    reduction_hint,
                    warp_size,
                )
        elif reduction_hint == ReductionHint.OUTER:
            configs = configs[-1:]
        elif reduction_hint == ReductionHint.OUTER_TINY:
            configs = tiny_configs

        if (
            triton_meta["device"].cc in (100, 103)  # B200/GB200, B300/GB300
            and reduction_hint == ReductionHint.INNER
            and "y" not in size_hints
            and not is_deterministic_mode(inductor_meta)
            and not inductor_meta.get("skip_extra_autotune_configs")
        ):
            # Autotuning config derived from comprehensively benchmarking inductor
            # kernels in 13 top ads models on GB300
            configs = configs + [
                triton_config_reduction(
                    size_hints,
                    1,
                    rnumel,
                    num_warps=1,
                    min_num_warps=1,
                    warp_size=warp_size,
                )
            ]

        if max_autotune_enabled and "y" not in size_hints:
            configs = unique_configs(
                configs
                + self._persistent_max_autotune_extras(
                    max_autotune_configs, tiny_configs
                )
            )

        for c in configs:
            for p in size_hints:
                if prefix_is_reduction(p):
                    c.kwargs.pop(f"{p.upper()}BLOCK")  # type: ignore[union-attr]

        return configs

    # ------------------------------------------------------------------
    # Hook methods for device-specific overrides
    # ------------------------------------------------------------------

    def _get_native_matmul_configs(
        self,
        *,
        size_hints: dict[str, int],
        rnumel: int,
        inductor_meta: dict[str, Any],
        triton_meta: dict[str, Any],
        persistent: bool,
    ) -> list[Config]:
        """Generate autotuning configs for native_matmul (ops.dot) kernels."""
        from torch._inductor.runtime.hints import native_matmul_persistent_rblock
        from torch._inductor.runtime.triton_heuristics import (
            _cap_native_matmul_configs,
            _enforce_native_matmul_config_min_xblock,
            make_matmul_triton_config,
            triton_native_bmm_configs,
            triton_native_mm_configs,
            triton_native_persistent_bmm_configs,
            triton_native_persistent_mm_configs,
        )

        if len(size_hints) == 3:
            raw_configs = (
                triton_native_persistent_mm_configs
                if persistent
                else triton_native_mm_configs
            )
        elif len(size_hints) == 4:
            raw_configs = (
                triton_native_persistent_bmm_configs
                if persistent
                else triton_native_bmm_configs
            )
        else:
            raise NotImplementedError("native matmul only supports mm/bmm pattern")

        configs = [
            make_matmul_triton_config(sizes, num_warps, num_stages)
            for sizes, num_warps, num_stages in raw_configs
        ]
        if persistent:
            native_matmul_rblock = inductor_meta.get("native_matmul_persistent_rblock")
            if native_matmul_rblock is None:
                native_matmul_rblock = native_matmul_persistent_rblock(rnumel)
            configs = _cap_native_matmul_configs(configs, native_matmul_rblock)
            return _enforce_native_matmul_config_min_xblock(
                configs,
                inductor_meta.get("min_xblock"),
                r0_block=native_matmul_rblock,
            )
        return _enforce_native_matmul_config_min_xblock(
            configs, inductor_meta.get("min_xblock")
        )

    def _max_r0_block(self, device_major: int | None) -> int:
        """Architecture cap on R0_BLOCK, before workload-specific limits."""
        # SM100+ (B200/GB200) needs the smaller cap.
        return 1024 if device_major is not None and device_major >= 10 else 2048

    def _get_outer_config(
        self,
        make_config,
        size_hints,
        rnumel,
        inductor_meta,
        num_dynamic,
        register_intensive,
    ):
        """Outer config. CUDA uses optimized heuristic."""
        return _outer_config_opt(
            make_config,
            size_hints,
            rnumel,
            inductor_meta,
            num_dynamic,
            register_intensive,
        )

    def _finalize_configs(self, configs, make_config, size_hints, inductor_meta):
        """Post-process non-persistent configs."""
        return configs

    def _get_inner_extra_configs(self, make_config, register_intensive):
        """Extra candidate configs to try for the INNER reduction hint."""
        return []

    def _persistent_xblock_vals(self) -> list[int]:
        """XBLOCK values for persistent reduction."""
        return [1, 8, 32, 128]

    def _persistent_inner_config(
        self,
        size_hints,
        rnumel,
        xnumel,
        inductor_meta,
        reduction_hint,
        warp_size: int = 32,
    ) -> list[Config]:
        """Config for INNER hint in persistent reduction."""
        from torch._inductor.runtime.triton_heuristics import triton_config_reduction

        x_block = min(1024 // rnumel, 8)
        return [
            triton_config_reduction(
                size_hints,
                x_block,
                rnumel,
                register_intensive=True,
                num_warps=1,
                min_num_warps=1,
                reduction_hint=reduction_hint,
                warp_size=warp_size,
            )
        ]

    def _persistent_max_autotune_extras(self, configs, tiny_configs):
        """Extra processing in max_autotune mode for persistent reduction."""
        return configs

    def get_cooperative_configs(
        self,
        *,
        size_hints: dict[str, int],
        reduction_hint: Any,
        inductor_meta: dict[str, Any],
        triton_meta: dict[str, Any],
    ) -> list[Config]:
        """Generate configs for cooperative reduction (RSPLIT)."""
        from torch._inductor.runtime.hints import TRITON_MAX_RSPLIT

        # Cooperative reductions currently only support a single reduction dimension.
        if len(size_hints) != 2:
            raise AssertionError(
                "Cooperative reductions don't support tiling reduction dims"
            )
        xnumel, rnumel = size_hints["x"], size_hints["r0_"]

        target = last_power_of_2(triton_meta["device"].multi_processor_count)
        split = max(1, min((rnumel, target // xnumel, TRITON_MAX_RSPLIT)))
        if inductor_meta["persistent_reduction"]:
            configs = self.get_persistent_configs(
                size_hints={"x": xnumel, "r0_": rnumel // split},
                reduction_hint=reduction_hint,
                inductor_meta=inductor_meta,
                triton_meta=triton_meta,
            )
        else:
            configs = self.get_configs(
                size_hints={"x": xnumel, "r0_": rnumel // split},
                inductor_meta=inductor_meta,
                triton_meta=triton_meta,
            )
        for config in configs:
            config.kwargs["RSPLIT"] = split  # type: ignore[union-attr]
        return configs

    def apply_rsplit_size(
        self,
        configs: list[Config],
        *,
        size_hints: dict[str, int],
        inductor_meta: dict[str, Any],
    ) -> list[Config]:
        """Apply RSPLIT_SIZE / mix-order post-processing to persistent configs."""
        import copy

        from torch._inductor.runtime.triton_heuristics import unique_configs

        max_autotune_enabled = _max_autotune_reduction_enabled(inductor_meta)

        rsplit_size = inductor_meta.get("RSPLIT_SIZE")
        if not rsplit_size:
            return configs

        rnumel_hint = size_hints["r0_"]
        min_x_block = 1
        if rnumel_hint <= 512:
            min_x_block = 4
        required_x_block = 1
        if (
            tma_min_block_sizes := inductor_meta.get("tma_min_block_sizes")
        ) is not None:
            required_x_block = max(
                required_x_block, tma_min_block_sizes.get("XBLOCK", 1)
            )
        x_block = last_power_of_2(
            min(
                max(rsplit_size // 32, min_x_block, required_x_block),
                TRITON_MAX_MIX_ORDER_XBLOCK,
            )
        )
        while rsplit_size % x_block != 0:
            x_block //= 2
        if x_block < required_x_block:
            raise ValueError(
                f"RSPLIT_SIZE={rsplit_size} is incompatible with the required "
                f"XBLOCK={required_x_block}"
            )

        new_configs: list[Config] = []
        for c in configs:
            c.kwargs["RSPLIT_SIZE"] = rsplit_size  # type: ignore[union-attr]
            c.kwargs["XBLOCK"] = x_block  # type: ignore[union-attr]

            num_iters = rsplit_size // x_block

            max_num_stages = mix_order_reduction_max_num_stages(
                rnumel_hint, inductor_meta
            )
            c.kwargs["NUM_STAGES"] = min(  # type: ignore[union-attr]
                max(num_iters // 4, 1), max_num_stages
            )

            if rnumel_hint <= 1024:
                c.num_warps //= 2  # type: ignore[union-attr]
                c.num_warps = max(c.num_warps, 1)  # type: ignore[union-attr]
                new_configs.append(c)

                if max_autotune_enabled:
                    newc = copy.deepcopy(c)
                    newc.num_warps = 2  # type: ignore[union-attr]
                    new_configs.append(newc)
            else:
                new_configs.append(c)

                max_warps_limit = self._max_warps_limit()
                if max_autotune_enabled and c.num_warps < max_warps_limit:  # type: ignore[union-attr]
                    newc = copy.deepcopy(c)
                    newc.num_warps *= 2  # type: ignore[union-attr]
                    new_configs.append(newc)
        if inductor_meta.get("mix_order_row_groups") and new_configs:
            # Row-group kernels with narrow rows also try unpipelined 2-warp configs of
            # 8 or 16 rows, even without max_autotune, as no single config won on all
            # such shapes. Larger tiles rarely won and could spill.
            max_tile_elements = 2048
            for row_block in (8, 16):
                if (
                    row_block <= TRITON_MAX_MIX_ORDER_XBLOCK
                    and rsplit_size % row_block == 0
                    and row_block * rnumel_hint <= max_tile_elements
                ):
                    newc = copy.deepcopy(new_configs[0])
                    newc.kwargs["XBLOCK"] = row_block  # type: ignore[union-attr]
                    newc.kwargs["NUM_STAGES"] = 1  # type: ignore[union-attr]
                    newc.num_warps = 2  # type: ignore[union-attr]
                    new_configs.append(newc)
        return unique_configs(new_configs)

    def _max_warps_limit(self) -> int:
        """Max warps limit for RSPLIT_SIZE processing."""
        return 32

    def get_split_scan_configs(
        self,
        *,
        size_hints: dict[str, int],
        inductor_meta: dict[str, Any],
        triton_meta: dict[str, Any],
    ) -> list[Config]:
        """Generate configs for split scan kernels."""
        configs = self.get_configs(
            size_hints=size_hints,
            inductor_meta=inductor_meta,
            triton_meta=triton_meta,
        )
        min_rblock = inductor_meta.get("min_split_scan_rblock", 256)
        for cfg in configs:
            for var in list(cfg.kwargs.keys()):  # type: ignore[union-attr]
                if var.startswith("R") and cfg.kwargs[var] < min_rblock:  # type: ignore[union-attr]
                    cfg.kwargs[var] = min_rblock  # type: ignore[union-attr]
        return configs


# ------------------------------------------------------------------
# ROCm/HIP reduction heuristic
# ------------------------------------------------------------------


@register_codegen_heuristic("reduction", "hip", register=torch.version.hip is not None)
class ROCmReductionHeuristic(ReductionHeuristic):
    """Reduction configs for ROCm/HIP devices (wave64, MI300-class CUs)."""

    def _max_r0_block(self, device_major: int | None) -> int:
        # gfx major is not an NVIDIA SM version, so keep the default cap.
        return 2048

    def _get_outer_config(
        self,
        make_config,
        size_hints,
        rnumel,
        inductor_meta,
        num_dynamic,
        register_intensive,
    ):
        # Column reductions are bandwidth bound. Shrink XBLOCK until the grid has at
        # least one program per CU.
        x = size_hints["x"]
        num_load = max(inductor_meta.get("num_load", 1), 1)
        if num_load == 1 and 64 * 64 <= x < 1024 * 1024:
            # Mid-size x: fewer than 2048 programs at 512 wide is too few waves to
            # hide latency, so keep the default tile.
            return make_config(64, 8, register_intensive=register_intensive)
        if num_load == 1:
            # Wide x tile with RBLOCK=8: stays fast when the runtime number of rows
            # per split is small (a tall RBLOCK would be mostly masked).
            x_block = 512
            while x_block > 1 and (x + x_block - 1) // x_block < 256:
                x_block //= 2
            r_block = max(min(4096 // x_block, next_power_of_2(rnumel), 2048), 8)
            num_warps = 2 if x_block >= 256 else 8
        else:
            # Multi-load: scale the tile down with the number of loads to keep VGPR
            # pressure in check (never below the old 64x8 tile).
            tile = max(4096 // next_power_of_2(num_load), 512)
            x_block = 64
            while x_block > 1 and (x + x_block - 1) // x_block < 256:
                x_block //= 2
            r_block = max(min(tile // x_block, next_power_of_2(rnumel), 2048), 8)
            num_warps = max(tile // 512, 4)
        return make_config(
            x_block, r_block, num_warps=num_warps, register_intensive=register_intensive
        )

    def _finalize_configs(self, configs, make_config, size_hints, inductor_meta):
        hip_configs = [
            make_config(1024, 8, num_warps=4, num_stages=1, waves_per_eu=2),
            make_config(512, 8, num_warps=4, num_stages=1, waves_per_eu=1),
        ]
        configs.extend(hip_configs)

        max_persistent_rblock = inductor_meta.get("max_persistent_rblock", 0)
        if max_persistent_rblock > 0:
            configs = [
                c
                for c in configs
                if c.kwargs.get("XBLOCK", 0) * max_persistent_rblock <= 4096
            ]
        return configs

    def _persistent_xblock_vals(self) -> list[int]:
        return [1, 4, 8, 16, 32, 64, 128, 256]

    def _persistent_inner_config(
        self,
        size_hints,
        rnumel,
        xnumel,
        inductor_meta,
        reduction_hint,
        warp_size: int = 32,
    ) -> list[Config]:
        configs = super()._persistent_inner_config(
            size_hints, rnumel, xnumel, inductor_meta, reduction_hint, warp_size
        )
        if inductor_meta.get("num_load", 0) >= 8:
            from torch._inductor.runtime.triton_heuristics import (
                triton_config_reduction,
            )

            # Rows that read many inputs (e.g. a LayerNorm backward fused with the
            # sum of several matmul outputs) can run out of VGPRs at XBLOCK>1 with
            # one wave64 warp. Whether one row per program with two warps is faster
            # depends on the kernel, so autotune it against the default.
            configs.append(
                triton_config_reduction(
                    size_hints,
                    1,
                    rnumel,
                    register_intensive=True,
                    num_warps=2,
                    min_num_warps=1,
                    reduction_hint=reduction_hint,
                    warp_size=warp_size,
                )
            )
        return configs

    def _persistent_max_autotune_extras(self, configs, tiny_configs):
        for conf in tiny_configs:
            if conf not in configs:
                configs.append(conf)
        return configs

    def _max_warps_limit(self) -> int:
        return 16


# ------------------------------------------------------------------
# XPU reduction heuristic
# ------------------------------------------------------------------


@register_codegen_heuristic("reduction", "xpu", register=torch.xpu._is_compiled())
class XPUReductionHeuristic(ReductionHeuristic):
    """Reduction and native_matmul autotuning configs for Intel XPU devices."""

    def _get_native_matmul_configs(
        self,
        *,
        size_hints: dict[str, int],
        rnumel: int,
        inductor_meta: dict[str, Any],
        triton_meta: dict[str, Any],
        persistent: bool,
    ) -> list[Config]:
        """Xe2-tuned, shape-pruned native_matmul configs for XPU.

        In native_matmul, y=M, x=N, r0_=K (and z0_=B for bmm). Compared with
        the CUDA table (19 configs, num_warps <= 8, num_stages up to 5), Xe2
        benefits from 16-32 warps on wide tiles, 2-3 stages to avoid GRF/SLM
        spills, smaller decode YBLOCK=16 tiles, and a compact shape-pruned pool
        (especially for BMM, where batch parallelism already fills the GPU).
        """
        from torch._inductor.runtime.hints import native_matmul_persistent_rblock
        from torch._inductor.runtime.triton_heuristics import (
            _cap_native_matmul_configs,
            _enforce_native_matmul_config_min_xblock,
            make_matmul_triton_config,
            unique_configs,
        )

        if len(size_hints) not in (3, 4):
            raise NotImplementedError("native matmul only supports mm/bmm pattern")

        is_bmm = len(size_hints) == 4
        m = size_hints["y"]
        n = size_hints["x"]
        k = rnumel

        # (sizes_dict, num_warps, num_stages); every entry keeps
        # YBLOCK * XBLOCK * R0_BLOCK <= TRITON_MAX_TENSOR_NUMEL (1 << 20).
        if is_bmm:
            if m <= 64 or n <= 128:
                raw: list[tuple[dict[str, int], int, int]] = [
                    ({"y": 32, "x": 64, "r": 32}, 8, 2),
                    ({"y": 32, "x": 128, "r": 64}, 8, 2),
                    ({"y": 64, "x": 64, "r": 64}, 16, 2),
                    ({"y": 64, "x": 128, "r": 64}, 16, 2),
                ]
            else:
                raw = [
                    ({"y": 64, "x": 128, "r": 64}, 16, 2),
                    ({"y": 128, "x": 128, "r": 32}, 8, 2),
                    ({"y": 128, "x": 128, "r": 64}, 32, 2),
                    ({"y": 128, "x": 256, "r": 32}, 16, 2),
                    ({"y": 128, "x": 256, "r": 32}, 32, 2),
                ]
        elif m <= 32:
            raw = [
                ({"y": 16, "x": 64, "r": 64}, 4, 3),
                ({"y": 16, "x": 128, "r": 64}, 8, 3),
                ({"y": 16, "x": 256, "r": 64}, 8, 2),
                ({"y": 32, "x": 128, "r": 64}, 8, 2),
                ({"y": 32, "x": 256, "r": 64}, 16, 2),
            ]
            if k < 64:
                raw.extend(
                    [
                        ({"y": 16, "x": 128, "r": 32}, 8, 2),
                        ({"y": 32, "x": 64, "r": 32}, 8, 2),
                    ]
                )
        elif m <= 64:
            raw = [
                ({"y": 32, "x": 128, "r": 64}, 16, 2),
                ({"y": 32, "x": 256, "r": 64}, 16, 2),
                ({"y": 64, "x": 64, "r": 64}, 16, 2),
                ({"y": 64, "x": 128, "r": 64}, 16, 2),
                ({"y": 64, "x": 256, "r": 32}, 16, 2),
                ({"y": 64, "x": 256, "r": 64}, 32, 2),
            ]
            if n <= 128:
                raw.insert(0, ({"y": 32, "x": 64, "r": 32}, 8, 2))
        else:
            raw = [
                ({"y": 64, "x": 64, "r": 64}, 16, 2),
                ({"y": 64, "x": 128, "r": 64}, 16, 2),
                ({"y": 128, "x": 128, "r": 32}, 8, 2),
                ({"y": 128, "x": 128, "r": 64}, 16, 2),
                ({"y": 128, "x": 128, "r": 64}, 32, 3),
                ({"y": 128, "x": 256, "r": 32}, 16, 2),
                ({"y": 128, "x": 256, "r": 32}, 32, 2),
                ({"y": 256, "x": 128, "r": 32}, 32, 2),
            ]
            if m <= 128 or n <= 256:
                raw.insert(0, ({"y": 32, "x": 128, "r": 64}, 16, 2))
            if n <= 128:
                raw.insert(0, ({"y": 32, "x": 64, "r": 32}, 8, 2))
            # Too few 128x128 tiles to fill the Xe-cores: add low-warp small tiles.
            if math.ceil(m / 128) * math.ceil(n / 128) < 32:
                raw[:0] = [
                    ({"y": 32, "x": 64, "r": 32}, 8, 2),
                    ({"y": 64, "x": 64, "r": 32}, 8, 2),
                ]

        # Shape-aware pruning: drop tiles far larger than M or N, and drop
        # R0_BLOCK > K (always keeping at least one candidate).
        max_y = max(32, next_power_of_2(m))
        max_x = max(64, next_power_of_2(n))
        pruned = [(d, w, s) for d, w, s in raw if d["y"] <= max_y and d["x"] <= max_x]
        if pruned:
            raw = pruned

        if not persistent:
            k_fit = [(d, w, s) for d, w, s in raw if d["r"] <= k]
            if k_fit:
                raw = k_fit
            else:
                r_clamp = max(16, last_power_of_2(k))
                raw = [({**d, "r": r_clamp}, w, s) for d, w, s in raw]

        configs: list[Config] = []
        for sizes, num_warps, num_stages in raw:
            d = dict(sizes)
            if persistent:
                d.pop("r", None)
            if is_bmm:
                d["z0_"] = 1
            configs.append(make_matmul_triton_config(d, num_warps, num_stages))

        configs = unique_configs(configs)
        if persistent:
            native_matmul_rblock = inductor_meta.get("native_matmul_persistent_rblock")
            if native_matmul_rblock is None:
                native_matmul_rblock = native_matmul_persistent_rblock(rnumel)
            configs = _cap_native_matmul_configs(configs, native_matmul_rblock)
            return _enforce_native_matmul_config_min_xblock(
                configs,
                inductor_meta.get("min_xblock"),
                r0_block=native_matmul_rblock,
            )
        return _enforce_native_matmul_config_min_xblock(
            configs, inductor_meta.get("min_xblock")
        )

    def _get_inner_extra_configs(self, make_config, register_intensive):
        # We see performance regression on xpu in some models because the
        # default INNER config lacks a high-num_warps candidate. Add one back
        # for XPU to recover the regressed performance.
        return [make_config(64, 64, num_warps=16)]

    def _persistent_inner_config(
        self,
        size_hints,
        rnumel,
        xnumel,
        inductor_meta,
        reduction_hint,
        warp_size: int = 32,
    ) -> list[Config]:
        from torch._inductor.runtime.triton_heuristics import triton_config_reduction

        # XBLOCK=8 vs 1 depends on rnumel and register pressure in ways a static
        # rule has not captured. let autotune pick the best one to avoid regression.
        # TODO(Intel): deterministic mode currently falls back to XBLOCK=1
        # Need to design an XPU heuristic for persistent inner reductions.
        return [
            triton_config_reduction(
                size_hints,
                x_block,
                rnumel,
                register_intensive=True,
                num_warps=None,
                min_num_warps=None,
                reduction_hint=None,
                warp_size=warp_size,
            )
            for x_block in (8, 1)
        ]
