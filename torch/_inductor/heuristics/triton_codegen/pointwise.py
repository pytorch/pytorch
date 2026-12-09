"""Codegen heuristics for Triton pointwise kernel autotuning.

Contains the default (CUDA) heuristic and device-specific overrides for
ROCm/HIP and XPU.  Subclasses override only the dimension methods that
differ from the base.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import torch
from torch._inductor.heuristics.registry import (
    CodegenConfigHeuristics,
    register_codegen_heuristic,
)
from torch._inductor.runtime.hints import TileHint, TRITON_MAX_BLOCK


if TYPE_CHECKING:
    from collections.abc import Callable

    from triton import Config
else:
    from torch._inductor.runtime.triton_compat import Config


# ----------------------------------------------------------------------
# Default (CUDA) pointwise heuristic
# ----------------------------------------------------------------------


@register_codegen_heuristic("pointwise")
class PointwiseHeuristic(CodegenConfigHeuristics):
    """Default pointwise autotuning configs (CUDA non-ROCm)."""

    def get_configs(
        self,
        size_hints: dict[str, int],
        bs: int,
        triton_config_fn: Callable[..., Any],
        hinted_configs: list[Any],
        tile_hint: TileHint | None = None,
        inductor_meta: dict[str, Any] | None = None,
        triton_meta: dict[str, Any] | None = None,
    ) -> list[Any]:
        from torch._inductor.runtime.triton_heuristics import is_deterministic_mode

        inductor_meta = inductor_meta or {}
        n = len(size_hints)
        extra_configs: list[Config] = []
        if (
            triton_meta is not None
            and triton_meta["device"].cc in (100, 103)  # B200/GB200, B300/GB300
            and n <= 2
            and inductor_meta.get("autotune_pointwise", True)
            and not is_deterministic_mode(inductor_meta)
            and not inductor_meta.get("skip_extra_autotune_configs")
        ):
            # Autotuning config derived from comprehensively benchmarking inductor
            # kernels in 13 top ads models on GB300
            if n == 1:
                extra_configs.append(triton_config_fn(size_hints, 2048, num_warps=4))
            elif tile_hint == TileHint.SQUARE:
                extra_configs.append(triton_config_fn(size_hints, 256, 32, num_warps=8))
            else:
                extra_configs.append(
                    triton_config_fn(size_hints, 16, 128, num_warps=16)
                )
        if n == 1:
            if inductor_meta.get("tma_variant"):
                # 1D bulk TMA copies prefer a wider block with 2 warps on sm90+ (#187175);
                # triton_config raises blocks of 128+ elements to 4 warps (#97950).
                xblock = min(2 * bs, size_hints["x"])
                return [Config({"XBLOCK": xblock}, num_warps=2, num_stages=1)]
            configs = self._configs_1d(
                size_hints, bs, hinted_configs, triton_config_fn, inductor_meta
            )
            max_autotune = inductor_meta.get("max_autotune") or inductor_meta.get(
                "max_autotune_pointwise"
            )
            if (
                not max_autotune
                and inductor_meta.get("dynamic_xnumel")
                and not inductor_meta.get("atomic_add_found")
            ):
                return configs
            return configs + extra_configs
        if n == 2:
            configs = self._configs_2d(
                size_hints,
                bs,
                hinted_configs,
                triton_config_fn,
                tile_hint,
                inductor_meta,
            )
            return configs + extra_configs
        if n >= 3:
            configs = self._configs_3d(
                size_hints, bs, hinted_configs, triton_config_fn, inductor_meta
            )
            return configs + extra_configs
        raise NotImplementedError(f"size_hints: {size_hints}")

    def _configs_1d(
        self, size_hints, bs, hinted_configs, triton_config_fn, inductor_meta
    ):
        max_autotune = inductor_meta.get("max_autotune") or inductor_meta.get(
            "max_autotune_pointwise"
        )
        if not max_autotune and not inductor_meta.get("autotune_pointwise", True):
            return [triton_config_fn(size_hints, bs)]

        configs = [
            triton_config_fn(size_hints, bs, num_elements_per_warp=256),
            triton_config_fn(size_hints, bs // 2, num_elements_per_warp=64),
            *hinted_configs,
        ]
        if inductor_meta.get("atomic_add_found"):
            # A thread's contiguous atomic adds lower to one vector red each: 4
            # elements per thread is one 16-byte red.v4.f32. The configs above give
            # 8 (two reds per thread, much slower on B200) or 2 (red.v2).
            configs.append(
                triton_config_fn(size_hints, bs // 2, num_elements_per_warp=128)
            )

        # TODO: max_autotune and coordinate descent time only the first call, so a
        # small one can pick a block that is slow at large sizes (SwiGLU [16384, 2, 2048]
        # bf16, GB300: 512/8 warps 61.6 us vs 1024/4 31.6 us). Needs re-tuning by size.
        if not max_autotune and inductor_meta.get("dynamic_xnumel"):
            return self._dynamic_1d_configs(configs, hinted_configs, inductor_meta)
        return configs

    def _dynamic_1d_configs(self, configs, hinted_configs, inductor_meta):
        """Pick the default-mode configs of a 1D kernel whose xnumel is dynamic.

        Autotuning times the configs on the first call, often a small warmup batch
        that can't tell them apart, and its pick then serves every size. So most
        kernels keep one config:

            hinted (bucketize)  -> hinted_configs[0]: one element per thread
            atomic add          -> every config: its fastest block depends on how
                                   often its writes collide
            any other kernel    -> configs[0]: bs elements, e.g. 1024 with 4 warps
        """
        if inductor_meta.get("atomic_add_found"):
            return configs
        return hinted_configs[:1] or configs[:1]

    def _configs_2d(
        self, size_hints, bs, hinted_configs, triton_config_fn, tile_hint, inductor_meta
    ):
        if (
            not inductor_meta.get("autotune_pointwise", True)
            or tile_hint == TileHint.SQUARE
        ) and not (
            inductor_meta.get("max_autotune")
            or inductor_meta.get("max_autotune_pointwise")
        ):
            return [triton_config_fn(size_hints, 32, 32)]
        return [
            triton_config_fn(size_hints, 32, 32),
            triton_config_fn(size_hints, 64, 64),  # ~8% better for fp16
            triton_config_fn(size_hints, 256, 16),
            triton_config_fn(size_hints, 16, 256),
            triton_config_fn(size_hints, bs, 1),
            triton_config_fn(size_hints, 1, bs),
            *hinted_configs,
        ]

    def _configs_3d(
        self, size_hints, bs, hinted_configs, triton_config_fn, inductor_meta
    ):
        if not (
            inductor_meta.get("max_autotune")
            or inductor_meta.get("max_autotune_pointwise")
        ):
            return [triton_config_fn(size_hints, 16, 16, 16)]
        return [
            triton_config_fn(size_hints, 16, 16, 16),
            triton_config_fn(size_hints, 64, 8, 8),
            triton_config_fn(size_hints, 8, 64, 8),
            triton_config_fn(size_hints, 8, 8, 64),
            triton_config_fn(size_hints, bs, 1, 1),
            triton_config_fn(size_hints, 1, bs, 1),
            triton_config_fn(size_hints, 1, 1, bs),
            *hinted_configs,
        ]


# ----------------------------------------------------------------------
# ROCm/HIP pointwise heuristic
# ----------------------------------------------------------------------


@register_codegen_heuristic("pointwise", "hip", register=torch.version.hip is not None)
class ROCmPointwiseHeuristic(PointwiseHeuristic):
    """Pointwise configs for ROCm/HIP devices.

    Inherits _configs_3d from PointwiseHeuristic (same configs).
    """

    def _dynamic_1d_configs(self, configs, hinted_configs, inductor_meta):
        # Large-xnumel sizing still applies, but keep autotuning all ROCm configs
        # (single-config default is only measured on CUDA).
        return configs

    def _configs_1d(
        self, size_hints, bs, hinted_configs, triton_config_fn, inductor_meta
    ):
        configs = super()._configs_1d(
            size_hints, bs, hinted_configs, triton_config_fn, inductor_meta
        )
        if len(configs) > 1:
            configs.extend(
                [
                    triton_config_fn(size_hints, TRITON_MAX_BLOCK["X"], waves_per_eu=2),
                    triton_config_fn(
                        size_hints,
                        4096,  # wrt: better than the max_block for some kernel
                    ),
                    triton_config_fn(
                        size_hints,
                        2048,
                        num_warps=8,
                        num_stages=2,
                        waves_per_eu=1,  # 20% improvement
                    ),
                ]
            )
            if inductor_meta.get("atomic_add_found"):
                configs.append(
                    triton_config_fn(
                        size_hints,
                        64,
                        num_warps=1,
                        num_stages=1,  # 250% improvement
                    )
                )
        return configs

    def _configs_2d(
        self, size_hints, bs, hinted_configs, triton_config_fn, tile_hint, inductor_meta
    ):
        # ROCm doesn't skip autotune for SQUARE tile hints
        if not inductor_meta.get("autotune_pointwise", True) and not (
            inductor_meta.get("max_autotune")
            or inductor_meta.get("max_autotune_pointwise")
        ):
            return [triton_config_fn(size_hints, 32, 32)]
        return [
            triton_config_fn(size_hints, 32, 32),
            triton_config_fn(size_hints, 64, 64),  # ~8% better for fp16
            triton_config_fn(size_hints, 256, 16),
            triton_config_fn(size_hints, 16, 256),
            triton_config_fn(size_hints, bs, 1),
            triton_config_fn(size_hints, 1, bs),
            *hinted_configs,
            triton_config_fn(size_hints, 64, 32),  # better for some kernels
            triton_config_fn(size_hints, 128, 16),  # +10% for some kernels
            triton_config_fn(size_hints, 128, 32),  # additional 10% more
            triton_config_fn(size_hints, 32, 512),  # +30% for some kernels
        ]


# ----------------------------------------------------------------------
# XPU pointwise heuristic
# ----------------------------------------------------------------------


@register_codegen_heuristic("pointwise", "xpu", register=torch.xpu._is_compiled())
class XPUPointwiseHeuristic(PointwiseHeuristic):
    """Pointwise configs for XPU devices."""

    def _dynamic_1d_configs(self, configs, hinted_configs, inductor_meta):
        # Large-xnumel sizing still applies, but keep autotuning all XPU configs
        # (single-config default is only measured on CUDA).
        return configs

    def _configs_1d(
        self, size_hints, bs, hinted_configs, triton_config_fn, inductor_meta
    ):
        configs = super()._configs_1d(
            size_hints, bs, hinted_configs, triton_config_fn, inductor_meta
        )
        if len(configs) > 1:
            configs.append(
                # intel-xpu-backend-for-triton #5124
                triton_config_fn(size_hints, 32)
            )
        return configs

    def _configs_2d(
        self, size_hints, bs, hinted_configs, triton_config_fn, tile_hint, inductor_meta
    ):
        # XPU doesn't skip autotune for SQUARE tile hints
        if not inductor_meta.get("autotune_pointwise", True) and not (
            inductor_meta.get("max_autotune")
            or inductor_meta.get("max_autotune_pointwise")
        ):
            return [triton_config_fn(size_hints, 32, 32)]
        return [
            triton_config_fn(size_hints, 32, 32),
            triton_config_fn(size_hints, 64, 64),  # ~8% better for fp16
            triton_config_fn(size_hints, 256, 16),
            triton_config_fn(size_hints, 16, 256),
            triton_config_fn(size_hints, bs, 1),
            triton_config_fn(size_hints, 1, bs),
            *hinted_configs,
            # intel-xpu-backend-for-triton #5198
            triton_config_fn(size_hints, 32, 32, num_warps=8),
            # intel-xpu-backend-for-triton #5199
            triton_config_fn(size_hints, 4, 256),
        ]

    def _configs_3d(
        self, size_hints, bs, hinted_configs, triton_config_fn, inductor_meta
    ):
        # XPU always uses full set of configs (no autotune gate)
        return [
            triton_config_fn(size_hints, 16, 16, 16),
            triton_config_fn(size_hints, 64, 8, 8),
            triton_config_fn(size_hints, 8, 64, 8),
            triton_config_fn(size_hints, 8, 8, 64),
            triton_config_fn(size_hints, bs, 1, 1),
            triton_config_fn(size_hints, 1, bs, 1),
            triton_config_fn(size_hints, 1, 1, bs),
            *hinted_configs,
        ]
