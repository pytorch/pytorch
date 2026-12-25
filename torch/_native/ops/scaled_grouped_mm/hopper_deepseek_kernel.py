"""Launch point for SM90 DeepSeek FP8 grouped mm."""

import torch
from torch._native.cutedsl.hw_caps import caps

from .group_meta import allocate_group_metadata
from .hopper_config import HopperDeepSeekConfig, select_kernel_config


def select_config(
    mat_a: torch.Tensor, mat_b: torch.Tensor, group_count: int
) -> HopperDeepSeekConfig:
    b_is_2d = mat_b.dim() == 2
    a_is_3d = mat_a.dim() == 3
    return select_kernel_config(
        total_m=mat_a.size(-2),
        n=mat_b.size(-1),
        group_count=group_count,
        num_sms=caps(mat_a.device.index).sm_count,
        groups_split_k=b_is_2d and not a_is_3d,
        batched=a_is_3d and not b_is_2d,
        jagged_n=a_is_3d and b_is_2d,
    )


def run_deepseek_grouped_gemm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    recipe_a: int,
    recipe_b: int,
    offs: torch.Tensor | None,
    out: torch.Tensor,
) -> torch.Tensor:
    # Local imports: keep cutlass off the `import torch` path.
    from .group_metadata_kernel import launch_build_group_metadata
    from .wgmma_kernel import launch_deepseek_grouped_wgmma

    group_count = mat_a.size(0) if offs is None else offs.numel()
    config = select_config(mat_a, mat_b, group_count)
    metadata = None
    if offs is not None:
        metadata = allocate_group_metadata(group_count, mat_a.device)
        launch_build_group_metadata(
            mat_a,
            mat_b,
            scale_a,
            scale_b,
            recipe_a,
            recipe_b,
            offs,
            out,
            config,
            metadata,
        )
    launch_deepseek_grouped_wgmma(
        mat_a,
        mat_b,
        scale_a,
        scale_b,
        recipe_a,
        recipe_b,
        metadata,
        out,
        config,
        caps(mat_a.device.index).sm_count,
    )
    return out
