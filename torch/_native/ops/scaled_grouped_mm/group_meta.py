"""Output and group metadata helpers for DeepSeek grouped mm."""

from typing import NamedTuple

import torch
from torch._meta_registrations import round_up


class GroupMetadata(NamedTuple):
    problem_sizes: torch.Tensor
    ptrs_abc: torch.Tensor
    scale_offsets: torch.Tensor
    tile_offsets: torch.Tensor
    total_tiles: torch.Tensor


def expected_out_size_stride(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    out_dtype: torch.dtype,
    group_count: int | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    n = mat_b.size(-1)
    padded_n = round_up(n, max(16 // out_dtype.itemsize, 1))
    if mat_a.dim() == 3:
        if mat_b.dim() == 2:
            # offs splits N: one 2-D output, groups own column ranges.
            return (mat_a.size(1), n), (padded_n, 1)
        batch, m = mat_a.size(0), mat_a.size(1)
        return (batch, m, n), (m * padded_n, padded_n, 1)
    m = mat_a.size(0)
    if mat_b.dim() == 2:
        if group_count is None:
            raise AssertionError("group_count is required for a 2d mat_b")
        return (group_count, m, n), (m * padded_n, padded_n, 1)
    return (m, n), (padded_n, 1)


def allocate_output(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    out_dtype: torch.dtype,
    group_count: int | None = None,
) -> torch.Tensor:
    size, stride = expected_out_size_stride(mat_a, mat_b, out_dtype, group_count)
    return torch.empty_strided(size, stride, dtype=out_dtype, device=mat_a.device)


def allocate_group_metadata(group_count: int, device: torch.device) -> GroupMetadata:
    return GroupMetadata(
        problem_sizes=torch.empty((group_count, 3), device=device, dtype=torch.int32),
        ptrs_abc=torch.empty((group_count, 3), device=device, dtype=torch.int64),
        scale_offsets=torch.empty((group_count, 2), device=device, dtype=torch.int32),
        tile_offsets=torch.empty(group_count + 1, device=device, dtype=torch.int32),
        total_tiles=torch.empty(1, device=device, dtype=torch.int32),
    )
