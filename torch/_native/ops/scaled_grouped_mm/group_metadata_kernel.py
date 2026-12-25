"""Build per-group metadata on device."""

import cuda.bindings.driver as cuda  # pyrefly: ignore[missing-import]
import cutlass
import cutlass.cute as cute
import cutlass.cute.testing as cute_testing
from cutlass import Int32, Int64

import torch
from torch._meta_registrations import ceil_div
from torch._native.cutedsl.launch import (
    compile_kernel,
    fake_compact,
    read_only,
    stream,
    sym,
)
from torch._native.instrumentation import instrumented_cutedsl_cache
from torch._native.utils.tensor import const_data_ptr

from ._common import scale_values_per_group
from .group_meta import GroupMetadata
from .hopper_config import HopperDeepSeekConfig


class _BuildGroupMetadata:
    def __init__(
        self,
        recipe_a: int,
        recipe_b: int,
        elem_size_ab: int,
        elem_size_c: int,
        cluster_m: int,
        groups_split_k: bool = False,
        jagged_n: bool = False,
        offs_align: int = 1,
    ):
        self.recipe_a = recipe_a
        self.recipe_b = recipe_b
        self.elem_size_ab = elem_size_ab
        self.elem_size_c = elem_size_c
        self.cluster_m = cluster_m
        self.groups_split_k = groups_split_k
        # offs splits N: A is indexed by group, B and C take a column offset.
        self.jagged_n = jagged_n
        # Checked here rather than on the host: reading offs back would sync
        # and so could not be captured into a CUDA graph.
        self.offs_align = offs_align

    @cute.jit
    def __call__(
        self,
        group_count: Int32,
        offs: cute.Tensor,
        base_a: Int64,
        base_b: Int64,
        base_c: Int64,
        scale_a_numel: Int32,
        scale_b_numel: Int32,
        stride_a_row: Int64,
        stride_b_group: Int64,
        stride_c_row: Int64,
        tile_m: Int32,
        tile_n: Int32,
        total_m: Int32,
        n: Int32,
        k: Int32,
        out_mnk: cute.Tensor,
        out_ptrs_abc: cute.Tensor,
        out_scale_offsets: cute.Tensor,
        out_tile_offsets: cute.Tensor,
        out_total_tiles: cute.Tensor,
        num_blocks: Int32,
        threads_per_block: cutlass.Constexpr[int],
        stream: cuda.CUstream,
    ):
        self.kernel(
            group_count,
            offs,
            base_a,
            base_b,
            base_c,
            scale_a_numel,
            scale_b_numel,
            stride_a_row,
            stride_b_group,
            stride_c_row,
            tile_m,
            tile_n,
            total_m,
            n,
            k,
            out_mnk,
            out_ptrs_abc,
            out_scale_offsets,
            out_tile_offsets,
            out_total_tiles,
        ).launch(
            grid=[num_blocks, 1, 1],
            block=[threads_per_block, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        group_count: Int32,
        offs: cute.Tensor,
        base_a: Int64,
        base_b: Int64,
        base_c: Int64,
        scale_a_numel: Int32,
        scale_b_numel: Int32,
        stride_a_row: Int64,
        stride_b_group: Int64,
        stride_c_row: Int64,
        tile_m: Int32,
        tile_n: Int32,
        total_m: Int32,
        n: Int32,
        k: Int32,
        out_mnk: cute.Tensor,
        out_ptrs_abc: cute.Tensor,
        out_scale_offsets: cute.Tensor,
        out_tile_offsets: cute.Tensor,
        out_total_tiles: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdimx, _, _ = cute.arch.block_dim()
        g = bidx * bdimx + tidx

        if g < group_count:
            off_start = Int32(0)
            if g > 0:
                off_start = offs[g - 1]
            off_end = offs[g]
            cute_testing.assert_(
                off_end >= off_start, "group offsets must be nondecreasing"
            )
            if cutlass.const_expr(self.offs_align > 1):
                cute_testing.assert_(
                    off_start % self.offs_align == 0,
                    "groups must start at 16-byte aligned addresses",
                )
            size = off_end - off_start
            elem_ab = Int64(cutlass.const_expr(self.elem_size_ab))
            elem_c = Int64(cutlass.const_expr(self.elem_size_c))

            if cutlass.const_expr(self.groups_split_k):
                cute_testing.assert_(
                    off_end <= k, "group offsets must not exceed mat_a.size(1)"
                )
                out_mnk[g, 0] = total_m
                out_mnk[g, 1] = n
                out_mnk[g, 2] = size

                out_ptrs_abc[g, 0] = base_a + Int64(off_start) * elem_ab
                out_ptrs_abc[g, 1] = base_b + Int64(off_start) * elem_ab
                out_ptrs_abc[g, 2] = base_c + Int64(g) * stride_c_row * elem_c
            elif cutlass.const_expr(self.jagged_n):
                cute_testing.assert_(
                    off_end <= n, "group offsets must not exceed mat_b.size(1)"
                )
                cute_testing.assert_(
                    size % 4 == 0, "scale_b requires group N divisible by 4"
                )
                out_mnk[g, 0] = total_m
                out_mnk[g, 1] = size
                out_mnk[g, 2] = k

                # stride_a_row is A's group stride here; the other two are the
                # N strides of B and C.
                out_ptrs_abc[g, 0] = base_a + Int64(g) * stride_a_row * elem_ab
                out_ptrs_abc[g, 1] = (
                    base_b + Int64(off_start) * stride_b_group * elem_ab
                )
                out_ptrs_abc[g, 2] = base_c + Int64(off_start) * stride_c_row * elem_c
            else:
                cute_testing.assert_(
                    off_end <= total_m, "group offsets must not exceed mat_a.size(0)"
                )
                cute_testing.assert_(
                    size % 4 == 0, "scale_a requires group M divisible by 4"
                )
                out_mnk[g, 0] = size
                out_mnk[g, 1] = n
                out_mnk[g, 2] = k

                out_ptrs_abc[g, 0] = base_a + Int64(off_start) * stride_a_row * elem_ab
                out_ptrs_abc[g, 1] = base_b + Int64(g) * stride_b_group * elem_ab
                out_ptrs_abc[g, 2] = base_c + Int64(off_start) * stride_c_row * elem_c

        if tidx == 0 and bidx == 0:
            total = Int32(0)
            scale_a_offset = Int32(0)
            scale_b_offset = Int32(0)
            out_tile_offsets[0] = total
            for i in cutlass.range(group_count):
                size = offs[i]
                if i > 0:
                    size = offs[i] - offs[i - 1]
                group_m = total_m
                group_n = n
                group_k = k
                if cutlass.const_expr(self.groups_split_k):
                    group_k = size
                elif cutlass.const_expr(self.jagged_n):
                    group_n = size
                else:
                    group_m = size
                out_scale_offsets[i, 0] = scale_a_offset
                out_scale_offsets[i, 1] = scale_b_offset
                scale_a_offset += scale_values_per_group(
                    self.recipe_a, group_m, group_k
                )
                scale_b_offset += scale_values_per_group(
                    self.recipe_b, group_n, group_k
                )
                tiles_m = cute.ceil_div(group_m, tile_m)
                tiles_m = cute.ceil_div(tiles_m, self.cluster_m) * self.cluster_m
                total += tiles_m * cute.ceil_div(group_n, tile_n)
                out_tile_offsets[i + 1] = total
            out_total_tiles[0] = total
            cute_testing.assert_(
                scale_a_offset <= scale_a_numel,
                "scale_a is too small for the grouped block scale layout",
            )
            cute_testing.assert_(
                scale_b_offset <= scale_b_numel,
                "scale_b is too small for the grouped block scale layout",
            )


@instrumented_cutedsl_cache(
    "aten::_scaled_grouped_mm_v2",
    key_fn=lambda recipe_a,
    recipe_b,
    elem_size_ab,
    elem_size_c,
    cluster_m,
    groups_split_k,
    jagged_n,
    offs_align: (
        f"build_group_metadata a={recipe_a} b={recipe_b} "
        f"ab={elem_size_ab} c={elem_size_c} cluster_m={cluster_m} "
        f"groups_split_k={groups_split_k} jagged_n={jagged_n} "
        f"offs_align={offs_align}"
    ),
)
def _compile_build_group_metadata(
    recipe_a: int,
    recipe_b: int,
    elem_size_ab: int,
    elem_size_c: int,
    cluster_m: int,
    groups_split_k: bool = False,
    jagged_n: bool = False,
    offs_align: int = 1,
):
    zero_i64 = Int64(0)
    zero_i32 = Int32(0)
    return compile_kernel(
        _BuildGroupMetadata(
            recipe_a,
            recipe_b,
            elem_size_ab,
            elem_size_c,
            cluster_m,
            groups_split_k,
            jagged_n,
            offs_align,
        ),
        zero_i32,
        fake_compact(Int32, (sym(),)),
        zero_i64,
        zero_i64,
        zero_i64,
        zero_i32,
        zero_i32,
        zero_i64,
        zero_i64,
        zero_i64,
        zero_i32,
        zero_i32,
        zero_i32,
        zero_i32,
        zero_i32,
        fake_compact(Int32, (sym(), 3), stride_order=(1, 0)),
        fake_compact(Int64, (sym(), 3), stride_order=(1, 0)),
        fake_compact(Int32, (sym(), 2), stride_order=(1, 0)),
        fake_compact(Int32, (sym(),)),
        fake_compact(Int32, (sym(),)),
        zero_i32,
        256,
        cute.runtime.make_fake_stream(),
        options="--enable-assertions",
    )


def launch_build_group_metadata(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    recipe_a: int,
    recipe_b: int,
    offs: torch.Tensor,
    out: torch.Tensor,
    config: HopperDeepSeekConfig,
    metadata: GroupMetadata,
) -> None:
    b_is_2d = mat_b.dim() == 2
    jagged_n = mat_a.dim() == 3 and b_is_2d
    groups_split_k = b_is_2d and not jagged_n
    # Where a group's data starts inside a 16-byte aligned row, its first
    # element must be aligned too: A and B when offs splits K, C when it splits N.
    if groups_split_k:
        offs_align = 16 // mat_a.element_size()
    elif jagged_n:
        offs_align = 16 // out.element_size()
    else:
        offs_align = 1
    threads_per_block = 256
    _compile_build_group_metadata(
        recipe_a,
        recipe_b,
        mat_a.element_size(),
        out.element_size(),
        config.cluster_m,
        groups_split_k,
        jagged_n,
        offs_align,
    )(
        offs.numel(),
        read_only(offs),
        const_data_ptr(mat_a),
        const_data_ptr(mat_b),
        out.data_ptr(),
        scale_a.numel(),
        scale_b.numel(),
        mat_a.stride(0),
        mat_b.stride(1) if jagged_n else mat_b.stride(0),
        out.stride(1) if jagged_n else out.stride(0),
        config.tile_m,
        config.tile_n,
        mat_a.size(-2),
        mat_b.size(-1),
        mat_a.size(-1),
        metadata.problem_sizes,
        metadata.ptrs_abc,
        metadata.scale_offsets,
        metadata.tile_offsets,
        metadata.total_tiles,
        ceil_div(offs.numel(), threads_per_block),
        stream(offs.device.index),
    )
