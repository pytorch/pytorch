"""WGMMA kernels for SM90 DeepSeek grouped mm."""

import cuda.bindings.driver as cuda  # pyrefly: ignore[missing-import]
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as hopper
from cutlass import BFloat16, Float32, Float8E4M3FN, Int32
from cutlass.cute.nvgpu import warpgroup
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.utils import LayoutEnum

import torch
from torch._meta_registrations import round_up
from torch._native.cutedsl.launch import (
    compile_kernel,
    fake_compact,
    read_only,
    stream,
    sym,
)
from torch._native.instrumentation import instrumented_cutedsl_cache

from ._common import BLOCKWISE_1X128, scale_values_per_group
from .group_meta import GroupMetadata
from .hopper_config import HopperDeepSeekConfig


# Derived from CUTLASS examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/
# dense_gemm_persistent.py, with the two-accumulator promotion of
# dense_gemm_fp8_2xacc.py and the per-group tensormap updates of
# grouped_gemm/grouped_gemm.py.


def _make_fake_matmul_operand(dtype, dim0, dim1):
    return cute.runtime.make_fake_tensor(
        dtype,
        (dim0, dim1),
        stride=(cute.sym_int64(divisibility=16), 1),
        assumed_align=16,
    )


def _make_fake_out_tensor(dtype, m, n, rank3):
    if not rank3:
        return _make_fake_matmul_operand(dtype, m, n)
    # Own symbol: mat_b's leading dim is 1 here.
    return cute.runtime.make_fake_tensor(
        dtype,
        (sym(), m, n),
        stride=(cute.sym_int64(divisibility=16), cute.sym_int64(divisibility=16), 1),
        assumed_align=16,
    )


def _make_fake_batched_operand(dtype, l, dim0, dim1):
    return cute.runtime.make_fake_tensor(
        dtype,
        (l, dim0, dim1),
        stride=(cute.sym_int64(divisibility=16), cute.sym_int64(divisibility=16), 1),
        assumed_align=16,
    )


def _make_fake_mat_b_tensor(dtype, g, k, n):
    return cute.runtime.make_fake_tensor(
        dtype,
        (g, k, n),
        stride=(cute.sym_int64(divisibility=16), 1, cute.sym_int64(divisibility=16)),
        assumed_align=16,
    )


class _DeepSeekWgmmaBase:
    # Set by subclasses; read by the scale/accumulate helpers below.
    small_scale_a: bool
    can_hoist_scale: bool

    def __init__(
        self, recipe_a: int, recipe_b: int, tile_m: int, tile_n: int, tile_k: int = 128
    ):
        self.recipe_a = recipe_a
        self.recipe_b = recipe_b
        self.tile_m = tile_m
        self.tile_n = tile_n
        self.tile_k = tile_k

    @cute.jit
    def _scale_a_value(self, sScaleA, row, scale_a, scale_a_start, scale_a_shift):
        if cutlass.const_expr(self.small_scale_a):
            last = cute.size(scale_a) - 1
            return scale_a[cutlass.min(scale_a_start + row, last)]
        return sScaleA[cutlass.min(row + scale_a_shift, self.tile_m - 1)]

    @cute.jit
    def _apply_scaled(
        self, acc_epi, partial_epi, w_lo, w_hi, tRS_cC, epi_tile_num, epi_tile_layout
    ):
        for epi_idx in cutlass.range_constexpr(epi_tile_num):
            epi_coord = epi_tile_layout.get_hier_coord(epi_idx)
            coord_cur = tRS_cC[(None, None, None, epi_coord[0], epi_coord[1])]
            size_coord = cute.size(cute.filter_zeros(coord_cur))
            for i in cutlass.range_constexpr(size_coord):
                acc_idx = epi_idx * size_coord + i
                w = w_hi if ((i >> 1) & 1) else w_lo
                acc_epi[acc_idx] = acc_epi[acc_idx] + partial_epi[acc_idx] * w

    @cute.jit
    def accumulate_scaled(
        self,
        acc_epi: cute.Tensor,
        partial_epi: cute.Tensor,
        sScaleA: cute.Tensor,
        sScaleB: cute.Tensor,
        scale_a: cute.Tensor,
        scale_a_start: Int32,
        scale_a_shift: Int32,
        scale_b_shift: Int32,
        scale_a128_val: Float32,
        scale_b128_val: Float32,
        tRS_cC: cute.Tensor,
        epi_tile_num: cutlass.Constexpr[int],
        epi_tile_layout,
        row_base: Int32,
    ):
        if cutlass.const_expr(self.can_hoist_scale):
            w_lo = scale_b128_val * self._scale_a_value(
                sScaleA, row_base, scale_a, scale_a_start, scale_a_shift
            )
            w_hi = scale_b128_val * self._scale_a_value(
                sScaleA, row_base + 8, scale_a, scale_a_start, scale_a_shift
            )
            self._apply_scaled(
                acc_epi, partial_epi, w_lo, w_hi, tRS_cC, epi_tile_num, epi_tile_layout
            )
        else:
            for epi_idx in cutlass.range_constexpr(epi_tile_num):
                epi_coord = epi_tile_layout.get_hier_coord(epi_idx)
                coord_cur = tRS_cC[(None, None, None, epi_coord[0], epi_coord[1])]
                coord_flt = cute.filter_zeros(coord_cur)
                size_coord = cute.size(coord_flt)
                for i in cutlass.range_constexpr(size_coord):
                    coord = coord_flt[i]
                    scale_a_val = scale_a128_val
                    if cutlass.const_expr(self.recipe_a == BLOCKWISE_1X128):
                        scale_a_val = self._scale_a_value(
                            sScaleA, coord[0], scale_a, scale_a_start, scale_a_shift
                        )
                    scale_b_val = scale_b128_val
                    if cutlass.const_expr(self.recipe_b == BLOCKWISE_1X128):
                        scale_b_val = sScaleB[
                            cutlass.min(coord[1] + scale_b_shift, self.tile_n - 1)
                        ]
                    acc_idx = epi_idx * size_coord + i
                    acc_epi[acc_idx] = (
                        acc_epi[acc_idx]
                        + partial_epi[acc_idx] * scale_a_val * scale_b_val
                    )


class _DeepSeekPersistentWgmma(_DeepSeekWgmmaBase):
    bytes_per_tensormap = 128
    # offs re-points two of A, B and C per group: A and C when it splits M, B
    # and C when it splits N, A and B when it splits K.
    num_tensormaps = 2
    # Loads read their descriptor asynchronously, so a group must not overwrite
    # the one the previous group's loads may still be using.
    num_tensormap_copies = 2
    _validated_register_budget_tiles = {(64, 64), (64, 128), (128, 64), (128, 128)}
    RASTER_GROUP_N = 8  # raster N-band width; must be a multiple of cluster_n

    def __init__(
        self,
        recipe_a: int,
        recipe_b: int,
        tile_m: int,
        tile_n: int,
        cluster_m: int = 1,
        cluster_n: int = 1,
        tile_k: int = 128,
        ab_stage: int = 4,
        epi_stage: int = 4,
        small_scale_a: bool = False,
        groups_split_k: bool = False,
        batched: bool = False,
        jagged_n: bool = False,
    ):
        super().__init__(recipe_a, recipe_b, tile_m, tile_n, tile_k)
        # cp.async.bulk has no bounds check, so a scale_a shorter than a tile is
        # read from global memory per thread instead of staged.
        self.small_scale_a = small_scale_a
        self.groups_split_k = groups_split_k
        # 3d-3d: no offs, uniform per-batch problem, batch is the L coordinate
        # on all three operands. No group metadata is needed.
        self.batched = batched
        self.jagged_n = jagged_n
        self.dynamic_a = not (batched or jagged_n)
        self.dynamic_b = groups_split_k or jagged_n
        self.dynamic_c = not (batched or groups_split_k)
        if cluster_m != 1:
            raise ValueError(
                "cluster_m must be 1 (only N-direction clustering is implemented)"
            )
        if cluster_n not in (1, 2):
            raise ValueError("cluster_n must be 1 or 2")
        self.cluster_m = cluster_m
        self.cluster_n = cluster_n
        # 2D grid: x indexes CTAs/clusters, y a CTA's rank within its cluster
        # (clusterDim puts the clustered axis on y).
        self.num_mcast_ctas_a = cluster_n
        self.num_mcast_ctas_b = cluster_m
        self.is_a_mcast = cluster_n > 1
        self.is_b_mcast = cluster_m > 1
        self.ab_stage = ab_stage
        self.load_warp_id = 0
        self.num_dma_warp_groups = 1
        self.num_warps_per_warp_group = 4
        self.num_threads_per_warp_group = 128
        if tile_m > 64 and tile_m % 128 != 0:
            raise ValueError(
                f"tile_m={tile_m} enters cooperative MMA mode (tile_m > 64) "
                "without being a multiple of 128; epi_tile's row tiling "
                "truncates output rows silently in that case"
            )
        if (tile_m, tile_n) not in self._validated_register_budget_tiles:
            raise ValueError(
                f"(tile_m={tile_m}, tile_n={tile_n}) has not been profiled "
                "for register spilling under the fixed "
                f"load_register_requirement=40/mma_register_requirement=232 "
                "budget; verify via ncu/cuobjdump before adding it to "
                "_validated_register_budget_tiles"
            )
        if tile_k != 128:
            raise ValueError(
                f"tile_k={tile_k} unsupported: DeepSeek blockwise scale "
                "loading assumes each k_tile is exactly one 128-element "
                "scale block"
            )
        self.atom_layout_mnk = (2, 1, 1) if tile_m > 64 else (1, 1, 1)
        self.num_mma_warp_groups = (
            self.atom_layout_mnk[0] * self.atom_layout_mnk[1] * self.atom_layout_mnk[2]
        )
        self.threads_per_cta = (
            self.num_dma_warp_groups + self.num_mma_warp_groups
        ) * self.num_threads_per_warp_group
        self.load_register_requirement = 40
        self.mma_register_requirement = 232
        self.epi_stage = epi_stage
        self.epi_store_warp_id = (
            self.num_dma_warp_groups * self.num_warps_per_warp_group
        )
        self.num_mma_threads = (
            self.num_mma_warp_groups * self.num_threads_per_warp_group
        )
        self.epi_tile = (128, 32) if self.num_mma_warp_groups > 1 else (64, 32)
        self.can_hoist_scale = (
            recipe_a == BLOCKWISE_1X128
            and recipe_b != BLOCKWISE_1X128
            and self.epi_tile[0] == self.tile_m
        )
        self.epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=self.num_mma_threads
        )
        self.shared_storage = None

    @cute.jit
    def _scale_bases(self, scale_offsets, group, group_m, group_n, k):
        if cutlass.const_expr(self.batched):
            return (
                group * scale_values_per_group(self.recipe_a, group_m, k),
                group * scale_values_per_group(self.recipe_b, group_n, k),
            )
        return scale_offsets[group, 0], scale_offsets[group, 1]

    @cute.jit
    def _scale_index(
        self, recipe: cutlass.Constexpr[int], base, outer, k_tiles, outer_start, k_tile
    ):
        if cutlass.const_expr(recipe == BLOCKWISE_1X128):
            return base + k_tile * outer + outer_start
        return base + outer_start // 128 * round_up(k_tiles, 4) + k_tile

    @cute.jit
    def _staged_scale_start(self, scale, start, tile_size: cutlass.Constexpr[int]):
        # A group's last tile can extend past its scales, and past the tensor for
        # the last group. Moving the copy back keeps it in bounds; both terms stay
        # multiples of 4, which cp.async.bulk's 16-byte alignment needs.
        return cutlass.min(start, cute.size(scale) // 4 * 4 - tile_size)

    @cute.jit
    def _locate_tile(
        self,
        tile,
        tile_offsets,
        problem_sizes,
        uniform_tiles=None,
        uniform_m=None,
        uniform_n=None,
    ):
        # Unlike the example's StaticPersistentGroupTileScheduler, groups are
        # found by binary search over the metadata kernel's tile_offsets.
        if cutlass.const_expr(self.batched):
            group = tile // uniform_tiles
            local_tile = tile - group * uniform_tiles
            group_m = uniform_m
            group_n = uniform_n
        else:
            lo = Int32(0)
            hi = Int32(tile_offsets.shape[0] - 1)
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if tile_offsets[mid] <= tile:
                    lo = mid
                else:
                    hi = mid
            group = lo
            local_tile = tile - tile_offsets[group]
            group_m = problem_sizes[group, 0]
            group_n = problem_sizes[group, 1]
        tiles_n = cute.ceil_div(group_n, self.tile_n)
        # Raster by N-band for L2 locality; falls back to one band if
        # tiles_n isn't divisible. band_width stays a multiple of cluster_n.
        band_width = tiles_n
        if tiles_n % self.RASTER_GROUP_N == 0:
            band_width = self.RASTER_GROUP_N
        tiles_per_band = band_width * cute.ceil_div(group_m, self.tile_m)
        band = local_tile // tiles_per_band
        tile_in_band = local_tile - band * tiles_per_band
        m_tile = tile_in_band // band_width
        n_tile = band * band_width + (tile_in_band - m_tile * band_width)
        return group, group_m, group_n, m_tile, n_tile

    @cute.jit
    def _barrier_wait(self, sync_object, state):
        # Spinning beats try_wait/suspend by ~6% at every timeout hint from 2k
        # to 200k ticks: suspend/resume latency is the cost, not the timeout.
        bar = sync_object.get_barrier(state.index)
        done = cute.arch.mbarrier_try_wait(bar, state.phase)
        while done == 0:
            done = cute.arch.mbarrier_try_wait(bar, state.phase)

    @cute.jit
    def _issue_wgmma(self, tiled_mma, partial, tCrA, tCrB, num_k_blocks, stage_index):
        # Promotes every k_tile rather than every mma_promotion_interval, since
        # the blockwise scales change with each 128-wide K block.
        partial.fill(0.0)
        warpgroup.fence()
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        mma_atom.set(warpgroup.Field.ACCUMULATE, False)
        for k_blk in cutlass.range_constexpr(num_k_blocks):
            coord = (None, None, k_blk, stage_index)
            cute.gemm(mma_atom, partial, tCrA[coord], tCrB[coord], partial)
            mma_atom.set(warpgroup.Field.ACCUMULATE, True)
        warpgroup.commit_group()

    @cute.jit
    def _make_tensor_for_tensormap_update(
        self, ptr_i64, dtype, dim0, dim1, stride0, stride1
    ):
        ptr = cute.make_ptr(dtype, ptr_i64, cute.AddressSpace.gmem, assumed_align=16)
        return cute.make_tensor(
            ptr,
            cute.make_layout(
                (dim0, dim1, Int32(1)), stride=(stride0, stride1, cutlass.Int64(0))
            ),
        )

    def _descriptor_ptr(self, tensormap_manager, tensormaps, bidx, slot, copy):
        return tensormap_manager.get_tensormap_ptr(
            tensormaps[(bidx, slot, copy, None)].iterator
        )

    @cute.jit
    def _stage_scale(
        self,
        scale_copy_atom,
        scale,
        start,
        tile_size: cutlass.Constexpr[int],
        stage,
        full_barrier,
    ):
        src = cute.make_tensor(
            scale.iterator + self._staged_scale_start(scale, start, tile_size),
            cute.make_layout((tile_size,)),
        )
        # elect_one is required: the op emits no lane election, so all 32 lanes
        # would issue the copy and the barrier would get 32x the expected bytes.
        with cute.arch.elect_one():
            cute.copy(scale_copy_atom, src, stage, mbar_ptr=full_barrier)

    @cute.jit
    def _update_descriptor(
        self,
        tensormap_manager,
        tma_atom,
        ptr_i64,
        dtype,
        dim0,
        dim1,
        stride0,
        stride1,
        gmem_ptr,
        smem_ptr,
        warp_id: cutlass.Constexpr[int],
    ):
        real_tensor = self._make_tensor_for_tensormap_update(
            ptr_i64, dtype, dim0, dim1, stride0, stride1
        )
        tensormap_manager.update_tensormap(
            (real_tensor,), (tma_atom,), (gmem_ptr,), warp_id, (smem_ptr,)
        )
        tensormap_manager.fence_tensormap_update(gmem_ptr)

    @cute.jit
    def __call__(
        self,
        mat_a: cute.Tensor,
        mat_b: cute.Tensor,
        scale_a: cute.Tensor,
        scale_b: cute.Tensor,
        scale_offsets: cute.Tensor | None,
        problem_sizes: cute.Tensor | None,
        tile_offsets: cute.Tensor | None,
        total_tiles: cute.Tensor | None,
        ptrs_abc: cute.Tensor | None,
        tensormaps: cute.Tensor | None,
        out: cute.Tensor,
        k: Int32,
        num_ctas: Int32,
        num_blocks: Int32,
        threads_per_block: cutlass.Constexpr[int],
        stream: cuda.CUstream,
    ):
        stride_a_m, stride_a_k = mat_a.stride[0], mat_a.stride[1]
        stride_b_n, stride_b_k = mat_b.stride[2], mat_b.stride[1]
        stride_c_m, stride_c_n = out.stride[0], out.stride[1]
        tiled_mma = hopper.make_trivial_tiled_mma(
            Float8E4M3FN,
            Float8E4M3FN,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            Float32,
            atom_layout_mnk=self.atom_layout_mnk,
            tiler_mn=(64, self.tile_n),
        )
        tile_shape = (self.tile_m, self.tile_n, self.tile_k)
        sA_layout = hopper.make_smem_layout_a(
            LayoutEnum.ROW_MAJOR, tile_shape, mat_a.element_type, self.ab_stage
        )
        sB_layout = hopper.make_smem_layout_b(
            LayoutEnum.ROW_MAJOR, tile_shape, mat_b.element_type, self.ab_stage
        )
        sC_layout = hopper.make_smem_layout_epi(
            out.element_type,
            LayoutEnum.ROW_MAJOR,
            self.epi_tile,
            self.epi_stage,
        )
        mat_a_lmk = cute.make_tensor(
            mat_a.iterator,
            cute.prepend(mat_a.layout, cute.make_layout(1), up_to_rank=3),
        )
        mat_a_mkl = cute.make_tensor(
            mat_a_lmk.iterator,
            cute.select(mat_a_lmk.layout, [1, 2, 0]),
        )
        mat_b_nkl = cute.make_tensor(
            mat_b.iterator,
            cute.select(mat_b.layout, [2, 1, 0]),
        )
        out_lmn = cute.make_tensor(
            out.iterator,
            cute.prepend(out.layout, cute.make_layout(1), up_to_rank=3),
        )
        out_mnl = cute.make_tensor(
            out_lmn.iterator,
            cute.select(out_lmn.layout, [1, 2, 0]),
        )
        sA_stage = cute.slice_(sA_layout, (None, None, 0))
        sB_stage = cute.slice_(sB_layout, (None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.cpasync.make_tiled_tma_atom(
            (
                cute.nvgpu.cpasync.CopyBulkTensorTileG2SMulticastOp()
                if cutlass.const_expr(self.is_a_mcast)
                else cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()
            ),
            mat_a_mkl,
            sA_stage,
            (self.tile_m, self.tile_k),
            num_multicast=(
                self.cluster_n if cutlass.const_expr(self.is_a_mcast) else 1
            ),
        )
        tma_atom_b, tma_tensor_b = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mat_b_nkl,
            sB_stage,
            (self.tile_n, self.tile_k),
        )
        sC_stage = cute.slice_(sC_layout, (None, None, 0))
        tma_atom_c, tma_tensor_c = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(),
            out_mnl,
            sC_stage,
            self.epi_tile,
        )
        copy_atom_r2s = hopper.sm90_get_smem_store_op(
            LayoutEnum.ROW_MAJOR,
            elem_ty_d=out.element_type,
            elem_ty_acc=Float32,
        )
        copy_atom_C = cute.make_copy_atom(
            cute.nvgpu.warp.StMatrix8x8x16bOp(False, 4),
            out.element_type,
        )
        tiled_copy_C = cute.make_tiled_copy_C_atom(copy_atom_C, tiled_mma)
        tiled_copy_r2s = cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_C)

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[
                cutlass.Int64, self.ab_stage * 2
            ]
            tensormap_buffer: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Int64,
                    self.num_tensormaps * self.bytes_per_tensormap // 8,
                ],
                128,
            ]
            sA: cute.struct.Align[
                cute.struct.MemRange[mat_a.element_type, cute.cosize(sA_layout)],
                1024,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[mat_b.element_type, cute.cosize(sB_layout)],
                1024,
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[out.element_type, cute.cosize(sC_layout)],
                1024,
            ]
            sScaleA: cute.struct.Align[
                cute.struct.MemRange[Float32, self.tile_m * self.ab_stage],
                16,
            ]
            sScaleB: cute.struct.Align[
                cute.struct.MemRange[Float32, self.tile_n * self.ab_stage],
                16,
            ]

        cta_layout_mnk = cute.make_layout((self.cluster_m, self.cluster_n, 1))

        self.shared_storage = SharedStorage
        kernel = self.persistent_kernel(
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_c,
            tma_tensor_c,
            scale_a,
            scale_b,
            scale_offsets,
            problem_sizes,
            tile_offsets,
            total_tiles,
            ptrs_abc,
            tensormaps,
            stride_a_m,
            stride_a_k,
            stride_b_n,
            stride_b_k,
            stride_c_m,
            stride_c_n,
            k,
            num_ctas,
            tiled_mma,
            sA_layout,
            sB_layout,
            sC_layout,
            tiled_copy_r2s,
            cta_layout_mnk,
        )
        if cutlass.const_expr(self.is_a_mcast):
            kernel.launch(
                grid=[num_blocks // self.cluster_n, self.cluster_n, 1],
                block=[threads_per_block, 1, 1],
                cluster=(self.cluster_m, self.cluster_n, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )
        else:
            kernel.launch(
                grid=[num_blocks, 1, 1],
                block=[threads_per_block, 1, 1],
                min_blocks_per_mp=1,
                stream=stream,
            )

    @cute.kernel
    def persistent_kernel(
        self,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        scale_a: cute.Tensor,
        scale_b: cute.Tensor,
        scale_offsets: cute.Tensor | None,
        problem_sizes: cute.Tensor | None,
        tile_offsets: cute.Tensor | None,
        total_tiles: cute.Tensor | None,
        ptrs_abc: cute.Tensor | None,
        tensormaps: cute.Tensor | None,
        stride_a_m: cutlass.Int64,
        stride_a_k: cutlass.Int64,
        stride_b_n: cutlass.Int64,
        stride_b_k: cutlass.Int64,
        stride_c_m: cutlass.Int64,
        stride_c_n: cutlass.Int64,
        k: Int32,
        num_ctas: Int32,
        tiled_mma: cute.TiledMma,
        sA_layout,
        sB_layout,
        sC_layout,
        tiled_copy_r2s: cute.TiledCopy,
        cta_layout_mnk: cute.Layout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        warp_group_idx = cute.arch.make_warp_uniform(
            tidx // self.num_threads_per_warp_group
        )
        is_dma_warp_group = warp_group_idx < self.num_dma_warp_groups

        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_c)

        cta_rank_in_cluster = Int32(0)
        if cutlass.const_expr(self.is_a_mcast):
            cidx, _, _ = cute.arch.cluster_idx()
            bidx = cidx * self.cluster_n
            cta_rank_in_cluster = cute.arch.make_warp_uniform(
                cute.arch.block_idx_in_cluster()
            )
            bidx += cta_rank_in_cluster
        cluster_coord_mnk = cta_layout_mnk.get_flat_coord(cta_rank_in_cluster)
        a_mcast_mask = cutlass.Int16(0)
        b_mcast_mask = cutlass.Int16(0)
        if cutlass.const_expr(self.is_a_mcast):
            cta_layout_vmnk = cute.make_layout((1, self.cluster_m, self.cluster_n, 1))
            cluster_coord_vmnk = cta_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
            a_mcast_mask = cute.nvgpu.cpasync.create_tma_multicast_mask(
                cta_layout_vmnk, cluster_coord_vmnk, 2
            )

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        sC = storage.sC.get_tensor(sC_layout.outer, swizzle=sC_layout.inner)
        sScaleA = storage.sScaleA.get_tensor(
            cute.make_layout((self.tile_m, self.ab_stage), stride=(1, self.tile_m))
        )
        sScaleB = storage.sScaleB.get_tensor(
            cute.make_layout((self.tile_n, self.ab_stage), stride=(1, self.tile_n))
        )
        tensormap_manager = utils.TensorMapManager(
            utils.TensorMapUpdateMode.SMEM, self.bytes_per_tensormap
        )
        tensormap_i64_stride = self.bytes_per_tensormap // 8
        desc_smem_ptrs = tuple(
            storage.tensormap_buffer.data_ptr() + i * tensormap_i64_stride
            for i in range(self.num_tensormaps)
        )
        desc_c_ptr = None
        if cutlass.const_expr(self.dynamic_c):
            desc_c_ptr = self._descriptor_ptr(tensormap_manager, tensormaps, bidx, 1, 0)
        # A only ever takes slot 0 and C slot 1; B takes the one that is free.
        b_slot = 1 if self.dynamic_a else 0
        # Acquire-fence any tensormap an earlier launch left in this memory
        # before this launch's first update_tensormap call.
        if cutlass.const_expr(not self.batched):
            for slot in range(self.num_tensormaps):
                for copy in range(self.num_tensormap_copies):
                    tensormap_manager.fence_tensormap_update(
                        self._descriptor_ptr(
                            tensormap_manager, tensormaps, bidx, slot, copy
                        )
                    )

        sA_stage = cute.slice_(sA_layout, (None, None, 0))
        sB_stage = cute.slice_(sB_layout, (None, None, 0))
        scale_bytes = 0
        if cutlass.const_expr(
            self.recipe_a == BLOCKWISE_1X128 and not self.small_scale_a
        ):
            scale_bytes += self.tile_m * 4
        if cutlass.const_expr(self.recipe_b == BLOCKWISE_1X128):
            scale_bytes += self.tile_n * 4
        tma_copy_bytes = (
            cute.size_in_bytes(Float8E4M3FN, sA_stage)
            + cute.size_in_bytes(Float8E4M3FN, sB_stage)
            + scale_bytes
        )
        mcast_size = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mainloop_pipeline_array_ptr.data_ptr(),
            num_stages=self.ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                mcast_size * self.num_mma_warp_groups * self.num_warps_per_warp_group,
            ),
            tx_count=tma_copy_bytes,
            cta_layout_vmnk=cute.make_layout((1, *cta_layout_mnk.shape)),
            defer_sync=True,
        )
        scale_copy_atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyBulkG2SOp(), Float32
        )
        pipeline_init_arrive(
            cluster_shape_mn=(self.cluster_m, self.cluster_n), is_relaxed=True
        )

        gA = cute.local_tile(
            mA_mkl,
            cute.slice_((self.tile_m, self.tile_n, self.tile_k), (None, 0, None)),
            (None, None, None),
        )
        gB = cute.local_tile(
            mB_nkl,
            cute.slice_((self.tile_m, self.tile_n, self.tile_k), (0, None, None)),
            (None, None, None),
        )
        gC = cute.local_tile(
            mC_mnl,
            cute.slice_((self.tile_m, self.tile_n, self.tile_k), (None, None, 0)),
            (None, None, None),
        )
        if cutlass.const_expr(self.is_a_mcast):
            a_cta_layout = cute.make_layout(
                cute.slice_(cta_layout_mnk, (0, None, 0)).shape
            )
            a_cta_crd = cluster_coord_mnk[1]
        else:
            a_cta_layout = cute.make_layout(1)
            a_cta_crd = 0
        tAsA, tAgA = cute.nvgpu.cpasync.tma_partition(
            tma_atom_a,
            a_cta_crd,
            a_cta_layout,
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA, 0, 2),
        )
        tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(
            tma_atom_b,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB, 0, 2),
        )

        pipeline_init_wait(cluster_shape_mn=(self.cluster_m, self.cluster_n))
        if is_dma_warp_group:
            cute.arch.setmaxregister_decrease(self.load_register_requirement)
        else:
            cute.arch.setmaxregister_increase(self.mma_register_requirement)

        tile = bidx
        chunks = cute.ceil_div(k, self.tile_k)
        uniform_m = Int32(0)
        uniform_n = Int32(0)
        uniform_tiles = Int32(1)
        if cutlass.const_expr(not self.batched):
            num_tiles = total_tiles[0]
        else:
            uniform_m = cute.size(mC_mnl, mode=[0])
            uniform_n = cute.size(mC_mnl, mode=[1])
            tiles_m_uniform = cute.ceil_div(uniform_m, self.tile_m)
            tiles_m_uniform = (
                cute.ceil_div(tiles_m_uniform, self.cluster_m) * self.cluster_m
            )
            uniform_tiles = tiles_m_uniform * cute.ceil_div(uniform_n, self.tile_n)
            num_tiles = cute.size(mC_mnl, mode=[2]) * uniform_tiles
        if warp_idx == self.load_warp_id:
            if cutlass.const_expr(self.dynamic_a):
                tensormap_manager.init_tensormap_from_atom(
                    tma_atom_a, desc_smem_ptrs[0], self.load_warp_id
                )
            if cutlass.const_expr(self.dynamic_b):
                tensormap_manager.init_tensormap_from_atom(
                    tma_atom_b, desc_smem_ptrs[b_slot], self.load_warp_id
                )
            producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.ab_stage
            )
            # ab_stage - 1 loads ahead: its empty barrier completes once the most
            # recent load has been consumed.
            drain_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.ab_stage
            )
            for _ in cutlass.range_constexpr(self.ab_stage - 1):
                drain_state.advance()
            loads_since_update = Int32(0)
            desc_copy = Int32(0)
            did_work = tile < num_tiles
            last_group_idx = Int32(-1)
            while tile < num_tiles:
                group, group_m, group_n, m_tile, n_tile = self._locate_tile(
                    tile,
                    tile_offsets,
                    problem_sizes,
                    uniform_tiles,
                    uniform_m,
                    uniform_n,
                )
                group_k = k
                k_tiles = chunks
                if cutlass.const_expr(self.groups_split_k):
                    group_k = problem_sizes[group, 2]
                    k_tiles = cute.ceil_div(group_k, self.tile_k)
                scale_a_base, scale_b_base = self._scale_bases(
                    scale_offsets, group, group_m, group_n, k
                )
                # An operand with a per-group descriptor has a length-1 L axis.
                a_l = Int32(0) if cutlass.const_expr(self.dynamic_a) else group
                b_l = Int32(0) if cutlass.const_expr(self.dynamic_b) else group
                if group != last_group_idx:
                    last_group_idx = group
                    if cutlass.const_expr(not self.batched):
                        # Older loads are complete: their stages were refilled.
                        if loads_since_update < self.ab_stage:
                            self._barrier_wait(
                                mainloop_pipeline.sync_object_empty, drain_state
                            )
                        loads_since_update = Int32(0)
                        desc_copy = 1 - desc_copy
                    if cutlass.const_expr(self.dynamic_a):
                        self._update_descriptor(
                            tensormap_manager,
                            tma_atom_a,
                            ptrs_abc[group, 0],
                            Float8E4M3FN,
                            group_m,
                            group_k,
                            stride_a_m,
                            stride_a_k,
                            self._descriptor_ptr(
                                tensormap_manager, tensormaps, bidx, 0, desc_copy
                            ),
                            desc_smem_ptrs[0],
                            self.load_warp_id,
                        )
                    if cutlass.const_expr(self.dynamic_b):
                        self._update_descriptor(
                            tensormap_manager,
                            tma_atom_b,
                            ptrs_abc[group, 1],
                            Float8E4M3FN,
                            group_n,
                            group_k,
                            stride_b_n,
                            stride_b_k,
                            self._descriptor_ptr(
                                tensormap_manager, tensormaps, bidx, b_slot, desc_copy
                            ),
                            desc_smem_ptrs[b_slot],
                            self.load_warp_id,
                        )
                desc_a = None
                desc_b = None
                if cutlass.const_expr(self.dynamic_a):
                    desc_a = tensormap_manager.get_tensormap_ptr(
                        self._descriptor_ptr(
                            tensormap_manager, tensormaps, bidx, 0, desc_copy
                        ),
                        cute.AddressSpace.generic,
                    )
                if cutlass.const_expr(self.dynamic_b):
                    desc_b = tensormap_manager.get_tensormap_ptr(
                        self._descriptor_ptr(
                            tensormap_manager, tensormaps, bidx, b_slot, desc_copy
                        ),
                        cute.AddressSpace.generic,
                    )
                loads_since_update += k_tiles
                producer_state.reset_count()
                drain_state.reset_count()
                for k_tile in cutlass.range(k_tiles):
                    self._barrier_wait(
                        mainloop_pipeline.sync_object_empty, producer_state
                    )
                    full_barrier = mainloop_pipeline.producer_get_barrier(
                        producer_state
                    )
                    if cutlass.const_expr(
                        self.recipe_a == BLOCKWISE_1X128 and not self.small_scale_a
                    ):
                        scale_a_start = self._scale_index(
                            self.recipe_a,
                            scale_a_base,
                            group_m,
                            k_tiles,
                            m_tile * self.tile_m,
                            k_tile,
                        )
                        self._stage_scale(
                            scale_copy_atom,
                            scale_a,
                            scale_a_start,
                            self.tile_m,
                            sScaleA[(None, producer_state.index)],
                            full_barrier,
                        )
                    if cutlass.const_expr(self.recipe_b == BLOCKWISE_1X128):
                        scale_b_start = self._scale_index(
                            self.recipe_b,
                            scale_b_base,
                            group_n,
                            k_tiles,
                            n_tile * self.tile_n,
                            k_tile,
                        )
                        self._stage_scale(
                            scale_copy_atom,
                            scale_b,
                            scale_b_start,
                            self.tile_n,
                            sScaleB[(None, producer_state.index)],
                            full_barrier,
                        )
                    mainloop_pipeline.sync_object_full.arrive(
                        producer_state.index, mainloop_pipeline.producer_mask
                    )
                    cute.copy(
                        tma_atom_a,
                        tAgA[(None, m_tile, k_tile, a_l)],
                        tAsA[(None, producer_state.index)],
                        tma_bar_ptr=full_barrier,
                        tma_desc_ptr=desc_a,
                        mcast_mask=a_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB[(None, n_tile, k_tile, b_l)],
                        tBsB[(None, producer_state.index)],
                        tma_bar_ptr=full_barrier,
                        tma_desc_ptr=desc_b,
                        mcast_mask=b_mcast_mask,
                    )
                    mainloop_pipeline.producer_commit(producer_state)
                    producer_state.advance()
                    drain_state.advance()
                tile += num_ctas
            if did_work:
                mainloop_pipeline.producer_tail(producer_state)
        elif not is_dma_warp_group:
            mma_warp_group_thread_layout = cute.make_layout(
                self.num_mma_warp_groups, stride=self.num_threads_per_warp_group
            )
            mma_wg_id = warp_group_idx - self.num_dma_warp_groups
            thr_mma = tiled_mma.get_slice(mma_warp_group_thread_layout(mma_wg_id))
            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)
            tCrA = tiled_mma.make_fragment_A(tCsA)
            tCrB = tiled_mma.make_fragment_B(tCsB)
            tCgC = thr_mma.partition_C(gC)
            acc = cute.make_rmem_tensor(tCgC.shape[:3], Float32)
            partial = cute.make_rmem_tensor(tCgC.shape[:3], Float32)
            num_k_blocks = cute.size(tCrA, mode=[2])
            mma_tidx = tidx - self.num_threads_per_warp_group

            cC = cute.make_identity_tensor((self.tile_m, self.tile_n))
            cC_epi = cute.flat_divide(cC, self.epi_tile)
            thr_copy_r2s = tiled_copy_r2s.get_slice(mma_tidx)
            tRS_cC = thr_copy_r2s.partition_S(cC_epi)
            acc_row_base = cute.filter_zeros(tRS_cC[(None, None, None, 0, 0)])[0][0]
            epi_tile_shape = (cute.size(cC_epi, mode=[2]), cute.size(cC_epi, mode=[3]))
            epi_tile_num = cute.size(epi_tile_shape)
            epi_tile_layout = cute.make_layout(
                epi_tile_shape, stride=(epi_tile_shape[1], 1)
            )
            acc_epi = tiled_copy_r2s.retile(acc)
            partial_epi = tiled_copy_r2s.retile(partial)

            read_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.ab_stage
            )
            release_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.ab_stage
            )
            tma_store_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.epi_stage,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    self.num_mma_threads,
                ),
            )
            tiles_executed = Int32(0)
            did_work = tile < num_tiles
            last_group_idx = Int32(-1)
            if warp_idx == self.epi_store_warp_id and cutlass.const_expr(
                self.dynamic_c
            ):
                tensormap_manager.init_tensormap_from_atom(
                    tma_atom_c, desc_smem_ptrs[1], self.epi_store_warp_id
                )
            while tile < num_tiles:
                group, group_m, group_n, m_tile, n_tile = self._locate_tile(
                    tile,
                    tile_offsets,
                    problem_sizes,
                    uniform_tiles,
                    uniform_m,
                    uniform_n,
                )
                k_tiles = chunks
                if cutlass.const_expr(self.groups_split_k):
                    k_tiles = cute.ceil_div(problem_sizes[group, 2], self.tile_k)
                scale_a_base, scale_b_base = self._scale_bases(
                    scale_offsets, group, group_m, group_n, k
                )
                c_l = Int32(0) if cutlass.const_expr(self.dynamic_c) else group
                if group != last_group_idx:
                    last_group_idx = group
                    if cutlass.const_expr(self.dynamic_c):
                        if warp_idx == self.epi_store_warp_id:
                            self._update_descriptor(
                                tensormap_manager,
                                tma_atom_c,
                                ptrs_abc[group, 2],
                                BFloat16,
                                group_m,
                                group_n,
                                stride_c_m,
                                stride_c_n,
                                desc_c_ptr,
                                desc_smem_ptrs[1],
                                self.epi_store_warp_id,
                            )
                        self.epilog_sync_barrier.arrive_and_wait()
                acc.fill(0.0)
                read_state.reset_count()
                release_state.reset_count()
                for k_tile in cutlass.range(k_tiles):
                    self._barrier_wait(mainloop_pipeline.sync_object_full, read_state)
                    self._issue_wgmma(
                        tiled_mma,
                        partial,
                        tCrA,
                        tCrB,
                        num_k_blocks,
                        read_state.index,
                    )
                    scale_a_start = self._scale_index(
                        self.recipe_a,
                        scale_a_base,
                        group_m,
                        k_tiles,
                        m_tile * self.tile_m,
                        k_tile,
                    )
                    scale_b_start = self._scale_index(
                        self.recipe_b,
                        scale_b_base,
                        group_n,
                        k_tiles,
                        n_tile * self.tile_n,
                        k_tile,
                    )
                    scale_a_shift = Int32(0)
                    scale_b_shift = Int32(0)
                    scale_a128_val = Float32(1.0)
                    scale_b128_val = Float32(1.0)
                    if cutlass.const_expr(self.recipe_a != BLOCKWISE_1X128):
                        scale_a128_val = scale_a[scale_a_start]
                    elif cutlass.const_expr(not self.small_scale_a):
                        scale_a_shift = scale_a_start - self._staged_scale_start(
                            scale_a, scale_a_start, self.tile_m
                        )
                    if cutlass.const_expr(self.recipe_b != BLOCKWISE_1X128):
                        scale_b128_val = scale_b[scale_b_start]
                    else:
                        scale_b_shift = scale_b_start - self._staged_scale_start(
                            scale_b, scale_b_start, self.tile_n
                        )
                    warpgroup.wait_group(0)
                    self.accumulate_scaled(
                        acc_epi,
                        partial_epi,
                        sScaleA[(None, read_state.index)],
                        sScaleB[(None, read_state.index)],
                        scale_a,
                        scale_a_start,
                        scale_a_shift,
                        scale_b_shift,
                        scale_a128_val,
                        scale_b128_val,
                        tRS_cC,
                        epi_tile_num,
                        epi_tile_layout,
                        acc_row_base,
                    )
                    mainloop_pipeline.consumer_release(release_state)
                    read_state.advance()
                    release_state.advance()
                self.epilogue_persistent(
                    acc,
                    gC[(None, None, m_tile, n_tile, c_l)],
                    sC,
                    tma_atom_c,
                    tensormap_manager.get_tensormap_ptr(
                        desc_c_ptr, cute.AddressSpace.generic
                    )
                    if cutlass.const_expr(self.dynamic_c)
                    else None,
                    tiled_copy_r2s,
                    mma_tidx,
                    warp_idx,
                    tma_store_pipeline,
                    tiles_executed,
                )
                tiles_executed += 1
                tile += num_ctas
            if did_work:
                tma_store_pipeline.producer_tail()

    @cute.jit
    def epilogue_persistent(
        self,
        acc: cute.Tensor,
        gC: cute.Tensor,
        sC: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        tma_desc_c: cute.Pointer,
        tiled_copy_r2s: cute.TiledCopy,
        tidx: Int32,
        warp_idx: Int32,
        tma_store_pipeline: pipeline.PipelineTmaStore,
        tiles_executed: Int32,
    ):
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
        tRS_sD = thr_copy_r2s.partition_D(sC)
        tRS_rAcc = tiled_copy_r2s.retile(acc)
        rD_shape = cute.shape(thr_copy_r2s.partition_S(sC))
        tRS_rD_layout = cute.make_layout(rD_shape[:3])
        tRS_rD = cute.make_rmem_tensor(tRS_rD_layout.shape, Float32)
        tRS_rD_out = cute.make_rmem_tensor(tRS_rD_layout.shape, BFloat16)
        size_tRS_rD = cute.size(tRS_rD)
        gC_epi = cute.zipped_divide(gC, self.epi_tile)
        epi_tile_num = cute.size(gC_epi, mode=[1])
        epi_tile_shape = gC_epi.shape[1]
        epi_tile_layout = cute.make_layout(
            epi_tile_shape, stride=(epi_tile_shape[1], 1)
        )
        bSG_sD, bSG_gD = cute.nvgpu.cpasync.tma_partition(
            tma_atom_c,
            0,
            cute.make_layout(1),
            cute.group_modes(sC, 0, 2),
            gC_epi,
        )
        for epi_idx in cutlass.range_constexpr(epi_tile_num):
            for epi_v in cutlass.range_constexpr(size_tRS_rD):
                tRS_rD[epi_v] = tRS_rAcc[epi_idx * size_tRS_rD + epi_v]
            tRS_rD_out.store(tRS_rD.load().to(BFloat16))
            epi_buffer = (tiles_executed * epi_tile_num + epi_idx) % cute.size(
                tRS_sD, mode=[3]
            )
            cute.copy(
                tiled_copy_r2s,
                tRS_rD_out,
                tRS_sD[(None, None, None, epi_buffer)],
            )
            cute.arch.fence_proxy("async.shared", space="cta")
            self.epilog_sync_barrier.arrive_and_wait()
            gmem_coord = epi_tile_layout.get_hier_coord(epi_idx)
            if warp_idx == self.epi_store_warp_id:
                cute.copy(
                    tma_atom_c,
                    bSG_sD[(None, epi_buffer)],
                    bSG_gD[(None, gmem_coord)],
                    tma_desc_ptr=tma_desc_c,
                )
                tma_store_pipeline.producer_commit()
                tma_store_pipeline.producer_acquire()
            self.epilog_sync_barrier.arrive_and_wait()


@instrumented_cutedsl_cache(
    "aten::_scaled_grouped_mm_v2",
    key_fn=lambda recipe_a,
    recipe_b,
    tile_m,
    tile_n,
    cluster_m,
    cluster_n,
    tile_k,
    ab_stage,
    epi_stage,
    small_scale_a,
    groups_split_k,
    batched,
    jagged_n: (
        f"deepseek_persistent_wgmma a={recipe_a} b={recipe_b} "
        f"tile={tile_m}x{tile_n}x{tile_k} cluster={cluster_m}x{cluster_n} "
        f"ab_stage={ab_stage} epi_stage={epi_stage} "
        f"small_scale_a={small_scale_a} "
        f"groups_split_k={groups_split_k} batched={batched} "
        f"jagged_n={jagged_n}"
    ),
)
def _compile_deepseek_persistent_wgmma(
    recipe_a: int,
    recipe_b: int,
    tile_m: int,
    tile_n: int,
    cluster_m: int,
    cluster_n: int,
    tile_k: int = 128,
    ab_stage: int = 4,
    epi_stage: int = 4,
    small_scale_a: bool = False,
    groups_split_k: bool = False,
    batched: bool = False,
    jagged_n: bool = False,
):
    kernel = _DeepSeekPersistentWgmma(
        recipe_a,
        recipe_b,
        tile_m,
        tile_n,
        cluster_m,
        cluster_n,
        tile_k=tile_k,
        ab_stage=ab_stage,
        epi_stage=epi_stage,
        small_scale_a=small_scale_a,
        groups_split_k=groups_split_k,
        batched=batched,
        jagged_n=jagged_n,
    )
    zero_i32 = Int32(0)

    m = sym()
    k = sym(16)
    g = sym()
    n = sym()

    group_args = (None,) * 6
    if not batched:
        group_args = (
            fake_compact(Int32, (sym(), 2), stride_order=(1, 0)),
            fake_compact(Int32, (sym(), 3), stride_order=(1, 0)),
            fake_compact(Int32, (sym(),)),
            fake_compact(Int32, (sym(),)),
            fake_compact(cutlass.Int64, (sym(), 3), stride_order=(1, 0)),
            fake_compact(
                cutlass.Int64,
                (
                    sym(),
                    _DeepSeekPersistentWgmma.num_tensormaps,
                    _DeepSeekPersistentWgmma.num_tensormap_copies,
                    _DeepSeekPersistentWgmma.bytes_per_tensormap // 8,
                ),
                stride_order=(3, 2, 1, 0),
            ),
        )

    return compile_kernel(
        kernel,
        _make_fake_batched_operand(Float8E4M3FN, g if batched else sym(), m, k)
        if batched or jagged_n
        else _make_fake_matmul_operand(Float8E4M3FN, m, k),
        _make_fake_mat_b_tensor(Float8E4M3FN, g, k, n),
        fake_compact(Float32, (sym(),), align=16),
        fake_compact(Float32, (sym(),), align=16),
        *group_args,
        _make_fake_out_tensor(BFloat16, m, n, groups_split_k or batched),
        zero_i32,
        zero_i32,
        zero_i32,
        kernel.threads_per_cta,
        cute.runtime.make_fake_stream(),
    )


def launch_deepseek_grouped_wgmma(
    mat_a,
    mat_b,
    scale_a,
    scale_b,
    recipe_a: int,
    recipe_b: int,
    metadata: GroupMetadata | None,
    out,
    config: HopperDeepSeekConfig,
    num_sms: int,
    tile_k: int = 128,
    ab_stage: int = 4,
    epi_stage: int = 4,
) -> None:
    num_blocks = num_sms // config.cluster_n * config.cluster_n
    # 3d-3d has no per-group metadata or descriptors.
    group_args = (None,) * 6
    if metadata is not None:
        tensormaps = torch.empty(
            (
                num_blocks,
                _DeepSeekPersistentWgmma.num_tensormaps,
                _DeepSeekPersistentWgmma.num_tensormap_copies,
                _DeepSeekPersistentWgmma.bytes_per_tensormap // 8,
            ),
            dtype=torch.int64,
            device=mat_a.device,
        )
        group_args = (
            metadata.scale_offsets,
            metadata.problem_sizes,
            metadata.tile_offsets,
            metadata.total_tiles,
            metadata.ptrs_abc,
            tensormaps,
        )
    b_is_2d = mat_b.dim() == 2
    a_is_3d = mat_a.dim() == 3
    small_scale_a = recipe_a == BLOCKWISE_1X128 and scale_a.numel() < config.tile_m
    if b_is_2d:
        # Length-1 L axis, indexed with 0; only the rank has to match.
        mat_b = mat_b.unsqueeze(0)
    _compile_deepseek_persistent_wgmma(
        recipe_a,
        recipe_b,
        config.tile_m,
        config.tile_n,
        config.cluster_m,
        config.cluster_n,
        tile_k,
        ab_stage,
        epi_stage,
        small_scale_a,
        groups_split_k=b_is_2d and not a_is_3d,
        batched=a_is_3d and not b_is_2d,
        jagged_n=a_is_3d and b_is_2d,
    )(
        read_only(mat_a),
        read_only(mat_b),
        read_only(scale_a.view(-1)),
        read_only(scale_b.view(-1)),
        *group_args,
        out,
        mat_a.size(-1),
        num_blocks,
        num_blocks,
        stream(mat_a.device.index),
    )
