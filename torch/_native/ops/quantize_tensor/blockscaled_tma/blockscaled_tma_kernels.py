"""CuTe DSL kernels and compilation for TMA-based block-scaled quantization."""

from collections.abc import Callable

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05

import torch
from torch._native.cutedsl.dtypes import torch2cute
from torch._native.instrumentation import instrumented_cutedsl_cache
from torch._vendor.packaging.version import Version


if Version(cutlass.__version__) >= Version("4.8.0"):
    from cutlass.memory import SmemAllocator
else:
    from cutlass.utils import SmemAllocator

from .blockscaled_tma_layout import _get_qdata_storage_dtype
from .blockscaled_tma_plan import (
    _NVFP4_BLOCK_SIZE,
    _QUANT_ORIENTATION_DIM_K,
    _QUANT_ORIENTATION_DIM_KM,
    _QUANT_ORIENTATION_DIM_M,
)
from .utils import (
    _blockscaled_quantize_group,
    _nvfp4_outer_reciprocal,
    _store_scale_groups_as_uint,
)


_DIM_K_TILE_M_SIZE_128 = 128
_MIN_CTA_WARPS_4 = 4
_MIN_CTA_THREADS_128 = _MIN_CTA_WARPS_4 * 32


@cute.jit
def _load_plane_scale(scale: cute.Tensor, batch_idx: cutlass.Int32):
    if cutlass.const_expr(cute.rank(scale) == 1):
        return scale[batch_idx]
    return scale[cute.idx2crd(batch_idx, scale.shape)]


class _BlockscaledTma:
    r"""Compile-time block-scaled TMA kernel configuration."""

    def __init__(
        self,
        input_element_type: type[cutlass.Numeric],
        tile_m_size: int,
        tile_k_size: int,
        cluster_k: int,
        needs_boundary_masking: bool,
        quant_orientation: int,
        is_square_scaling: bool,
        is_scale_swizzled: bool,
        is_batched: bool,
        quant_block_size: tuple[int, int],
        qdata_dtype: type[cutlass.Numeric],
        use_tma_store: bool,
    ) -> None:
        if quant_block_size not in ((1, 32), _NVFP4_BLOCK_SIZE):
            raise AssertionError(
                f"unsupported quantization block size: {quant_block_size}"
            )
        self.qdata_dtype = qdata_dtype
        self.use_tma_store = use_tma_store
        self.is_nvfp4 = quant_block_size == _NVFP4_BLOCK_SIZE
        self.input_element_type = input_element_type
        self.tile_m_size = tile_m_size
        self.tile_k_size = tile_k_size
        self.cluster_k = cluster_k
        self.needs_boundary_masking = needs_boundary_masking
        self.quant_orientation = quant_orientation
        self.is_square_scaling = is_square_scaling
        self.is_scale_swizzled = is_scale_swizzled
        self.is_batched = is_batched
        self.quant_block_size = quant_block_size

    @cute.kernel
    def kernel(
        self,
        input_tma_atom: cute.CopyAtom,
        input_tma_tensor: cute.Tensor,
        output_k_tma_atom: cute.CopyAtom | None,
        output_k_tma_tensor: cute.Tensor | None,
        output_m_tma_atom: cute.CopyAtom | None,
        output_m_tma_tensor: cute.Tensor | None,
        output_gmem: cute.Tensor | None,
        mScaleKLogical: cute.Tensor | None,
        mScaleMLogical: cute.Tensor | None,
        mPlaneScaleK: cute.Tensor | None,
        mPlaneScaleM: cute.Tensor | None,
        input_smem_layout: cute.ComposedLayout,
        output_k_smem_layout: cute.ComposedLayout | None,
        output_m_smem_layout: cute.ComposedLayout | None,
        data_k_tv_layout: cute.Layout | None,
        output_k_tv_layout: cute.Layout | None,
        M: cutlass.Int64,
        K: cutlass.Int64,
        inner_batch_size: cutlass.Int64,
    ) -> None:
        r"""
        Kernel for MXFP quantization across dim-K, dim-M, and dim-KM.

        High level flow:
          0. create smem scratchpad
             a. both dim-k and dim-m use a tile_m_size * tile_k_size input-typed scratchpad,
             b. dim-k reuses the leading region of 0a for qdata (to save smem)
             c. dim-m additionally uses a qdata scratchpad
          1. load input data with TMA
          2. barrier to wait for (1)
          3. if do_dim_m:
             - read input data from smem and quantize in registers
             - store scale to global memory
             - store qdata to smem scratchpad from 0c
          4. if do_dim_k:
             - read input data from smem and quantize in registers
             - store scale in registers
             - syncthreads for dim-k smem input reads
             - store qdata to smem scratchpad from 0b
          5. synchronize/publish dim-m and dim-k shared-memory output writes
          6. launch and commit each enabled TMA qdata store
          7. if do_dim_k, store scales from registers to global memory
          8. wait for each issuing warp's TMA reads from shared memory to complete

        When packed NVFP4 rows are too narrow for TMA alignment, write qdata
        directly from registers in one 64-bit word per quantization block.

        """

        input_element_type = self.input_element_type
        tile_m_size = cutlass.const_expr(self.tile_m_size)
        tile_k_size = cutlass.const_expr(self.tile_k_size)
        needs_boundary_masking = cutlass.const_expr(self.needs_boundary_masking)
        quant_orientation = cutlass.const_expr(self.quant_orientation)
        is_batched = cutlass.const_expr(self.is_batched)
        is_square_scaling = cutlass.const_expr(self.is_square_scaling)
        is_scale_swizzled = cutlass.const_expr(self.is_scale_swizzled)
        scale_group_size = cutlass.const_expr(self.quant_block_size[1])
        is_nvfp4 = cutlass.const_expr(self.is_nvfp4)
        use_tma_store = cutlass.const_expr(self.use_tma_store)
        qdata_dtype = self.qdata_dtype
        is_packed_fp4_qdata = cutlass.const_expr(qdata_dtype == cutlass.Float4E2M1FN)
        qdata_k_divisor = 2 if cutlass.const_expr(is_packed_fp4_qdata) else 1
        qdata_storage_element_type = (
            cutlass.Uint8
            if cutlass.const_expr(is_packed_fp4_qdata)
            else cutlass.Float8E4M3FN
        )
        qdata_storage_elements_per_group = scale_group_size // qdata_k_divisor
        # Dim-m stages 32 rows; the quantization block size must divide this stage.
        qdata_storage_elements_per_32 = 32 // qdata_k_divisor
        do_dim_k = quant_orientation != _QUANT_ORIENTATION_DIM_M
        do_dim_m = quant_orientation != _QUANT_ORIENTATION_DIM_K

        # bookkeeping
        tidx, _, _ = cute.arch.thread_idx()
        tile_k_idx_i32, tile_m_idx_i32, batch_idx = cute.arch.block_idx()
        tile_k_idx = cutlass.Int64(tile_k_idx_i32)
        tile_m_idx = cutlass.Int64(tile_m_idx_i32)
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if cutlass.const_expr(not needs_boundary_masking):
            M = cute.assume(M, divby=128)
            K = cute.assume(K, divby=128)
        elif cutlass.const_expr(quant_orientation == _QUANT_ORIENTATION_DIM_K):
            K = cute.assume(K, divby=scale_group_size)
        elif cutlass.const_expr(quant_orientation == _QUANT_ORIENTATION_DIM_M):
            M = cute.assume(M, divby=scale_group_size)
            K = cute.assume(K, divby=16)
        else:
            M = cute.assume(M, divby=scale_group_size)
            K = cute.assume(K, divby=scale_group_size)

        # create smem scratchpad
        smem = SmemAllocator()
        input_storage = smem.allocate_array(
            input_element_type, tile_m_size * tile_k_size, byte_alignment=1024
        )
        if cutlass.const_expr(use_tma_store and do_dim_m):
            output_m_storage = smem.allocate_array(
                qdata_storage_element_type,
                tile_m_size * tile_k_size // qdata_k_divisor,
                byte_alignment=1024,
            )
        # Put the small barrier after the 1KB-aligned tile buffers to avoid an otherwise unused 1016B
        # alignment gap at the front of every CTA's shared-memory allocation.
        tma_bar_ptr = smem.allocate_array(cutlass.Int64, 1)

        # create smem barrier for input data TMA load
        if tidx == 0:
            cute.arch.mbarrier_init(tma_bar_ptr, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        # set up TMA machinery
        # Note:
        # * All quant orientations share one input TMA load
        # * Dim-K aliases the input buffer for qdata output, to save smem
        # * Dim-M does not alias the input and has a separate qdata smem buffer
        sInput = cute.make_tensor(
            cute.recast_ptr(
                input_storage, input_smem_layout.inner, dtype=input_element_type
            ),
            input_smem_layout.outer,
        )
        if cutlass.const_expr(is_batched):
            sInputTma = cute.make_tensor(
                sInput.iterator,
                cute.append(
                    cute.append(input_smem_layout.outer, cute.make_layout(1)),
                    cute.make_layout(1),
                ),
            )
            gInput = cute.local_tile(
                input_tma_tensor,
                (tile_m_size, tile_k_size, 1, 1),
                (None, None, None, None),
            )
        else:
            sInputTma = sInput
            gInput = cute.local_tile(
                input_tma_tensor, (tile_m_size, tile_k_size), (None, None)
            )
        tma_rank = cutlass.const_expr(4 if is_batched else 2)
        tInputsInput, tInputgInput = cpasync.tma_partition(
            input_tma_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sInputTma, 0, tma_rank),
            cute.group_modes(gInput, 0, tma_rank),
        )

        if cutlass.const_expr(use_tma_store and do_dim_k):
            sOutputK = cute.make_tensor(
                cute.recast_ptr(
                    input_storage,
                    output_k_smem_layout.inner,
                    dtype=qdata_storage_element_type,
                ),
                output_k_smem_layout.outer,
            )
            if cutlass.const_expr(is_batched):
                sOutputKTma = cute.make_tensor(
                    sOutputK.iterator,
                    cute.append(
                        cute.append(output_k_smem_layout.outer, cute.make_layout(1)),
                        cute.make_layout(1),
                    ),
                )
                gOutputK = cute.local_tile(
                    output_k_tma_tensor,
                    (tile_m_size, tile_k_size // qdata_k_divisor, 1, 1),
                    (None, None, None, None),
                )
            else:
                sOutputKTma = sOutputK
                gOutputK = cute.local_tile(
                    output_k_tma_tensor,
                    (tile_m_size, tile_k_size // qdata_k_divisor),
                    (None, None),
                )
            tOutputsK, tOutputgK = cpasync.tma_partition(
                output_k_tma_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(sOutputKTma, 0, tma_rank),
                cute.group_modes(gOutputK, 0, tma_rank),
            )

        if cutlass.const_expr(use_tma_store and do_dim_m):
            sOutputM = cute.make_tensor(
                cute.recast_ptr(
                    output_m_storage,  # pyrefly: ignore[unbound-name]
                    output_m_smem_layout.inner,
                    dtype=qdata_storage_element_type,
                ),
                output_m_smem_layout.outer,
            )
            if cutlass.const_expr(is_batched):
                sOutputMTma = cute.make_tensor(
                    sOutputM.iterator,
                    cute.append(
                        cute.append(output_m_smem_layout.outer, cute.make_layout(1)),
                        cute.make_layout(1),
                    ),
                )
                gOutputM = cute.local_tile(
                    output_m_tma_tensor,
                    (tile_k_size, tile_m_size // qdata_k_divisor, 1, 1),
                    (None, None, None, None),
                )
            else:
                sOutputMTma = sOutputM
                gOutputM = cute.local_tile(
                    output_m_tma_tensor,
                    (tile_k_size, tile_m_size // qdata_k_divisor),
                    (None, None),
                )
            tOutputsM, tOutputgM = cpasync.tma_partition(
                output_m_tma_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(sOutputMTma, 0, tma_rank),
                cute.group_modes(gOutputM, 0, tma_rank),
            )

        if cutlass.const_expr(is_batched):
            if cutlass.const_expr(do_dim_k):
                mScaleKLogical = mScaleKLogical[(None, None, batch_idx)]
            if cutlass.const_expr(do_dim_m):
                mScaleMLogical = mScaleMLogical[(None, None, batch_idx)]

        if cutlass.const_expr(not use_tma_store and is_batched):
            output_gmem = output_gmem[
                (
                    None,
                    None,
                    batch_idx % inner_batch_size,
                    batch_idx // inner_batch_size,
                )
            ]

        # kick off input data TMA
        if warp == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    tma_bar_ptr,
                    tile_m_size * tile_k_size * input_element_type.width // 8,
                )
            if cutlass.const_expr(is_batched):
                input_tile = (
                    None,
                    tile_m_idx,
                    tile_k_idx,
                    batch_idx % inner_batch_size,
                    batch_idx // inner_batch_size,
                )
            else:
                input_tile = (None, tile_m_idx, tile_k_idx)
            cute.copy(
                input_tma_atom,
                tInputgInput[input_tile],
                tInputsInput,
                tma_bar_ptr=tma_bar_ptr,
            )

        reciprocal_outer_k = reciprocal_outer_m = None
        outer_scale_is_zero_k = outer_scale_is_zero_m = False
        if cutlass.const_expr(is_nvfp4 and do_dim_k):
            outer_k = _load_plane_scale(mPlaneScaleK, batch_idx)
            outer_scale_is_zero_k = outer_k == 0
            reciprocal_outer_k = _nvfp4_outer_reciprocal(outer_k)
        if cutlass.const_expr(is_nvfp4 and do_dim_m):
            outer_m = _load_plane_scale(mPlaneScaleM, batch_idx)
            outer_scale_is_zero_m = outer_m == 0
            reciprocal_outer_m = _nvfp4_outer_reciprocal(outer_m)

        # wait for input data to arrive
        cute.arch.mbarrier_wait(tma_bar_ptr, 0)

        smem_load_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), input_element_type, num_bits_per_copy=128
        )
        smem_store_bits = 128
        smem_store_elements = smem_store_bits // qdata_storage_element_type.width
        smem_store_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            qdata_storage_element_type,
            num_bits_per_copy=smem_store_bits,
        )

        if cutlass.const_expr(do_dim_m):
            # dim_m main pass (for dim_m and dim_km)
            # * read input data from smem and quantize in registers
            # * store scale to global memory
            # * store qdata to smem (to be stored to global memory) with TMA later
            #
            # Note:
            # Each dim-M thread owns one input column and processes every 32-row group. Its transposed
            # qdata uses separate shared memory, so the optional dim-K pass can still read sInput.
            row_blocks = tile_m_size // 32
            groups_per_row_block = 32 // scale_group_size
            scale_groups_m = tile_m_size // scale_group_size
            output_row_m = tile_k_idx * tile_k_size + tidx
            scale_col_m = tile_m_idx * scale_groups_m
            rScaleM = cute.make_rmem_tensor(scale_groups_m, cutlass.Uint8)
            for row_block in cutlass.range_constexpr(row_blocks):
                rQM = cute.make_rmem_tensor(
                    qdata_storage_elements_per_32,
                    qdata_storage_element_type,
                )
                rQMGroups = cute.tiled_divide(rQM, (qdata_storage_elements_per_group,))
                for group in cutlass.range_constexpr(groups_per_row_block):
                    row_start = row_block * 32 + group * scale_group_size
                    rInputM = cute.make_rmem_tensor(
                        scale_group_size, input_element_type
                    )
                    for value in cutlass.range_constexpr(scale_group_size):
                        rInputM[value] = sInput[(row_start + value, tidx)]
                    vm = rInputM.load().to(cutlass.Float32)
                    qdata_m, scale_m = _blockscaled_quantize_group(
                        vm,
                        scale_group_size,
                        is_square_scaling,
                        qdata_dtype,
                        is_nvfp4,
                        reciprocal_outer_m,
                        outer_scale_is_zero_m,
                    )
                    rQMGroups[(None, group)].store(qdata_m)
                    rScaleM[row_block * groups_per_row_block + group] = scale_m.to(
                        cutlass.Uint8
                    )

                if cutlass.const_expr(use_tma_store):
                    rQMVector = cute.tiled_divide(rQM, (smem_store_elements,))
                    sQMVector = cute.tiled_divide(
                        # pyrefly: ignore[unbound-name]
                        sOutputM[(tidx, None)],
                        (smem_store_elements,),
                    )
                    for vec in cutlass.range_constexpr(
                        qdata_storage_elements_per_32 // smem_store_elements
                    ):
                        cute.copy(
                            smem_store_atom,
                            rQMVector[(None, vec)],
                            sQMVector[
                                (
                                    None,
                                    row_block
                                    * (
                                        qdata_storage_elements_per_32
                                        // smem_store_elements
                                    )
                                    + vec,
                                )
                            ],
                        )
                elif output_row_m < K:
                    # Each NVFP4 block occupies one aligned 64-bit output word.
                    packed = cute.recast_tensor(rQM, cutlass.Uint64)
                    for group in cutlass.range_constexpr(groups_per_row_block):
                        col = scale_col_m + row_block * groups_per_row_block + group
                        if col < M // scale_group_size:
                            output_gmem[(output_row_m, col)] = packed[group]

            use_full_tile_m = cutlass.const_expr(not needs_boundary_masking) or (
                (tile_m_idx < M // tile_m_size) & (tile_k_idx < K // tile_k_size)
            )
            if use_full_tile_m:
                _store_scale_groups_as_uint(
                    mScaleMLogical,
                    rScaleM,
                    output_row_m,
                    scale_col_m,
                    scale_groups_m,
                )
            else:
                rScaleMPadded = cute.make_rmem_tensor(scale_groups_m, cutlass.Uint8)
                # pad unused scale entries with zeros
                rScaleMPadded.fill(0)
                if output_row_m < K:
                    for group in cutlass.range_constexpr(scale_groups_m):
                        if scale_col_m + group < M // scale_group_size:
                            rScaleMPadded[group] = rScaleM[group]
                scale_row_m_in_bounds = output_row_m < cute.ceil_div(K, 128) * 128
                if cutlass.const_expr(is_nvfp4 and do_dim_k):
                    scale_row_m_in_bounds = scale_row_m_in_bounds & (
                        scale_col_m // 4 * 64 < M
                    )
                if scale_row_m_in_bounds:
                    _store_scale_groups_as_uint(
                        mScaleMLogical,
                        rScaleMPadded,
                        output_row_m,
                        scale_col_m,
                        scale_groups_m,
                    )

        if cutlass.const_expr(do_dim_k):
            # dim-k main pass (for dim_k and dim_km)
            # * read input data from smem and quantize in registers
            # * keep scale to registers
            # * store qdata in smem, overwriting the first half of input data (to save smem)
            groups_per_row_k = tile_k_size // scale_group_size
            rows_per_stage_k = _MIN_CTA_THREADS_128 // groups_per_row_k
            row_owned_k = tile_m_size == _DIM_K_TILE_M_SIZE_128 or is_nvfp4
            if cutlass.const_expr(row_owned_k):
                threads_per_row_k = _MIN_CTA_THREADS_128 // tile_m_size
                iters = groups_per_row_k // threads_per_row_k
            else:
                iters = tile_m_size // (
                    scale_group_size if is_square_scaling else rows_per_stage_k
                )
            tidfrgInputK = cute.composition(sInput, data_k_tv_layout)
            thrInputGroupsK = tidfrgInputK[(tidx, None)]
            rScaleK = cute.make_rmem_tensor(iters, cutlass.Uint8)
            rQK = cute.make_rmem_tensor(
                qdata_storage_elements_per_group * iters,
                qdata_storage_element_type,
            )
            rQGroupsK = cute.tiled_divide(rQK, (qdata_storage_elements_per_group,))
            for it in cutlass.range_constexpr(iters):
                sGroupK = thrInputGroupsK[((None, it),)]
                rInputK = cute.make_rmem_tensor(scale_group_size, input_element_type)
                input_values_per_copy = 128 // input_element_type.width
                sGroupKVec = cute.tiled_divide(sGroupK, (input_values_per_copy,))
                rInputKVec = cute.tiled_divide(rInputK, (input_values_per_copy,))
                for vec in cutlass.range_constexpr(
                    scale_group_size // input_values_per_copy
                ):
                    cute.copy(
                        smem_load_atom,
                        sGroupKVec[(None, vec)],
                        rInputKVec[(None, vec)],
                    )
                vk = rInputK.load().to(cutlass.Float32)
                qdata_k, scale_k = _blockscaled_quantize_group(
                    vk,
                    scale_group_size,
                    is_square_scaling,
                    qdata_dtype,
                    is_nvfp4,
                    reciprocal_outer_k,
                    outer_scale_is_zero_k,
                )
                rQGroupsK[(None, it)].store(qdata_k)
                rScaleK[it] = scale_k.to(rScaleK.element_type)

            if cutlass.const_expr(use_tma_store):
                # All input reads must finish before the aliased qK view overwrites the input tile.
                cute.arch.sync_threads()
                # pyrefly: ignore[unbound-name]
                tidfrgOutputK = cute.composition(sOutputK, output_k_tv_layout)
                thrOutputGroupsK = tidfrgOutputK[(tidx, None)]
                rQKVector = cute.tiled_divide(rQK, (smem_store_elements,))
                sGroupKVector = cute.tiled_divide(
                    thrOutputGroupsK, (smem_store_elements,)
                )
                for vec in cutlass.range_constexpr(
                    qdata_storage_elements_per_group * iters // smem_store_elements
                ):
                    cute.copy(
                        smem_store_atom,
                        rQKVector[(None, vec)],
                        sGroupKVector[(None, vec)],
                    )

        if cutlass.const_expr(use_tma_store):
            # Publish all enabled qdata writes before launching their TMA transfers.
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
        if cutlass.const_expr(use_tma_store and do_dim_k):
            # kick off dim-k TMA qdata store
            if warp == 0:
                if cutlass.const_expr(is_batched):
                    output_k_tile = (
                        None,
                        tile_m_idx,
                        tile_k_idx,
                        batch_idx % inner_batch_size,
                        batch_idx // inner_batch_size,
                    )
                else:
                    output_k_tile = (None, tile_m_idx, tile_k_idx)
                cute.copy(
                    output_k_tma_atom,
                    tOutputsK,  # pyrefly: ignore[unbound-name]
                    tOutputgK[output_k_tile],  # pyrefly: ignore[unbound-name]
                )
                cute.arch.cp_async_bulk_commit_group()
        if cutlass.const_expr(use_tma_store and do_dim_m):
            if warp == 0:
                if cutlass.const_expr(is_batched):
                    output_m_tile = (
                        None,
                        tile_k_idx,
                        tile_m_idx,
                        batch_idx % inner_batch_size,
                        batch_idx // inner_batch_size,
                    )
                else:
                    output_m_tile = (None, tile_k_idx, tile_m_idx)
                cute.copy(
                    output_m_tma_atom,
                    tOutputsM,  # pyrefly: ignore[unbound-name]
                    tOutputgM[output_m_tile],  # pyrefly: ignore[unbound-name]
                )
                cute.arch.cp_async_bulk_commit_group()

        if cutlass.const_expr(do_dim_k):
            # do the dim-k scale write (overlaps with qdata TMA store)
            use_full_tile_k = cutlass.const_expr(not needs_boundary_masking) or (
                (tile_m_idx < M // tile_m_size) & (tile_k_idx < K // tile_k_size)
            )
            if cutlass.const_expr(row_owned_k):  # pyrefly: ignore[unbound-name]
                # pyrefly: ignore[unbound-name]
                input_row_k = tile_m_idx * tile_m_size + tidx // threads_per_row_k
                scale_col_k = (
                    # pyrefly: ignore[unbound-name]
                    tile_k_idx * groups_per_row_k + (tidx % threads_per_row_k) * iters
                )
                if cutlass.const_expr(not use_tma_store):
                    # pyrefly: ignore[unbound-name]
                    packed = cute.recast_tensor(rQK, cutlass.Uint64)
                    if input_row_k < M:
                        for it in cutlass.range_constexpr(iters):
                            col = scale_col_k + it
                            if col < K // scale_group_size:
                                output_gmem[(input_row_k, col)] = packed[it]
                if cutlass.const_expr(not is_scale_swizzled):
                    compact_scale_cols = K // scale_group_size
                    if use_full_tile_k and compact_scale_cols % iters == 0:
                        _store_scale_groups_as_uint(
                            mScaleKLogical,
                            rScaleK,  # pyrefly: ignore[unbound-name]
                            input_row_k,
                            scale_col_k,
                            iters,
                        )
                    elif input_row_k < M:
                        for it in cutlass.range_constexpr(iters):
                            col = scale_col_k + it
                            if col < compact_scale_cols:
                                # pyrefly: ignore[unbound-name]
                                mScaleKLogical[(input_row_k, col)] = rScaleK[it]
                elif use_full_tile_k:
                    _store_scale_groups_as_uint(
                        mScaleKLogical,
                        rScaleK,  # pyrefly: ignore[unbound-name]
                        input_row_k,
                        scale_col_k,
                        iters,
                    )
                elif cutlass.const_expr(is_scale_swizzled):
                    rScaleKPadded = cute.make_rmem_tensor(iters, cutlass.Uint8)
                    rScaleKPadded.fill(0)
                    if input_row_k < M:
                        for it in cutlass.range_constexpr(iters):
                            if scale_col_k + it < K // scale_group_size:
                                # pyrefly: ignore[unbound-name]
                                rScaleKPadded[it] = rScaleK[it]
                    store_scales = True
                    if cutlass.const_expr(is_nvfp4 and do_dim_m):
                        store_scales = scale_col_k // 4 * (scale_group_size * 4) < K
                    if store_scales:
                        _store_scale_groups_as_uint(
                            mScaleKLogical,
                            rScaleKPadded,
                            input_row_k,
                            scale_col_k,
                            iters,
                        )

                if cutlass.const_expr(needs_boundary_masking and is_scale_swizzled):
                    s_num_col_blk_k = cute.ceil_div(K, scale_group_size * 4)
                    grid_n = cute.ceil_div(K, tile_k_size)
                    covered_groups = grid_n * groups_per_row_k
                    if covered_groups < s_num_col_blk_k * 4:
                        if tile_k_idx == grid_n - 1:
                            for offset in cutlass.range_constexpr(3):
                                col = covered_groups + offset
                                if col < s_num_col_blk_k * 4:
                                    mScaleKLogical[(input_row_k, col)] = cutlass.Uint8(
                                        0
                                    )
            else:
                # Short tiles distribute (row, quantization group) pairs across all threads. The fused 1D path
                # is group-major; square scaling is warp/block-major. Both need individual scale stores
                # because their slots are strided across rows.
                if cutlass.const_expr(is_square_scaling):
                    local_group_k = tidx // scale_group_size
                    local_row_k = tidx % scale_group_size
                    row_step_k = scale_group_size
                else:
                    # pyrefly: ignore[unbound-name]
                    local_group_k = tidx % groups_per_row_k
                    local_row_k = tidx // groups_per_row_k
                    # pyrefly: ignore[unbound-name]
                    row_step_k = rows_per_stage_k
                # pyrefly: ignore[unbound-name]
                for it in cutlass.range_constexpr(iters):
                    input_row_k = (
                        tile_m_idx * tile_m_size + local_row_k + it * row_step_k
                    )
                    # pyrefly: ignore[unbound-name]
                    scale_col_k = tile_k_idx * groups_per_row_k + local_group_k
                    if cutlass.const_expr(not is_scale_swizzled):
                        if input_row_k < M:
                            if scale_col_k < K // scale_group_size:
                                # pyrefly: ignore[unbound-name]
                                mScaleKLogical[(input_row_k, scale_col_k)] = rScaleK[it]
                    elif use_full_tile_k:
                        # pyrefly: ignore[unbound-name]
                        mScaleKLogical[(input_row_k, scale_col_k)] = rScaleK[it]
                    else:
                        scale_k = cutlass.Uint8(0)
                        if input_row_k < M:
                            if scale_col_k < K // scale_group_size:
                                scale_k = rScaleK[it]  # pyrefly: ignore[unbound-name]
                        mScaleKLogical[(input_row_k, scale_col_k)] = scale_k

        # TMA store groups are thread-local. Drain each issuing warp before the CTA's shared-memory
        # source buffers go out of scope; the read-only wait need not wait for global writes.
        if cutlass.const_expr(use_tma_store and do_dim_k):
            if warp == 0:
                cute.arch.cp_async_bulk_wait_group(0, read=True)
        if cutlass.const_expr(use_tma_store and do_dim_m):
            if warp == 0:
                cute.arch.cp_async_bulk_wait_group(0, read=True)

    @cute.jit
    def __call__(
        self,
        mInput: cute.Tensor,
        mOutputK: cute.Tensor | None,
        mScaleK: cute.Tensor | None,
        mOutputM: cute.Tensor | None,
        mScaleM: cute.Tensor | None,
        mPlaneScaleK: cute.Tensor | None,
        mPlaneScaleM: cute.Tensor | None,
        stream: cuda.CUstream,
        M: cutlass.Int64,
        K: cutlass.Int64,
        grid_m: cutlass.Int32,
        grid_k: cutlass.Int32,
    ) -> None:
        tile_m_size = cutlass.const_expr(self.tile_m_size)
        tile_k_size = cutlass.const_expr(self.tile_k_size)
        cluster_k = cutlass.const_expr(self.cluster_k)
        quant_orientation = cutlass.const_expr(self.quant_orientation)
        is_batched = cutlass.const_expr(self.is_batched)
        is_square_scaling = cutlass.const_expr(self.is_square_scaling)
        is_scale_swizzled = cutlass.const_expr(self.is_scale_swizzled)
        scale_group_size = cutlass.const_expr(self.quant_block_size[1])
        is_nvfp4 = cutlass.const_expr(self.is_nvfp4)
        use_tma_store = cutlass.const_expr(self.use_tma_store)
        qdata_dtype = self.qdata_dtype
        is_packed_fp4_qdata = cutlass.const_expr(qdata_dtype == cutlass.Float4E2M1FN)
        qdata_k_divisor = 2 if cutlass.const_expr(is_packed_fp4_qdata) else 1
        qdata_storage_element_type = (
            cutlass.Uint8
            if cutlass.const_expr(is_packed_fp4_qdata)
            else cutlass.Float8E4M3FN
        )
        qdata_storage_elements_per_group = scale_group_size // qdata_k_divisor

        do_dim_k = quant_orientation != _QUANT_ORIENTATION_DIM_M
        do_dim_m = quant_orientation != _QUANT_ORIENTATION_DIM_K

        if cutlass.const_expr(is_batched):
            batch_count = mInput.shape[2] * mInput.shape[3]
        else:
            batch_count = 1

        if cutlass.const_expr(quant_orientation == _QUANT_ORIENTATION_DIM_K):
            if cutlass.const_expr(mOutputK is None):
                raise AssertionError("expected mOutputK, got None")
            if cutlass.const_expr(mScaleK is None):
                raise AssertionError("expected mScaleK, got None")
        elif cutlass.const_expr(quant_orientation == _QUANT_ORIENTATION_DIM_M):
            if cutlass.const_expr(mOutputM is None):
                raise AssertionError("expected mOutputM, got None")
            if cutlass.const_expr(mScaleM is None):
                raise AssertionError("expected mScaleM, got None")
        else:
            if cutlass.const_expr(quant_orientation != _QUANT_ORIENTATION_DIM_KM):
                raise AssertionError(f"expected dim-KM, got {quant_orientation}")
            if cutlass.const_expr(mOutputK is None):
                raise AssertionError("expected mOutputK, got None")
            if cutlass.const_expr(mScaleK is None):
                raise AssertionError("expected mScaleK, got None")
            if cutlass.const_expr(mOutputM is None):
                raise AssertionError("expected mOutputM, got None")
            if cutlass.const_expr(mScaleM is None):
                raise AssertionError("expected mScaleM, got None")

        if cutlass.const_expr(quant_orientation == _QUANT_ORIENTATION_DIM_M):
            # Keep the kernel argument type uniform while retaining the original unswizzled dim-M
            # address mapping.
            input_smem_layout = cute.make_composed_layout(
                cute.make_swizzle(0, 0, 0),
                0,
                cute.make_layout((tile_m_size, tile_k_size), stride=(tile_k_size, 1)),
            )
        else:
            # Keep each 128-bit row vector intact while XORing row bits into the shared-memory bank
            # selection. This targets the dim-K phase's 16-way row-read conflicts.
            use_k_sw64 = (
                quant_orientation == _QUANT_ORIENTATION_DIM_K and tile_k_size == 32
            )
            input_smem_kind = (
                tcgen05.SmemLayoutAtomKind.K_SW64
                if cutlass.const_expr(use_k_sw64)
                else tcgen05.SmemLayoutAtomKind.K_SW128
            )
            input_smem_atom = tcgen05.make_smem_layout_atom(
                input_smem_kind, mInput.element_type
            )
            input_smem_layout = cute.coalesce(
                cute.tile_to_shape(
                    input_smem_atom, (tile_m_size, tile_k_size), order=(0, 1)
                ),
                target_profile=(1, 1),
            )

        if cutlass.const_expr(is_batched):
            input_tma_smem_layout = cute.append(
                cute.append(input_smem_layout, cute.make_layout(1)),
                cute.make_layout(1),
            )
        else:
            input_tma_smem_layout = input_smem_layout
        input_tma_atom, input_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mInput,
            input_tma_smem_layout,
            (tile_m_size, tile_k_size, 1, 1)
            if cutlass.const_expr(is_batched)
            else (tile_m_size, tile_k_size),
        )

        if cutlass.const_expr(do_dim_k):
            if cutlass.const_expr(is_nvfp4):
                output_k_smem_kind = (
                    tcgen05.SmemLayoutAtomKind.K_SW64
                    if cutlass.const_expr(tile_k_size == 128 or do_dim_m)
                    else tcgen05.SmemLayoutAtomKind.K_SW32
                )
                output_k_smem_atom = tcgen05.make_smem_layout_atom(
                    output_k_smem_kind, qdata_storage_element_type
                )
                output_k_smem_layout = cute.coalesce(
                    cute.tile_to_shape(
                        output_k_smem_atom,
                        (tile_m_size, tile_k_size // 2),
                        order=(0, 1),
                    ),
                    target_profile=(1, 1),
                )
            elif cutlass.const_expr(is_packed_fp4_qdata):
                output_k_smem_layout = cute.make_composed_layout(
                    cute.make_swizzle(0, 0, 0),
                    0,
                    cute.make_layout(
                        (tile_m_size, tile_k_size // 2), stride=(tile_k_size // 2, 1)
                    ),
                )
            else:
                if cutlass.const_expr(quant_orientation == _QUANT_ORIENTATION_DIM_K):
                    if cutlass.const_expr(tile_k_size == 32):
                        output_k_smem_kind = tcgen05.SmemLayoutAtomKind.K_SW32
                    elif cutlass.const_expr(tile_k_size == 64):
                        output_k_smem_kind = tcgen05.SmemLayoutAtomKind.K_SW64
                    else:
                        output_k_smem_kind = tcgen05.SmemLayoutAtomKind.K_SW128
                else:
                    output_k_smem_kind = tcgen05.SmemLayoutAtomKind.K_SW128
                output_k_smem_atom = tcgen05.make_smem_layout_atom(
                    output_k_smem_kind, qdata_storage_element_type
                )
                output_k_smem_layout = cute.coalesce(
                    cute.tile_to_shape(
                        output_k_smem_atom,
                        (tile_m_size, tile_k_size),
                        order=(0, 1),
                    ),
                    target_profile=(1, 1),
                )
            if cutlass.const_expr(is_batched):
                output_k_tma_smem_layout = cute.append(
                    cute.append(output_k_smem_layout, cute.make_layout(1)),
                    cute.make_layout(1),
                )
            else:
                output_k_tma_smem_layout = output_k_smem_layout
            if cutlass.const_expr(use_tma_store):
                output_k_tma_atom, output_k_tma_tensor = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileS2GOp(),
                    mOutputK,
                    output_k_tma_smem_layout,
                    (tile_m_size, tile_k_size // qdata_k_divisor, 1, 1)
                    if cutlass.const_expr(is_batched)
                    else (tile_m_size, tile_k_size // qdata_k_divisor),
                )
            else:
                output_k_tma_atom = None
                output_k_tma_tensor = None

            if cutlass.const_expr(is_scale_swizzled):
                s_num_row_blk_k = cute.ceil_div(M, 128)
                s_num_col_blk_k = cute.ceil_div(K, scale_group_size * 4)
                scale_k_row_block_stride = cutlass.Int64(s_num_col_blk_k) * 32 * 16
                scale_k_layout = cute.make_layout(
                    ((32, 4, s_num_row_blk_k), (4, s_num_col_blk_k)),
                    stride=((16, 4, scale_k_row_block_stride), (1, 32 * 16)),
                )
                if cutlass.const_expr(is_batched):
                    scale_k_layout = cute.append(
                        scale_k_layout,
                        cute.make_layout(
                            batch_count,
                            stride=s_num_row_blk_k * s_num_col_blk_k * 32 * 16,
                        ),
                    )
                mScaleKLogical = cute.make_tensor(mScaleK.iterator, scale_k_layout)
            else:
                scale_k_cols = K // scale_group_size
                scale_k_layout = cute.make_layout(
                    (M, scale_k_cols), stride=(scale_k_cols, 1)
                )
                if cutlass.const_expr(is_batched):
                    scale_k_layout = cute.append(
                        scale_k_layout,
                        cute.make_layout(batch_count, stride=M * scale_k_cols),
                    )
                mScaleKLogical = cute.make_tensor(mScaleK.iterator, scale_k_layout)

            groups_per_row_k = tile_k_size // scale_group_size
            row_owned_k = tile_m_size == _DIM_K_TILE_M_SIZE_128 or is_nvfp4
            if cutlass.const_expr(row_owned_k):
                threads_per_row_k = _MIN_CTA_THREADS_128 // tile_m_size
                groups_per_thread_k = groups_per_row_k // threads_per_row_k
                data_k_tv_layout = cute.make_layout(
                    (
                        (threads_per_row_k, tile_m_size),
                        (scale_group_size, groups_per_thread_k),
                    ),
                    stride=(
                        (
                            tile_m_size * scale_group_size * groups_per_thread_k,
                            1,
                        ),
                        (tile_m_size, tile_m_size * scale_group_size),
                    ),
                )
                output_k_tv_layout = cute.make_layout(
                    (
                        (threads_per_row_k, tile_m_size),
                        (
                            qdata_storage_elements_per_group,
                            groups_per_thread_k,
                        ),
                    ),
                    stride=(
                        (
                            tile_m_size
                            * qdata_storage_elements_per_group
                            * groups_per_thread_k,
                            1,
                        ),
                        (
                            tile_m_size,
                            tile_m_size * qdata_storage_elements_per_group,
                        ),
                    ),
                )
            elif cutlass.const_expr(is_square_scaling):
                square_row_blocks = tile_m_size // scale_group_size
                data_k_tv_layout = cute.make_layout(
                    (
                        (scale_group_size, groups_per_row_k),
                        (scale_group_size, square_row_blocks),
                    ),
                    stride=(
                        (1, tile_m_size * scale_group_size),
                        (tile_m_size, scale_group_size),
                    ),
                )
                output_k_tv_layout = cute.make_layout(
                    (
                        (scale_group_size, groups_per_row_k),
                        (
                            qdata_storage_elements_per_group,
                            square_row_blocks,
                        ),
                    ),
                    stride=(
                        (
                            1,
                            tile_m_size * qdata_storage_elements_per_group,
                        ),
                        (tile_m_size, scale_group_size),
                    ),
                )
            else:
                rows_per_stage = _MIN_CTA_THREADS_128 // groups_per_row_k
                row_blocks = tile_m_size // rows_per_stage
                data_k_tv_layout = cute.make_layout(
                    (
                        (groups_per_row_k, rows_per_stage),
                        (scale_group_size, row_blocks),
                    ),
                    stride=(
                        (tile_m_size * scale_group_size, 1),
                        (tile_m_size, rows_per_stage),
                    ),
                )
                output_k_tv_layout = cute.make_layout(
                    (
                        (groups_per_row_k, rows_per_stage),
                        (qdata_storage_elements_per_group, row_blocks),
                    ),
                    stride=(
                        (tile_m_size * qdata_storage_elements_per_group, 1),
                        (tile_m_size, rows_per_stage),
                    ),
                )
        else:
            output_k_smem_layout = None
            output_k_tma_atom = None
            output_k_tma_tensor = None
            mScaleKLogical = None
            data_k_tv_layout = None
            output_k_tv_layout = None

        if cutlass.const_expr(do_dim_m):
            if cutlass.const_expr(is_nvfp4 and tile_m_size != 32):
                output_m_smem_kind = (
                    tcgen05.SmemLayoutAtomKind.K_SW64
                    if cutlass.const_expr(tile_m_size == 128)
                    else tcgen05.SmemLayoutAtomKind.K_SW32
                )
                output_m_smem_atom = tcgen05.make_smem_layout_atom(
                    output_m_smem_kind, qdata_storage_element_type
                )
                output_m_smem_layout = cute.coalesce(
                    cute.tile_to_shape(
                        output_m_smem_atom,
                        (tile_k_size, tile_m_size // 2),
                        order=(0, 1),
                    ),
                    target_profile=(1, 1),
                )
            else:
                output_m_smem_layout = cute.make_composed_layout(
                    cute.make_swizzle(0, 0, 0),
                    0,
                    cute.make_layout(
                        (tile_k_size, tile_m_size // qdata_k_divisor),
                        stride=(tile_m_size // qdata_k_divisor, 1),
                    ),
                )
            if cutlass.const_expr(is_batched):
                output_m_tma_smem_layout = cute.append(
                    cute.append(output_m_smem_layout, cute.make_layout(1)),
                    cute.make_layout(1),
                )
            else:
                output_m_tma_smem_layout = output_m_smem_layout
            if cutlass.const_expr(use_tma_store):
                output_m_tma_atom, output_m_tma_tensor = cpasync.make_tiled_tma_atom(
                    cpasync.CopyBulkTensorTileS2GOp(),
                    mOutputM,
                    output_m_tma_smem_layout,
                    (tile_k_size, tile_m_size // qdata_k_divisor, 1, 1)
                    if cutlass.const_expr(is_batched)
                    else (tile_k_size, tile_m_size // qdata_k_divisor),
                )
            else:
                output_m_tma_atom = None
                output_m_tma_tensor = None

            s_num_row_blk_m = cute.ceil_div(K, 128)
            s_num_col_blk_m = cute.ceil_div(M, scale_group_size * 4)
            scale_m_row_block_stride = cutlass.Int64(s_num_col_blk_m) * 32 * 16
            scale_m_layout = cute.make_layout(
                ((32, 4, s_num_row_blk_m), (4, s_num_col_blk_m)),
                stride=((16, 4, scale_m_row_block_stride), (1, 32 * 16)),
            )
            if cutlass.const_expr(is_batched):
                scale_m_layout = cute.append(
                    scale_m_layout,
                    cute.make_layout(
                        batch_count,
                        stride=s_num_row_blk_m * s_num_col_blk_m * 32 * 16,
                    ),
                )
            mScaleMLogical = cute.make_tensor(mScaleM.iterator, scale_m_layout)
        else:
            output_m_smem_layout = None
            output_m_tma_atom = None
            output_m_tma_tensor = None
            mScaleMLogical = None

        output_gmem = None
        if cutlass.const_expr(not use_tma_store):
            output = mOutputK if cutlass.const_expr(do_dim_k) else mOutputM
            output_gmem = cute.recast_tensor(output, cutlass.Uint64)

        kernel = self.kernel(
            input_tma_atom,
            input_tma_tensor,
            output_k_tma_atom,
            output_k_tma_tensor,
            output_m_tma_atom,
            output_m_tma_tensor,
            output_gmem,
            mScaleKLogical,
            mScaleMLogical,
            mPlaneScaleK,
            mPlaneScaleM,
            input_smem_layout,
            output_k_smem_layout,
            output_m_smem_layout,
            data_k_tv_layout,
            output_k_tv_layout,
            M,
            K,
            mInput.shape[2] if cutlass.const_expr(is_batched) else 1,
        )
        grid = (grid_k, grid_m, batch_count)
        block_threads = max(_MIN_CTA_THREADS_128, tile_k_size)
        block = (block_threads, 1, 1)
        if cutlass.const_expr(is_nvfp4):
            launch_cluster = (
                (cluster_k, 1, 1)
                if cutlass.const_expr(
                    quant_orientation == _QUANT_ORIENTATION_DIM_K or cluster_k != 1
                )
                else None
            )
        elif cutlass.const_expr(
            quant_orientation == _QUANT_ORIENTATION_DIM_KM and tile_m_size != 32
        ):
            # A degenerate cluster constrains residency for this larger two-output
            # specialization; an ordinary launch lets Blackwell keep nine CTAs resident per SM.
            launch_cluster = None
        else:
            # K-major scheduling keeps adjacent row-major input columns together.
            launch_cluster = (cluster_k, 1, 1)
        kernel.launch(grid=grid, block=block, cluster=launch_cluster, stream=stream)


def _make_dynamic_matrix_fake(
    dtype: type[cutlass.Numeric], is_batched: bool, divisibility: int = 16
) -> cute.Tensor:
    r"""_make_dynamic_matrix_fake(dtype, is_batched, divisibility=16) -> cute.Tensor

    Match a 16-byte-aligned matrix with a stride-1 inner axis and
    the requested divisibility for its width and outer strides.
    For batched matrices, ``_blockscaled_tma_impl_on_current_device`` permutes
    canonical (B0, rows, B1, cols) operands with ``permute(1, 3, 2, 0)``.
    The fake matches (rows, cols, B1, B0), with stride 1 along cols and
    the same divisibility elsewhere. For the input this is (M, K, B1, B0);
    the kernel reads the batch count from ``mInput.shape[2] * mInput.shape[3]``.
    """
    if is_batched:
        return cute.runtime.make_fake_tensor(
            dtype,
            (
                cute.sym_int64(),
                cute.sym_int64(divisibility=divisibility),
                cute.sym_int64(),
                cute.sym_int64(),
            ),
            stride=(
                cute.sym_int64(divisibility=divisibility),
                1,
                cute.sym_int64(divisibility=divisibility),
                cute.sym_int64(divisibility=divisibility),
            ),
            assumed_align=16,
        )
    return cute.runtime.make_fake_tensor(
        dtype,
        (cute.sym_int64(), cute.sym_int64(divisibility=divisibility)),
        stride=(cute.sym_int64(divisibility=divisibility), 1),
        assumed_align=16,
    )


def _make_dynamic_scale_fake() -> cute.Tensor:
    """Match the compact, padded byte-scale allocation used by the runtime wrapper."""
    return cute.runtime.make_fake_tensor(
        cutlass.Uint8,
        (cute.sym_int64(divisibility=512),),
        stride=(1,),
        assumed_align=4,
    )


def _make_dynamic_compact_scale_fake() -> cute.Tensor:
    """Match the flat allocation backing a compact scale output."""
    return cute.runtime.make_fake_tensor(
        cutlass.Uint8,
        (cute.sym_int64(),),
        stride=(1,),
        assumed_align=4,
    )


def _blockscaled_tma_compile_log_key(
    input_dtype: torch.dtype,
    tile_m_size: int,
    tile_k_size: int,
    cluster_k: int,
    needs_boundary_masking: bool,
    quant_orientation: int,
    is_square_scaling: bool,
    is_scale_swizzled: bool,
    is_batched: bool,
    quant_block_size: tuple[int, int],
    qdata_dtype: torch.dtype,
    plane_scale_rank: int,
    use_tma_store: bool,
) -> str:
    return (
        f"dtype={input_dtype} orientation={quant_orientation} "
        f"tile={tile_m_size}x{tile_k_size} cluster_k={cluster_k} "
        f"masking={needs_boundary_masking} rounding=RTNE "
        f"square={is_square_scaling} scale_swizzled={is_scale_swizzled} "
        f"is_batched={is_batched} quant_block_size={quant_block_size} qdata_dtype={qdata_dtype} "
        f"plane_scale_rank={plane_scale_rank} use_tma_store={use_tma_store}"
    )


@instrumented_cutedsl_cache(
    "torch._native::blockscaled_tma",
    key_fn=_blockscaled_tma_compile_log_key,
)
def _compile_blockscaled_tma(
    input_dtype: torch.dtype,
    tile_m_size: int,
    tile_k_size: int,
    cluster_k: int,
    needs_boundary_masking: bool,
    quant_orientation: int,
    is_square_scaling: bool,
    is_scale_swizzled: bool,
    is_batched: bool,
    quant_block_size: tuple[int, int],
    qdata_dtype: torch.dtype,
    plane_scale_rank: int,
    use_tma_store: bool,
) -> Callable[..., None]:
    input_element_type = torch2cute[input_dtype]
    qdata_types = {
        torch.float4_e2m1fn_x2: cutlass.Float4E2M1FN,
        torch.float8_e4m3fn: cutlass.Float8E4M3FN,
        torch.uint8: cutlass.Uint8,
    }
    qdata_element_type = qdata_types[qdata_dtype]
    qdata_storage_element_type = qdata_types[_get_qdata_storage_dtype(qdata_dtype)]
    do_dim_k = quant_orientation != _QUANT_ORIENTATION_DIM_M
    do_dim_m = quant_orientation != _QUANT_ORIENTATION_DIM_K

    operation = _BlockscaledTma(
        input_element_type,
        tile_m_size,
        tile_k_size,
        cluster_k,
        needs_boundary_masking,
        quant_orientation,
        is_square_scaling,
        is_scale_swizzled,
        is_batched,
        quant_block_size,
        qdata_element_type,
        use_tma_store,
    )

    mInput = _make_dynamic_matrix_fake(input_element_type, is_batched)
    output_divisibility = 16 if use_tma_store else 8
    mOutputK = (
        _make_dynamic_matrix_fake(
            qdata_storage_element_type, is_batched, output_divisibility
        )
        if do_dim_k
        else None
    )
    mScaleK = (
        (
            _make_dynamic_scale_fake()
            if is_scale_swizzled
            else _make_dynamic_compact_scale_fake()
        )
        if do_dim_k
        else None
    )
    mOutputM = (
        _make_dynamic_matrix_fake(
            qdata_storage_element_type, is_batched, output_divisibility
        )
        if do_dim_m
        else None
    )
    mScaleM = _make_dynamic_scale_fake() if do_dim_m else None

    def plane_scale_fake():
        return cute.runtime.make_fake_tensor(
            cutlass.Float32,
            tuple(cute.sym_int32() for _ in range(plane_scale_rank)),
            stride=tuple(cute.sym_int64() for _ in range(plane_scale_rank)),
            assumed_align=4,
        )

    mPlaneScaleK = plane_scale_fake() if operation.is_nvfp4 and do_dim_k else None
    mPlaneScaleM = plane_scale_fake() if operation.is_nvfp4 and do_dim_m else None
    return cute.compile(
        operation,
        mInput,
        mOutputK,
        mScaleK,
        mOutputM,
        mScaleM,
        mPlaneScaleK,
        mPlaneScaleM,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(0),
        cutlass.Int32(0),
        options="--enable-tvm-ffi",
    )
