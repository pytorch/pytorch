"""SM121 block-scaled GEMM for ragged expert groups.

The grid splits columns, experts, and row stripes. Each warp loads packed
operands and scales from global memory and accumulates a 16x8 output tile in
FP32, consuming 32 packed bytes of K per MMA.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.testing as cute_testing
from cutlass import const_expr, Float32, Int32, Int64, Uint8
from cutlass.cute.nvgpu import warp

import torch
from torch._native.instrumentation import instrumented_cutedsl_cache


_TILE_M = 16
_TILE_N = 8
_WARPS_PER_CTA = 4
_CTA_N = _WARPS_PER_CTA * _TILE_N
_K_WORDS = 8


@cute.jit
def _load_word(row: cute.Tensor, k: Int64, live: cutlass.Boolean) -> Int32:
    word = Int32(0)
    if live:
        word = row[k]
    return word


@cute.jit
def _load_nvfp4_scales(
    scales: cute.Tensor,
    k: Int64,
    dst: cute.Tensor,
    live: cutlass.Boolean,
    has_second_half: cutlass.Boolean,
) -> None:
    # The scale base is only byte aligned, even when the tensor is contiguous.
    for i in cutlass.range_constexpr(4):
        dst[i] = Uint8(0)
    if live:
        dst[0] = scales[k]
        dst[1] = scales[k + 1]
        if has_second_half:
            dst[2] = scales[k + 2]
            dst[3] = scales[k + 3]


@cute.kernel
def sm121_ragged_blockscaled_gemm(
    a: cute.Tensor,
    b: cute.Tensor,
    sa: cute.Tensor,
    sb: cute.Tensor,
    offs: cute.Tensor,
    out: cute.Tensor,
    nvfp4: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    lane, warp_n = cute.idx2crd(tid, (cute.arch.WARP_SIZE, _WARPS_PER_CTA))
    bx, group, bz = cute.arch.block_idx()
    _, groups, stripes = cute.arch.grid_dim()
    start = Int64(0)
    if group != 0:
        start = Int64(offs[group - 1])
    end = Int64(offs[group])
    ordered_offsets = (start >= 0) & (start <= end) & (end <= a.shape[0])
    covers_rows = (group + 1 != groups) | (end == a.shape[0])
    cute_testing.assert_(ordered_offsets)
    cute_testing.assert_(covers_rows)

    first_col = (Int64(bx) * _WARPS_PER_CTA + warp_n) * _TILE_N
    if ordered_offsets & covers_rows & (first_col < out.shape[1]):
        if const_expr(nvfp4):
            data_type = cutlass.Float4E2M1FN
            sf_type = cutlass.Float8E4M3FN
            op = warp.MmaMXF4NVF4Op(data_type, Float32, sf_type)
            scale_count, unroll = 4, 2
        else:
            data_type = cutlass.Float8E4M3FN
            sf_type = cutlass.Float8E8M0FNU
            op = warp.MmaMXF8Op(data_type, Float32, sf_type)
            scale_count, unroll = 1, 4
        atom = cute.make_tiled_mma(op)
        atom_k = _K_WORDS * Int32.width // data_type.width
        fa = cute.make_rmem_tensor(atom.partition_shape_A((_TILE_M, atom_k)), data_type)
        fb = cute.make_rmem_tensor(atom.partition_shape_B((_TILE_N, atom_k)), data_type)
        aw = cute.recast_tensor(fa, Int32)
        bw = cute.recast_tensor(fb, Int32)
        sfa = cute.make_rmem_tensor(scale_count, sf_type)
        sfb = cute.make_rmem_tensor(scale_count, sf_type)
        sa_bytes = cute.recast_tensor(sfa, Uint8)
        sb_bytes = cute.recast_tensor(sfb, Uint8)
        acc = cute.make_rmem_tensor(atom.partition_shape_C((_TILE_M, _TILE_N)), Float32)

        thr_mma = atom.get_slice(lane)
        coords_a = thr_mma.partition_A(cute.make_identity_tensor((_TILE_M, atom_k)))
        coords_b = thr_mma.partition_B(cute.make_identity_tensor((_TILE_N, atom_k)))
        coords_c = thr_mma.partition_C(cute.make_identity_tensor((_TILE_M, _TILE_N)))
        elems_per_word = Int32.width // data_type.width
        # The MMA layout counts elements; global loads and aw/bw count 32-bit words.
        m0, k_elem = coords_a[0]
        m1, _ = coords_a[elems_per_word]
        word_in_atom = k_elem // elems_per_word
        n, _ = coords_b[0]
        b_col = b[group, first_col + n, None]
        sb_col = sb[group, first_col + n, None]

        packed_words = a.shape[1]
        k_tiles = (packed_words + _K_WORDS - 1) // _K_WORDS
        tile = start + Int64(bz) * _TILE_M
        while tile < end:
            row0, row1 = tile + m0, tile + m1
            # The scale selector takes the upper eight A rows from odd lanes.
            scale_row = row0 + (lane % 2) * (_TILE_M // 2)
            a0, a1 = a[row0, None], a[row1, None]
            sa_row = sa[scale_row, None]
            live0, live1, live_scale = row0 < end, row1 < end, scale_row < end
            acc.fill(0.0)
            for ki in cutlass.range(Int64(0), k_tiles, unroll=unroll):
                base = ki * _K_WORDS
                word = base + word_in_atom
                word_hi = word + _K_WORDS // 2
                if const_expr(nvfp4):
                    # NVFP4 permits a final 16-byte half atom; MXFP8 does not.
                    has_second_half = base + _K_WORDS // 2 < packed_words
                else:
                    has_second_half = cutlass.Boolean(True)
                aw[0] = _load_word(a0, word, live0)
                aw[1] = _load_word(a1, word, live1)
                aw[2] = _load_word(a0, word_hi, live0 & has_second_half)
                aw[3] = _load_word(a1, word_hi, live1 & has_second_half)
                bw[0] = b_col[word]
                bw[1] = _load_word(b_col, word_hi, has_second_half)
                if const_expr(nvfp4):
                    scale_k = ki * scale_count
                    _load_nvfp4_scales(
                        sa_row, scale_k, sa_bytes, live_scale, has_second_half
                    )
                    _load_nvfp4_scales(
                        sb_col,
                        scale_k,
                        sb_bytes,
                        cutlass.Boolean(True),
                        has_second_half,
                    )
                else:
                    sa_bytes[0] = Uint8(127)  # E8M0 encodes 1.0 as 127.
                    if live_scale:
                        sa_bytes[0] = sa_row[ki]
                    sb_bytes[0] = sb_col[ki]
                atom.set(warp.Field.SFA, sfa.iterator)
                atom.set(warp.Field.SFB, sfb.iterator)
                cute.gemm(atom, acc, fa, fb, acc)

            for i in cutlass.range_constexpr(cute.size(coords_c)):
                m, n = coords_c[i]
                if tile + m < end:
                    out[tile + m, first_col + n] = acc[i].to(out.element_type)
            tile += Int64(stripes) * _TILE_M


@cute.jit
def _launch_kernel(
    a: cute.Tensor,
    b: cute.Tensor,
    sa: cute.Tensor,
    sb: cute.Tensor,
    offs: cute.Tensor,
    out: cute.Tensor,
    stripes: Int32,
    nvfp4: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    sm121_ragged_blockscaled_gemm(a, b, sa, sb, offs, out, nvfp4).launch(
        grid=(cute.ceil_div(out.shape[1], _CTA_N), offs.shape[0], stripes),
        block=(_WARPS_PER_CTA * cute.arch.WARP_SIZE, 1, 1),
        stream=stream,
    )


@instrumented_cutedsl_cache("aten::_scaled_grouped_mm_v2")
def _compile_sm121(nvfp4: bool, out_dtype: torch.dtype):
    def tensor(dtype, ndim):
        return cute.runtime.make_fake_tensor(
            dtype,
            tuple(cute.sym_int64() for _ in range(ndim)),
            stride=(*(cute.sym_int64() for _ in range(ndim - 1)), 1),
            assumed_align=dtype.width // 8,
        )

    return cute.compile(
        _launch_kernel,
        tensor(Int32, 2),
        tensor(Int32, 3),
        tensor(Uint8, 2),
        tensor(Uint8, 3),
        tensor(Int32, 1),
        tensor(Float32 if out_dtype == torch.float32 else cutlass.BFloat16, 2),
        Int32(1),
        nvfp4,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --enable-assertions --gpu-arch=sm_121a",
    )


def launch(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    offs: torch.Tensor,
    out: torch.Tensor,
    *,
    nvfp4: bool,
) -> None:
    rows_per_stripe = _TILE_M * offs.numel()
    stripes = min(65535, cute.ceil_div(a.size(0), rows_per_stripe))
    _compile_sm121(nvfp4, out.dtype)(
        a.view(torch.int32),
        b.transpose(1, 2).view(torch.int32),
        scale_a.view(torch.uint8),
        scale_b.view(torch.uint8),
        offs,
        out,
        stripes,
    )
