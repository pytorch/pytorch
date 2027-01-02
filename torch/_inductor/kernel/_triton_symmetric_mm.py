# mypy: allow-untyped-decorators
# mypy: allow-untyped-defs
"""Persistent upper-triangular Triton TMA kernels for symmetric matrix multiply."""

import functools

import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

import torch
from torch import Tensor


@triton.jit
def _tri_isqrt(x):
    """Return floor((sqrt(8 * x + 1) - 1) / 2) for a triangular tile index."""
    r = ((tl.sqrt(8.0 * x.to(tl.float64) + 1.0) - 1.0) * 0.5).to(tl.int32)
    r = tl.where((r + 1) * (r + 2) // 2 <= x, r + 1, r)
    r = tl.where(r * (r + 1) // 2 > x, r - 1, r)
    return r


@triton.jit
def _decode_tri_swizzle(pid, T, GROUP_SIZE: tl.constexpr):
    """Map linear upper-triangular index pid to L2-swizzled block coordinates (bi, bj) with bi <= bj."""
    t_col = _tri_isqrt(pid)
    band = t_col // GROUP_SIZE
    j0 = band * GROUP_SIZE
    base = (j0 * (j0 + 1)) // 2
    local = pid - base
    w = tl.minimum(GROUP_SIZE, T - j0)
    rect_tiles = j0 * w
    is_rect = local < rect_tiles
    bi_rect = local // w
    bj_rect = j0 + (local % w)
    rem = tl.where(is_rect, 0, local - rect_tiles)
    r = _tri_isqrt(rem)
    bi_tri = j0 + (rem - (r * (r + 1)) // 2)
    bj_tri = j0 + r
    bi = tl.where(is_rect, bi_rect, bi_tri)
    bj = tl.where(is_rect, bj_rect, bj_tri)
    return bi, bj


@triton.jit
def _tma_syrk_sq_2d_kernel(
    a_desc,
    c_desc,
    M,
    K,
    num_workers,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    INNER_WS: tl.constexpr,
):
    """Persistent 2D 128x128 upper-triangular TMA symmetric matmul with bitwise mirroring.

    Computes the upper triangle (bi <= bj) of X @ X^T for a contiguous BF16
    matrix of shape (M, K) and mirrors finalized BF16 tiles across the diagonal
    so the output satisfies exact bitwise symmetry (out == out.T).
    """
    sm_id = tl.program_id(0)
    T = tl.cdiv(M, BLOCK_M)
    total_tiles = (T * (T + 1)) // 2
    k_tiles = tl.cdiv(K, BLOCK_K)
    offs = tl.arange(0, BLOCK_M)
    lower_mask = offs[:, None] > offs[None, :]

    for tile_id in range(sm_id, total_tiles, num_workers):
        bi, bj = _decode_tri_swizzle(tile_id, T, GROUP_SIZE)
        m0 = bi * BLOCK_M
        n0 = bj * BLOCK_M

        acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)
        for k_idx in tl.range(0, k_tiles, warp_specialize=INNER_WS):
            k0 = k_idx * BLOCK_K
            a = a_desc.load([m0, k0])
            b = a_desc.load([n0, k0])
            acc = tl.dot(a, tl.trans(b), acc)

        out = acc.to(c_desc.dtype)
        if bi == bj:
            out = tl.where(lower_mask, tl.trans(out), out)
        c_desc.store([m0, n0], out)
        if bi < bj:
            c_desc.store([n0, m0], tl.trans(out))


@triton.jit
def _tma_syrk_sq_3d_kernel(
    a_desc,
    c_desc,
    B,
    M,
    K,
    num_workers,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    INNER_WS: tl.constexpr,
):
    """Persistent batched 3D 128x128 upper-triangular TMA symmetric matmul.

    Computes bmm(X, X.mT) for a contiguous BF16 tensor of shape (B, M, K) using
    rank-3 TMA descriptors and mirrors finalized BF16 tiles across each batch
    diagonal so out == out.mT holds bitwise.
    """
    sm_id = tl.program_id(0)
    T = tl.cdiv(M, BLOCK_M)
    tri_tiles = (T * (T + 1)) // 2
    total_tiles = B * tri_tiles
    k_tiles = tl.cdiv(K, BLOCK_K)
    offs = tl.arange(0, BLOCK_M)
    lower_mask = offs[:, None] > offs[None, :]

    for tile_id in range(sm_id, total_tiles, num_workers):
        batch = tile_id // tri_tiles
        tri_id = tile_id % tri_tiles
        bi, bj = _decode_tri_swizzle(tri_id, T, GROUP_SIZE)
        m0 = bi * BLOCK_M
        n0 = bj * BLOCK_M

        acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)
        for k_idx in tl.range(0, k_tiles, warp_specialize=INNER_WS):
            k0 = k_idx * BLOCK_K
            a = a_desc.load([batch, m0, k0]).reshape(BLOCK_M, BLOCK_K)
            b = a_desc.load([batch, n0, k0]).reshape(BLOCK_M, BLOCK_K)
            acc = tl.dot(a, tl.trans(b), acc)

        out = acc.to(c_desc.dtype)
        if bi == bj:
            out = tl.where(lower_mask, tl.trans(out), out)
        c_desc.store([batch, m0, n0], out.reshape(1, BLOCK_M, BLOCK_M))
        if bi < bj:
            c_desc.store([batch, n0, m0], tl.trans(out).reshape(1, BLOCK_M, BLOCK_M))


@triton.jit
def _tma_syrk_rect128x256_2d_kernel(
    a_desc,
    b_desc,
    c128_desc,
    M,
    K,
    num_workers,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    """Blackwell SM100 2D 128x256 TMA symmetric matmul with 128x128 epilogue subtiling.

    Splits each 128x256 accumulator into two 128x128 subtiles via tl.split so
    each output 128x128 block on diagonal 256x256 super-tiles has a single
    owning CTA (avoiding TMA write-write races) and satisfies exact bitwise
    symmetry (out == out.T). Requires M % 256 == 0.
    """
    sm_id = tl.program_id(0)
    Tn = M // 256
    total_tiles = Tn * (Tn + 1)
    k_tiles = tl.cdiv(K, BLOCK_K)
    offs128 = tl.arange(0, 128)
    lower128 = offs128[:, None] > offs128[None, :]

    for tile_id in range(sm_id, total_tiles, num_workers):
        super_id = tile_id >> 1
        half = tile_id & 1
        Bi, Bj = _decode_tri_swizzle(super_id, Tn, GROUP_SIZE)
        m0 = (Bi * 2 + half) * 128
        n0 = Bj * 256

        acc = tl.zeros((128, 256), dtype=tl.float32)
        for k_idx in tl.range(0, k_tiles, warp_specialize=True):
            k0 = k_idx * BLOCK_K
            a = a_desc.load([m0, k0])
            b = b_desc.load([n0, k0])
            acc = tl.dot(a, tl.trans(b), acc)

        acc_L, acc_R = tl.split(tl.permute(tl.reshape(acc, (128, 2, 128)), (0, 2, 1)))
        if Bi < Bj:
            oL = acc_L.to(c128_desc.dtype)
            c128_desc.store([m0, n0], oL)
            c128_desc.store([n0, m0], tl.trans(oL))
            oR = acc_R.to(c128_desc.dtype)
            c128_desc.store([m0, n0 + 128], oR)
            c128_desc.store([n0 + 128, m0], tl.trans(oR))
        else:
            if half == 0:
                oL = acc_L.to(c128_desc.dtype)
                oL = tl.where(lower128, tl.trans(oL), oL)
                c128_desc.store([m0, n0], oL)
                oR = acc_R.to(c128_desc.dtype)
                c128_desc.store([m0, n0 + 128], oR)
                c128_desc.store([n0 + 128, m0], tl.trans(oR))
            else:
                oR = acc_R.to(c128_desc.dtype)
                oR = tl.where(lower128, tl.trans(oR), oR)
                c128_desc.store([m0, n0 + 128], oR)


@triton.jit
def _tma_syrk_rect128x256_3d_kernel(
    a_desc,
    b_desc,
    c128_desc,
    B,
    M,
    K,
    num_workers,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    """Blackwell SM100 batched 3D 128x256 TMA symmetric matmul with 128x128 subtiling.

    Batched counterpart to _tma_syrk_rect128x256_2d_kernel for contiguous BF16
    inputs of shape (B, M, K) with M % 256 == 0.
    """
    sm_id = tl.program_id(0)
    Tn = M // 256
    tri_tiles = Tn * (Tn + 1)
    total_tiles = B * tri_tiles
    k_tiles = tl.cdiv(K, BLOCK_K)
    offs128 = tl.arange(0, 128)
    lower128 = offs128[:, None] > offs128[None, :]

    for tile_id in range(sm_id, total_tiles, num_workers):
        batch = tile_id // tri_tiles
        local_id = tile_id % tri_tiles
        super_id = local_id >> 1
        half = local_id & 1
        Bi, Bj = _decode_tri_swizzle(super_id, Tn, GROUP_SIZE)
        m0 = (Bi * 2 + half) * 128
        n0 = Bj * 256

        acc = tl.zeros((128, 256), dtype=tl.float32)
        for k_idx in tl.range(0, k_tiles, warp_specialize=True):
            k0 = k_idx * BLOCK_K
            a = a_desc.load([batch, m0, k0]).reshape(128, BLOCK_K)
            b = b_desc.load([batch, n0, k0]).reshape(256, BLOCK_K)
            acc = tl.dot(a, tl.trans(b), acc)

        acc_L, acc_R = tl.split(tl.permute(tl.reshape(acc, (128, 2, 128)), (0, 2, 1)))
        if Bi < Bj:
            oL = acc_L.to(c128_desc.dtype)
            c128_desc.store([batch, m0, n0], oL.reshape(1, 128, 128))
            c128_desc.store([batch, n0, m0], tl.trans(oL).reshape(1, 128, 128))
            oR = acc_R.to(c128_desc.dtype)
            c128_desc.store([batch, m0, n0 + 128], oR.reshape(1, 128, 128))
            c128_desc.store([batch, n0 + 128, m0], tl.trans(oR).reshape(1, 128, 128))
        else:
            if half == 0:
                oL = acc_L.to(c128_desc.dtype)
                oL = tl.where(lower128, tl.trans(oL), oL)
                c128_desc.store([batch, m0, n0], oL.reshape(1, 128, 128))
                oR = acc_R.to(c128_desc.dtype)
                c128_desc.store([batch, m0, n0 + 128], oR.reshape(1, 128, 128))
                c128_desc.store(
                    [batch, n0 + 128, m0], tl.trans(oR).reshape(1, 128, 128)
                )
            else:
                oR = acc_R.to(c128_desc.dtype)
                oR = tl.where(lower128, tl.trans(oR), oR)
                c128_desc.store([batch, m0, n0 + 128], oR.reshape(1, 128, 128))


@functools.cache
def _device_props(device_index: int) -> tuple[int, int]:
    """Return cached (major_capability, sm_count) for a CUDA device index."""
    props = torch.cuda.get_device_properties(device_index)
    return props.major, props.multi_processor_count


def triton_symmetric_mm_kernel(x: Tensor, out: Tensor) -> None:
    """Launch the persistent TMA symmetric matmul kernel for x @ x.mT into out.

    Preconditions validated by caller: x and out are contiguous BF16 CUDA
    tensors on the same SM90/SM100 device with 16-byte aligned pointers,
    x.ndim in (2, 3), M % 8 == 0, and K % 8 == 0.
    """
    if out.numel() == 0:
        return
    if x.shape[-1] == 0:
        out.zero_()
        return

    device_index = (
        x.device.index if x.device.index is not None else torch.cuda.current_device()
    )
    major, num_sms = _device_props(device_index)
    m_dim, k_dim = x.shape[-2], x.shape[-1]
    use_rect = major >= 10 and m_dim >= 4096 and m_dim % 256 == 0

    with torch.cuda.device(x.device):
        if x.ndim == 3:
            b_dim = x.shape[0]
            if use_rect:
                tn = m_dim // 256
                total_tiles = b_dim * tn * (tn + 1)
                n_workers = min(num_sms, total_tiles)
                a_desc = TensorDescriptor.from_tensor(x, [1, 128, 64])
                b_desc = TensorDescriptor.from_tensor(x, [1, 256, 64])
                c128_desc = TensorDescriptor.from_tensor(out, [1, 128, 128])
                _tma_syrk_rect128x256_3d_kernel[(n_workers,)](
                    a_desc,
                    b_desc,
                    c128_desc,
                    b_dim,
                    m_dim,
                    k_dim,
                    n_workers,
                    BLOCK_K=64,
                    GROUP_SIZE=8,
                    num_warps=8,
                    num_stages=4,
                )
            else:
                t_blocks = (m_dim + 127) // 128
                total_tiles = b_dim * (t_blocks * (t_blocks + 1) // 2)
                n_workers = min(num_sms, total_tiles)
                a_desc = TensorDescriptor.from_tensor(x, [1, 128, 64])
                c_desc = TensorDescriptor.from_tensor(out, [1, 128, 128])
                _tma_syrk_sq_3d_kernel[(n_workers,)](
                    a_desc,
                    c_desc,
                    b_dim,
                    m_dim,
                    k_dim,
                    n_workers,
                    BLOCK_M=128,
                    BLOCK_K=64,
                    GROUP_SIZE=8,
                    INNER_WS=(major >= 10),
                    num_warps=8,
                    num_stages=5,
                )
        else:
            if use_rect:
                tn = m_dim // 256
                total_tiles = tn * (tn + 1)
                n_workers = min(num_sms, total_tiles)
                a_desc = TensorDescriptor.from_tensor(x, [128, 64])
                b_desc = TensorDescriptor.from_tensor(x, [256, 64])
                c128_desc = TensorDescriptor.from_tensor(out, [128, 128])
                _tma_syrk_rect128x256_2d_kernel[(n_workers,)](
                    a_desc,
                    b_desc,
                    c128_desc,
                    m_dim,
                    k_dim,
                    n_workers,
                    BLOCK_K=64,
                    GROUP_SIZE=8,
                    num_warps=8,
                    num_stages=4,
                )
            else:
                t_blocks = (m_dim + 127) // 128
                total_tiles = t_blocks * (t_blocks + 1) // 2
                n_workers = min(num_sms, total_tiles)
                a_desc = TensorDescriptor.from_tensor(x, [128, 64])
                c_desc = TensorDescriptor.from_tensor(out, [128, 128])
                _tma_syrk_sq_2d_kernel[(n_workers,)](
                    a_desc,
                    c_desc,
                    m_dim,
                    k_dim,
                    n_workers,
                    BLOCK_M=128,
                    BLOCK_K=64,
                    GROUP_SIZE=8,
                    INNER_WS=(major >= 10),
                    num_warps=8,
                    num_stages=5,
                )
