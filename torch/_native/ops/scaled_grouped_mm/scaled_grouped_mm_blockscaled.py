import functools
from collections.abc import Sequence
from typing import cast, NamedTuple

import torch
from torch import Tensor
from torch._meta_registrations import ceil_div, round_up
from torch._native.utils.capability import device_ok, is_traced, on_current_device
from torch._native.utils.tensor import const_data_ptr
from torch.nn.functional import ScalingType, SwizzleType

from .scaled_grouped_mm_blockscaled_heuristics import (
    _KernelConfig,
    _select_kernel_config_fp4,
    _select_kernel_config_fp8,
)


# CUDA's limit for the y and z grid dimensions.
_MAX_GRID_DIM_YZ = 65535


class _BlockScaledFormat(NamedTuple):
    name: str
    ab_dtype: torch.dtype
    scale_dtypes: tuple[torch.dtype, ...]
    scale_recipes: tuple[int, ...]
    scale_ab_vec_size: int
    logical_vals_per_elem: int

    def matches(
        self,
        mat_a: Tensor,
        mat_b: Tensor,
        scale_a: Sequence[Tensor],
        scale_b: Sequence[Tensor],
        recipe_a: tuple[int, ...],
        recipe_b: tuple[int, ...],
    ) -> bool:
        return (
            mat_a.dtype == self.ab_dtype
            and mat_b.dtype == self.ab_dtype
            and tuple(scale.dtype for scale in scale_a) == self.scale_dtypes
            and tuple(scale.dtype for scale in scale_b) == self.scale_dtypes
            and recipe_a == self.scale_recipes
            and recipe_b == self.scale_recipes
        )


_BLOCKSCALED_FORMATS = {
    fmt.name: fmt
    for fmt in (
        _BlockScaledFormat(
            name="mxfp8",
            ab_dtype=torch.float8_e4m3fn,
            scale_dtypes=(torch.float8_e8m0fnu,),
            scale_recipes=(ScalingType.BlockWise1x32.value,),
            scale_ab_vec_size=32,
            logical_vals_per_elem=1,
        ),
        _BlockScaledFormat(
            name="mxfp4",
            ab_dtype=torch.float4_e2m1fn_x2,
            scale_dtypes=(torch.float8_e8m0fnu,),
            scale_recipes=(ScalingType.BlockWise1x32.value,),
            scale_ab_vec_size=32,
            logical_vals_per_elem=2,
        ),
        _BlockScaledFormat(
            name="nvfp4",
            ab_dtype=torch.float4_e2m1fn_x2,
            scale_dtypes=(torch.float8_e4m3fn, torch.float32),
            scale_recipes=(
                ScalingType.BlockWise1x16.value,
                ScalingType.TensorWise.value,
            ),
            scale_ab_vec_size=16,
            logical_vals_per_elem=2,
        ),
    )
}


def _get_blockscaled_format(
    mat_a: Tensor,
    mat_b: Tensor,
    scale_a: Sequence[Tensor],
    scale_b: Sequence[Tensor],
    scale_recipe_a: Sequence[int],
    scale_recipe_b: Sequence[int],
) -> _BlockScaledFormat | None:
    recipe_a = tuple(scale_recipe_a)
    recipe_b = tuple(scale_recipe_b)
    return next(
        (
            fmt
            for fmt in _BLOCKSCALED_FORMATS.values()
            if fmt.matches(mat_a, mat_b, scale_a, scale_b, recipe_a, recipe_b)
        ),
        None,
    )


def _output_size_stride(
    mat_a: Tensor, mat_b: Tensor, ngroups: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    # Same layout as ATen's compute_grouped_gemm_output_size_stride for bf16.
    M, N = mat_a.size(0), mat_b.size(-1)
    N_padded = round_up(N, 8)
    if mat_b.dim() == 2:
        return (ngroups, M, N), (max(M, 1) * max(N_padded, 1), max(N_padded, 1), 1)
    return (M, N), (max(N_padded, 1), 1)


def _with_l_dim(t: Tensor) -> Tensor:
    # Kernel expects L as the last dimension.  Use a stride-0 L to
    # avoid ambiguous layouts (multiple stride==1) for
    # mark_layout_dynamic.
    return t.as_strided((*t.size(), 1), (*t.stride(), 0))


def _get_cluster_tile_shape_mn(
    mma_tile_mn: tuple[int, int], cluster_shape_mn: tuple[int, int]
) -> tuple[int, int]:
    cta_tile_m = mma_tile_mn[0]
    if mma_tile_mn[0] == 256:
        cta_tile_m //= 2
    return cta_tile_m * cluster_shape_mn[0], mma_tile_mn[1] * cluster_shape_mn[1]


@functools.lru_cache(maxsize=1024)
def _select_launch(
    fmt: _BlockScaledFormat, M: int, N: int, K: int, ngroups: int, b_is_2d: bool
) -> tuple[_KernelConfig, tuple[int, int, int]]:
    select = (
        _select_kernel_config_fp8 if fmt.name == "mxfp8" else _select_kernel_config_fp4
    )
    config = select(M if b_is_2d else M // ngroups, N, K // ngroups if b_is_2d else K)
    cluster_m, cluster_n = config.cluster_shape_mn
    cluster_tile_m, cluster_tile_n = _get_cluster_tile_shape_mn(
        config.mma_tile_mn, config.cluster_shape_mn
    )
    if b_is_2d:
        rows, cols = (N, M) if config.transpose_ab else (M, N)
        clusters_m = ceil_div(rows, cluster_tile_m)
        clusters_n = ceil_div(cols, cluster_tile_n)
        return config, (clusters_m * cluster_m, clusters_n * cluster_n, ngroups)

    # Upper bound over the group splits of M, as offs is on the device.
    m_tile, n_tile = cluster_tile_m, cluster_tile_n
    if config.transpose_ab:
        m_tile, n_tile = cluster_tile_n, cluster_tile_m
    num_clusters = (ceil_div(M, m_tile) + ngroups - 1) * ceil_div(N, n_tile)
    return config, (cluster_m, cluster_n, num_clusters)


def _alloc_aux_tensors(
    ngroups: int, device: torch.device
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    # Allocated per call: a cached buffer would be overwritten by calls on other
    # streams and by CUDA graph replays.
    from .scaled_grouped_mm_blockscaled_kernel import Sm100GroupedBlockScaledGemmKernel

    problem_sizes = torch.empty((ngroups, 4), device=device, dtype=torch.int32)
    total_num_clusters = torch.empty((1,), device=device, dtype=torch.int32)
    tensormaps = torch.empty(
        (
            ngroups,
            Sm100GroupedBlockScaledGemmKernel.num_tensormaps,
            Sm100GroupedBlockScaledGemmKernel.bytes_per_tensormap // 8,
        ),
        device=device,
        dtype=torch.int64,
    )
    group_offsets = torch.empty((ngroups, 2), device=device, dtype=torch.int32)
    return problem_sizes, total_num_clusters, tensormaps, group_offsets


def _validated_blockscaled_format(mat_a: Tensor, scale_a: list[Tensor]):
    if mat_a.dtype == torch.float8_e4m3fn:
        return _BLOCKSCALED_FORMATS["mxfp8"]
    return _BLOCKSCALED_FORMATS["nvfp4" if len(scale_a) == 2 else "mxfp4"]


def scaled_grouped_mm_blockscaled(
    mat_a: Tensor,
    mat_b: Tensor,
    scale_a: list[Tensor],
    scale_b: list[Tensor],
    offs: Tensor,
    out: Tensor | None = None,
) -> Tensor:
    # Assumes _should_use_cutedsl_scaled_grouped_mm_blockscaled accepted the inputs.
    from torch._native.cutedsl.hw_caps import caps
    from torch._native.cutedsl.launch import read_only, stream

    from .scaled_grouped_mm_blockscaled_kernel import (
        _compile_scaled_grouped_mm_blockscaled,
    )

    b_is_2d = mat_b.dim() == 2
    fmt = _validated_blockscaled_format(mat_a, scale_a)

    device = mat_a.device
    ngroups = int(offs.numel())
    mat_a_m = int(mat_a.size(0))
    mat_b_n = int(mat_b.size(-1))
    logical_k_a = int(mat_a.size(-1)) * fmt.logical_vals_per_elem
    scale_a0 = scale_a[0]
    scale_b0 = scale_b[0]
    global_scale_ptrs = (0, 0)
    if fmt.name == "nvfp4":
        global_scale_a = scale_a[1].reshape(-1).expand(ngroups).contiguous()
        global_scale_b = scale_b[1].reshape(-1).expand(ngroups).contiguous()
        global_scale_ptrs = (
            const_data_ptr(global_scale_a),
            const_data_ptr(global_scale_b),
        )
    if out is None:
        size, stride = _output_size_stride(mat_a, mat_b, ngroups)
        out = torch.empty_strided(size, stride, device=device, dtype=torch.bfloat16)
    if out.numel() == 0:
        return out
    # An empty contraction leaves no K tile to accumulate, so write the zeros here.
    if logical_k_a == 0:
        return out.zero_()

    device_id = device.index
    config, grid = _select_launch(fmt, mat_a_m, mat_b_n, logical_k_a, ngroups, b_is_2d)

    scaled_grouped_mm_blockscaled_compiled = _compile_scaled_grouped_mm_blockscaled(
        b_is_2d,
        config.mma_tile_mn,
        config.cluster_shape_mn,
        config.transpose_ab,
        fmt.ab_dtype,
        fmt.scale_dtypes[0],
        fmt.scale_ab_vec_size,
        caps(device).cc,
    )

    problem_sizes, total_num_clusters, tensormaps, group_offsets = _alloc_aux_tensors(
        ngroups, device
    )

    scale_cols = round_up(logical_k_a // fmt.scale_ab_vec_size, 4)
    # Whole 128-row blocks only: the scale layout rounds rows up to them.
    sf_act_rows = scale_a0.numel() // scale_cols // 128 * 128

    mat_a_ptr = const_data_ptr(mat_a)
    mat_b_ptr = const_data_ptr(mat_b)
    out_ptr = out.data_ptr()
    scale_a_ptr = const_data_ptr(scale_a0)
    scale_b_ptr = const_data_ptr(scale_b0)
    mat_a_stride = mat_a.stride()
    mat_b_stride = mat_b.stride()
    out_stride = out[0].stride() if b_is_2d else out.stride()
    scale_a_stride = scale_a0.stride()
    scale_b_stride = scale_b0.stride()

    if b_is_2d:
        if fmt.logical_vals_per_elem > 1:
            stride_b_logical = (0, 1, logical_k_a)
        else:
            stride_b_logical = (0, mat_b_stride[0], mat_b_stride[1])
    elif fmt.logical_vals_per_elem > 1:
        stride_b_logical = (mat_b_stride[0], 1, logical_k_a)
    else:
        stride_b_logical = mat_b_stride

    metadata_strides = (
        mat_a_stride,
        (0, mat_b_stride[0], mat_b_stride[1]) if b_is_2d else mat_b_stride,
        ((logical_k_a, 1) if fmt.logical_vals_per_elem > 1 else mat_a_stride),
        stride_b_logical,
        out_stride,
        (
            (
                scale_cols,
                1,
            )
            if (not b_is_2d) and fmt.name == "nvfp4"
            else scale_a_stride
        ),
        scale_b_stride,
    )

    scaled_grouped_mm_blockscaled_compiled(
        read_only(_with_l_dim(mat_a)),
        read_only(
            _with_l_dim(mat_b.transpose(0, 1)) if b_is_2d else mat_b.permute(2, 1, 0)
        ),
        _with_l_dim(
            (out[0].transpose(0, 1) if config.transpose_ab else out[0])
            if b_is_2d
            else (out.transpose(0, 1) if config.transpose_ab else out)
        ),
        read_only(_with_l_dim(scale_a0)),
        read_only(_with_l_dim(scale_b0)),
        ngroups,
        problem_sizes,
        grid[2],
        total_num_clusters,
        tensormaps,
        read_only(offs),
        group_offsets,
        sf_act_rows,
        (mat_a_m, mat_b_n, logical_k_a),
        (
            mat_a_ptr,
            mat_b_ptr,
            out_ptr,
            scale_a_ptr,
            scale_b_ptr,
            *global_scale_ptrs,
        ),
        metadata_strides,
        stream(device_id),
    )
    return out


def _has_aligned_rows(mat: Tensor) -> bool:
    # Mirrors ATen's check_valid_strides_and_return_transposed for one-byte elements.
    # is_contiguous() ignores the strides of empty tensors, but ATen does not.
    return (
        mat.stride(-1) == 1
        and mat.stride(-2) >= max(mat.size(-1), 1)
        and all(stride % 16 == 0 for stride in mat.stride()[:-1])
    )


def _should_use_cutedsl_scaled_grouped_mm_blockscaled(
    mat_a: object,
    mat_b: object,
    scale_a: object,
    scale_recipe_a: object,
    swizzle_a: object,
    scale_b: object,
    scale_recipe_b: object,
    swizzle_b: object,
    offs: object,
    bias: object,
    out_dtype: object,
    contraction_dim: object,
    use_fast_accum: object,
) -> bool:
    if not isinstance(mat_a, Tensor) or not isinstance(mat_b, Tensor):
        return False
    if not isinstance(scale_a, list) or not isinstance(scale_b, list):
        return False
    if is_traced(mat_a) or not device_ok(mat_a, (10,)):
        return False
    if not on_current_device(mat_a):
        return False
    if mat_a.dim() != 2 or mat_b.dim() not in (2, 3):
        return False
    if out_dtype not in (None, torch.bfloat16):
        return False
    if not isinstance(contraction_dim, Sequence):
        return False
    if (
        mat_b.dim() == 3
        and contraction_dim
        and tuple(cast(Sequence[int], contraction_dim)) != (-1, -2)
    ):
        return False
    if not isinstance(scale_recipe_a, list) or not isinstance(scale_recipe_b, list):
        return False
    if not isinstance(swizzle_a, list) or not isinstance(swizzle_b, list):
        return False
    swizzle = [SwizzleType.SWIZZLE_32_4_4.value]
    if swizzle_a != swizzle or swizzle_b != swizzle:
        return False
    fmt = _get_blockscaled_format(
        mat_a,
        mat_b,
        cast(list[Tensor], scale_a),
        cast(list[Tensor], scale_b),
        cast(list[int], scale_recipe_a),
        cast(list[int], scale_recipe_b),
    )
    if fmt is None:
        return False
    if offs is None:
        return False
    # Kernel requirements ATen does not check: decline rather than fail.
    if mat_a.size(-1) * fmt.logical_vals_per_elem % 32 != 0:
        return False
    if not isinstance(offs, Tensor) or offs.dim() != 1 or offs.stride(0) != 1:
        return False
    # Our kernel has no group limit, but ATen's MSLK path rejects these counts.
    if not 1 <= offs.size(0) <= 1024:
        return False
    if any(t.device != mat_a.device for t in (mat_b, offs, *scale_a, *scale_b)):
        return False
    # ATen raises for everything declined up to the layout checks.
    if offs.dtype != torch.int32 or mat_b.size(-1) % 16 != 0:
        return False
    if mat_a.size(-1) != mat_b.size(-2):
        return False
    scales = (scale_a[0], scale_b[0])
    if any(scale.dim() != 2 for scale in scales):
        return False
    if scales[0].size(0) < mat_a.size(0):
        return False
    global_scales = (*scale_a[1:], *scale_b[1:])
    if any(scale.numel() not in (1, offs.size(0)) for scale in global_scales):
        return False
    if mat_b.dim() == 2:
        if scales[1].size(0) < mat_b.size(-1):
            return False
    else:
        logical_k = mat_a.size(-1) * fmt.logical_vals_per_elem
        scale_cols = round_up(logical_k // fmt.scale_ab_vec_size, 4)
        scale_b_shape = (offs.size(0), scale_cols * round_up(mat_b.size(-1), 128))
        if mat_b.size(0) != offs.size(0) or tuple(scales[1].shape) != scale_b_shape:
            return False
    # The kernel assumes packed layouts, and ATen's MSLK path rejects others.
    packed = (mat_a, mat_b.transpose(-2, -1), *scales)
    if not all(t.is_contiguous() for t in packed):
        return False
    if any(const_data_ptr(t) % 16 != 0 for t in (mat_a, mat_b, *scales)):
        return False
    if not all(_has_aligned_rows(t) for t in packed[:2]):
        return False
    if bias is not None:
        return False
    if bool(use_fast_accum):
        return False
    _, grid = _select_launch(
        fmt,
        mat_a.size(0),
        mat_b.size(-1),
        mat_a.size(-1) * fmt.logical_vals_per_elem,
        offs.size(0),
        b_is_2d=mat_b.dim() == 2,
    )
    return max(grid[1:]) <= _MAX_GRID_DIM_YZ


def _should_use_cutedsl_scaled_grouped_mm_blockscaled_out(
    mat_a: Tensor, mat_b: Tensor, offs: Tensor, out: Tensor
) -> bool:
    # Anything else goes to ATen, which resizes or rejects `out` as usual.
    ngroups = offs.size(0) if mat_b.dim() == 2 else 0
    size, stride = _output_size_stride(mat_a, mat_b, ngroups)
    return (
        out.dtype == torch.bfloat16
        and out.device == mat_a.device
        and tuple(out.shape) == size
        and out.stride() == stride
        and const_data_ptr(out) % 16 == 0
    )


__all__ = ["scaled_grouped_mm_blockscaled"]
