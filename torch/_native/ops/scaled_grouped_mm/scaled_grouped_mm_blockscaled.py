from collections.abc import Sequence
from typing import cast, NamedTuple

import torch
from torch import Tensor
from torch._meta_registrations import ceil_div, round_up
from torch._native.instrumentation import instrumented_cutedsl_cache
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
        return (ngroups, M, N), (M * N_padded, N_padded, 1)
    return (M, N), (N_padded, 1)


@instrumented_cutedsl_cache("aten::_scaled_grouped_mm_v2")
def _compile_scaled_grouped_mm_blockscaled(
    uniform_mn_groups: bool,
    mma_tile_mn: tuple[int, int],
    cluster_shape_mn: tuple[int, int],
    transpose_ab: bool,
    ab_dtype: torch.dtype,
    scale_ab_dtype: torch.dtype,
    scale_ab_vec_size: int,
    arch: tuple[int, int],
):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    from torch._native.cutedsl.dtypes import torch2cute
    from torch._native.cutedsl.launch import compile_kernel, fake_compact, sym

    from .scaled_grouped_mm_blockscaled_kernel import Sm100GroupedBlockScaledGemmKernel

    # The compiled function checks these constraints at call time, natively:
    # shared sizes, unit strides (layout), divisibility (16-byte rows and sizes,
    # as ATen requires) and 16-byte data alignment.
    cute_ab_dtype = torch2cute[ab_dtype]
    cute_scale_ab_dtype = torch2cute[scale_ab_dtype]
    c_dtype = torch2cute[torch.bfloat16]
    ab_16_bytes = 128 // cute_ab_dtype.width
    m = sym()
    n = sym(16)
    k = sym(32)
    g = sym()

    fake_a = make_fake_tensor(
        cute_ab_dtype, (m, k, 1), stride=(sym(ab_16_bytes), 1, 0), assumed_align=16
    )
    if uniform_mn_groups:
        b_shape, b_stride = (n, k, 1), (sym(ab_16_bytes), 1, 0)
    else:
        b_shape, b_stride = (n, k, g), (sym(ab_16_bytes), 1, sym(ab_16_bytes))
    fake_b = make_fake_tensor(cute_ab_dtype, b_shape, stride=b_stride, assumed_align=16)
    c_stride_0 = sym(128 // c_dtype.width)
    if transpose_ab:
        # In transpose mode, C is passed as (N, M, 1) with transpose strides.
        fake_c = make_fake_tensor(
            c_dtype, (n, m, 1), stride=(1, c_stride_0, 0), assumed_align=16
        )
    else:
        fake_c = make_fake_tensor(
            c_dtype, (m, n, 1), stride=(c_stride_0, 1, 0), assumed_align=16
        )
    fake_scale_a = make_fake_tensor(
        cute_scale_ab_dtype,
        (sym(), sym(), 1),
        stride=(sym(), sym(), 0),
        assumed_align=16,
    )
    fake_scale_b = make_fake_tensor(
        cute_scale_ab_dtype,
        (sym() if uniform_mn_groups else g, sym(), 1),
        stride=(sym(), sym(), 0),
        assumed_align=16,
    )

    fake_problem = fake_compact(cutlass.Int32, (g, 4), stride_order=(1, 0))
    fake_total_clusters = fake_compact(cutlass.Int32, (1,))
    fake_tensormap = fake_compact(
        cutlass.Int64,
        (
            g,
            Sm100GroupedBlockScaledGemmKernel.num_tensormaps,
            Sm100GroupedBlockScaledGemmKernel.bytes_per_tensormap // 8,
        ),
        stride_order=(2, 1, 0),
    )
    fake_offs = fake_compact(cutlass.Int32, (g,))
    fake_group_offsets = fake_compact(cutlass.Int32, (g, 2), stride_order=(1, 0))

    grouped_gemm = Sm100GroupedBlockScaledGemmKernel(
        sf_vec_size=scale_ab_vec_size,
        mma_tiler_mn=mma_tile_mn,
        cluster_shape_mn=cluster_shape_mn,
        transpose_ab=transpose_ab,
        uniform_mn_groups=uniform_mn_groups,
    )

    group_count = 0
    estimate_total_num_clusters = cutlass.Int32(1)
    sf_act_rows = cutlass.Int32(1)
    dims_mnk = tuple(cute.sym_int(32) for _ in range(3))
    base_ptrs = tuple(cute.sym_int(64) for _ in range(7))
    strides = tuple(
        tuple(cute.sym_int(64) for _ in range(rank)) for rank in (2, 3, 2, 3, 2, 2, 2)
    )
    return compile_kernel(
        grouped_gemm,
        fake_a,
        fake_b,
        fake_c,
        fake_scale_a,
        fake_scale_b,
        group_count,
        fake_problem,
        estimate_total_num_clusters,
        fake_total_clusters,
        fake_tensormap,
        fake_offs,
        fake_group_offsets,
        sf_act_rows,
        dims_mnk,
        base_ptrs,
        strides,
        make_fake_stream(),
        # tcgen05 instructions exist only in the arch-specific "a" targets.
        options=f"--enable-assertions --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )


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
    # The rest of ATen's validation runs natively in the compiled function, from
    # the fake-tensor constraints; only what those can't express is checked here.
    from torch._native.cutedsl.hw_caps import caps
    from torch._native.cutedsl.launch import read_only, stream

    b_is_2d = mat_b.dim() == 2
    fmt = _validated_blockscaled_format(mat_a, scale_a)

    device = mat_a.device
    if any(t.device != device for t in (mat_b, offs, *scale_a, *scale_b)):
        raise ValueError("all tensors must be on the same device as mat_a")

    ngroups = int(offs.numel())
    mat_a_m = int(mat_a.size(0))
    mat_b_n = int(mat_b.size(-1))
    logical_k_a = int(mat_a.size(-1)) * fmt.logical_vals_per_elem
    # Repeats some native checks, as empty inputs return before those run.
    if mat_a.size(-1) != mat_b.size(-2):
        raise ValueError("contraction dimension of mat_a and mat_b must match")
    if mat_b_n % 16 != 0:
        raise ValueError(
            f"Expected mat_b shape to be divisible by 16, got {tuple(mat_b.shape)}"
        )
    if offs.dtype != torch.int32:
        raise ValueError("Offsets have to be int32")
    if not b_is_2d and mat_b.size(0) != ngroups:
        raise ValueError(
            f"mat_b has {mat_b.size(0)} groups, but offs has {ngroups} elements"
        )
    scale_a0 = scale_a[0]
    scale_b0 = scale_b[0]
    if scale_a0.size(0) < mat_a_m:
        raise ValueError(
            f"for block-scaled, mat_a of shape {tuple(mat_a.shape)} needs a 2d "
            f"scale with at least {mat_a_m} rows, got {tuple(scale_a0.shape)}"
        )
    if b_is_2d:
        if scale_b0.size(0) < mat_b_n:
            raise ValueError(
                f"for block-scaled, mat_b of shape {tuple(mat_b.shape)} needs a 2d "
                f"scale with at least {mat_b_n} rows, got {tuple(scale_b0.shape)}"
            )
    else:
        scale_b_cols = round_up(logical_k_a // fmt.scale_ab_vec_size, 4)
        expected_scale_b = (mat_b.size(0), scale_b_cols * round_up(mat_b_n, 128))
        if tuple(scale_b0.shape) != expected_scale_b:
            raise ValueError(
                f"for block-scaled 2d-3d grouped GEMM, mat_b of shape "
                f"{tuple(mat_b.shape)} needs scale shape {expected_scale_b}, "
                f"got {tuple(scale_b0.shape)}"
            )
    global_scale_ptrs = (0, 0)
    if fmt.name == "nvfp4":
        if any(scale[1].numel() not in (1, ngroups) for scale in (scale_a, scale_b)):
            raise ValueError(
                "NVFP4 global scales must have one element or offs.numel() elements"
            )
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
                round_up(logical_k_a // fmt.scale_ab_vec_size, 4),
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
        scale_a0.numel() // round_up(logical_k_a // fmt.scale_ab_vec_size, 4),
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
    if not on_current_device(mat_a) or mat_b.device != mat_a.device:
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
    scales = (scale_a[0], scale_b[0])
    if any(scale.dim() != 2 for scale in scales):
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


__all__ = [
    "scaled_grouped_mm_blockscaled",
    "_should_use_cutedsl_scaled_grouped_mm_blockscaled",
    "_should_use_cutedsl_scaled_grouped_mm_blockscaled_out",
]
