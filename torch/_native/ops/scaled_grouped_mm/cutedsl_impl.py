import functools
from collections.abc import Sequence

import torch
from torch._subclasses.fake_tensor import maybe_get_fake_device
from torch._vendor.packaging.version import Version
from torch.nn.functional import ScalingType, SwizzleType

from ... import cutedsl_utils as cu, registry


_OP_KEY = ("aten", "_scaled_grouped_mm_v2", "CUDA")
_MIN_CUTEDSL_VERSION = Version("4.8.1")  # SM12x warp MMA atoms


@functools.cache
def _is_sm121(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device) == (12, 1)


def _eligible_metadata(
    self: torch.Tensor,
    mat2: torch.Tensor,
    scale_a: list[torch.Tensor],
    recipe_a: list[int],
    swizzle_a: list[int],
    scale_b: list[torch.Tensor],
    recipe_b: list[int],
    swizzle_b: list[int],
    offs: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    contraction_dim: Sequence[int] | None = None,
    use_fast_accum: bool = False,
) -> bool | torch.SymBool:
    if (
        self.ndim != 2
        or mat2.ndim != 3
        or self.dtype != mat2.dtype
        or offs is None
        or bias is not None
        or use_fast_accum
        or out_dtype not in (None, torch.float32, torch.bfloat16)
        or (contraction_dim and tuple(contraction_dim) != (-1, -2))
        or len(scale_a) != 1
        or len(scale_b) != 1
    ):
        return False

    if self.dtype == torch.float4_e2m1fn_x2:
        recipe = ScalingType.BlockWise1x16.value
        scale_dtype = torch.float8_e4m3fn
        bytes_per_scale = 8
        k_alignment = 16
    elif self.dtype == torch.float8_e4m3fn:
        recipe = ScalingType.BlockWise1x32.value
        scale_dtype = torch.float8_e8m0fnu
        bytes_per_scale = k_alignment = 32
    else:
        return False

    unswizzled = ([], [SwizzleType.NO_SWIZZLE.value])
    sa, sb = scale_a[0], scale_b[0]
    if (
        not (recipe_a == recipe_b == [recipe])
        or swizzle_a not in unswizzled
        or swizzle_b not in unswizzled
        or sa.dtype != scale_dtype
        or sb.dtype != scale_dtype
        or sa.ndim != 2
        or sb.ndim != 3
        or offs.dtype != torch.int32
        or offs.ndim != 1
    ):
        return False

    device = self.device
    fake_device = maybe_get_fake_device(self) if device.type == "meta" else None
    if any(
        t.device != device
        or (device.type == "meta" and maybe_get_fake_device(t) != fake_device)
        or t.layout != torch.strided
        or t.is_neg()
        for t in (self, mat2, sa, sb, offs)
    ):
        return False

    # Importing symbolic_shapes at registration time pulls SymPy into import torch.
    from torch.fx.experimental.symbolic_shapes import sym_and, sym_eq

    rows, packed_k = self.shape
    groups, b_k, cols = mat2.shape
    scale_k = packed_k // bytes_per_scale
    is_contiguous = (
        torch.ops.aten.sym_is_contiguous.default
        if device.type == "meta"
        else torch.Tensor.is_contiguous
    )
    return sym_and(
        0 < rows,
        rows <= 2**31 - 1,
        0 < groups,
        groups <= 65535,
        0 < cols,
        cols <= 2**31 - 32,
        cols % 16 == 0,
        b_k == packed_k,
        0 < packed_k,
        packed_k <= 2**31 - 32,
        packed_k % k_alignment == 0,
        self.stride(1) == 1,
        self.stride(0) >= packed_k,
        self.stride(0) % 16 == 0,
        mat2.stride(1) == 1,
        mat2.stride(2) >= packed_k,
        mat2.stride(2) % 16 == 0,
        mat2.stride(0) % 16 == 0,
        self.storage_offset() % 4 == 0,
        mat2.storage_offset() % 4 == 0,
        offs.size(0) == groups,
        offs.stride(0) == 1,
        sym_eq(sa.shape, (rows, scale_k)),
        sym_eq(sb.shape, (groups, cols, scale_k)),
        is_contiguous(sa),
        is_contiguous(sb),
        sa.stride(-1) == 1,
        sb.stride(-1) == 1,
    )


def _has_active_override() -> bool:
    return _OP_KEY in registry._override_libs and any(
        node.active and node.cond_fn is _eligible
        for node in registry._graphs.get(_OP_KEY, ())
    )


def _supports_fp32_meta(mat_a: torch.Tensor) -> bool:
    device = maybe_get_fake_device(mat_a) or mat_a.device
    if device.type == "meta":
        return True  # Shape inference does not select an execution target.
    if device.type != "cuda" or not _has_active_override():
        return False
    try:
        return _is_sm121(device)
    except (AssertionError, RuntimeError):
        # A fake tensor can name a CUDA device that is not present locally.
        return False


def _eligible(
    self: torch.Tensor,
    mat2: torch.Tensor,
    scale_a: list[torch.Tensor],
    recipe_a: list[int],
    swizzle_a: list[int],
    scale_b: list[torch.Tensor],
    recipe_b: list[int],
    swizzle_b: list[int],
    offs: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    contraction_dim: Sequence[int] = (),
    use_fast_accum: bool = False,
) -> bool:
    if (
        not self.is_cuda
        or offs is None
        or type(self) not in (torch.Tensor, torch.nn.Parameter)
        or torch._C._is_fake_tensor(self)
        or not _is_sm121(self.device)
        or len(scale_a) != 1
        or len(scale_b) != 1
        or any(
            type(t) not in (torch.Tensor, torch.nn.Parameter)
            or torch._C._is_fake_tensor(t)
            or torch._C._is_cow_tensor(t)
            for t in (self, mat2, scale_a[0], scale_b[0], offs)
        )
        or not _eligible_metadata(
            self,
            mat2,
            scale_a,
            recipe_a,
            swizzle_a,
            scale_b,
            recipe_b,
            swizzle_b,
            offs,
            bias,
            out_dtype,
            contraction_dim,
            use_fast_accum,
        )
    ):
        return False

    # Dtype views require divisible storage offsets, but imported bases may still
    # be misaligned. Only eager dispatch can check the actual addresses.
    return (
        self.const_data_ptr() % 16 == 0
        and mat2.const_data_ptr() % 16 == 0
        and offs.const_data_ptr() % 4 == 0
    )


def _impl(
    self: torch.Tensor,
    mat2: torch.Tensor,
    scale_a: list[torch.Tensor],
    recipe_a: list[int],
    swizzle_a: list[int],
    scale_b: list[torch.Tensor],
    recipe_b: list[int],
    swizzle_b: list[int],
    offs: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    contraction_dim: Sequence[int] = (),
    use_fast_accum: bool = False,
) -> torch.Tensor:
    from .cutedsl_kernel import launch

    if offs is None:
        raise AssertionError("ragged grouped GEMM requires offsets")
    with torch.cuda.device(self.device):
        out = torch.empty(
            (self.size(0), mat2.size(2)),
            dtype=out_dtype or torch.bfloat16,
            device=self.device,
        )
        launch(
            self,
            mat2,
            scale_a[0],
            scale_b[0],
            offs,
            out,
            nvfp4=self.dtype == torch.float4_e2m1fn_x2,
        )
    return out


def register_to_dispatch() -> None:
    # ATen handles .out resizing, overlap checks and padded output views.
    version = cu.runtime_version()
    if version is not None and version >= _MIN_CUTEDSL_VERSION:
        cu.register_op_override(*_OP_KEY, _eligible, _impl)
