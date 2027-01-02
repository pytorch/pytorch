import functools

import torch
from torch import Tensor
from torch.utils._triton import has_triton_package

from ..ir import ExternKernel, FixedLayout, FlexibleLayout
from ..lowering import register_lowering
from ..select_algorithm import ExternKernelChoice, realize_inputs


@functools.cache
def _has_triton_tma_descriptor() -> bool:
    """Return whether Triton's host TensorDescriptor API is importable."""
    if not has_triton_package():
        return False
    try:
        from triton.tools.tensor_descriptor import TensorDescriptor  # noqa: F401

        return True
    except ImportError:
        return False


def _quack_symmetric_mm(x: Tensor, *, out: Tensor) -> None:
    from ..utils import ensure_cute_available

    if (
        torch.version.hip is not None
        or not ensure_cute_available()
        or torch.cuda.get_device_capability(x.device)[0] != 10
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        torch.matmul(x, x.mT, out=out)
        return

    from torch._inductor.kernel.flex_gemm.runtime import inductor_quack_cache_dir
    from torch._vendor.quack.cache import cache_dir_override
    from torch._vendor.quack.gemm_interface import gemm_symmetric

    with cache_dir_override(inductor_quack_cache_dir()):
        gemm_symmetric(x, x.mT, out=out)


def _triton_symmetric_mm(x: Tensor, *, out: Tensor) -> None:
    """Compute x @ x.mT into out via Triton TMA SYRK, falling back to torch.matmul."""
    if (
        torch.version.hip is not None
        or not _has_triton_tma_descriptor()
        or x.ndim not in (2, 3)
        or x.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or x.device.type != "cuda"
        or out.device != x.device
        or torch.cuda.get_device_capability(x.device)[0] not in (9, 10)
        or not x.is_contiguous()
        or not out.is_contiguous()
        or x.data_ptr() % 16
        or out.data_ptr() % 16
        or x.shape[-2] % 8
        or x.shape[-1] % 8
        or out.shape != (*x.shape[:-2], x.shape[-2], x.shape[-2])
    ):
        torch.matmul(x, x.mT, out=out)
        return

    from ._triton_symmetric_mm import triton_symmetric_mm_kernel

    triton_symmetric_mm_kernel(x, out)


quack_symmetric_mm_extern = ExternKernelChoice(_quack_symmetric_mm)
triton_symmetric_mm_extern = ExternKernelChoice(_triton_symmetric_mm)


@torch.library.custom_op(
    "inductor::quack_symmetric_mm", mutates_args=(), device_types="cuda"
)
def quack_symmetric_mm(x: Tensor) -> Tensor:
    out = torch.empty(
        (*x.shape[:-2], x.shape[-2], x.shape[-2]),
        dtype=x.dtype,
        device=x.device,
    )
    _quack_symmetric_mm(x, out=out)
    return out


@quack_symmetric_mm.register_fake
def _(x: Tensor) -> Tensor:
    return x.new_empty((*x.shape[:-2], x.shape[-2], x.shape[-2]))


@torch.library.custom_op(
    "inductor::triton_symmetric_mm", mutates_args=(), device_types="cuda"
)
def triton_symmetric_mm(x: Tensor) -> Tensor:
    out = torch.empty(
        (*x.shape[:-2], x.shape[-2], x.shape[-2]),
        dtype=x.dtype,
        device=x.device,
    )
    _triton_symmetric_mm(x, out=out)
    return out


@triton_symmetric_mm.register_fake
def _(x: Tensor) -> Tensor:
    return x.new_empty((*x.shape[:-2], x.shape[-2], x.shape[-2]))


def _symmetric_mm_lowering(x, extern_choice: ExternKernelChoice):
    x = ExternKernel.require_contiguous(realize_inputs(x))
    size = x.get_size()
    output_size = [*size[:-2], size[-2], size[-2]]
    layout = FixedLayout(
        x.get_device_or_error(),
        x.get_dtype(),
        output_size,
        FlexibleLayout.contiguous_strides(output_size),
    )
    return extern_choice.bind([x], layout).output_node()


@register_lowering(
    torch.ops.inductor.quack_symmetric_mm.default, type_promotion_kind=None
)
def quack_symmetric_mm_lowering(x):
    return _symmetric_mm_lowering(x, quack_symmetric_mm_extern)


@register_lowering(
    torch.ops.inductor.triton_symmetric_mm.default, type_promotion_kind=None
)
def triton_symmetric_mm_lowering(x):
    return _symmetric_mm_lowering(x, triton_symmetric_mm_extern)
