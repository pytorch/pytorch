"""Host-side TensorIterator geometry for CuTeDSL launchers."""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch


CUDA_OFFSET_MAX_DIMS = 25  # aten/src/ATen/cuda/detail/OffsetCalculator.cuh


def cuda_offset_dims_ok(
    outputs: Sequence[torch.Tensor], inputs: Sequence[torch.Tensor] = ()
) -> bool:
    if outputs[0].ndim <= CUDA_OFFSET_MAX_DIMS or not outputs[0].numel():
        return True
    from torch._tensor_iterator import TensorIterator

    iterator = TensorIterator(
        outputs=list(outputs),
        const_inputs=list(inputs),
        resize_outputs=False,
        check_all_same_dtype=False,
        check_mem_overlap=False,
        allow_cpu_scalars=True,
    )
    return all(
        sub.ndim <= CUDA_OFFSET_MAX_DIMS for sub in iterator.with_32bit_indexing()
    )
