"""Host-side TensorIterator geometry shared by CuTeDSL launchers and AOT codegen."""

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


def cpp_iterator_view(dimensions: int) -> str:
    return f"""
inline bool cutedsl_aot_offset_dims_ok(at::TensorIterator& iter) {{
  if (iter.ndim() <= {CUDA_OFFSET_MAX_DIMS} || !iter.numel()) return true;
  for (const auto& sub : iter.with_32bit_indexing()) {{
    if (sub.ndim() > {CUDA_OFFSET_MAX_DIMS}) return false;
  }}
  return true;
}}

inline at::Tensor cutedsl_aot_iteration_view(const at::Tensor& t,
    const at::TensorIteratorBase& iter, int operand, at::ScalarType dtype) {{
  TORCH_CHECK(iter.ndim() <= {dimensions}, "native AOT iterator rank exceeds {dimensions}");
  at::DimVector shape({dimensions}, 1), strides({dimensions}, 0);
  for (int d = 0; d < iter.ndim(); ++d) {{
    shape[d] = iter.shape()[d]; strides[d] = iter.strides(operand)[d] / t.element_size();
  }}
  const auto offset = (reinterpret_cast<intptr_t>(iter.data_ptr(operand)) -
      reinterpret_cast<intptr_t>(t.const_data_ptr())) / t.element_size();
  return at::empty({{0}}, t.options().dtype(dtype)).set_(t.storage(),
      t.storage_offset() + offset, shape, strides);
}}
"""
