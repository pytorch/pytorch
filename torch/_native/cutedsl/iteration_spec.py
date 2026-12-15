"""Torch-free C++ views for native AOT TensorIterator launches."""


def cpp_iterator_view(dimensions: int) -> str:
    return f"""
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
