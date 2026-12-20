#pragma once

#include <ATen/native/SparseTensorUtils.h>

namespace at::native {

TORCH_API at::sparse::SparseTensor& mul_out_sparse_scalar(at::sparse::SparseTensor& r, const at::sparse::SparseTensor& t, const Scalar& value);
TORCH_API at::sparse::SparseTensor& mul_out_sparse_zerodim(at::sparse::SparseTensor& r, const at::sparse::SparseTensor& t, const Tensor& value);
TORCH_API at::sparse::SparseTensor& _mul_dense_sparse_out(const Tensor& d, const Tensor& s, Tensor& res);
TORCH_API at::sparse::SparseTensor& _mul_sparse_sparse_zero_dim_out(const Tensor& zero_dim, const Tensor& other, Tensor& res);
TORCH_API at::sparse::SparseTensor& _mul_sparse_sparse_out(const Tensor& x, const Tensor& y, Tensor& res);

} // namespace at::native
