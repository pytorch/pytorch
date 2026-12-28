#pragma once

#include <ATen/Tensor.h>
#include <c10/core/ScalarType.h>
#include <optional>

namespace at {
namespace hip {
namespace detail {
// Returns true if the grouped GEMM was launched with CK; false if CK does not
// support this argument (shape/layout/type), in which case the caller should
// fall back to the default grouped GEMM.
bool group_gemm_ck(
    const at::Tensor& mat_a,
    const at::Tensor& mat_b,
    const std::optional<at::Tensor>& offs,
    const std::optional<at::Tensor>& bias,
    at::Tensor& out);

} // namespace detail
} // namespace hip
} // namespace at
