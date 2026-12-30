#pragma once

#include <ATen/core/Tensor.h>
#include <ATen/native/DispatchStub.h>

#include <optional>

namespace at::native {

// Preconditions guaranteed by ScaledBlas.cpp: 2D kFloat4_e2m1fn_x2 mat_a
// [M, K_packed] (stride(1) == 1) and mat_b [K_packed, N] (stride(0) == 1);
// contiguous kFloat8_e4m3fn scale_a/scale_b (NO_SWIZZLE or SWIZZLE_32_4_4);
// optional paired 1-element kFloat global_scale_a/b and N-element bias;
// pre-sized non-overlapping [M, N] out; bias/out in BFloat16, Half, or Float.
using scaled_mm_nvfp4_fn = void (*)(
    const Tensor& mat_a,
    const Tensor& mat_b,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& global_scale_a,
    const std::optional<Tensor>& global_scale_b,
    bool swizzle_a,
    bool swizzle_b,
    const std::optional<Tensor>& bias,
    Tensor& out);

DECLARE_DISPATCH(scaled_mm_nvfp4_fn, scaled_mm_nvfp4_stub)

} // namespace at::native
