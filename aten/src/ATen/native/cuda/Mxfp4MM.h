#pragma once

#include <ATen/core/Tensor.h>

namespace at::native {

bool mxfp4_sm12x_supported(c10::DeviceIndex device);

Tensor& scaled_mxfp4_sm120(
    const Tensor& mat_a,
    const Tensor& mat_b,
    const Tensor& scale_a,
    const Tensor& scale_b,
    Tensor& out);

}
