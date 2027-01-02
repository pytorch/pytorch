#pragma once

#include <c10/core/Scalar.h>
#include <c10/util/BFloat16-math.h>
#include <c10/util/FloatRounding.h>

namespace at::native {

// The threshold of threshold/threshold_backward as scalar_t. CPU compares
// reduced floating types in float. Every scalar_t is exact in float, so
// float(x) <= t is equivalent to x <= t rounded toward -inf to scalar_t, for
// every x of type scalar_t, including +-inf and NaN.
template <typename scalar_t>
inline scalar_t threshold_to_dtype(const c10::Scalar& threshold) {
  if constexpr (c10::is_reduced_floating_point_v<scalar_t>) {
    return c10::convert_with_rounding<scalar_t>(threshold.to<float>(), c10::FloatRoundingMode::TowardNegative);
  } else {
    return threshold.to<scalar_t>();
  }
}

} // namespace at::native
