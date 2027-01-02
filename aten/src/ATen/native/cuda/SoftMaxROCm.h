// ROCm cached-row softmax kernels (SoftMaxROCm.cu), instantiated for float, Half and BFloat16 input with output of
// the same type, and for Half and BFloat16 input with float output (half_to_float).
//
// Softmax of each of the M contiguous rows of N elements at X. Y may be X. Returns false, having launched nothing,
// for an architecture the kernels are not enabled on or a shape they do not take; the caller then runs its existing
// kernels.
#pragma once

#ifdef USE_ROCM

#include <cstdint>

namespace at::native {

template <typename In, typename Out>
bool softmax_fwd_rocm(const In* X, Out* Y, int64_t M, int64_t N);

}  // namespace at::native

#endif  // USE_ROCM
