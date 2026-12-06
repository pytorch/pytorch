// ROCm cached-row LayerNorm / RMSNorm kernels (LayerNormROCm.cu), instantiated for float, Half and BFloat16.
//
// Both entry points return false, having launched nothing, when they do not take the problem: an architecture
// the kernels are not enabled on, unaligned pointers, a row shape without a fitting configuration, or (backward)
// no dX, no gamma or neither dgamma nor dbeta requested. The caller then runs its existing kernels.
// gamma, beta, dgamma and dbeta may be null; mean is not accessed for RMSNorm.
#pragma once

#ifdef USE_ROCM

#include <cstdint>

namespace at::native {

template <typename T>
bool layer_norm_fwd_rocm(const T* X, const T* gamma, const T* beta, T* Y, float* mean, float* rstd, int64_t M,
                         int64_t N, float eps, bool rms);

template <typename T>
bool layer_norm_bwd_rocm(const T* dY, const T* X, const float* mean, const float* rstd, const T* gamma, T* dX,
                         T* dgamma, T* dbeta, int64_t M, int64_t N, bool rms);

}  // namespace at::native

#endif  // USE_ROCM
