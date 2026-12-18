#pragma once
#include <c10/metal/common.h>

// Upper bound on the random numbers one thread of a rejection sampler
// (binomial, gamma, poisson) consumes. Each thread offsets its Philox stream by
// tid * kRandomsStridePerThread, and the host advances the generator offset by
// kRandomsStridePerThread * numel, so both sides must agree.
C10_METAL_CONSTEXPR uint32_t kRandomsStridePerThread = 32;
