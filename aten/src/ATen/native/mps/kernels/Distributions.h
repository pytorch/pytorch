#pragma once
#include <c10/metal/common.h>

// Budget of Philox offsets reserved per output element by the rejection
// samplers (binomial, gamma, dirichlet, poisson): each element offsets its
// stream by elem_idx * kRandomsStridePerElement, and the host advances the
// generator by kRandomsStridePerElement * numel. Not enforced; an element that
// needs more draws reads into the next element's stream.
C10_METAL_CONSTEXPR uint32_t kRandomsStridePerElement = 32;

// Threadgroup buffer size of randperm_small, an upper bound for its n
C10_METAL_CONSTEXPR uint32_t kRandpermSmallMaxN = 4096;

// Outputs written per random_int thread; one Philox call yields 4 x 32 bits
constexpr inline uint32_t random_int_elems_per_thread(uint32_t elem_size) {
  return elem_size == 8 ? 2 : 4;
}
