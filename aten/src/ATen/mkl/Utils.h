#pragma once

#include <c10/util/CallOnce.h>
#include <mkl_types.h>
#include <mkl_vml.h>

static inline MKL_INT mkl_int_cast(int64_t value, const char* varname) {
  auto result = static_cast<MKL_INT>(value);
  TORCH_CHECK(
      static_cast<int64_t>(result) == value,
      "mkl_int_cast: The value of ",
      varname,
      "(",
      (long long)value,
      ") is too large to fit into a MKL_INT (",
      sizeof(MKL_INT),
      " bytes)");
  return result;
}

namespace at::mkl {

// Workaround for a data race in oneMKL, see
// https://github.com/pytorch/pytorch/issues/188792
// The CPU-type cache that selects VML kernels is filled lazily and without
// synchronization, so concurrent first calls can dispatch to a low-accuracy
// kernel. Fill it with one serial call before any parallel region runs.
static inline void init_vml_dispatch() {
#ifndef __APPLE__
  static c10::once_flag flag;
  c10::call_once(flag, [] {
    float in = 1.f, out = 0.f;
    vmsSqrt(1, &in, &out, VML_HA | VML_FTZDAZ_OFF | VML_ERRMODE_IGNORE);
  });
#endif
}

} // namespace at::mkl
