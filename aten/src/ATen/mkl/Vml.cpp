#include <ATen/mkl/Vml.h>

#include <c10/util/CallOnce.h>
#include <mkl.h>

namespace at::mkl {

// Workaround for a data race inside Intel's closed-source oneMKL, see
// https://github.com/pytorch/pytorch/issues/188792
//
// Every VML function (vmsSqrt, vmsCos, ...) picks its kernel from a table
// indexed by accuracy mode and CPU type, ttab[6 * (mode - 1) + cpu_type], where
// cpu_type comes from the undocumented mkl_vml_serv_cpu_detect(). That helper
// lazily fills a process-wide static shared by all VML functions, without any
// synchronization, and in two steps: it first stores the raw CPU code (9 on
// AVX-512) and only then overwrites it with the remapped table index (5).
// A thread that reads the cache between the two stores indexes past its row,
// so a VML_HA call on an AVX-512 CPU silently runs the AVX2 VML_EP kernel
// (about half of the mantissa bits correct, up to ~4000 ulp for float).
//
// at::vml (ATen/cpu/vml.h) calls VML from every intra-op thread at once, so the
// first parallel VML call in a process could return a corrupted chunk. Seen with
// oneMKL 2024.2.x; the same code is still present in oneMKL 2025.0.
// As the cache can't be filled through a public API, make one tiny VML call
// serially, before any parallel region runs, to fill it.
void init_vml_dispatch() {
#ifndef __APPLE__
  static c10::once_flag flag;
  c10::call_once(flag, [] {
    float in = 1.f, out = 0.f;
    vmsSqrt(1, &in, &out, VML_HA | VML_FTZDAZ_OFF | VML_ERRMODE_IGNORE);
  });
#endif
}

} // namespace at::mkl
