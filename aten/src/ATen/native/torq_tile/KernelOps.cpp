#include <ATen/native/torq_tile/BuildConfig.h>
#include <ATen/native/torq_tile/KernelOps.h>
#include <riscv_vector.h>
#include <algorithm>
#include <stdexcept>

size_t tqt_aten_nr16(void) {
  // Both native 16-bit kernels use one e16,m1 panel. Keep this getter
  // independent of either optional kernel and read the CSR only on demand.
  size_t vlenb;
  asm volatile("csrr %0, vlenb" : "=r"(vlenb));
  return vlenb / sizeof(uint16_t);
}

void tqt_aten_pack16(
    size_t rows,
    size_t k,
    const void* src,
    size_t rs,
    size_t cs,
    size_t panel,
    void* dst) {
  auto in = static_cast<const uint16_t*>(src);
  auto out = static_cast<uint16_t*>(dst);
  for (size_t i = 0; i < rows; i += panel) {
    const size_t width = std::min(panel, rows - i);
    if (cs == 1) {
      for (size_t r = 0; r < width; ++r) {
        for (size_t q = 0; q < k;) {
          size_t vl = __riscv_vsetvl_e16m1(k - q);
          auto x = __riscv_vle16_v_u16m1(in + (i + r) * rs + q, vl);
          __riscv_vsse16_v_u16m1(out + i * k + q * width + r, width * 2, x, vl);
          q += vl;
        }
      }
    } else {
      for (size_t q = 0; q < k; ++q) {
        for (size_t r = 0; r < width;) {
          size_t vl = __riscv_vsetvl_e16m1(width - r);
          auto x =
              __riscv_vlse16_v_u16m1(in + (i + r) * rs + q * cs, rs * 2, vl);
          __riscv_vse16_v_u16m1(out + i * k + q * width + r, x, vl);
          r += vl;
        }
      }
    }
  }
}

void tqt_aten_gemm16(
    tqt_aten_dtype dtype,
    size_t m,
    size_t n,
    size_t k,
    const void* a,
    const void* b,
    void* c,
    size_t ldc) {
  if (dtype == TQT_ATEN_FLOAT16) {
#if AT_TORQ_TILE_HAS_RVV_F16
    tqt_aten_gemm_fp16(m, n, k, a, b, c, ldc);
    return;
#else
    // @allow-raw-throw: this scalar-ABI library has no c10 dependency.
    throw std::runtime_error("torq-tile FP16 kernel was not compiled");
#endif
  }
  // @allow-raw-throw: this scalar-ABI library has no c10 dependency.
  throw std::invalid_argument("invalid torq-tile native 16-bit GEMM dtype");
}
