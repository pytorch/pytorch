#include <ATen/native/torq_tile/BuildConfig.h>
#include <ATen/native/torq_tile/KernelOps.h>

#if AT_TORQ_TILE_HAS_RVV_F16
#include <riscv_vector.h>
#include <torq_tile/gemm/gemm_f16_f16/gemm_1xnbias_clamp_f16_f16p_f16p/tqt_gemm_1xnbias_clamp_f16_f16p_f16p_8x1vl_f32acc_rvv.h>

void tqt_aten_gemm_fp16(
    size_t m,
    size_t n,
    size_t k,
    const void* a,
    const void* b,
    void* c,
    size_t ldc) {
  tqt_run_gemm_1xnbias_clamp_f16_f16p_f16p_8x1vl_f32acc_rvv(
      m,
      n,
      k,
      a,
      k,
      0,
      b,
      k,
      0,
      nullptr,
      ldc,
      c,
      ldc,
      nullptr,
      static_cast<float16_t>(-INFINITY),
      static_cast<float16_t>(INFINITY));
}
#endif
