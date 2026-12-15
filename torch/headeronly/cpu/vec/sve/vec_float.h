#pragma once

#if defined(__ARM_FEATURE_SVE) && \
    (defined(CPU_CAPABILITY_SVE128) || defined(CPU_CAPABILITY_SVE256))

#include <arm_sve.h>
#include <torch/headeronly/cpu/vec/sve/sve_helper.h>
#include <torch/headeronly/macros/Macros.h>
#include <cmath>

#if defined(CPU_CAPABILITY_SVE256)
#if !defined(AT_VEC_CUSTOM_MATH) && defined(AT_BUILD_ARM_VEC256_WITH_SLEEF)
#include <sleef.h>
#define TORCH_HEADERONLY_SVE_USE_SLEEF(sleef_code, non_sleef_code) sleef_code
#else
#define TORCH_HEADERONLY_SVE_USE_SLEEF(sleef_code, non_sleef_code) \
  non_sleef_code
#endif
#endif

HIDDEN_NAMESPACE_BEGIN(torch, headeronly, vec)

// Implementation copied from Arm Optimized Routines:
// https://github.com/ARM-software/optimized-routines/blob/v26.07/math/aarch64/sve/expf.c
static inline svfloat32_t exp_u20_fast_path(svfloat32_t values) {
  // For |x| >= 0x1.5d5e2ap+6f (~87.34), exp(x) may overflow or become
  // subnormal, which FEXPA does not handle accurately; callers should handle
  // those inputs separately.
  const svfloat32_t ln2_hi = svdup_n_f32(0x1.62e4p-1f);
  const svfloat32_t ln2_lo = svdup_n_f32(0x1.7f7d1cp-20f);
  const svfloat32_t c1 = svdup_n_f32(0.5f);
  const svfloat32_t inv_ln2 = svdup_n_f32(0x1.715476p+0f);

  const float shift = 0x1.803f8p17f;

  /* n = round(x/(ln2/N)).  */
  svfloat32_t z = svmad_x(svptrue_b32(), inv_ln2, values, shift);
  svfloat32_t n = svsub_x(svptrue_b32(), z, shift);

  /* r = x - n*ln2/N.  */
  svfloat32_t r = values;
  r = svmls_x(svptrue_b32(), r, n, ln2_hi);
  r = svmls_x(svptrue_b32(), r, n, ln2_lo);

  /* scale = 2^(n/N).  */
  svfloat32_t scale = svexpa(svreinterpret_u32(z));

  /* poly(r) = exp(r) - 1 ~= r + 0.5 r^2.  */
  svfloat32_t r2 = svmul_x(svptrue_b32(), r, r);
  svfloat32_t poly = svmla_x(svptrue_b32(), r, r2, c1);
  return svmla_x(svptrue_b32(), scale, scale, poly);
}

// Implementation from Arm Optimized Routines:
// https://github.com/ARM-software/optimized-routines/blob/v26.01/math/aarch64/experimental/sve/sv_expf_inline.h
static inline svfloat32_t fexp_u20(svfloat32_t values) {
  // fast exponential intended for cases where outputs will be downcasted to
  // FP16 / BF16 (e.g. attention softmax).
  // Accurate within 1 ULP for FP16
  // Accurate within 1 ULP for BF16 for inputs in [-87.346, max_float] &
  // clamps
  //  inputs < -87.346 to zero.
  // Implementation is similar to exp_u20, but:
  // - approximates exp(r) - 1 as r instead of r + 0.5 r^2
  // - does not split natural log (ln) into high / low parts
  // - avoids special case code by clamping exp(x) to 0 for x < -87.346 and
  // inf for x > 88.717

  constexpr float upper_bound = 0x1.62dea4p+6f;
  constexpr float lower_bound = -0x1.5d619ap+6f;

  const svfloat32_t ln2 = svdup_n_f32(0x1.62e43p-1f);
  const svfloat32_t inv_ln2 = svdup_n_f32(0x1.715476p+0f);

  constexpr float shift = 0x1.803f8p17f;

  // exp(x) = 2^n (1 + poly(r)), with 1 + poly(r) in [1/sqrt(2),sqrt(2)]
  // x = ln2*n + r, with r in [-ln2/2, ln2/2] and poly(r) ~= r.

  // n = round(x/(ln2/N))
  svfloat32_t z = svmad_x(svptrue_b32(), inv_ln2, values, shift);
  svfloat32_t n = svsub_x(svptrue_b32(), z, shift);

  // n = round(x/(ln2/N))
  svfloat32_t r = svmls_x(svptrue_b32(), values, n, ln2);

  // scale = 2^(n/N)
  svfloat32_t scale = svexpa(svreinterpret_u32(z));

  // poly(r) = exp(r) - 1 ~= r
  svfloat32_t y = svmla_x(svptrue_b32(), scale, scale, r);

  // clamp to 0, inf
  y = svsel_f32(
      svcmplt_f32(svptrue_b32(), values, svdup_n_f32(lower_bound)),
      svdup_n_f32(0.0f),
      y);
  y = svsel_f32(
      svcmpgt_f32(svptrue_b32(), values, svdup_n_f32(upper_bound)),
      svdup_n_f32(INFINITY),
      y);
  return y;
}

HIDDEN_NAMESPACE_END(torch, headeronly, vec)

namespace at::vec {
// Note [CPU_CAPABILITY namespace]
// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
// This header, and all of its subheaders, will be compiled with
// different architecture flags for each supported set of vector
// intrinsics. So we need to make sure they aren't inadvertently
// linked together. We do this by declaring objects in an `inline
// namespace` which changes the name mangling, but can still be
// accessed as `at::vec`.
inline namespace CPU_CAPABILITY {

using torch::headeronly::vec::exp_u20_fast_path;
using torch::headeronly::vec::fexp_u20;

#if defined(CPU_CAPABILITY_SVE256)

template <>
struct is_vec_specialized_for<float> : std::bool_constant<true> {};

template <>
struct VecBoolType<float> {
  using type = SveVecBool<float>;
};

template <>
class Vectorized<float> {
 private:
  vls_float32_t values;

 public:
  using value_type = float;
  using size_type = int;
  C10_HIDDEN static constexpr size_type size() {
    return VECTOR_WIDTH / sizeof(float);
  }
  C10_HIDDEN Vectorized() {
    values = svdup_n_f32(0);
  }
  C10_HIDDEN Vectorized(svfloat32_t v) : values(v) {}
  C10_HIDDEN Vectorized(float val) {
    values = svdup_n_f32(val);
  }
  // A comparison result as a mask: all bits set in a true lane.
  C10_HIDDEN Vectorized(VecBool<float> p)
      : values(svsel_f32(p, ALL_F32_TRUE_MASK, ALL_F32_FALSE_MASK)) {}
  template <
      typename... Args,
      typename = std::enable_if_t<(sizeof...(Args) == size())>>
  C10_HIDDEN Vectorized(Args... vals) {
    __at_align__ float buffer[size()] = {vals...};
    values = svld1_f32(ptrue, buffer);
  }
  C10_HIDDEN operator svfloat32_t() const {
    return values;
  }
  template <uint64_t mask>
  C10_HIDDEN static Vectorized<float> blend(
      const Vectorized<float>& a,
      const Vectorized<float>& b) {
    // Build an array of flags: each element is 1 if the corresponding bit in
    // 'mask' is set, 0 otherwise.
    __at_align__ int32_t flag_arr[size()];
    for (int i = 0; i < size(); i++) {
      flag_arr[i] = (mask & (1ULL << i)) ? 1 : 0;
    }
    // Load the flag array into an SVE int32 vector.
    svint32_t int_mask = svld1_s32(svptrue_b32(), flag_arr);
    // Compare each lane of int_mask to 0; returns an svbool_t predicate where
    // true indicates a nonzero flag.
    svbool_t blend_mask = svcmpne_n_s32(svptrue_b32(), int_mask, 0);
    // Use svsel to select elements from b where the predicate is true, else
    // from a.
    svfloat32_t result = svsel_f32(blend_mask, b.values, a.values);
    return Vectorized<float>(result);
  }
  C10_HIDDEN static Vectorized<float> blendv(
      const Vectorized<float>& a,
      const Vectorized<float>& b,
      const Vectorized<float>& mask_) {
    svbool_t mask =
        svcmpeq_s32(ptrue, svreinterpret_s32_f32(mask_), ALL_S32_TRUE_MASK);
    return svsel_f32(mask, b, a);
  }
  C10_HIDDEN static Vectorized<float> blendv(
      const Vectorized<float>& a,
      const Vectorized<float>& b,
      VecBool<float> mask) {
    return svsel_f32(mask, b, a);
  }
  template <typename step_t>
  C10_HIDDEN static Vectorized<float> arange(
      float base = 0.f,
      step_t step = static_cast<step_t>(1)) {
    __at_align__ float buffer[size()];
    for (int64_t i = 0; i < size(); i++) {
      buffer[i] = base + i * step;
    }
    return svld1_f32(ptrue, buffer);
  }
  C10_HIDDEN static Vectorized<float> set(
      const Vectorized<float>& a,
      const Vectorized<float>& b,
      int64_t count = size()) {
    if (count == 0) {
      return a;
    } else if (count < size()) {
      return svsel_f32(svwhilelt_b32(0ull, count), b, a);
    }
    return b;
  }
  C10_HIDDEN static Vectorized<float> loadu(
      const void* ptr,
      int64_t count = size()) {
    if (count == size())
      return svld1_f32(ptrue, reinterpret_cast<const float*>(ptr));
    svbool_t pg = svwhilelt_b32(0ull, count);
    return svld1_f32(pg, reinterpret_cast<const float*>(ptr));
  }
  C10_HIDDEN void store(void* ptr, int64_t count = size()) const {
    if (count == size()) {
      svst1_f32(ptrue, reinterpret_cast<float*>(ptr), values);
    } else {
      svbool_t pg = svwhilelt_b32(0ull, count);
      svst1_f32(pg, reinterpret_cast<float*>(ptr), values);
    }
  }
  const float& operator[](int idx) const = delete;
  float& operator[](int idx) = delete;
  C10_HIDDEN int64_t zero_mask() const {
    // returns an integer mask where all zero elements are translated to 1-bit
    // and others are translated to 0-bit
    int64_t mask = 0;
    __at_align__ int32_t mask_array[size()];

    svbool_t svbool_mask = svcmpeq_f32(ptrue, values, ZERO_F32);
    svst1_s32(
        ptrue,
        mask_array,
        svsel_s32(svbool_mask, ALL_S32_TRUE_MASK, ALL_S32_FALSE_MASK));
    for (int64_t i = 0; i < size(); ++i) {
      if (mask_array[i])
        mask |= (1ull << i);
    }
    return mask;
  }
  C10_HIDDEN VecBool<float> isnan() const {
    return svcmpuo_f32(ptrue, values, ZERO_F32);
  }
  C10_HIDDEN bool has_inf_nan() const {
    return svptest_any(
        ptrue,
        svcmpuo_f32(ptrue, svsub_f32_x(ptrue, values, values), ZERO_F32));
  }
  C10_HIDDEN Vectorized<float> map(float (*f)(float)) const {
    __at_align__ float tmp[size()];
    store(tmp);
    for (int64_t i = 0; i < size(); ++i) {
      tmp[i] = f(tmp[i]);
    }
    return loadu(tmp);
  }
  C10_HIDDEN float reduce_add() const {
    return svaddv_f32(ptrue, values);
  }
  C10_HIDDEN float reduce_max() const {
    return svmaxv_f32(ptrue, values);
  }
  // A NaN (all bits set) where mask is true, this otherwise.
  C10_HIDDEN Vectorized<float> or_nan_if(VecBool<float> mask) const {
    return svsel_f32(mask, ALL_F32_TRUE_MASK, values);
  }
  C10_HIDDEN Vectorized<float> abs() const {
    return svabs_f32_x(ptrue, values);
  }
  C10_HIDDEN Vectorized<float> angle() const {
    const auto nan_vec = svdup_n_f32(NAN);
    const auto nan_mask = svcmpuo_f32(ptrue, values, ZERO_F32);
    const auto pi = svdup_n_f32(torch::headeronly::pi<float>);

    const auto neg_mask =
        svcmplt_n_s32(ptrue, svreinterpret_s32_f32(values), 0);
    auto angle = svsel_f32(neg_mask, pi, ZERO_F32);
    angle = svsel_f32(nan_mask, nan_vec, angle);
    return angle;
  }
  C10_HIDDEN Vectorized<float> real() const {
    return values;
  }
  C10_HIDDEN Vectorized<float> imag() const {
    return Vectorized<float>(0.f);
  }
  C10_HIDDEN Vectorized<float> conj() const {
    return values;
  }
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> acos() const;
  Vectorized<float> acosh() const;
  Vectorized<float> asin() const;
  Vectorized<float> asinh() const;
  Vectorized<float> atan() const;
  Vectorized<float> atanh() const;
  Vectorized<float> atan2(const Vectorized<float>& b) const;
  Vectorized<float> copysign(const Vectorized<float>& sign) const;
#else
  C10_HIDDEN Vectorized<float> acos() const {
    return TORCH_HEADERONLY_SVE_USE_SLEEF(
        Vectorized<float>(Sleef_acosfx_u10sve(values)), map(std::acos));
  }
  // Sleef acoshf/sinhf/coshf overflow for large float inputs where the scalar
  // C library returns finite results, because Sleef uses float-range
  // intermediates internally while the scalar C library uses double precision.
  C10_HIDDEN Vectorized<float> acosh() const {
    return map(std::acosh);
  }
  C10_HIDDEN Vectorized<float> asin() const {
    return TORCH_HEADERONLY_SVE_USE_SLEEF(
        Vectorized<float>(Sleef_asinfx_u10sve(values)), map(std::asin));
  }
  C10_HIDDEN Vectorized<float> asinh() const {
    return TORCH_HEADERONLY_SVE_USE_SLEEF(
        Vectorized<float>(Sleef_asinhfx_u10sve(values)), map(std::asinh));
  }
  C10_HIDDEN Vectorized<float> atan() const {
    return TORCH_HEADERONLY_SVE_USE_SLEEF(
        Vectorized<float>(Sleef_atanfx_u10sve(values)), map(std::atan));
  }
  C10_HIDDEN Vectorized<float> atanh() const {
    return TORCH_HEADERONLY_SVE_USE_SLEEF(
        Vectorized<float>(Sleef_atanhfx_u10sve(values)), map(std::atanh));
  }
  C10_HIDDEN Vectorized<float> atan2(const Vectorized<float>& b) const {
    TORCH_HEADERONLY_SVE_USE_SLEEF(
        { return Vectorized<float>(Sleef_atan2fx_u10sve(values, b)); },
        {
          __at_align__ float tmp[size()];
          __at_align__ float tmp_b[size()];
          store(tmp);
          b.store(tmp_b);
          for (int64_t i = 0; i < size(); i++) {
            tmp[i] = std::atan2(tmp[i], tmp_b[i]);
          }
          return loadu(tmp);
        });
  }
  C10_HIDDEN Vectorized<float> copysign(const Vectorized<float>& sign) const {
    TORCH_HEADERONLY_SVE_USE_SLEEF(
        { return Vectorized<float>(Sleef_copysignfx_sve(values, sign)); },
        {
          __at_align__ float tmp[size()];
          __at_align__ float tmp_sign[size()];
          store(tmp);
          sign.store(tmp_sign);
          for (int64_t i = 0; i < size(); ++i) {
            tmp[i] = std::copysign(tmp[i], tmp_sign[i]);
          }
          return loadu(tmp);
        });
  }
#endif
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> erf() const;
  Vectorized<float> erfc() const;
  Vectorized<float> erfinv() const;
  Vectorized<float> exp() const;
  Vectorized<float> exp2() const;
  Vectorized<float> expm1() const;
#else
  C10_HIDDEN Vectorized<float> erf() const {
    return TORCH_HEADERONLY_SVE_USE_SLEEF(
        Vectorized<float>(Sleef_erffx_u10sve(values)), map(std::erf));
  }
  C10_HIDDEN Vectorized<float> erfc() const {
    return TORCH_HEADERONLY_SVE_USE_SLEEF(
        Vectorized<float>(Sleef_erfcfx_u15sve(values)), map(std::erfc));
  }
  C10_HIDDEN Vectorized<float> erfinv() const {
    return map(torch::headeronly::calc_erfinv);
  }
  C10_HIDDEN Vectorized<float> exp() const {
    return TORCH_HEADERONLY_SVE_USE_SLEEF(
        Vectorized<float>(Sleef_expfx_u10sve(values)), map(std::exp));
  }
  C10_HIDDEN Vectorized<float> exp2() const {
    return TORCH_HEADERONLY_SVE_USE_SLEEF(
        Vectorized<float>(Sleef_exp2fx_u10sve(values)), map(std::exp2));
  }
  C10_HIDDEN Vectorized<float> expm1() const {
    return TORCH_HEADERONLY_SVE_USE_SLEEF(
        Vectorized<float>(Sleef_expm1fx_u10sve(values)), map(std::expm1));
  }
#endif
  C10_HIDDEN Vectorized<float> exp_u20() const {
    // special case to handle special inputs that are too large or too small
    // i.e. where there's at least one element x, s.t. |x| >= 87.3...
    svbool_t is_special_case = svacgt(svptrue_b32(), values, 0x1.5d5e2ap+6f);
    if (svptest_any(svptrue_b32(), is_special_case)) {
      return exp();
    }
    return torch::headeronly::vec::exp_u20_fast_path(values);
  }
  C10_HIDDEN Vectorized<float> fexp_u20() const {
    return torch::headeronly::vec::fexp_u20(values);
  }
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> fmod(const Vectorized<float>& q) const;
  Vectorized<float> hypot(const Vectorized<float>& b) const;
  Vectorized<float> i0() const;
  Vectorized<float> i0e() const;
  Vectorized<float> digamma() const;
  Vectorized<float> igamma(const Vectorized<float>& x) const;
  Vectorized<float> igammac(const Vectorized<float>& x) const;
  Vectorized<float> nextafter(const Vectorized<float>& b) const;
  Vectorized<float> log() const;
  Vectorized<float> log2() const;
  Vectorized<float> log10() const;
  Vectorized<float> log1p() const;
#else
  C10_HIDDEN Vectorized<float> fmod(const Vectorized<float>& q) const {
    TORCH_HEADERONLY_SVE_USE_SLEEF(
        { return Vectorized<float>(Sleef_fmodfx_sve(values, q)); },
        {
          __at_align__ float tmp[size()];
          __at_align__ float tmp_q[size()];
          store(tmp);
          q.store(tmp_q);
          for (int64_t i = 0; i < size(); ++i) {
            tmp[i] = std::fmod(tmp[i], tmp_q[i]);
          }
          return loadu(tmp);
        });
  }
  C10_HIDDEN Vectorized<float> hypot(const Vectorized<float>& b) const {
    TORCH_HEADERONLY_SVE_USE_SLEEF(
        { return Vectorized<float>(Sleef_hypotfx_u05sve(values, b)); },
        {
          __at_align__ float tmp[size()];
          __at_align__ float tmp_b[size()];
          store(tmp);
          b.store(tmp_b);
          for (int64_t i = 0; i < size(); i++) {
            tmp[i] = std::hypot(tmp[i], tmp_b[i]);
          }
          return loadu(tmp);
        });
  }
  C10_HIDDEN Vectorized<float> i0() const {
    return map(torch::headeronly::calc_i0);
  }
  C10_HIDDEN Vectorized<float> i0e() const {
    return map(torch::headeronly::calc_i0e);
  }
  C10_HIDDEN Vectorized<float> digamma() const {
    return map(torch::headeronly::calc_digamma);
  }
  C10_HIDDEN Vectorized<float> igamma(const Vectorized<float>& x) const {
    __at_align__ float tmp[size()];
    __at_align__ float tmp_x[size()];
    store(tmp);
    x.store(tmp_x);
    for (int64_t i = 0; i < size(); i++) {
      tmp[i] = torch::headeronly::calc_igamma(tmp[i], tmp_x[i]);
    }
    return loadu(tmp);
  }
  C10_HIDDEN Vectorized<float> igammac(const Vectorized<float>& x) const {
    __at_align__ float tmp[size()];
    __at_align__ float tmp_x[size()];
    store(tmp);
    x.store(tmp_x);
    for (int64_t i = 0; i < size(); i++) {
      tmp[i] = torch::headeronly::calc_igammac(tmp[i], tmp_x[i]);
    }
    return loadu(tmp);
  }
  C10_HIDDEN Vectorized<float> nextafter(const Vectorized<float>& b) const {
    TORCH_HEADERONLY_SVE_USE_SLEEF(
        { return Vectorized<float>(Sleef_nextafterfx_sve(values, b)); },
        {
          __at_align__ float tmp[size()];
          __at_align__ float tmp_b[size()];
          store(tmp);
          b.store(tmp_b);
          for (int64_t i = 0; i < size(); ++i) {
            tmp[i] = std::nextafter(tmp[i], tmp_b[i]);
          }
          return loadu(tmp);
        });
  }
  C10_HIDDEN Vectorized<float> log() const {
    return TORCH_HEADERONLY_SVE_USE_SLEEF(
        Vectorized<float>(Sleef_logfx_u10sve(values)), map(std::log));
  }
  C10_HIDDEN Vectorized<float> log2() const {
    return TORCH_HEADERONLY_SVE_USE_SLEEF(
        Vectorized<float>(Sleef_log2fx_u10sve(values)), map(std::log2));
  }
  C10_HIDDEN Vectorized<float> log10() const {
    return TORCH_HEADERONLY_SVE_USE_SLEEF(
        Vectorized<float>(Sleef_log10fx_u10sve(values)), map(std::log10));
  }
  C10_HIDDEN Vectorized<float> log1p() const {
    return TORCH_HEADERONLY_SVE_USE_SLEEF(
        Vectorized<float>(Sleef_log1pfx_u10sve(values)), map(std::log1p));
  }
#endif
  C10_HIDDEN Vectorized<float> frac() const;
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> sin() const;
  Vectorized<float> sinh() const;
  Vectorized<float> cos() const;
  Vectorized<float> cosh() const;
  Vectorized<float> ceil() const;
  Vectorized<float> floor() const;
#else
  C10_HIDDEN Vectorized<float> sin() const {
    return TORCH_HEADERONLY_SVE_USE_SLEEF(
        Vectorized<float>(Sleef_sinfx_u35sve(values)), map(std::sin));
  }
  // Sleef sinhf/coshf overflow for large float inputs where std::sinh/cosh
  // return finite results, because Sleef uses float-range intermediates
  // internally while the scalar C library uses double precision.
  C10_HIDDEN Vectorized<float> sinh() const {
    return map(std::sinh);
  }
  C10_HIDDEN Vectorized<float> cos() const {
    return TORCH_HEADERONLY_SVE_USE_SLEEF(
        Vectorized<float>(Sleef_cosfx_u35sve(values)), map(std::cos));
  }
  C10_HIDDEN Vectorized<float> cosh() const {
    return map(std::cosh);
  }
  C10_HIDDEN Vectorized<float> ceil() const {
    return svrintp_f32_x(ptrue, values);
  }
  C10_HIDDEN Vectorized<float> floor() const {
    return svrintm_f32_x(ptrue, values);
  }
#endif
  C10_HIDDEN Vectorized<float> neg() const {
    return svneg_f32_x(ptrue, values);
  }
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> round() const;
  Vectorized<float> tan() const;
  Vectorized<float> tanh() const;
#else
  C10_HIDDEN Vectorized<float> round() const {
    return svrinti_f32_x(ptrue, values);
  }
  C10_HIDDEN Vectorized<float> tan() const {
    return TORCH_HEADERONLY_SVE_USE_SLEEF(
        Vectorized<float>(Sleef_tanfx_u10sve(values)), map(std::tan));
  }
  // Implementation is picked from
  // https://github.com/ARM-software/ComputeLibrary/blob/v25.01/src/core/NEON/SVEMath.inl#L179
#if defined(TORCH_INDUCTOR_PRECOMPILE_HEADERS) && defined(__GNUC__) && \
    !defined(__clang__) &&                                             \
    ((__GNUC__ == 14 && __GNUC_MINOR__ < 4) ||                         \
     (__GNUC__ == 15 && __GNUC_MINOR__ < 3))
  // GCC 14/15 can ICE when compiling AArch64 SVE intrinsics with PCH enabled
  // (GCC PR target/123457). The fix is expected in GCC 14.4 and 15.3, and is
  // backported to only some 14.3 and 15.2 packages, so conservatively guard by
  // upstream minor version.
  __attribute__((optimize("O0")))
#endif
  C10_HIDDEN Vectorized<float>
  tanh() const {
    // Constants used for the tanh calculation.
    const svfloat32_t CONST_1 =
        svdup_n_f32(1.f); // Constant 1.0f for the tanh formula.
    const svfloat32_t CONST_2 = svdup_n_f32(
        2.f); // Constant 2.0f for the tanh formula (used in exp(2x)).
    const svfloat32_t CONST_MIN_TANH = svdup_n_f32(
        -10.f); // Minimum threshold for input values to prevent overflow.
    const svfloat32_t CONST_MAX_TANH = svdup_n_f32(
        10.f); // Maximum threshold for input values to prevent overflow.

    // Step 1: Clamp the values within the range [-10, 10] to prevent overflow
    // during exponentiation. The tanh function approaches ±1 rapidly as the
    // input grows large, so we limit the input range to avoid numerical
    // instability. svmax_f32_z ensures values are greater than -10, and
    // svmin_f32_z ensures they are less than 10.
    svfloat32_t x = svmin_f32_z(
        ptrue, svmax_f32_z(ptrue, values, CONST_MIN_TANH), CONST_MAX_TANH);

    // Step 2: Calculate exp(2 * x), where x is the clamped value.
    // svmul_f32_z computes 2 * x, and exp_u20() computes the exponential of
    // the result (via Vectorized<float>, then auto-converts back to
    // svfloat32_t).
    svfloat32_t exp2x =
        Vectorized<float>(svmul_f32_z(ptrue, CONST_2, x)).exp_u20();

    // Step 3: Calculate the numerator of the tanh function, which is exp(2x)
    // - 1.
    svfloat32_t num = svsub_f32_z(ptrue, exp2x, CONST_1);

    // Step 4: Calculate the denominator of the tanh function, which is exp(2x)
    // + 1.
    svfloat32_t den = svadd_f32_z(ptrue, exp2x, CONST_1);

    // Step 5: Calculate the tanh function as the ratio of the numerator and
    // denominator: num / den.
    svfloat32_t tanh = svdiv_f32_z(ptrue, num, den);

    // Return the calculated tanh values.
    return tanh;
  }
#endif
  C10_HIDDEN Vectorized<float> trunc() const {
    return svrintz_f32_x(ptrue, values);
  }
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> lgamma() const;
#else
  C10_HIDDEN Vectorized<float> lgamma() const {
    return TORCH_HEADERONLY_SVE_USE_SLEEF(
        Vectorized<float>(Sleef_lgammafx_u10sve(values)), map(std::lgamma));
  }
#endif
  C10_HIDDEN Vectorized<float> sqrt() const {
    return svsqrt_f32_x(ptrue, values);
  }
  C10_HIDDEN Vectorized<float> reciprocal() const {
    return svdivr_f32_x(ptrue, values, ONE_F32);
  }
  C10_HIDDEN Vectorized<float> rsqrt() const {
    return svdivr_f32_x(ptrue, svsqrt_f32_x(ptrue, values), ONE_F32);
  }
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> pow(const Vectorized<float>& b) const;
#else
  C10_HIDDEN Vectorized<float> pow(const Vectorized<float>& b) const {
    TORCH_HEADERONLY_SVE_USE_SLEEF(
        { return Vectorized<float>(Sleef_powfx_u10sve(values, b)); },
        {
          __at_align__ float tmp[size()];
          __at_align__ float tmp_b[size()];
          store(tmp);
          b.store(tmp_b);
          for (int64_t i = 0; i < size(); i++) {
            tmp[i] = std::pow(tmp[i], tmp_b[i]);
          }
          return loadu(tmp);
        });
  }
#endif
  // Comparison using the _CMP_**_OQ predicate.
  //   `O`: get false if an operand is NaN
  //   `Q`: do not raise if an operand is NaN
  C10_HIDDEN VecBool<float> operator==(const Vectorized<float>& other) const {
    return svcmpeq_f32(ptrue, values, other);
  }

  C10_HIDDEN VecBool<float> operator!=(const Vectorized<float>& other) const {
    return svcmpne_f32(ptrue, values, other);
  }

  C10_HIDDEN VecBool<float> operator<(const Vectorized<float>& other) const {
    return svcmplt_f32(ptrue, values, other);
  }

  C10_HIDDEN VecBool<float> operator<=(const Vectorized<float>& other) const {
    return svcmple_f32(ptrue, values, other);
  }

  C10_HIDDEN VecBool<float> operator>(const Vectorized<float>& other) const {
    return svcmpgt_f32(ptrue, values, other);
  }

  C10_HIDDEN VecBool<float> operator>=(const Vectorized<float>& other) const {
    return svcmpge_f32(ptrue, values, other);
  }

  C10_HIDDEN Vectorized<float> eq(const Vectorized<float>& other) const;
  C10_HIDDEN Vectorized<float> ne(const Vectorized<float>& other) const;
  C10_HIDDEN Vectorized<float> gt(const Vectorized<float>& other) const;
  C10_HIDDEN Vectorized<float> ge(const Vectorized<float>& other) const;
  C10_HIDDEN Vectorized<float> lt(const Vectorized<float>& other) const;
  C10_HIDDEN Vectorized<float> le(const Vectorized<float>& other) const;
};

template <>
C10_HIDDEN Vectorized<float> inline operator+(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return svadd_f32_x(ptrue, a, b);
}

template <>
C10_HIDDEN Vectorized<float> inline operator-(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return svsub_f32_x(ptrue, a, b);
}

template <>
C10_HIDDEN Vectorized<float> inline operator*(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return svmul_f32_x(ptrue, a, b);
}

template <>
C10_HIDDEN Vectorized<float> inline operator/(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return svdiv_f32_x(ptrue, a, b);
}

// frac. Implement this here so we can use subtraction
C10_HIDDEN Vectorized<float> inline Vectorized<float>::frac() const {
  return *this - this->trunc();
}

// Implements the IEEE 754 201X `maximum` operation, which propagates NaN if
// either input is a NaN.
template <>
C10_HIDDEN Vectorized<float> inline maximum(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return svmax_f32_x(ptrue, a, b);
}

// Implements the IEEE 754 201X `minimum` operation, which propagates NaN if
// either input is a NaN.
template <>
C10_HIDDEN Vectorized<float> inline minimum(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return svmin_f32_x(ptrue, a, b);
}

template <>
C10_HIDDEN Vectorized<float> inline clamp(
    const Vectorized<float>& a,
    const Vectorized<float>& min,
    const Vectorized<float>& max) {
  return svmin_f32_x(ptrue, max, svmax_f32_x(ptrue, min, a));
}

template <>
C10_HIDDEN Vectorized<float> inline clamp_max(
    const Vectorized<float>& a,
    const Vectorized<float>& max) {
  return svmin_f32_x(ptrue, max, a);
}

template <>
C10_HIDDEN Vectorized<float> inline clamp_min(
    const Vectorized<float>& a,
    const Vectorized<float>& min) {
  return svmax_f32_x(ptrue, min, a);
}

template <>
C10_HIDDEN Vectorized<float> inline operator&(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return svreinterpret_f32_s32(
      svand_s32_x(ptrue, svreinterpret_s32_f32(a), svreinterpret_s32_f32(b)));
}

template <>
C10_HIDDEN Vectorized<float> inline operator|(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return svreinterpret_f32_s32(
      svorr_s32_x(ptrue, svreinterpret_s32_f32(a), svreinterpret_s32_f32(b)));
}

template <>
C10_HIDDEN Vectorized<float> inline operator^(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return svreinterpret_f32_s32(
      sveor_s32_x(ptrue, svreinterpret_s32_f32(a), svreinterpret_s32_f32(b)));
}

C10_HIDDEN Vectorized<float> inline Vectorized<float>::eq(
    const Vectorized<float>& other) const {
  return svsel_f32(*this == other, ONE_F32, ZERO_F32);
}

C10_HIDDEN Vectorized<float> inline Vectorized<float>::ne(
    const Vectorized<float>& other) const {
  return svsel_f32(*this != other, ONE_F32, ZERO_F32);
}

C10_HIDDEN Vectorized<float> inline Vectorized<float>::gt(
    const Vectorized<float>& other) const {
  return svsel_f32(*this > other, ONE_F32, ZERO_F32);
}

C10_HIDDEN Vectorized<float> inline Vectorized<float>::ge(
    const Vectorized<float>& other) const {
  return svsel_f32(*this >= other, ONE_F32, ZERO_F32);
}

C10_HIDDEN Vectorized<float> inline Vectorized<float>::lt(
    const Vectorized<float>& other) const {
  return svsel_f32(*this < other, ONE_F32, ZERO_F32);
}

C10_HIDDEN Vectorized<float> inline Vectorized<float>::le(
    const Vectorized<float>& other) const {
  return svsel_f32(*this <= other, ONE_F32, ZERO_F32);
}

template <>
C10_HIDDEN inline void convert(const float* src, float* dst, int64_t n) {
  const int64_t fraction = n % Vectorized<float>::size();
#pragma unroll
  for (int64_t i = 0; i < n - fraction; i += Vectorized<float>::size()) {
    svst1_f32(ptrue, dst + i, svldnt1_f32(ptrue, src + i));
  }
#pragma unroll
  for (int64_t i = n - fraction; i < n; i += Vectorized<float>::size()) {
    svbool_t pg = svwhilelt_b32(i, n);
    svst1_f32(pg, dst + i, svldnt1_f32(pg, src + i));
  }
}

// The Half conversions below access Half values as their only member.
static_assert(
    std::is_standard_layout_v<torch::headeronly::Half> &&
    std::is_same_v<decltype(torch::headeronly::Half::x), uint16_t> &&
    sizeof(torch::headeronly::Half) == sizeof(uint16_t));

template <>
C10_HIDDEN inline void convert(
    const float* src,
    torch::headeronly::Half* dst,
    int64_t n) {
  const int64_t fraction = n % Vectorized<float>::size();
  // Access the values as their uint16_t member: GCC assumes that float16_t
  // accesses cannot alias Half (strict aliasing).
  auto dst_u16 = reinterpret_cast<uint16_t*>(dst);
  svbool_t pg_16 = svwhilelt_b16(0ull, Vectorized<float>::size());
  svbool_t pg_32 = svwhilelt_b32(0ull, Vectorized<float>::size());
#pragma unroll
  for (int64_t i = 0; i < n - fraction; i += Vectorized<float>::size()) {
    svfloat16_t src_vec = svuzp1_f16(
        svcvt_f16_f32_x(ptrue, svldnt1_f32(pg_32, src + i)), ZERO_F16);
    svst1_u16(pg_16, dst_u16 + i, svreinterpret_u16_f16(src_vec));
  }
#pragma unroll
  for (int64_t i = n - fraction; i < n; i += Vectorized<float>::size()) {
    pg_16 = svwhilelt_b16(i, n);
    pg_32 = svwhilelt_b32(i, n);
    svfloat16_t src_vec = svuzp1_f16(
        svcvt_f16_f32_x(ptrue, svldnt1_f32(pg_32, src + i)), ZERO_F16);
    svst1_u16(pg_16, dst_u16 + i, svreinterpret_u16_f16(src_vec));
  }
}

template <>
C10_HIDDEN inline void convert(
    const torch::headeronly::Half* src,
    float* dst,
    int64_t n) {
  const int64_t fraction = n % Vectorized<float>::size();
  // Access the values as their uint16_t member, as above.
  auto src_u16 = reinterpret_cast<const uint16_t*>(src);
  svbool_t pg_16 = svwhilelt_b16(0ull, Vectorized<float>::size());
  svbool_t pg_32 = svwhilelt_b32(0ull, Vectorized<float>::size());
#pragma unroll
  for (int64_t i = 0; i < n - fraction; i += Vectorized<float>::size()) {
    svfloat16_t src_vec = svzip1_f16(
        svreinterpret_f16_u16(svldnt1_u16(pg_16, src_u16 + i)), ZERO_F16);
    svst1_f32(pg_32, dst + i, svcvt_f32_f16_x(ptrue, src_vec));
  }
#pragma unroll
  for (int64_t i = n - fraction; i < n; i += Vectorized<float>::size()) {
    pg_16 = svwhilelt_b16(i, n);
    pg_32 = svwhilelt_b32(i, n);
    svfloat16_t src_vec = svzip1_f16(
        svreinterpret_f16_u16(svldnt1_u16(pg_16, src_u16 + i)), ZERO_F16);
    svst1_f32(pg_32, dst + i, svcvt_f32_f16_x(ptrue, src_vec));
  }
}

template <>
C10_HIDDEN inline void convert(const bool* src, float* dst, int64_t n) {
  const int64_t fraction = n % Vectorized<float>::size();
  svbool_t pg_8 = svwhilelt_b8(0ull, Vectorized<float>::size());
  svbool_t pg_32 = svwhilelt_b32(0ull, Vectorized<float>::size());
#pragma unroll
  for (int64_t i = 0; i < n - fraction; i += Vectorized<float>::size()) {
    svuint8_t src_vec_u8 =
        svldnt1_u8(pg_8, reinterpret_cast<const uint8_t*>(src) + i);
    svuint32_t src_vec_u32 = svunpklo_u32(svunpklo_u16(src_vec_u8));
    svbool_t mask = svcmpne_u32(pg_32, src_vec_u32, ZERO_U32);
    svst1_f32(pg_32, dst + i, svsel_f32(mask, ONE_F32, ZERO_F32));
  }
#pragma unroll
  for (int64_t i = n - fraction; i < n; i += Vectorized<float>::size()) {
    pg_8 = svwhilelt_b8(i, n);
    pg_32 = svwhilelt_b32(i, n);
    svuint8_t src_vec_u8 =
        svldnt1_u8(pg_8, reinterpret_cast<const uint8_t*>(src) + i);
    svuint32_t src_vec_u32 = svunpklo_u32(svunpklo_u16(src_vec_u8));
    svbool_t mask = svcmpne_u32(pg_32, src_vec_u32, ZERO_U32);
    svst1_f32(pg_32, dst + i, svsel_f32(mask, ONE_F32, ZERO_F32));
  }
}

template <>
C10_HIDDEN Vectorized<float> inline fmadd(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return svmad_f32_x(ptrue, a, b, c);
}

template <>
C10_HIDDEN Vectorized<float> inline fnmadd(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return svmsb_f32_x(ptrue, a, b, c);
}

template <>
C10_HIDDEN Vectorized<float> inline fmsub(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return svnmsb_f32_x(ptrue, a, b, c);
}

template <>
C10_HIDDEN Vectorized<float> inline fnmsub(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return svnmad_f32_x(ptrue, a, b, c);
}

#endif // defined(CPU_CAPABILITY_SVE256)

} // namespace CPU_CAPABILITY
} // namespace at::vec

#undef TORCH_HEADERONLY_SVE_USE_SLEEF

// With AT_VEC_CUSTOM_MATH, some math methods can depend on definitions
// supplied via <ATen/cpu/vec/fb/mathlib.h>. Expose the header-only API
// only when the inline definitions are available.
#if defined(CPU_CAPABILITY_SVE256) && !defined(AT_VEC_CUSTOM_MATH)
HIDDEN_NAMESPACE_BEGIN(torch, headeronly, vec)
inline namespace CPU_CAPABILITY {
using VectorizedSveF32 = at::vec::Vectorized<float>;

// Forward the SVE256 overloads without importing the generic templates.
inline VectorizedSveF32 operator+(
    const VectorizedSveF32& a,
    const VectorizedSveF32& b) {
  return at::vec::operator+ <float>(a, b);
}

inline VectorizedSveF32 operator-(
    const VectorizedSveF32& a,
    const VectorizedSveF32& b) {
  return at::vec::operator- <float>(a, b);
}

inline VectorizedSveF32 operator*(
    const VectorizedSveF32& a,
    const VectorizedSveF32& b) {
  return at::vec::operator* <float>(a, b);
}

inline VectorizedSveF32 operator/(
    const VectorizedSveF32& a,
    const VectorizedSveF32& b) {
  return at::vec::operator/ <float>(a, b);
}

inline VectorizedSveF32 maximum(
    const VectorizedSveF32& a,
    const VectorizedSveF32& b) {
  return at::vec::maximum<float>(a, b);
}

inline VectorizedSveF32 minimum(
    const VectorizedSveF32& a,
    const VectorizedSveF32& b) {
  return at::vec::minimum<float>(a, b);
}

inline VectorizedSveF32 clamp(
    const VectorizedSveF32& a,
    const VectorizedSveF32& min,
    const VectorizedSveF32& max) {
  return at::vec::clamp<float>(a, min, max);
}

inline VectorizedSveF32 clamp_max(
    const VectorizedSveF32& a,
    const VectorizedSveF32& max) {
  return at::vec::clamp_max<float>(a, max);
}

inline VectorizedSveF32 clamp_min(
    const VectorizedSveF32& a,
    const VectorizedSveF32& min) {
  return at::vec::clamp_min<float>(a, min);
}

inline VectorizedSveF32 operator&(
    const VectorizedSveF32& a,
    const VectorizedSveF32& b) {
  return at::vec::operator& <float>(a, b);
}

inline VectorizedSveF32 operator|(
    const VectorizedSveF32& a,
    const VectorizedSveF32& b) {
  return at::vec::operator| <float>(a, b);
}

inline VectorizedSveF32 operator^(
    const VectorizedSveF32& a,
    const VectorizedSveF32& b) {
  return at::vec::operator^ <float>(a, b);
}

inline void convert(const float* src, float* dst, int64_t n) {
  at::vec::convert<float, float>(src, dst, n);
}

inline void convert(const float* src, Half* dst, int64_t n) {
  at::vec::convert<float, Half>(src, dst, n);
}

inline void convert(const Half* src, float* dst, int64_t n) {
  at::vec::convert<Half, float>(src, dst, n);
}

inline void convert(const bool* src, float* dst, int64_t n) {
  at::vec::convert<bool, float>(src, dst, n);
}

inline VectorizedSveF32 fmadd(
    const VectorizedSveF32& a,
    const VectorizedSveF32& b,
    const VectorizedSveF32& c) {
  return at::vec::fmadd<float>(a, b, c);
}

inline VectorizedSveF32 fnmadd(
    const VectorizedSveF32& a,
    const VectorizedSveF32& b,
    const VectorizedSveF32& c) {
  return at::vec::fnmadd<float>(a, b, c);
}

inline VectorizedSveF32 fmsub(
    const VectorizedSveF32& a,
    const VectorizedSveF32& b,
    const VectorizedSveF32& c) {
  return at::vec::fmsub<float>(a, b, c);
}

inline VectorizedSveF32 fnmsub(
    const VectorizedSveF32& a,
    const VectorizedSveF32& b,
    const VectorizedSveF32& c) {
  return at::vec::fnmsub<float>(a, b, c);
}
} // namespace CPU_CAPABILITY
HIDDEN_NAMESPACE_END(torch, headeronly, vec)
#endif // defined(CPU_CAPABILITY_SVE256) && !defined(AT_VEC_CUSTOM_MATH)

#endif // SVE128 or SVE256
