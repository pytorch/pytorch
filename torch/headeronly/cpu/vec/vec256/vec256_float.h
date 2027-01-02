#pragma once
// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <torch/headeronly/cpu/vec/intrinsics.h>
#include <torch/headeronly/cpu/vec/vec_base.h>
#include <torch/headeronly/util/irange.h>

#include <limits>
#if defined(CPU_CAPABILITY_AVX2)
#define SLEEF_STATIC_LIBS
#include <sleef.h>
#endif

namespace at::vec {
// See Note [CPU_CAPABILITY namespace]
inline namespace CPU_CAPABILITY {

#if defined(CPU_CAPABILITY_AVX2)

template <>
struct is_vec_specialized_for<float> : std::bool_constant<true> {};

template <>
class Vectorized<float> {
 private:
  __m256 values;

 public:
  using value_type = float;
  using size_type = int;
  static constexpr size_type size() {
    return 8;
  }
  Vectorized() {
    values = _mm256_setzero_ps();
  }
  Vectorized(__m256 v) : values(v) {}
  Vectorized(float val) {
    values = _mm256_set1_ps(val);
  }
  Vectorized(
      float val1,
      float val2,
      float val3,
      float val4,
      float val5,
      float val6,
      float val7,
      float val8) {
    values = _mm256_setr_ps(val1, val2, val3, val4, val5, val6, val7, val8);
  }
  Vectorized(const float (&arr)[8])
      : Vectorized(
            arr[0],
            arr[1],
            arr[2],
            arr[3],
            arr[4],
            arr[5],
            arr[6],
            arr[7]) {}
  operator __m256() const {
    return values;
  }
  template <int64_t mask>
  static Vectorized<float> blend(
      const Vectorized<float>& a,
      const Vectorized<float>& b) {
    return _mm256_blend_ps(a.values, b.values, mask);
  }
  static Vectorized<float> blendv(
      const Vectorized<float>& a,
      const Vectorized<float>& b,
      const Vectorized<float>& mask) {
    return _mm256_blendv_ps(a.values, b.values, mask.values);
  }
  template <typename step_t>
  static Vectorized<float> arange(
      float base = 0.f,
      step_t step = static_cast<step_t>(1)) {
    return Vectorized<float>(
        base,
        base + step,
        base + 2 * step,
        base + 3 * step,
        base + 4 * step,
        base + 5 * step,
        base + 6 * step,
        base + 7 * step);
  }
  static Vectorized<float> set(
      const Vectorized<float>& a,
      const Vectorized<float>& b,
      int64_t count = size()) {
    switch (count) {
      case 0:
        return a;
      case 1:
        return blend<1>(a, b);
      case 2:
        return blend<3>(a, b);
      case 3:
        return blend<7>(a, b);
      case 4:
        return blend<15>(a, b);
      case 5:
        return blend<31>(a, b);
      case 6:
        return blend<63>(a, b);
      case 7:
        return blend<127>(a, b);
    }
    return b;
  }
  static Vectorized<float> loadu(const void* ptr, int64_t count = size()) {
    if (count >= size())
      return _mm256_loadu_ps(reinterpret_cast<const float*>(ptr));
    // Masked load: lanes [0, count) are read, the rest are zero.
    const __m256i mask = _mm256_cmpgt_epi32(
        _mm256_set1_epi32(static_cast<int32_t>(count)),
        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    return _mm256_maskload_ps(reinterpret_cast<const float*>(ptr), mask);
  }
  void store(void* ptr, int64_t count = size()) const {
    if (count >= size()) {
      _mm256_storeu_ps(reinterpret_cast<float*>(ptr), values);
    } else if (count > 0) {
      // Masked store: only lanes [0, count) are written.
      const __m256i mask = _mm256_cmpgt_epi32(
          _mm256_set1_epi32(static_cast<int32_t>(count)),
          _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
      _mm256_maskstore_ps(reinterpret_cast<float*>(ptr), mask, values);
    }
  }
  const float& operator[](int idx) const = delete;
  float& operator[](int idx) = delete;
  int zero_mask() const {
    // returns an integer mask where all zero elements are translated to 1-bit
    // and others are translated to 0-bit
    __m256 cmp = _mm256_cmp_ps(values, _mm256_set1_ps(0.0f), _CMP_EQ_OQ);
    return _mm256_movemask_ps(cmp);
  }
  Vectorized<float> isnan() const {
    return _mm256_cmp_ps(values, _mm256_set1_ps(0.0f), _CMP_UNORD_Q);
  }

  bool has_inf_nan() const {
    __m256 self_sub = _mm256_sub_ps(values, values);
    return (_mm256_movemask_epi8(_mm256_castps_si256(self_sub)) & 0x77777777) !=
        0;
  }

  Vectorized<float> map(float (*const f)(float)) const {
    __at_align__ float tmp[size()];
    store(tmp);
    for (const auto i : torch::headeronly::irange(size())) {
      tmp[i] = f(tmp[i]);
    }
    return loadu(tmp);
  }
  // A NaN (all bits set) where mask is true, this otherwise.
  Vectorized<float> or_nan_if(const Vectorized<float>& mask) const {
    return _mm256_or_ps(values, mask);
  }
  Vectorized<float> abs() const {
    auto mask = _mm256_set1_ps(-0.f);
    return _mm256_andnot_ps(mask, values);
  }
  Vectorized<float> angle() const {
    const auto zero_vec = _mm256_set1_ps(0.f);
    const auto nan_vec =
        _mm256_set1_ps(std::numeric_limits<float>::quiet_NaN());
    const auto not_nan_mask = _mm256_cmp_ps(values, values, _CMP_EQ_OQ);
    const auto nan_mask = _mm256_cmp_ps(not_nan_mask, zero_vec, _CMP_EQ_OQ);
    const auto pi = _mm256_set1_ps(torch::headeronly::pi<float>);

    auto angle = _mm256_blendv_ps(zero_vec, pi, values);
    angle = _mm256_blendv_ps(angle, nan_vec, nan_mask);
    return angle;
  }
  Vectorized<float> real() const {
    return *this;
  }
  Vectorized<float> imag() const {
    return _mm256_set1_ps(0);
  }
  Vectorized<float> conj() const {
    return *this;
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
  Vectorized<float> acos() const {
    return Vectorized<float>(Sleef_acosf8_u10(values));
  }
  // Division-free Lookup8 float32 acoshf (<= 1 ULP w/ FMA, zero overflow up to
  // FLT_MAX via x >= 8192.0f bypass, no Sleef dependency).
  Vectorized<float> acosh() const {
    constexpr float kNear1K0 = -8.333330938e-02f;
    constexpr float kNear1K1 = +1.874933414e-02f;
    constexpr float kNear1K2 = -5.574177088e-03f;
    constexpr float kNear1K3 = +1.871471798e-03f;
    constexpr float kNear1K4 = -6.323617376e-04f;
    constexpr float kNear1K5 = +1.758860576e-04f;
    constexpr float kNear1K6 = -2.698452633e-05f;
    constexpr float kLut8C3  = +3.333323002e-01f;
    constexpr float kLut8C4  = -2.505171597e-01f;
    constexpr float kLut8C5  = +2.007917911e-01f;
    constexpr float kLn2Hi   = 0.693145751953125f;
    constexpr float kLn2Lo   = 1.428606765330187045e-6f;

    const __m256 x     = values;
    const __m256 one   = _mm256_set1_ps(1.0f);
    const __m256 two   = _mm256_set1_ps(2.0f);
    const __m256 m_one = _mm256_set1_ps(-1.0f);

    const __m256 is_near  = _mm256_cmp_ps(x, two, _CMP_LT_OQ);
    const __m256 is_large = _mm256_cmp_ps(x, _mm256_set1_ps(8192.0f), _CMP_GE_OQ);

    const __m256 t = _mm256_sub_ps(x, one);
    const __m256 a = _mm256_add_ps(t, t);
#if defined(__FMA__)
    const __m256 r = _mm256_fmadd_ps(x, x, m_one);
#else
    const __m256 r = _mm256_add_ps(_mm256_mul_ps(x, x), m_one);
#endif
    const __m256 sqrt_arg = _mm256_blendv_ps(r, a, is_near);
    const __m256 u  = _mm256_sqrt_ps(sqrt_arg);
    const __m256 h0 = _mm256_mul_ps(_mm256_set1_ps(0.5f), _mm256_rsqrt_ps(a));

    auto fmadd = [](__m256 p, __m256 q, __m256 s) {
#if defined(__FMA__)
      return _mm256_fmadd_ps(p, q, s);
#else
      return _mm256_add_ps(_mm256_mul_ps(p, q), s);
#endif
    };
    auto fnmadd = [](__m256 p, __m256 q, __m256 s) {
#if defined(__FMA__)
      return _mm256_fnmadd_ps(p, q, s);
#else
      return _mm256_sub_ps(s, _mm256_mul_ps(p, q));
#endif
    };

    const __m256 t2 = _mm256_mul_ps(t, t);
    __m256 pe = fmadd(_mm256_set1_ps(kNear1K6), t2, _mm256_set1_ps(kNear1K4));
    __m256 po = fmadd(_mm256_set1_ps(kNear1K5), t2, _mm256_set1_ps(kNear1K3));
    pe        = fmadd(pe, t2, _mm256_set1_ps(kNear1K2));
    po        = fmadd(po, t2, _mm256_set1_ps(kNear1K1));
    pe        = fmadd(pe, t2, _mm256_set1_ps(kNear1K0));
    const __m256 qn = fmadd(po, t, pe);

    const __m256 ru = fnmadd(u, u, a);
    const __m256 ut = _mm256_mul_ps(u, t);
    const __m256 res_near = _mm256_add_ps(u, fmadd(ut, qn, _mm256_mul_ps(h0, ru)));

    const __m256 arg_log = _mm256_blendv_ps(_mm256_add_ps(x, u), x, is_large);
    const __m256i ai     = _mm256_castps_si256(arg_log);
    const __m256i e_raw  = _mm256_sub_epi32(_mm256_srli_epi32(ai, 23), _mm256_set1_epi32(127));
    const __m256i e_int  = _mm256_sub_epi32(e_raw, _mm256_castps_si256(is_large));
    const __m256 ef      = _mm256_cvtepi32_ps(e_int);

    const __m256i idx = _mm256_srli_epi32(ai, 20);
    const __m256i mi  = _mm256_or_si256(
        _mm256_and_si256(ai, _mm256_set1_epi32(0x007fffff)),
        _mm256_set1_epi32(0x3f800000));
    const __m256 m    = _mm256_castsi256_ps(mi);

    const __m256 t_invc = _mm256_setr_ps(
        9.411764741e-01f, 8.421052694e-01f, 7.619047761e-01f, 6.956521869e-01f,
        6.399999857e-01f, 5.925925970e-01f, 5.517241359e-01f, 5.161290169e-01f);
    const __m256 t_hi = _mm256_setr_ps(
        +6.060791016e-02f, +1.718750000e-01f, +2.719116211e-01f, +3.629150391e-01f,
        +4.462890625e-01f, +5.232543945e-01f, +5.947265625e-01f, +6.613769531e-01f);
    const __m256 t_lo = _mm256_setr_ps(
        +1.670793426e-05f, -2.475052315e-05f, +2.207576290e-05f, -9.563999811e-06f,
        -1.937519755e-06f, -6.258217127e-06f, -1.945102849e-05f, +2.155892253e-05f);

    const __m256 invc = _mm256_permutevar8x32_ps(t_invc, idx);
    const __m256 l_hi = _mm256_permutevar8x32_ps(t_hi, idx);
    const __m256 l_lo = _mm256_permutevar8x32_ps(t_lo, idx);

    const __m256 z  = fmadd(m, invc, m_one);
    const __m256 z2 = _mm256_mul_ps(z, z);
    __m256 q = fmadd(_mm256_set1_ps(kLut8C5), z, _mm256_set1_ps(kLut8C4));
    q        = fmadd(q, z, _mm256_set1_ps(kLut8C3));
    q        = fmadd(q, z, _mm256_set1_ps(-0.5f));

    const __m256 lo      = fmadd(z2, q, fmadd(ef, _mm256_set1_ps(kLn2Lo), l_lo));
    const __m256 hi      = fmadd(ef, _mm256_set1_ps(kLn2Hi), l_hi);
    const __m256 res_gen = _mm256_add_ps(hi, _mm256_add_ps(z, lo));

    __m256 res = _mm256_blendv_ps(res_gen, res_near, is_near);

    const __m256i xi    = _mm256_castps_si256(x);
    const __m256 is_one = _mm256_castsi256_ps(_mm256_cmpeq_epi32(xi, _mm256_set1_epi32(0x3f800000)));
    const __m256 is_inf = _mm256_castsi256_ps(_mm256_cmpeq_epi32(xi, _mm256_set1_epi32(0x7f800000)));
    const __m256 is_bad = _mm256_cmp_ps(x, one, _CMP_NGE_UQ);

    res = _mm256_andnot_ps(is_one, res);
    res = _mm256_blendv_ps(res, x, is_inf);
    res = _mm256_or_ps(res, is_bad);
    return Vectorized<float>(res);
  }
  Vectorized<float> asin() const {
    return Vectorized<float>(Sleef_asinf8_u10(values));
  }
  Vectorized<float> asinh() const {
    return Vectorized<float>(Sleef_asinhf8_u10(values));
  }
  Vectorized<float> atan() const {
    return Vectorized<float>(Sleef_atanf8_u10(values));
  }
  Vectorized<float> atanh() const {
    return Vectorized<float>(Sleef_atanhf8_u10(values));
  }
  Vectorized<float> atan2(const Vectorized<float>& b) const {
    return Vectorized<float>(Sleef_atan2f8_u10(values, b));
  }
  Vectorized<float> copysign(const Vectorized<float>& sign) const {
    return Vectorized<float>(Sleef_copysignf8(values, sign));
  }
#endif
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> erf() const;
#else
  Vectorized<float> erf() const {
    // constants
    const auto neg_zero_vec = _mm256_set1_ps(-0.f);
    const auto one_vec = _mm256_set1_ps(1.0f);
    const auto p = _mm256_set1_ps(0.3275911f);
    const auto p1 = _mm256_set1_ps(0.254829592f);
    const auto p2 = _mm256_set1_ps(-0.284496736f);
    const auto p3 = _mm256_set1_ps(1.421413741f);
    const auto p4 = _mm256_set1_ps(-1.453152027f);
    const auto p5 = _mm256_set1_ps(1.061405429f);
    // sign(x)
    auto sign_mask = _mm256_and_ps(neg_zero_vec, values);
    auto abs_vec = _mm256_xor_ps(sign_mask, values);
    // t = 1 / (p * abs(x) + 1)
    auto tmp0 = _mm256_fmadd_ps(p, abs_vec, one_vec);
    auto t = _mm256_div_ps(one_vec, tmp0);
    // r = p5 * t ^ 4 + p4 * t ^ 3 + p3 * t ^ 2 + p2 * t + p1
    auto tmp1 = _mm256_fmadd_ps(p5, t, p4);
    auto tmp2 = _mm256_fmadd_ps(tmp1, t, p3);
    auto tmp3 = _mm256_fmadd_ps(tmp2, t, p2);
    auto r = _mm256_fmadd_ps(tmp3, t, p1);
    // - exp(- x * x)
    auto pow_2 = _mm256_mul_ps(values, values);
    auto neg_pow_2 = _mm256_xor_ps(neg_zero_vec, pow_2);
    // auto tmp4 = exp(neg_pow_2);
    auto tmp4 = Vectorized<float>(Sleef_expf8_u10(neg_pow_2));
    auto tmp5 = _mm256_xor_ps(neg_zero_vec, tmp4);
    // erf(x) = sign(x) * (1 - r * t * exp(- x * x))
    auto tmp6 = _mm256_mul_ps(tmp5, t);
    auto tmp7 = _mm256_fmadd_ps(tmp6, r, one_vec);
    auto erf_vec = _mm256_xor_ps(sign_mask, tmp7);
    // 1 - r * t * exp(-x * x) cancels to 0 for small |x|; use the Taylor
    // series x * (c0 + c1 * x^2 + c2 * x^4) there instead, with
    // c0 = 2 / sqrt(pi) split into c0_hi + c0_lo to stay within 1 ulp.
    const auto small_threshold = _mm256_set1_ps(0.1f);
    const auto c0_hi = _mm256_set1_ps(1.12837923f);
    const auto c0_lo = _mm256_set1_ps(-5.86353828e-08f);
    const auto c1 = _mm256_set1_ps(-0.376126379f);
    const auto c2 = _mm256_set1_ps(0.112837918f);
    auto poly = _mm256_fmadd_ps(_mm256_fmadd_ps(pow_2, c2, c1), pow_2, c0_lo);
    auto small_abs =
        _mm256_fmadd_ps(abs_vec, c0_hi, _mm256_mul_ps(abs_vec, poly));
    auto small_vec = _mm256_xor_ps(sign_mask, small_abs);
    auto is_small = _mm256_cmp_ps(abs_vec, small_threshold, _CMP_LT_OQ);
    return _mm256_blendv_ps(erf_vec, small_vec, is_small);
  }
#endif
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> erfc() const;
  Vectorized<float> erfinv() const;
  Vectorized<float> exp() const;
  Vectorized<float> exp2() const;
  Vectorized<float> expm1() const;
#else
  Vectorized<float> erfc() const {
    return Vectorized<float>(Sleef_erfcf8_u15(values));
  }
  Vectorized<float> erfinv() const {
    return map(torch::headeronly::calc_erfinv);
  }
  Vectorized<float> exp() const {
    return Vectorized<float>(Sleef_expf8_u10(values));
  }
  Vectorized<float> exp2() const {
    return Vectorized<float>(Sleef_exp2f8_u10(values));
  }
  Vectorized<float> expm1() const {
    return Vectorized<float>(Sleef_expm1f8_u10(values));
  }
#endif
  Vectorized<float> fexp_u20() const {
    const __m256 vec_c0 = _mm256_set1_ps(0.00010703434948458272f);
    const __m256 vec_c1 = _mm256_set1_ps(0.30354260500649682f);
    const __m256 vec_c2 = _mm256_set1_ps(-0.22433836478672356);
    const __m256 vec_c3 = _mm256_set1_ps(-0.079204240219773236);

    const __m256 vec_exp_log2ef =
        _mm256_castsi256_ps(_mm256_set1_epi32(0x3fb8aa3b)); // log2(e)

    const __m256 vec_a = _mm256_set1_ps(std::pow(2, 23) / std::log2(2));
    const __m256 vec_b = _mm256_set1_ps(std::pow(2, 23) * 127.f);

    const __m256 vec_ln_flt_min =
        _mm256_castsi256_ps(_mm256_set1_epi32(0xc2aeac50));
    const __m256 vec_ln_flt_max =
        _mm256_castsi256_ps(_mm256_set1_epi32(0x42b17218));
    const __m256 vec_inf = _mm256_set1_ps(INFINITY);
    const __m256 zero = _mm256_setzero_ps();

    // exp(x) = 2**(x * log2(e))
    //        = 2**xi * 2**xf   - TIPS we are using  the EEEE floating point
    //        representation with identification to the exponent and the
    //        mentissa
    //  2**xf will be approximated to a polynomial of degree 3 computed with
    //  Horner method
    // compute the min/max for the mask
    // Masks
    __m256 mask_too_small =
        _mm256_cmp_ps(values, vec_ln_flt_min, _CMP_LT_OS); // x < min
    __m256 mask_too_large =
        _mm256_cmp_ps(values, vec_ln_flt_max, _CMP_GT_OS); // x > max

    // transformation with log2(e)
    auto vec_src = _mm256_mul_ps(values, vec_exp_log2ef);
    auto vec_fractional = _mm256_sub_ps(vec_src, _mm256_floor_ps(vec_src));

    // compute polynomial using Horner Scheme
    auto vec_res = _mm256_fmadd_ps(vec_fractional, vec_c3, vec_c2);
    vec_res = _mm256_fmadd_ps(vec_fractional, vec_res, vec_c1);
    vec_res = _mm256_fmadd_ps(vec_fractional, vec_res, vec_c0);

    vec_src = _mm256_sub_ps(vec_src, vec_res);
    // // the tips is here, headache in perspective
    auto tmp = _mm256_fmadd_ps(vec_a, vec_src, vec_b);
    // headache bis
    __m256i casted_integer = _mm256_cvttps_epi32(tmp);
    // bitwise to float for the final transformation
    auto result = _mm256_castsi256_ps(casted_integer);
    // boundary condition
    // Set to 0 where x < ln(FLT_MIN)
    result = _mm256_blendv_ps(result, zero, mask_too_small);
    // Set to +inf where x > ln(FLT_MAX)
    result = _mm256_blendv_ps(result, vec_inf, mask_too_large);
    // final interpretation to float
    return result;
  }

  Vectorized<float> exp_u20() const {
    // A faster version of exp, within 2 ULP
    const __m256 vec_factorial_1 =
        _mm256_set1_ps(0.999999701f); // 1/factorial(1)
    const __m256 vec_factorial_2 =
        _mm256_set1_ps(0.499991506f); // 1/factorial(2)
    const __m256 vec_factorial_3 =
        _mm256_set1_ps(0.166676521f); // 1/factorial(3)
    const __m256 vec_factorial_4 =
        _mm256_set1_ps(0.0418978221f); // 1/factorial(4)
    const __m256 vec_factorial_5 =
        _mm256_set1_ps(0.00828929059f); // 1/factorial(5)
    const __m256 vec_exp_log2ef =
        _mm256_castsi256_ps(_mm256_set1_epi32(0x3fb8aa3b)); // log2(e)
    const __m256 vec_half = _mm256_set1_ps(0.5f);
    const __m256 vec_one = _mm256_set1_ps(1.f);
    // Cody-Waite split of ln(2).
    const __m256 vec_ln2f_hi =
        _mm256_castsi256_ps(_mm256_set1_epi32(0x3f317218)); // ln(2)
    const __m256 vec_ln2f_lo =
        _mm256_set1_ps(-0x1.05c61p-29f); // ln(2) - ln2f_hi
    // exp(x) rounds to zero below this.
    const __m256 vec_exp_min = _mm256_set1_ps(-104.f);
    const __m256 vec_ln_flt_max =
        _mm256_castsi256_ps(_mm256_set1_epi32(0x42b17218));
    const __m256i vec_127 = _mm256_set1_epi32(0x0000007f);
    const int n_mantissa_bits = 23;

    // exp(x) =
    // = exp(n * ln(2) + r) // divide x by ln(2) and get quot and rem
    // = 2^n * exp(r) // simplify the exp(n*ln(2)) expression

    // Below vec_exp_min exp rounds to 0. Those lanes, -inf included, are
    // computed from 0 and zeroed at the end, which avoids slow subnormal
    // arithmetic. NaN compares false and propagates.
    const auto zero_mask = _mm256_cmp_ps(values, vec_exp_min, _CMP_LT_OQ);
    auto vec_src =
        _mm256_andnot_ps(zero_mask, _mm256_min_ps(vec_ln_flt_max, values));

    // fx = floorf(x * log2ef + 0.5)
    auto vec_fx = _mm256_fmadd_ps(vec_src, vec_exp_log2ef, vec_half);
    vec_fx = _mm256_floor_ps(vec_fx);

    // x = x - fx * ln2
    auto vec_exp_poly = _mm256_fnmadd_ps(vec_fx, vec_ln2f_hi, vec_src);
    vec_exp_poly = _mm256_fnmadd_ps(vec_fx, vec_ln2f_lo, vec_exp_poly);

    // compute polynomial
    auto vec_res =
        _mm256_fmadd_ps(vec_exp_poly, vec_factorial_5, vec_factorial_4);
    vec_res = _mm256_fmadd_ps(vec_exp_poly, vec_res, vec_factorial_3);
    vec_res = _mm256_fmadd_ps(vec_exp_poly, vec_res, vec_factorial_2);
    vec_res = _mm256_fmadd_ps(vec_exp_poly, vec_res, vec_factorial_1);
    vec_res = _mm256_fmadd_ps(vec_exp_poly, vec_res, vec_one);

    // y = y * 2^n: add n to the exponent bits. For n outside [-125, 127]
    // (subnormal results, or 2^128), scale by two normal factors instead so
    // the result rounds once and does not overflow.
    auto vec_n = _mm256_cvtps_epi32(vec_fx);
    auto vec_scaled = _mm256_castsi256_ps(_mm256_add_epi32(
        _mm256_castps_si256(vec_res),
        _mm256_slli_epi32(vec_n, n_mantissa_bits)));
    const auto rare = _mm256_castsi256_ps(_mm256_cmpgt_epi32(
        _mm256_add_epi32(vec_n, _mm256_set1_epi32(INT32_MIN + 125)),
        _mm256_set1_epi32(INT32_MIN + 252)));
    if (_mm256_movemask_ps(rare)) {
      auto vec_n1 = _mm256_srai_epi32(vec_n, 1);
      auto vec_n2 = _mm256_sub_epi32(vec_n, vec_n1);
      auto vec_two_pow_n1 = _mm256_castsi256_ps(_mm256_slli_epi32(
          _mm256_add_epi32(vec_n1, vec_127), n_mantissa_bits));
      auto vec_two_pow_n2 = _mm256_castsi256_ps(_mm256_slli_epi32(
          _mm256_add_epi32(vec_n2, vec_127), n_mantissa_bits));
      auto vec_two_factor =
          _mm256_mul_ps(_mm256_mul_ps(vec_res, vec_two_pow_n1), vec_two_pow_n2);
      vec_scaled = _mm256_blendv_ps(vec_scaled, vec_two_factor, rare);
    }
    return _mm256_andnot_ps(zero_mask, vec_scaled);
  }
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> fmod(const Vectorized<float>& q) const;
  Vectorized<float> log() const;
  Vectorized<float> log2() const;
  Vectorized<float> log10() const;
  Vectorized<float> log1p() const;
#else
  Vectorized<float> fmod(const Vectorized<float>& q) const {
    return Vectorized<float>(Sleef_fmodf8(values, q));
  }
  Vectorized<float> log() const {
    return Vectorized<float>(Sleef_logf8_u10(values));
  }
  Vectorized<float> log2() const {
    return Vectorized<float>(Sleef_log2f8_u10(values));
  }
  Vectorized<float> log10() const {
    return Vectorized<float>(Sleef_log10f8_u10(values));
  }
  Vectorized<float> log1p() const {
    return Vectorized<float>(Sleef_log1pf8_u10(values));
  }
#endif
  Vectorized<float> frac() const;
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> sin() const;
  Vectorized<float> sinh() const;
  Vectorized<float> cos() const;
  Vectorized<float> cosh() const;
  Vectorized<float> ceil() const;
  Vectorized<float> floor() const;
  Vectorized<float> hypot(const Vectorized<float>& b) const;
  Vectorized<float> i0() const;
  Vectorized<float> i0e() const;
  Vectorized<float> digamma() const;
  Vectorized<float> igamma(const Vectorized<float>& x) const;
  Vectorized<float> igammac(const Vectorized<float>& x) const;
#else
  Vectorized<float> sin() const {
    return Vectorized<float>(Sleef_sinf8_u35(values));
  }
  // Sleef sinhf/coshf overflow for large float inputs where std::sinh/cosh
  // return finite results, because Sleef uses float-range intermediates
  // internally while the scalar C library uses double precision.
  Vectorized<float> sinh() const {
    return map(std::sinh);
  }
  Vectorized<float> cos() const {
    return Vectorized<float>(Sleef_cosf8_u35(values));
  }
  Vectorized<float> cosh() const {
    return map(std::cosh);
  }
  Vectorized<float> ceil() const {
    return _mm256_ceil_ps(values);
  }
  Vectorized<float> floor() const {
    return _mm256_floor_ps(values);
  }
  Vectorized<float> hypot(const Vectorized<float>& b) const {
    return Vectorized<float>(Sleef_hypotf8_u05(values, b));
  }
  Vectorized<float> i0() const {
    return map(torch::headeronly::calc_i0);
  }
  Vectorized<float> i0e() const {
    return map(torch::headeronly::calc_i0e);
  }
  Vectorized<float> digamma() const {
    return map(torch::headeronly::calc_digamma);
  }
  Vectorized<float> igamma(const Vectorized<float>& x) const {
    __at_align__ float tmp[size()];
    __at_align__ float tmp_x[size()];
    store(tmp);
    x.store(tmp_x);
    for (const auto i : torch::headeronly::irange(size())) {
      tmp[i] = torch::headeronly::calc_igamma(tmp[i], tmp_x[i]);
    }
    return loadu(tmp);
  }
  Vectorized<float> igammac(const Vectorized<float>& x) const {
    __at_align__ float tmp[size()];
    __at_align__ float tmp_x[size()];
    store(tmp);
    x.store(tmp_x);
    for (const auto i : torch::headeronly::irange(size())) {
      tmp[i] = torch::headeronly::calc_igammac(tmp[i], tmp_x[i]);
    }
    return loadu(tmp);
  }
#endif
  Vectorized<float> neg() const {
    return _mm256_xor_ps(_mm256_set1_ps(-0.f), values);
  }
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> nextafter(const Vectorized<float>& b) const;
  Vectorized<float> round() const;
  Vectorized<float> tan() const;
  Vectorized<float> tanh() const;
#else
  Vectorized<float> nextafter(const Vectorized<float>& b) const {
    return Vectorized<float>(Sleef_nextafterf8(values, b));
  }
  Vectorized<float> round() const {
    return _mm256_round_ps(
        values, (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  }
  Vectorized<float> tan() const {
    return Vectorized<float>(Sleef_tanf8_u10(values));
  }
  Vectorized<float> tanh() const {
    return Vectorized<float>(Sleef_tanhf8_u10(values));
  }
#endif
  Vectorized<float> trunc() const {
    return _mm256_round_ps(values, (_MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
  }
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> lgamma() const;
#else
  Vectorized<float> lgamma() const {
    return Vectorized<float>(Sleef_lgammaf8_u10(values));
  }
#endif
  Vectorized<float> sqrt() const {
    return _mm256_sqrt_ps(values);
  }
  Vectorized<float> reciprocal() const {
    return _mm256_div_ps(_mm256_set1_ps(1), values);
  }
  Vectorized<float> rsqrt() const {
    return _mm256_div_ps(_mm256_set1_ps(1), _mm256_sqrt_ps(values));
  }
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> pow(const Vectorized<float>& b) const;
#else
  Vectorized<float> pow(const Vectorized<float>& b) const {
    return Vectorized<float>(Sleef_powf8_u10(values, b));
  }
#endif
  float reduce_add() const {
    auto v = values;
    // 128-bit shuffle
    auto v1 = _mm256_permute2f128_ps(v, v, 0x1);
    v = _mm256_add_ps(v, v1);
    // 64-bit shuffle
    v1 = _mm256_shuffle_ps(v, v, 0x4E);
    v = _mm256_add_ps(v, v1);
    // 32-bit shuffle
    v1 = _mm256_shuffle_ps(v, v, 0xB1);
    v = _mm256_add_ps(v, v1);
    return _mm256_cvtss_f32(v);
  }
  // Propagates NaN, matching maximum() and torch.max. MAXPS returns its second
  // operand when either input is NaN, so the ladder below does not merely drop
  // a NaN, it displaces whatever the NaN was compared against -- a real maximum
  // can fall out of the reduction. Test the inputs rather than the result.
  float reduce_max() const {
    auto v = values;
    // 128-bit shuffle
    auto v1 = _mm256_permute2f128_ps(v, v, 0x1);
    v = _mm256_max_ps(v, v1);
    // 64-bit shuffle
    v1 = _mm256_shuffle_ps(v, v, 0x4E);
    v = _mm256_max_ps(v, v1);
    // 32-bit shuffle
    v1 = _mm256_shuffle_ps(v, v, 0xB1);
    v = _mm256_max_ps(v, v1);
    const float m = _mm256_cvtss_f32(v);
    return _mm256_movemask_ps(_mm256_cmp_ps(values, values, _CMP_UNORD_Q))
        ? std::numeric_limits<float>::quiet_NaN()
        : m;
  }
  // Comparison using the _CMP_**_OQ predicate.
  //   `O`: get false if an operand is NaN
  //   `Q`: do not raise if an operand is NaN
  Vectorized<float> operator==(const Vectorized<float>& other) const {
    return _mm256_cmp_ps(values, other.values, _CMP_EQ_OQ);
  }

  Vectorized<float> operator!=(const Vectorized<float>& other) const {
    return _mm256_cmp_ps(values, other.values, _CMP_NEQ_UQ);
  }

  Vectorized<float> operator<(const Vectorized<float>& other) const {
    return _mm256_cmp_ps(values, other.values, _CMP_LT_OQ);
  }

  Vectorized<float> operator<=(const Vectorized<float>& other) const {
    return _mm256_cmp_ps(values, other.values, _CMP_LE_OQ);
  }

  Vectorized<float> operator>(const Vectorized<float>& other) const {
    return _mm256_cmp_ps(values, other.values, _CMP_GT_OQ);
  }

  Vectorized<float> operator>=(const Vectorized<float>& other) const {
    return _mm256_cmp_ps(values, other.values, _CMP_GE_OQ);
  }

  Vectorized<float> eq(const Vectorized<float>& other) const;
  Vectorized<float> ne(const Vectorized<float>& other) const;
  Vectorized<float> gt(const Vectorized<float>& other) const;
  Vectorized<float> ge(const Vectorized<float>& other) const;
  Vectorized<float> lt(const Vectorized<float>& other) const;
  Vectorized<float> le(const Vectorized<float>& other) const;
};

template <>
Vectorized<float> inline operator+(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return _mm256_add_ps(a, b);
}

template <>
Vectorized<float> inline operator-(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return _mm256_sub_ps(a, b);
}

template <>
Vectorized<float> inline operator*(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return _mm256_mul_ps(a, b);
}

template <>
Vectorized<float> inline operator/(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return _mm256_div_ps(a, b);
}

// frac. Implement this here so we can use subtraction
inline Vectorized<float> Vectorized<float>::frac() const {
  return *this - this->trunc();
}

// Implements the IEEE 754 201X `maximum` operation, which propagates NaN if
// either input is a NaN.
template <>
Vectorized<float> inline maximum(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  Vectorized<float> max = _mm256_max_ps(a, b);
  Vectorized<float> isnan = _mm256_cmp_ps(a, b, _CMP_UNORD_Q);
  // Exploit the fact that all-ones is a NaN.
  return _mm256_or_ps(max, isnan);
}

// Implements the IEEE 754 201X `minimum` operation, which propagates NaN if
// either input is a NaN.
template <>
Vectorized<float> inline minimum(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  Vectorized<float> min = _mm256_min_ps(a, b);
  Vectorized<float> isnan = _mm256_cmp_ps(a, b, _CMP_UNORD_Q);
  // Exploit the fact that all-ones is a NaN.
  return _mm256_or_ps(min, isnan);
}

template <>
Vectorized<float> inline clamp(
    const Vectorized<float>& a,
    const Vectorized<float>& min,
    const Vectorized<float>& max) {
  return _mm256_min_ps(max, _mm256_max_ps(min, a));
}

template <>
Vectorized<float> inline clamp_max(
    const Vectorized<float>& a,
    const Vectorized<float>& max) {
  return _mm256_min_ps(max, a);
}

template <>
Vectorized<float> inline clamp_min(
    const Vectorized<float>& a,
    const Vectorized<float>& min) {
  return _mm256_max_ps(min, a);
}

template <>
Vectorized<float> inline operator&(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return _mm256_and_ps(a, b);
}

template <>
Vectorized<float> inline operator|(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return _mm256_or_ps(a, b);
}

template <>
Vectorized<float> inline operator^(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return _mm256_xor_ps(a, b);
}

inline Vectorized<float> Vectorized<float>::eq(
    const Vectorized<float>& other) const {
  return (*this == other) & Vectorized<float>(1.0f);
}

inline Vectorized<float> Vectorized<float>::ne(
    const Vectorized<float>& other) const {
  return (*this != other) & Vectorized<float>(1.0f);
}

inline Vectorized<float> Vectorized<float>::gt(
    const Vectorized<float>& other) const {
  return (*this > other) & Vectorized<float>(1.0f);
}

inline Vectorized<float> Vectorized<float>::ge(
    const Vectorized<float>& other) const {
  return (*this >= other) & Vectorized<float>(1.0f);
}

inline Vectorized<float> Vectorized<float>::lt(
    const Vectorized<float>& other) const {
  return (*this < other) & Vectorized<float>(1.0f);
}

inline Vectorized<float> Vectorized<float>::le(
    const Vectorized<float>& other) const {
  return (*this <= other) & Vectorized<float>(1.0f);
}

template <>
inline void convert(const float* src, float* dst, int64_t n) {
  int64_t i;
#ifndef __msvc_cl__
#pragma unroll
#endif
  for (i = 0; i <= (n - Vectorized<float>::size());
       i += Vectorized<float>::size()) {
    _mm256_storeu_ps(dst + i, _mm256_loadu_ps(src + i));
  }
#ifndef __msvc_cl__
#pragma unroll
#endif
  for (; i < n; i++) {
    dst[i] = src[i];
  }
}

template <>
Vectorized<float> inline fmadd(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return _mm256_fmadd_ps(a, b, c);
}

template <>
Vectorized<float> inline fnmadd(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return _mm256_fnmadd_ps(a, b, c);
}

template <>
Vectorized<float> inline fmsub(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return _mm256_fmsub_ps(a, b, c);
}

template <>
Vectorized<float> inline fnmsub(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return _mm256_fnmsub_ps(a, b, c);
}

// TODO: rewrite with ATEN vectorized (need to add unpack and shuffle)
// Used by Inductor CPP codegen for micro gemm
inline void transpose_block(VectorizedN<float, 8>& input) {
  __m256 temp0[8];
  // unpacking and interleaving 32-bit elements
  // a0  b0  a1  b1  a4  b4  a5  b5
  // a2  b2  a3  b3  a6  b6  a7  b7
  // c0  d0  c1  d1 ...
  // c2  d2  c3  d3 ...
  // e0  f0  e1  f1 ...
  // e2  f2  e3  f3 ...
  // g0  h0  g1  h1 ...
  // g2  h2  g3  h3 ...
  temp0[0] = _mm256_unpacklo_ps(input[0], input[1]);
  temp0[1] = _mm256_unpackhi_ps(input[0], input[1]);
  temp0[2] = _mm256_unpacklo_ps(input[2], input[3]);
  temp0[3] = _mm256_unpackhi_ps(input[2], input[3]);
  temp0[4] = _mm256_unpacklo_ps(input[4], input[5]);
  temp0[5] = _mm256_unpackhi_ps(input[4], input[5]);
  temp0[6] = _mm256_unpacklo_ps(input[6], input[7]);
  temp0[7] = _mm256_unpackhi_ps(input[6], input[7]);

  __m256 temp1[8];
  // unpacking and interleaving 64-bit elements
  //  a0  b0  c0  d0  a4  b4  c4  d4
  //  a1  b1  c1  d1 ...
  //  a2  b2  c2  d2 ...
  //  a3  b3  c3  d3 ...
  //  e0  f0  g0  h0  e4  f4  g4  h4
  //  e1  f1  g1  h1 ...
  //  e2  f2  g2  h2 ...
  //  e3  f3  g3  h3 ...
  temp1[0] = _mm256_castpd_ps(_mm256_unpacklo_pd(
      _mm256_castps_pd(temp0[0]), _mm256_castps_pd(temp0[2])));
  temp1[1] = _mm256_castpd_ps(_mm256_unpackhi_pd(
      _mm256_castps_pd(temp0[0]), _mm256_castps_pd(temp0[2])));
  temp1[2] = _mm256_castpd_ps(_mm256_unpacklo_pd(
      _mm256_castps_pd(temp0[1]), _mm256_castps_pd(temp0[3])));
  temp1[3] = _mm256_castpd_ps(_mm256_unpackhi_pd(
      _mm256_castps_pd(temp0[1]), _mm256_castps_pd(temp0[3])));
  temp1[4] = _mm256_castpd_ps(_mm256_unpacklo_pd(
      _mm256_castps_pd(temp0[4]), _mm256_castps_pd(temp0[6])));
  temp1[5] = _mm256_castpd_ps(_mm256_unpackhi_pd(
      _mm256_castps_pd(temp0[4]), _mm256_castps_pd(temp0[6])));
  temp1[6] = _mm256_castpd_ps(_mm256_unpacklo_pd(
      _mm256_castps_pd(temp0[5]), _mm256_castps_pd(temp0[7])));
  temp1[7] = _mm256_castpd_ps(_mm256_unpackhi_pd(
      _mm256_castps_pd(temp0[5]), _mm256_castps_pd(temp0[7])));

  //  shuffle 128-bits (composed of 4 32-bit elements)
  //  a0  b0  c0  d0  e0  f0  g0  h0
  //  a1  b1  c1  d1 ...
  //  a2  b2  c2  d2 ...
  //  a3  b3  c3  d3 ...
  //  a4  b4  c4  d4 ...
  //  a5  b5  c5  d5 ...
  //  a6  b6  c6  d6 ...
  //  a7  b7  c7  d7 ...
  input[0] = _mm256_permute2f128_ps(temp1[0], temp1[4], 0x20);
  input[1] = _mm256_permute2f128_ps(temp1[1], temp1[5], 0x20);
  input[2] = _mm256_permute2f128_ps(temp1[2], temp1[6], 0x20);
  input[3] = _mm256_permute2f128_ps(temp1[3], temp1[7], 0x20);
  input[4] = _mm256_permute2f128_ps(temp1[0], temp1[4], 0x31);
  input[5] = _mm256_permute2f128_ps(temp1[1], temp1[5], 0x31);
  input[6] = _mm256_permute2f128_ps(temp1[2], temp1[6], 0x31);
  input[7] = _mm256_permute2f128_ps(temp1[3], temp1[7], 0x31);
}

// Used by Inductor CPP codegen
template <>
inline void transpose_mxn<float, 8, 8>(
    const float* src,
    int64_t ld_src,
    float* dst,
    int64_t ld_dst) {
  // load from src to registers
  VectorizedN<float, 8> input;
  // a: a0  a1  a2  a3  a4  a5  a6  a7
  // b: b0  b1  b2  b3  b4  b5  b6  b7
  // c: c0  c1  c2  c3  c4  c5  c6  c7
  // d: d0  d1  d2  d3  d4  d5  d6  d7
  // e: e0  e1  e2  e3  e4  e5  e6  e7
  // f: f0  f1  f2  f3  f4  f5  f6  f7
  // g: g0  g1  g2  g3  g4  g5  g6  g7
  // h: h0  h1  h2  h3  h4  h5  h6  h7
  int i;
#ifndef __msvc_cl__
#pragma unroll
#endif
  for (i = 0; i < 8; i++) {
    input[i] = _mm256_loadu_ps(&src[i * ld_src]);
  }

  transpose_block(input);

  // store from registers to dst
#ifndef __msvc_cl__
#pragma unroll
#endif
  for (i = 0; i < 8; i++) {
    _mm256_storeu_ps(&dst[i * ld_dst], input[i]);
  }
}

template <>
inline void transpose_mxn<float, 16, 16>(
    const float* src,
    int64_t ld_src,
    float* dst,
    int64_t ld_dst) {
  transpose_mxn<float, 8, 8>(src, ld_src, dst, ld_dst);
  transpose_mxn<float, 8, 8>(src + 8, ld_src, dst + 8 * ld_dst, ld_dst);
  transpose_mxn<float, 8, 8>(src + 8 * ld_src, ld_src, dst + 8, ld_dst);
  transpose_mxn<float, 8, 8>(
      src + 8 * ld_src + 8, ld_src, dst + 8 * ld_dst + 8, ld_dst);
}
#endif

} // namespace CPU_CAPABILITY
} // namespace at::vec
