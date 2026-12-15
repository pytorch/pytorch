#pragma once

#include <torch/headeronly/cpu/vec/intrinsics.h>
#include <torch/headeronly/cpu/vec/sve/sve_helper.h>
#include <torch/headeronly/cpu/vec/sve/vec_float.h>
#include <torch/headeronly/cpu/vec/vec_base.h>
#include <torch/headeronly/util/bit_cast.h>
#include <algorithm>
#include <cmath>

namespace at {
namespace vec {
// Note [CPU_CAPABILITY namespace]
// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
// This header, and all of its subheaders, will be compiled with
// different architecture flags for each supported set of vector
// intrinsics. So we need to make sure they aren't inadvertently
// linked together. We do this by declaring objects in an `inline
// namespace` which changes the name mangling, but can still be
// accessed as `at::vec`.
inline namespace CPU_CAPABILITY {

#if defined(CPU_CAPABILITY_SVE256) && defined(__ARM_FEATURE_BF16)

// loadu and convert access BFloat16 values as their only member (see loadu).
static_assert(
    std::is_standard_layout_v<torch::headeronly::BFloat16> &&
    std::is_same_v<decltype(torch::headeronly::BFloat16::x), uint16_t> &&
    sizeof(torch::headeronly::BFloat16) == sizeof(uint16_t));

template <>
struct is_vec_specialized_for<torch::headeronly::BFloat16> : std::bool_constant<true> {};

template <>
struct VecBoolType<torch::headeronly::BFloat16> {
  using type = SveVecBool<torch::headeronly::BFloat16>;
};

template <>
class Vectorized<torch::headeronly::BFloat16> {
 private:
  vls_bfloat16_t values;

 public:
  using headeronly_vector_tag = std::true_type;
  using value_type = torch::headeronly::BFloat16;
  using size_type = int;

  static constexpr size_type size() {
    return VECTOR_WIDTH / sizeof(torch::headeronly::BFloat16);
  }

  Vectorized();
  Vectorized(svbfloat16_t v) : values(v) {}
  Vectorized(int val);
  Vectorized(torch::headeronly::BFloat16 val);
  // A comparison result as a mask: all bits set in a true lane.
  Vectorized(VecBool<torch::headeronly::BFloat16> p)
      : values(svsel_bf16(p, ALL_BF16_TRUE_MASK, ALL_BF16_FALSE_MASK)) {}

  template <
      typename... Args,
      typename = std::enable_if_t<(sizeof...(Args) == size())>>
  Vectorized(Args... vals) {
    __at_align__ uint16_t buffer[size()] = {torch::headeronly::BFloat16(vals).x...};
    values = loadu(buffer);
  }

  operator svbfloat16_t() const {
    return values;
  }
  static Vectorized<torch::headeronly::BFloat16> blendv(
      const Vectorized<torch::headeronly::BFloat16>& a,
      const Vectorized<torch::headeronly::BFloat16>& b,
      const Vectorized<torch::headeronly::BFloat16>& mask_) {
    svbool_t mask =
        svcmpeq_s16(ptrue, svreinterpret_s16_bf16(mask_), ALL_S16_TRUE_MASK);
    return svsel_bf16(mask, b, a);
  }
  static Vectorized<torch::headeronly::BFloat16> blendv(
      const Vectorized<torch::headeronly::BFloat16>& a,
      const Vectorized<torch::headeronly::BFloat16>& b,
      VecBool<torch::headeronly::BFloat16> mask) {
    return svsel_bf16(mask, b, a);
  }
  template <typename step_t>
  static Vectorized<torch::headeronly::BFloat16> arange(
      torch::headeronly::BFloat16 base = 0.f,
      step_t step = static_cast<step_t>(1)) {
    __at_align__ uint16_t buffer[size()];
    for (int64_t i = 0; i < size(); i++) {
      buffer[i] = torch::headeronly::BFloat16(base + i * step).x;
    }
    return loadu(buffer);
  }
  static Vectorized<torch::headeronly::BFloat16> set(
      const Vectorized<torch::headeronly::BFloat16>& a,
      const Vectorized<torch::headeronly::BFloat16>& b,
      int64_t count = size()) {
    if (count == 0) {
      return a;
    } else if (count < size()) {
      return svsel_bf16(svwhilelt_b16(0ull, count), b, a);
    }
    return b;
  }
  static Vectorized<torch::headeronly::BFloat16> loadu(const void* ptr, int64_t count = size()) {
    // A BFloat16 may be read through its member's type, uint16_t, but not
    // through bfloat16_t: GCC assumes that bfloat16_t loads can't read
    // BFloat16 objects (strict aliasing) and may drop earlier stores to them.
    auto p = reinterpret_cast<const uint16_t*>(ptr);
    if (count == size())
      return svreinterpret_bf16_u16(svld1_u16(ptrue, p));
    svbool_t pg = svwhilelt_b16(0ull, count);
    return svreinterpret_bf16_u16(svld1_u16(pg, p));
  }
  void store(void* ptr, int64_t count = size()) const {
    __at_align__ bfloat16_t tmp[size()];
    std::memset(tmp, 0, sizeof(tmp));
    if (count == size()) {
      svst1_bf16(ptrue, reinterpret_cast<bfloat16_t*>(tmp), values);
    } else {
      svbool_t pg = svwhilelt_b16(0ull, count);
      svst1_bf16(pg, reinterpret_cast<bfloat16_t*>(tmp), values);
    }
    std::memcpy(
        reinterpret_cast<bfloat16_t*>(ptr),
        reinterpret_cast<const bfloat16_t*>(tmp),
        std::min<int64_t>(count, size()) * sizeof(bfloat16_t));
  }
  const torch::headeronly::BFloat16& operator[](int idx) const = delete;
  torch::headeronly::BFloat16& operator[](int idx) = delete;
  int64_t zero_mask() const {
    int64_t mask = 0;
    // returns an integer mask where all zero elements are translated to
    // 1-bit and others are translated to 0-bit int64_t mask = 0;
    __at_align__ int16_t mask_array[size()];

    svbool_t svbool_mask =
        svcmpeq_f16(ptrue, svreinterpret_f16_bf16(values), ZERO_F16);
    svst1_s16(
        ptrue,
        mask_array,
        svsel_s16(svbool_mask, ALL_S16_TRUE_MASK, ALL_S16_FALSE_MASK));
    for (int64_t i = 0; i < size(); ++i) {
      if (mask_array[i])
        mask |= (1ull << i);
    }
    return mask;
  }
  VecBool<torch::headeronly::BFloat16> isnan() const;
  bool has_inf_nan() const;
  Vectorized<torch::headeronly::BFloat16> map(torch::headeronly::BFloat16 (*f)(torch::headeronly::BFloat16)) const {
    __at_align__ torch::headeronly::BFloat16 tmp[size()];
    store(tmp);
    for (int64_t i = 0; i < size(); ++i) {
      tmp[i] = f(tmp[i]);
    }
    return loadu(tmp);
  }
  Vectorized<torch::headeronly::BFloat16> abs() const {
    auto mask = svdup_n_u16(0x7FFF);
    auto vals = svreinterpret_u16_bf16(values);
    vals = svand_u16_x(ptrue, vals, mask);
    return svreinterpret_bf16_u16(vals);
  }
  Vectorized<torch::headeronly::BFloat16> angle() const;
  Vectorized<torch::headeronly::BFloat16> real() const {
    return values;
  }
  Vectorized<torch::headeronly::BFloat16> imag() const {
    return Vectorized<torch::headeronly::BFloat16>(0.f);
  }
  Vectorized<torch::headeronly::BFloat16> conj() const {
    return values;
  }
  Vectorized<torch::headeronly::BFloat16> acos() const;
  Vectorized<torch::headeronly::BFloat16> acosh() const;
  Vectorized<torch::headeronly::BFloat16> asin() const;
  Vectorized<torch::headeronly::BFloat16> atan() const;
  Vectorized<torch::headeronly::BFloat16> atanh() const;
  Vectorized<torch::headeronly::BFloat16> atan2(const Vectorized<torch::headeronly::BFloat16>& b) const;
  Vectorized<torch::headeronly::BFloat16> copysign(const Vectorized<torch::headeronly::BFloat16>& sign) const;
  Vectorized<torch::headeronly::BFloat16> erf() const;
  Vectorized<torch::headeronly::BFloat16> erfc() const;
  Vectorized<torch::headeronly::BFloat16> erfinv() const;
  Vectorized<torch::headeronly::BFloat16> exp() const;
  Vectorized<torch::headeronly::BFloat16> exp2() const;
  Vectorized<torch::headeronly::BFloat16> expm1() const;
  Vectorized<torch::headeronly::BFloat16> exp_u20() const {
    return exp();
  }
  Vectorized<torch::headeronly::BFloat16> fexp_u20() const {
    return exp();
  }
  Vectorized<torch::headeronly::BFloat16> fmod(const Vectorized<torch::headeronly::BFloat16>& q) const;
  Vectorized<torch::headeronly::BFloat16> hypot(const Vectorized<torch::headeronly::BFloat16>& b) const;
  Vectorized<torch::headeronly::BFloat16> i0() const;
  Vectorized<torch::headeronly::BFloat16> i0e() const;
  Vectorized<torch::headeronly::BFloat16> digamma() const;
  Vectorized<torch::headeronly::BFloat16> igamma(const Vectorized<torch::headeronly::BFloat16>& x) const;
  Vectorized<torch::headeronly::BFloat16> igammac(const Vectorized<torch::headeronly::BFloat16>& x) const;
  Vectorized<torch::headeronly::BFloat16> nextafter(const Vectorized<torch::headeronly::BFloat16>& b) const;
  Vectorized<torch::headeronly::BFloat16> log() const;
  Vectorized<torch::headeronly::BFloat16> log2() const;
  Vectorized<torch::headeronly::BFloat16> log10() const;
  Vectorized<torch::headeronly::BFloat16> log1p() const;
  Vectorized<torch::headeronly::BFloat16> frac() const;
  Vectorized<torch::headeronly::BFloat16> sin() const;
  Vectorized<torch::headeronly::BFloat16> sinh() const;
  Vectorized<torch::headeronly::BFloat16> cos() const;
  Vectorized<torch::headeronly::BFloat16> cosh() const;
  Vectorized<torch::headeronly::BFloat16> ceil() const;
  Vectorized<torch::headeronly::BFloat16> floor() const;
  Vectorized<torch::headeronly::BFloat16> neg() const {
    auto mask = svdup_n_u16(0x8000);
    auto vals = svreinterpret_u16_bf16(values);
    vals = sveor_u16_x(ptrue, vals, mask);
    return svreinterpret_bf16_u16(vals);
  }
  Vectorized<torch::headeronly::BFloat16> round() const;
  Vectorized<torch::headeronly::BFloat16> tan() const;
  Vectorized<torch::headeronly::BFloat16> tanh() const;
  Vectorized<torch::headeronly::BFloat16> trunc() const;
  Vectorized<torch::headeronly::BFloat16> lgamma() const;
  Vectorized<torch::headeronly::BFloat16> sqrt() const;
  Vectorized<torch::headeronly::BFloat16> reciprocal() const;
  Vectorized<torch::headeronly::BFloat16> rsqrt() const;
  Vectorized<torch::headeronly::BFloat16> pow(const Vectorized<torch::headeronly::BFloat16>& b) const;
  // Comparison using the _CMP_**_OQ predicate.
  //   `O`: get false if an operand is NaN
  //   `Q`: do not raise if an operand is NaN
  VecBool<torch::headeronly::BFloat16> operator==(const Vectorized<torch::headeronly::BFloat16>& other) const;

  VecBool<torch::headeronly::BFloat16> operator!=(const Vectorized<torch::headeronly::BFloat16>& other) const;

  VecBool<torch::headeronly::BFloat16> operator<(const Vectorized<torch::headeronly::BFloat16>& other) const;

  VecBool<torch::headeronly::BFloat16> operator<=(const Vectorized<torch::headeronly::BFloat16>& other) const;

  VecBool<torch::headeronly::BFloat16> operator>(const Vectorized<torch::headeronly::BFloat16>& other) const;

  VecBool<torch::headeronly::BFloat16> operator>=(const Vectorized<torch::headeronly::BFloat16>& other) const;

  Vectorized<torch::headeronly::BFloat16> eq(const Vectorized<torch::headeronly::BFloat16>& other) const;
  Vectorized<torch::headeronly::BFloat16> ne(const Vectorized<torch::headeronly::BFloat16>& other) const;
  Vectorized<torch::headeronly::BFloat16> gt(const Vectorized<torch::headeronly::BFloat16>& other) const;
  Vectorized<torch::headeronly::BFloat16> ge(const Vectorized<torch::headeronly::BFloat16>& other) const;
  Vectorized<torch::headeronly::BFloat16> lt(const Vectorized<torch::headeronly::BFloat16>& other) const;
  Vectorized<torch::headeronly::BFloat16> le(const Vectorized<torch::headeronly::BFloat16>& other) const;
};

#if defined(__GNUC__) && __GNUC__ == 14
// Workaround for gcc-14.2.0 ICE during RTL pass: vregs when compiling for SVE
__attribute__((optimize("no-tree-vectorize")))
#endif
inline std::tuple<Vectorized<float>, Vectorized<float>>
convert_bfloat16_float(const Vectorized<torch::headeronly::BFloat16>& a) {
  static_assert(
      Vectorized<torch::headeronly::BFloat16>::size() == 2 * Vectorized<float>::size());
  auto zero = svreinterpret_bf16_f32(svdup_n_f32(0.0f));
  auto bf16_vec1 = svzip1_bf16(zero, a);
  auto bf16_vec2 = svzip2_bf16(zero, a);
  auto x1 = svreinterpret_f32_bf16(bf16_vec1);
  auto x2 = svreinterpret_f32_bf16(bf16_vec2);
  return {Vectorized<float>(x1), Vectorized<float>(x2)};
}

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
inline Vectorized<torch::headeronly::BFloat16>
convert_float_bfloat16(const Vectorized<float>& a, const Vectorized<float>& b) {
  static_assert(
      Vectorized<torch::headeronly::BFloat16>::size() == 2 * Vectorized<float>::size());
  svbfloat16_t x1 = svcvt_bf16_f32_z(ptrue, a);
  svbfloat16_t x2 = svcvt_bf16_f32_z(ptrue, b);
  return Vectorized<torch::headeronly::BFloat16>(svuzp1_bf16(x1, x2));
}

inline void load_fp32_from_bf16(const torch::headeronly::BFloat16* data, Vectorized<float>& out) {
  __at_align__ float values[Vectorized<float>::size()];
  for (const auto k : torch::headeronly::irange(Vectorized<float>::size())) {
    values[k] = data[k];
  }
  out = Vectorized<float>::loadu(values);
}

inline void load_fp32_from_bf16(
    const torch::headeronly::BFloat16* data,
    Vectorized<float>& out1,
    Vectorized<float>& out2) {
  Vectorized<torch::headeronly::BFloat16> bf16_vec = Vectorized<torch::headeronly::BFloat16>::loadu(data);
  auto floats = convert_bfloat16_float(bf16_vec);
  out1 = std::get<0>(floats);
  out2 = std::get<1>(floats);
}

template <typename Op>
Vectorized<torch::headeronly::BFloat16> binary_operator_via_float(
    Op op,
    const Vectorized<torch::headeronly::BFloat16>& a,
    const Vectorized<torch::headeronly::BFloat16>& b) {
  const auto [a_float_low, a_float_high] = convert_bfloat16_float(a);
  const auto [b_float_low, b_float_high] = convert_bfloat16_float(b);
  return convert_float_bfloat16(
      op(a_float_low, b_float_low), op(a_float_high, b_float_high));
}

template <>
Vectorized<torch::headeronly::BFloat16> inline operator+(
    const Vectorized<torch::headeronly::BFloat16>& a,
    const Vectorized<torch::headeronly::BFloat16>& b) {
  return binary_operator_via_float(std::plus<Vectorized<float>>(), a, b);
}

template <>
Vectorized<torch::headeronly::BFloat16> inline operator-(
    const Vectorized<torch::headeronly::BFloat16>& a,
    const Vectorized<torch::headeronly::BFloat16>& b) {
  return binary_operator_via_float(std::minus<Vectorized<float>>(), a, b);
}

template <>
Vectorized<torch::headeronly::BFloat16> inline operator*(
    const Vectorized<torch::headeronly::BFloat16>& a,
    const Vectorized<torch::headeronly::BFloat16>& b) {
  return binary_operator_via_float(std::multiplies<Vectorized<float>>(), a, b);
}

template <>
Vectorized<torch::headeronly::BFloat16> inline operator/(
    const Vectorized<torch::headeronly::BFloat16>& a,
    const Vectorized<torch::headeronly::BFloat16>& b) {
  return binary_operator_via_float(std::divides<Vectorized<float>>(), a, b);
}

inline Vectorized<torch::headeronly::BFloat16>::Vectorized() {
  auto vals_f = svdup_n_f32(0);
  values = convert_float_bfloat16(vals_f, vals_f);
}

inline Vectorized<torch::headeronly::BFloat16>::Vectorized(int val) {
  auto vals_f = svdup_n_f32(val);
  values = convert_float_bfloat16(vals_f, vals_f);
}

inline Vectorized<torch::headeronly::BFloat16>::Vectorized(torch::headeronly::BFloat16 val) {
  auto vals_f = svdup_n_f32((float)val);
  values = convert_float_bfloat16(vals_f, vals_f);
}

bool inline Vectorized<torch::headeronly::BFloat16>::has_inf_nan() const {
  auto [v1, v2] = convert_bfloat16_float(values);
  return v1.has_inf_nan() || v2.has_inf_nan();
}
// frac. Implement this here so we can use subtraction
Vectorized<torch::headeronly::BFloat16> inline Vectorized<torch::headeronly::BFloat16>::frac() const {
  return *this - this->trunc();
}

#define DEFINE_BF16_FUNC_VIA_FLOAT(func_name)                           \
  Vectorized<torch::headeronly::BFloat16> inline Vectorized<torch::headeronly::BFloat16>::func_name() const { \
    auto [v1, v2] = convert_bfloat16_float(*this);                      \
    v1 = v1.func_name();                                                \
    v2 = v2.func_name();                                                \
    return convert_float_bfloat16(v1, v2);                              \
  }

#define DEFINE_BF16_FUNC_VIA_FLOAT_W_ARG(func_name)            \
  Vectorized<torch::headeronly::BFloat16> inline Vectorized<torch::headeronly::BFloat16>::func_name( \
      const Vectorized<torch::headeronly::BFloat16>& a) const {                   \
    auto [v1, v2] = convert_bfloat16_float(*this);             \
    auto [v3, v4] = convert_bfloat16_float(a);                 \
    v1 = v1.func_name(v3);                                     \
    v2 = v2.func_name(v4);                                     \
    return convert_float_bfloat16(v1, v2);                     \
  }

DEFINE_BF16_FUNC_VIA_FLOAT(angle)
DEFINE_BF16_FUNC_VIA_FLOAT(acos)
DEFINE_BF16_FUNC_VIA_FLOAT(acosh)
DEFINE_BF16_FUNC_VIA_FLOAT(asin)
DEFINE_BF16_FUNC_VIA_FLOAT(atan)
DEFINE_BF16_FUNC_VIA_FLOAT(atanh)
DEFINE_BF16_FUNC_VIA_FLOAT_W_ARG(atan2)
DEFINE_BF16_FUNC_VIA_FLOAT_W_ARG(copysign)
DEFINE_BF16_FUNC_VIA_FLOAT(erf)
DEFINE_BF16_FUNC_VIA_FLOAT(erfc)
DEFINE_BF16_FUNC_VIA_FLOAT(exp)
DEFINE_BF16_FUNC_VIA_FLOAT(exp2)
DEFINE_BF16_FUNC_VIA_FLOAT(expm1)
DEFINE_BF16_FUNC_VIA_FLOAT_W_ARG(fmod)
DEFINE_BF16_FUNC_VIA_FLOAT_W_ARG(hypot)
DEFINE_BF16_FUNC_VIA_FLOAT(i0)
DEFINE_BF16_FUNC_VIA_FLOAT(i0e)
DEFINE_BF16_FUNC_VIA_FLOAT(digamma)
DEFINE_BF16_FUNC_VIA_FLOAT_W_ARG(igamma)
DEFINE_BF16_FUNC_VIA_FLOAT_W_ARG(igammac)
DEFINE_BF16_FUNC_VIA_FLOAT_W_ARG(nextafter)
DEFINE_BF16_FUNC_VIA_FLOAT(log)
DEFINE_BF16_FUNC_VIA_FLOAT(log2)
DEFINE_BF16_FUNC_VIA_FLOAT(log10)
DEFINE_BF16_FUNC_VIA_FLOAT(log1p)
DEFINE_BF16_FUNC_VIA_FLOAT(sin)
DEFINE_BF16_FUNC_VIA_FLOAT(sinh)
DEFINE_BF16_FUNC_VIA_FLOAT(cos)
DEFINE_BF16_FUNC_VIA_FLOAT(cosh)
DEFINE_BF16_FUNC_VIA_FLOAT(ceil)
DEFINE_BF16_FUNC_VIA_FLOAT(floor)
DEFINE_BF16_FUNC_VIA_FLOAT(round)
DEFINE_BF16_FUNC_VIA_FLOAT(tan)
DEFINE_BF16_FUNC_VIA_FLOAT(tanh)
DEFINE_BF16_FUNC_VIA_FLOAT(trunc)
DEFINE_BF16_FUNC_VIA_FLOAT(lgamma)
DEFINE_BF16_FUNC_VIA_FLOAT(sqrt)
DEFINE_BF16_FUNC_VIA_FLOAT(reciprocal)
DEFINE_BF16_FUNC_VIA_FLOAT(rsqrt)
DEFINE_BF16_FUNC_VIA_FLOAT_W_ARG(pow)

// A float compare sets the low b16 element of each 32-bit lane, so the even
// b16 elements of the two float predicates are the BFloat16 predicate.
VecBool<torch::headeronly::BFloat16> inline Vectorized<torch::headeronly::BFloat16>::isnan() const {
  auto [v1, v2] = convert_bfloat16_float(*this);
  return svuzp1_b16(v1.isnan(), v2.isnan());
}
VecBool<torch::headeronly::BFloat16> inline Vectorized<torch::headeronly::BFloat16>::operator==(
    const Vectorized<torch::headeronly::BFloat16>& other) const {
  auto [v1, v2] = convert_bfloat16_float(*this);
  auto [v3, v4] = convert_bfloat16_float(other);
  return svuzp1_b16(v1 == v3, v2 == v4);
}
VecBool<torch::headeronly::BFloat16> inline Vectorized<torch::headeronly::BFloat16>::operator!=(
    const Vectorized<torch::headeronly::BFloat16>& other) const {
  auto [v1, v2] = convert_bfloat16_float(*this);
  auto [v3, v4] = convert_bfloat16_float(other);
  return svuzp1_b16(v1 != v3, v2 != v4);
}
VecBool<torch::headeronly::BFloat16> inline Vectorized<torch::headeronly::BFloat16>::operator>(
    const Vectorized<torch::headeronly::BFloat16>& other) const {
  auto [v1, v2] = convert_bfloat16_float(*this);
  auto [v3, v4] = convert_bfloat16_float(other);
  return svuzp1_b16(v1 > v3, v2 > v4);
}
VecBool<torch::headeronly::BFloat16> inline Vectorized<torch::headeronly::BFloat16>::operator>=(
    const Vectorized<torch::headeronly::BFloat16>& other) const {
  auto [v1, v2] = convert_bfloat16_float(*this);
  auto [v3, v4] = convert_bfloat16_float(other);
  return svuzp1_b16(v1 >= v3, v2 >= v4);
}
VecBool<torch::headeronly::BFloat16> inline Vectorized<torch::headeronly::BFloat16>::operator<(
    const Vectorized<torch::headeronly::BFloat16>& other) const {
  auto [v1, v2] = convert_bfloat16_float(*this);
  auto [v3, v4] = convert_bfloat16_float(other);
  return svuzp1_b16(v1 < v3, v2 < v4);
}
VecBool<torch::headeronly::BFloat16> inline Vectorized<torch::headeronly::BFloat16>::operator<=(
    const Vectorized<torch::headeronly::BFloat16>& other) const {
  auto [v1, v2] = convert_bfloat16_float(*this);
  auto [v3, v4] = convert_bfloat16_float(other);
  return svuzp1_b16(v1 <= v3, v2 <= v4);
}

// Implements the IEEE 754 201X `maximum` operation, which propagates NaN if
// either input is a NaN.
template <>
Vectorized<torch::headeronly::BFloat16> inline maximum(
    const Vectorized<torch::headeronly::BFloat16>& a,
    const Vectorized<torch::headeronly::BFloat16>& b) {
  return binary_operator_via_float(
      static_cast<Vectorized<float> (*)(
          const Vectorized<float>&, const Vectorized<float>&)>(&maximum),
      a,
      b);
}

// Implements the IEEE 754 201X `minimum` operation, which propagates NaN if
// either input is a NaN.
template <>
Vectorized<torch::headeronly::BFloat16> inline minimum(
    const Vectorized<torch::headeronly::BFloat16>& a,
    const Vectorized<torch::headeronly::BFloat16>& b) {
  return binary_operator_via_float(
      static_cast<Vectorized<float> (*)(
          const Vectorized<float>&, const Vectorized<float>&)>(&minimum),
      a,
      b);
}

template <>
Vectorized<torch::headeronly::BFloat16> inline clamp_max(
    const Vectorized<torch::headeronly::BFloat16>& a,
    const Vectorized<torch::headeronly::BFloat16>& max) {
  return binary_operator_via_float(
      static_cast<Vectorized<float> (*)(
          const Vectorized<float>&, const Vectorized<float>&)>(&clamp_max),
      a,
      max);
}

template <>
Vectorized<torch::headeronly::BFloat16> inline clamp_min(
    const Vectorized<torch::headeronly::BFloat16>& a,
    const Vectorized<torch::headeronly::BFloat16>& min) {
  return binary_operator_via_float(
      static_cast<Vectorized<float> (*)(
          const Vectorized<float>&, const Vectorized<float>&)>(&clamp_min),
      a,
      min);
}

template <>
Vectorized<torch::headeronly::BFloat16> inline clamp(
    const Vectorized<torch::headeronly::BFloat16>& a,
    const Vectorized<torch::headeronly::BFloat16>& min,
    const Vectorized<torch::headeronly::BFloat16>& max) {
  return clamp_min(clamp_max(a, max), min);
}

template <>
Vectorized<torch::headeronly::BFloat16> inline operator&(
    const Vectorized<torch::headeronly::BFloat16>& a,
    const Vectorized<torch::headeronly::BFloat16>& b) {
  return svreinterpret_bf16_u16(
      svand_u16_x(ptrue, svreinterpret_u16_bf16(a), svreinterpret_u16_bf16(b)));
}

template <>
Vectorized<torch::headeronly::BFloat16> inline operator|(
    const Vectorized<torch::headeronly::BFloat16>& a,
    const Vectorized<torch::headeronly::BFloat16>& b) {
  return svreinterpret_bf16_u16(
      svorr_u16_x(ptrue, svreinterpret_u16_bf16(a), svreinterpret_u16_bf16(b)));
}

template <>
Vectorized<torch::headeronly::BFloat16> inline operator^(
    const Vectorized<torch::headeronly::BFloat16>& a,
    const Vectorized<torch::headeronly::BFloat16>& b) {
  return svreinterpret_bf16_u16(
      sveor_u16_x(ptrue, svreinterpret_u16_bf16(a), svreinterpret_u16_bf16(b)));
}

Vectorized<torch::headeronly::BFloat16> inline Vectorized<torch::headeronly::BFloat16>::eq(
    const Vectorized<torch::headeronly::BFloat16>& other) const {
  return svsel_bf16(
      *this == other, Vectorized<BFloat16>(1.0f), ALL_BF16_FALSE_MASK);
}

Vectorized<torch::headeronly::BFloat16> inline Vectorized<torch::headeronly::BFloat16>::ne(
    const Vectorized<torch::headeronly::BFloat16>& other) const {
  return svsel_bf16(
      *this != other, Vectorized<BFloat16>(1.0f), ALL_BF16_FALSE_MASK);
}

Vectorized<torch::headeronly::BFloat16> inline Vectorized<torch::headeronly::BFloat16>::gt(
    const Vectorized<torch::headeronly::BFloat16>& other) const {
  return svsel_bf16(
      *this > other, Vectorized<BFloat16>(1.0f), ALL_BF16_FALSE_MASK);
}

Vectorized<torch::headeronly::BFloat16> inline Vectorized<torch::headeronly::BFloat16>::ge(
    const Vectorized<torch::headeronly::BFloat16>& other) const {
  return svsel_bf16(
      *this >= other, Vectorized<BFloat16>(1.0f), ALL_BF16_FALSE_MASK);
}

Vectorized<torch::headeronly::BFloat16> inline Vectorized<torch::headeronly::BFloat16>::lt(
    const Vectorized<torch::headeronly::BFloat16>& other) const {
  return svsel_bf16(
      *this < other, Vectorized<BFloat16>(1.0f), ALL_BF16_FALSE_MASK);
}

Vectorized<torch::headeronly::BFloat16> inline Vectorized<torch::headeronly::BFloat16>::le(
    const Vectorized<torch::headeronly::BFloat16>& other) const {
  return svsel_bf16(
      *this <= other, Vectorized<BFloat16>(1.0f), ALL_BF16_FALSE_MASK);
}

template <>
inline void convert(const torch::headeronly::BFloat16* src, torch::headeronly::BFloat16* dst, int64_t n) {
  const int64_t fraction = n % Vectorized<torch::headeronly::BFloat16>::size();
  // Access the values as their uint16_t member, like loadu.
  auto src_u16 = reinterpret_cast<const uint16_t*>(src);
  auto dst_u16 = reinterpret_cast<uint16_t*>(dst);
#pragma unroll
  for (int64_t i = 0; i < n - fraction; i += Vectorized<torch::headeronly::BFloat16>::size()) {
    svst1_u16(ptrue, dst_u16 + i, svldnt1_u16(ptrue, src_u16 + i));
  }
#pragma unroll
  for (int64_t i = n - fraction; i < n; i += Vectorized<torch::headeronly::BFloat16>::size()) {
    svbool_t pg = svwhilelt_b16(i, n);
    svst1_u16(pg, dst_u16 + i, svldnt1_u16(pg, src_u16 + i));
  }
}

template <>
Vectorized<torch::headeronly::BFloat16> inline fmadd(
    const Vectorized<torch::headeronly::BFloat16>& a,
    const Vectorized<torch::headeronly::BFloat16>& b,
    const Vectorized<torch::headeronly::BFloat16>& c) {
  // Compute in float, where the product is exact (unless it overflows or
  // underflows): a * b + c would round it to BFloat16 before adding.
  const auto [a_float_low, a_float_high] = convert_bfloat16_float(a);
  const auto [b_float_low, b_float_high] = convert_bfloat16_float(b);
  const auto [c_float_low, c_float_high] = convert_bfloat16_float(c);
  return convert_float_bfloat16(
      fmadd(a_float_low, b_float_low, c_float_low),
      fmadd(a_float_high, b_float_high, c_float_high));
}

template <>
void inline transpose_mxn<torch::headeronly::BFloat16>(
    const torch::headeronly::BFloat16* src,
    int64_t ld_src,
    torch::headeronly::BFloat16* dst,
    int64_t ld_dst,
    int M,
    int N) {
  if (M <= 0 || N <= 0) {
    return;
  }
  constexpr int TILE = 8;

  alignas(64) torch::headeronly::BFloat16 tile_in[TILE * TILE];
  alignas(64) torch::headeronly::BFloat16 tile_out[TILE * TILE];

  // Predicated bf16 load with zeroing of inactiva lanes as raw 16-bit lanes
  auto ld_bf16_u16_zeroed = [](const torch::headeronly::BFloat16* p, int count) -> svuint16_t {
    svuint16_t z = svdup_n_u16(0);
    if (count <= 0) {
      return z;
    }
    // Works for any count<= vector lanes
    svbool_t pg = svwhilelt_b16((uint64_t)0, (uint64_t)count);
    const uint16_t* pu16 = &p->x;
    svuint16_t v = svld1_u16(pg, pu16);
    return svsel_u16(pg, v, z);
  };

  // Predicated bf16 store as raw 16-bit lanes(only those active will be stored)
  auto st_bf16_u16 = [](torch::headeronly::BFloat16* p, int count, svuint16_t v) {
    if (count <= 0) {
      return;
    }
    svbool_t pg = svwhilelt_b16((uint64_t)0, (uint64_t)count);
    uint16_t* pu16 = &p->x;
    svst1_u16(pg, pu16, v);
  };

  for (int i0 = 0; i0 < M; i0 += TILE) {
    const int m_blk = std::min(TILE, M - i0);
    for (int j0 = 0; j0 < N; j0 += TILE) {
      const int n_blk = std::min(TILE, N - j0);

      // Load src tile into tile_in(row major, ld=TILE), pad with zeros
      // Use SVE load+store(from the helpers above) into each row
      for (int r = 0; r < TILE; r++) {
        for (int c = 0; c < TILE; c++) {
          tile_in[r * TILE + c].x = 0;
        }
        if (r < m_blk) {
          const torch::headeronly::BFloat16* srow = src + (i0 + r) * ld_src + j0;
          svuint16_t v = ld_bf16_u16_zeroed(srow, n_blk);
          st_bf16_u16(tile_in + r * TILE, n_blk, v);
        }
      }

      // Transpose tile_in to tile_out (scalar on tiny tile)
      for (int r = 0; r < TILE; r++) {
        for (int c = 0; c < TILE; c++) {
          tile_out[r * TILE + c].x = 0;
        }
      }
      for (int r = 0; r < m_blk; r++) {
        for (int c = 0; c < n_blk; c++) {
          tile_out[c * TILE + r].x = tile_in[r * TILE + c].x;
        }
      }

      // Store tile_out to dst with SVE store(from the helpers above)
      for (int r = 0; r < n_blk; r++) {
        torch::headeronly::BFloat16* drow = dst + (j0 + r) * ld_dst + i0;
        svuint16_t v = ld_bf16_u16_zeroed(tile_out + r * TILE, m_blk);
        st_bf16_u16(drow, m_blk, v);
      }
    }
  }
}

#endif // defined(CPU_CAPABILITY_SVE256) && defined(__ARM_FEATURE_BF16)

} // namespace CPU_CAPABILITY
} // namespace vec
} // namespace at
