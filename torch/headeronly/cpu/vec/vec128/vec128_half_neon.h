#pragma once

#include <torch/headeronly/macros/Macros.h>

#if defined(__aarch64__) && !defined(C10_MOBILE) && \
    !defined(CPU_CAPABILITY_SVE256)

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <torch/headeronly/cpu/vec/intrinsics.h>
#include <torch/headeronly/cpu/vec/vec128/vec128_float_neon.h>
#include <torch/headeronly/cpu/vec/vec128/vec128_reduced_precision_common_neon.h>
#include <torch/headeronly/cpu/vec/vec_base.h>
#include <torch/headeronly/util/Half.h>
#include <torch/headeronly/util/irange.h>
#include <tuple>

namespace at::vec {
// See Note [CPU_CAPABILITY namespace]
inline namespace CPU_CAPABILITY {

// Right now contains only aarch64 implementation.
// Due to follow two reasons aarch32 is not currently supported.
// 1. Due to difference in ISA been aarch32 and aarch64, intrinsics
//    that work for aarch64 dont work for aarch32.
// 2. Android NDK r21 has problems with compiling aarch32.
//    Clang seg faults.
//    https://github.com/android/ndk/issues/1248
//    https://bugs.llvm.org/show_bug.cgi?id=45824
// Most likely we will do aarch32 support with inline asm.
#ifdef __BIG_ENDIAN__
#error "Big endian is not supported."
#endif

template <int index, bool mask_val>
struct BlendHalfRegs {
  static float16x8_t impl(
      const float16x8_t& a,
      const float16x8_t& b,
      float16x8_t& res);
};

template <int index>
struct BlendHalfRegs<index, true> {
  static float16x8_t impl(
      const float16x8_t& a,
      const float16x8_t& b,
      float16x8_t& res) {
    return vsetq_lane_f16(vgetq_lane_f16(b, index), res, index);
  }
};

template <int index>
struct BlendHalfRegs<index, false> {
  static float16x8_t impl(
      const float16x8_t& a,
      const float16x8_t& b,
      float16x8_t& res) {
    return vsetq_lane_f16(vgetq_lane_f16(a, index), res, index);
  }
};

template <>
struct is_vec_specialized_for<torch::headeronly::Half>
    : std::bool_constant<true> {};

// On ARM, Half type supports float16_t->Half constructor and Half->float16_t
// conversion
template <>
class Vectorized<torch::headeronly::Half>
    : public Vectorized16<
          float16x8_t,
          torch::headeronly::Half,
          BlendHalfRegs,
          Vectorized<torch::headeronly::Half>> {
  using Base = Vectorized16<
      float16x8_t,
      torch::headeronly::Half,
      BlendHalfRegs,
      Vectorized<torch::headeronly::Half>>;
  friend Base;

 private:
  // We use these private map functions to implement various methods
  Vectorized<torch::headeronly::Half> map_with_vec_float_method(
      Vectorized<float> (Vectorized<float>::*m)() const) const {
    float32x4_t v00 = vcvt_f32_f16(vget_low_f16(values));
    float32x4_t v01 = vcvt_f32_f16(vget_high_f16(values));
    Vectorized<float> mv0 = (Vectorized<float>(v00).*m)();
    Vectorized<float> mv1 = (Vectorized<float>(v01).*m)();
    float16x4_t r00 = vcvt_f16_f32(mv0);
    float16x4_t r01 = vcvt_f16_f32(mv1);
    return Vectorized<torch::headeronly::Half>(vcombine_f16(r00, r01));
  }

  Vectorized<torch::headeronly::Half> map2_with_vec_float_method(
      const Vectorized<torch::headeronly::Half>& second,
      Vectorized<float> (Vectorized<float>::*m)(const Vectorized<float>&)
          const) const {
    float32x4_t v00 = vcvt_f32_f16(vget_low_f16(values));
    float32x4_t v01 = vcvt_f32_f16(vget_high_f16(values));
    float32x4_t second_v00 = vcvt_f32_f16(vget_low_f16(second.values));
    float32x4_t second_v01 = vcvt_f32_f16(vget_high_f16(second.values));
    Vectorized<float> mv0 =
        (Vectorized<float>(v00).*m)(Vectorized<float>(second_v00));
    Vectorized<float> mv1 =
        (Vectorized<float>(v01).*m)(Vectorized<float>(second_v01));
    float16x4_t r00 = vcvt_f16_f32(mv0);
    float16x4_t r01 = vcvt_f16_f32(mv1);

    // Pack result into Vectorized<torch::headeronly::Half>
    return Vectorized<torch::headeronly::Half>(vcombine_f16(r00, r01));
  }

  Vectorized<torch::headeronly::Half> map2_bitmask_with_vec_float_method(
      const Vectorized<torch::headeronly::Half>& second,
      Vectorized<float> (Vectorized<float>::*m)(const Vectorized<float>&)
          const) const {
    float32x4_t v00 = vcvt_f32_f16(vget_low_f16(values));
    float32x4_t v01 = vcvt_f32_f16(vget_high_f16(values));
    float32x4_t second_v00 = vcvt_f32_f16(vget_low_f16(second.values));
    float32x4_t second_v01 = vcvt_f32_f16(vget_high_f16(second.values));
    Vectorized<float> mv0 =
        (Vectorized<float>(v00).*m)(Vectorized<float>(second_v00));
    Vectorized<float> mv1 =
        (Vectorized<float>(v01).*m)(Vectorized<float>(second_v01));
    // Assume the operator returns a bitmask, not "real" floats, and
    // just narrow the bits. All-ones is a NaN and will get mangled by
    // conversion!
    float16x4_t r00 =
        vreinterpret_f16_u16(vmovn_u32(vreinterpretq_u32_f32(mv0)));
    float16x4_t r01 =
        vreinterpret_f16_u16(vmovn_u32(vreinterpretq_u32_f32(mv1)));

    // Pack result into Vectorized<torch::headeronly::Half>
    return Vectorized<torch::headeronly::Half>(vcombine_f16(r00, r01));
  }

 public:
  using Vectorized16::Vectorized16;

  Vectorized() = default;

  // A ctor that accepts torch::headeronly::Half is needed to fit interface with
  // vec_base.h A second constructor that takes float16_t is also included
  Vectorized(torch::headeronly::Half val) : Vectorized((float16_t)val) {}
  Vectorized(float16_t val) : Vectorized16(vdupq_n_f16(val)) {}
  Vectorized(
      value_type val0,
      value_type val1,
      value_type val2,
      value_type val3,
      value_type val4,
      value_type val5,
      value_type val6,
      value_type val7)
      : Vectorized16(
            float16x8_t{val0, val1, val2, val3, val4, val5, val6, val7}) {}

  static Vectorized<torch::headeronly::Half> blendv(
      const Vectorized<torch::headeronly::Half>& a,
      const Vectorized<torch::headeronly::Half>& b,
      const Vectorized<torch::headeronly::Half>& mask) {
    // Note: using blendv is very awkward because 0xFFFF is one of
    // many NaN's in FP16 It's unfortunate that the mask has type Half
    // (required from vec_base)

    // TODO
    // NB: This requires that each value, i.e., each uint value,
    // of the mask either all be zeros or all be 1s.
    // We perhaps need some kind of an assert?
    // But that will affect performance.

    // NOTE [vbslq_f16]: vbslq_f16 doesn't work on clang without
    // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC. vbslq_u16 generates the
    // same instruction anyway. see https://godbolt.org/z/cY4a55Y7P
    Vectorized<torch::headeronly::Half> vec(mask.values);
    vec.values = vreinterpretq_f16_u16(vbslq_u16(
        vreinterpretq_u16_f16(vec.values),
        vreinterpretq_u16_f16(b.values),
        vreinterpretq_u16_f16(a.values)));
    return vec;
  }
  static Vectorized<torch::headeronly::Half> set(
      const Vectorized<torch::headeronly::Half>& a,
      const Vectorized<torch::headeronly::Half>& b,
      int64_t count = size()) {
    uint16_t pre_mask[size()] = {0};
    for (int i = 0; i < count; i++) {
      pre_mask[i] = 0xFFFF;
    }
    uint16x8_t mask = vld1q_u16(pre_mask);

    // Using blendv is awkward because 0xFFFF is one of many NaN's in FP16
    // so we directly use vbslq_u16 instead. (See NOTE [vbslq_f16] above.)
    Vectorized<torch::headeronly::Half> vec(vreinterpretq_f16_u16(vbslq_u16(
        mask,
        vreinterpretq_u16_f16(b.values),
        vreinterpretq_u16_f16(a.values))));

    return vec;
  }
  static Vectorized<torch::headeronly::Half> loadu(
      const void* ptr,
      int64_t count = size()) {
    if (count == size()) {
      return vld1q_f16(reinterpret_cast<const float16_t*>(ptr));
    }
    // Zero tail past `count`.
    __at_align__ float16_t tmp_values[size()] = {};
    std::memcpy(
        tmp_values,
        reinterpret_cast<const float16_t*>(ptr),
        std::min<int64_t>(count, size()) * sizeof(float16_t));
    return vld1q_f16(reinterpret_cast<const float16_t*>(tmp_values));
  }
  void store(void* ptr, int64_t count = size()) const {
    if (count == size()) {
      vst1q_f16(reinterpret_cast<float16_t*>(ptr), values);
      return;
    } else {
      float16_t tmp_values[size()];
      vst1q_f16(reinterpret_cast<float16_t*>(tmp_values), values);
      std::memcpy(
          ptr,
          tmp_values,
          std::min<int64_t>(count, size()) * sizeof(float16_t));
    }
  }
  int zero_mask() const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    uint16x8_t is_zero_vec = vceqzq_f16(values);
    const int16x8_t shift = vcombine_s16(
        vcreate_s16(
            0x0 | (int64_t(0x1) << 16) | (int64_t(0x2) << 32) |
            (int64_t(0x3) << 48)),
        vcreate_s16(
            0x4 | (int64_t(0x5) << 16) | (int64_t(0x6) << 32) |
            (int64_t(0x7) << 48)));
    uint16x8_t bits_vec =
        vshlq_u16(vandq_u16(is_zero_vec, vdupq_n_u16(1)), shift);
    return vaddvq_u16(bits_vec);
#else // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    // use known working implementation.
    __at_align__ value_type tmp[size()];
    store(tmp);
    int mask = 0;
    for (int i = 0; i < size(); ++i) {
      if (tmp[i] == 0) {
        mask |= (1 << i);
      }
    }
    return mask;
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
  }
  Vectorized<torch::headeronly::Half> isnan() const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return vreinterpretq_f16_u16(vmvnq_u16(vceqq_f16(values, values)));
#else
    // NOTE: we could make this faster by doing vectorized checks of
    // exponent/payload bits.
    __at_align__ torch::headeronly::Half tmp[size()];
    __at_align__ torch::headeronly::Half res[size()];
    store(tmp);
    for (const auto i : torch::headeronly::irange(size())) {
      if (torch::headeronly::_isnan(tmp[i])) {
        std::memset(
            static_cast<void*>(&res[i]), 0xFF, sizeof(torch::headeronly::Half));
      } else {
        std::memset(
            static_cast<void*>(&res[i]), 0, sizeof(torch::headeronly::Half));
      }
    }
    return loadu(res);
#endif
  }
  bool has_inf_nan() const {
    __at_align__ torch::headeronly::Half tmp[size()];
    store(tmp);
    for (const auto i : torch::headeronly::irange(size())) {
      if (torch::headeronly::_isnan(tmp[i]) ||
          torch::headeronly::_isinf(tmp[i])) {
        return true;
      }
    }
    return false;
  }
  Vectorized<torch::headeronly::Half> abs() const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Vectorized<torch::headeronly::Half>(vabsq_f16(values));
#else
    return map_with_vec_float_method(&Vectorized<float>::abs);
#endif
  }
  Vectorized<torch::headeronly::Half> frac() const;
  Vectorized<torch::headeronly::Half> neg() const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Vectorized<torch::headeronly::Half>(vnegq_f16(values));
#else
    return map_with_vec_float_method(&Vectorized<float>::neg);
#endif
  }
  Vectorized<torch::headeronly::Half> trunc() const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Vectorized<torch::headeronly::Half>(vrndq_f16(values));
#else
    return map_with_vec_float_method(&Vectorized<float>::trunc);
#endif
  }
  Vectorized<torch::headeronly::Half> sqrt() const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Vectorized<torch::headeronly::Half>(vsqrtq_f16(values));
#else
    return map_with_vec_float_method(&Vectorized<float>::sqrt);
#endif
  }
  Vectorized<torch::headeronly::Half> reciprocal() const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    auto ones = vdupq_n_f16(1.0f);
    return Vectorized<torch::headeronly::Half>(vdivq_f16(ones, values));
#else
    return map_with_vec_float_method(&Vectorized<float>::reciprocal);
#endif
  }
  Vectorized<torch::headeronly::Half> operator==(
      const Vectorized<torch::headeronly::Half>& other) const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Vectorized<torch::headeronly::Half>(
        vreinterpretq_f16_u16(vceqq_f16(values, other.values)));
#else
    return map2_bitmask_with_vec_float_method(
        other, &Vectorized<float>::operator==);
#endif
  }

  Vectorized<torch::headeronly::Half> operator!=(
      const Vectorized<torch::headeronly::Half>& other) const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Vectorized<torch::headeronly::Half>(
        vreinterpretq_f16_u16(vmvnq_u16(vceqq_f16(values, other.values))));
#else
    return map2_bitmask_with_vec_float_method(
        other, &Vectorized<float>::operator!=);
#endif
  }

  Vectorized<torch::headeronly::Half> operator<(
      const Vectorized<torch::headeronly::Half>& other) const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Vectorized<torch::headeronly::Half>(
        vreinterpretq_f16_u16(vcltq_f16(values, other.values)));
#else
    return map2_bitmask_with_vec_float_method(
        other, &Vectorized<float>::operator<);
#endif
  }

  Vectorized<torch::headeronly::Half> operator<=(
      const Vectorized<torch::headeronly::Half>& other) const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Vectorized<torch::headeronly::Half>(
        vreinterpretq_f16_u16(vcleq_f16(values, other.values)));
#else
    return map2_bitmask_with_vec_float_method(
        other, &Vectorized<float>::operator<=);
#endif
  }

  Vectorized<torch::headeronly::Half> operator>(
      const Vectorized<torch::headeronly::Half>& other) const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Vectorized<torch::headeronly::Half>(
        vreinterpretq_f16_u16(vcgtq_f16(values, other.values)));
#else
    return map2_bitmask_with_vec_float_method(
        other, &Vectorized<float>::operator>);
#endif
  }

  Vectorized<torch::headeronly::Half> operator>=(
      const Vectorized<torch::headeronly::Half>& other) const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Vectorized<torch::headeronly::Half>(
        vreinterpretq_f16_u16(vcgeq_f16(values, other.values)));
#else
    return map2_bitmask_with_vec_float_method(
        other, &Vectorized<float>::operator>=);
#endif
  }

  Vectorized<torch::headeronly::Half> eq(
      const Vectorized<torch::headeronly::Half>& other) const;
  Vectorized<torch::headeronly::Half> ne(
      const Vectorized<torch::headeronly::Half>& other) const;
  Vectorized<torch::headeronly::Half> gt(
      const Vectorized<torch::headeronly::Half>& other) const;
  Vectorized<torch::headeronly::Half> ge(
      const Vectorized<torch::headeronly::Half>& other) const;
  Vectorized<torch::headeronly::Half> lt(
      const Vectorized<torch::headeronly::Half>& other) const;
  Vectorized<torch::headeronly::Half> le(
      const Vectorized<torch::headeronly::Half>& other) const;
}; // Vectorized<torch::headeronly::Half>

inline std::tuple<Vectorized<float>, Vectorized<float>> convert_half_float(
    const Vectorized<torch::headeronly::Half>& a) {
  static_assert(
      Vectorized<torch::headeronly::Half>::size() ==
      2 * Vectorized<float>::size());
  float16x8_t x = a;
  float32x4_t x1 = vcvt_f32_f16(vget_low_f16(x));
  float32x4_t x2 = vcvt_f32_f16(vget_high_f16(x));
  return {Vectorized<float>(x1), Vectorized<float>(x2)};
}
inline Vectorized<torch::headeronly::Half> convert_float_half(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  static_assert(
      Vectorized<torch::headeronly::Half>::size() ==
      2 * Vectorized<float>::size());
  float32x4_t x = a;
  float32x4_t y = b;
  float16x4_t x1 = vcvt_f16_f32(x);
  float16x4_t x2 = vcvt_f16_f32(y);
  return Vectorized<torch::headeronly::Half>(vcombine_f16(x1, x2));
}

template <typename Op>
Vectorized<torch::headeronly::Half> binary_operator_via_float(
    Op op,
    const Vectorized<torch::headeronly::Half>& a,
    const Vectorized<torch::headeronly::Half>& b) {
  const auto [a_float_low, a_float_high] = convert_half_float(a);
  const auto [b_float_low, b_float_high] = convert_half_float(b);
  return convert_float_half(
      op(a_float_low, b_float_low), op(a_float_high, b_float_high));
}

template <>
Vectorized<torch::headeronly::Half> inline operator+(
    const Vectorized<torch::headeronly::Half>& a,
    const Vectorized<torch::headeronly::Half>& b) {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
  return Vectorized<torch::headeronly::Half>(vaddq_f16(a, b));
#else
  return binary_operator_via_float(std::plus<Vectorized<float>>(), a, b);
#endif
}

template <>
Vectorized<torch::headeronly::Half> inline operator-(
    const Vectorized<torch::headeronly::Half>& a,
    const Vectorized<torch::headeronly::Half>& b) {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
  return Vectorized<torch::headeronly::Half>(vsubq_f16(a, b));
#else
  return binary_operator_via_float(std::minus<Vectorized<float>>(), a, b);
#endif
}

template <>
Vectorized<torch::headeronly::Half> inline operator*(
    const Vectorized<torch::headeronly::Half>& a,
    const Vectorized<torch::headeronly::Half>& b) {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
  return Vectorized<torch::headeronly::Half>(vmulq_f16(a, b));
#else
  return binary_operator_via_float(std::multiplies<Vectorized<float>>(), a, b);
#endif
}

template <>
Vectorized<torch::headeronly::Half> inline operator/(
    const Vectorized<torch::headeronly::Half>& a,
    const Vectorized<torch::headeronly::Half>& b) {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
  return Vectorized<torch::headeronly::Half>(vdivq_f16(a, b));
#else
  return binary_operator_via_float(std::divides<Vectorized<float>>(), a, b);
#endif
}

// frac. Implement this here so we can use subtraction
inline Vectorized<torch::headeronly::Half> Vectorized<
    torch::headeronly::Half>::frac() const {
  return *this - this->trunc();
}

// Implements the IEEE 754 201X `maximum` operation, which propagates NaN if
// either input is a NaN.
template <>
Vectorized<torch::headeronly::Half> inline maximum(
    const Vectorized<torch::headeronly::Half>& a,
    const Vectorized<torch::headeronly::Half>& b) {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
  return Vectorized<torch::headeronly::Half>(vmaxq_f16(a, b));
#else
  return binary_operator_via_float(
      static_cast<Vectorized<float> (*)(
          const Vectorized<float>&, const Vectorized<float>&)>(&maximum),
      a,
      b);
#endif
}

// Implements the IEEE 754 201X `minimum` operation, which propagates NaN if
// either input is a NaN.
template <>
Vectorized<torch::headeronly::Half> inline minimum(
    const Vectorized<torch::headeronly::Half>& a,
    const Vectorized<torch::headeronly::Half>& b) {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
  return Vectorized<torch::headeronly::Half>(vminq_f16(a, b));
#else
  return binary_operator_via_float(
      static_cast<Vectorized<float> (*)(
          const Vectorized<float>&, const Vectorized<float>&)>(&minimum),
      a,
      b);
#endif
}

template <>
Vectorized<torch::headeronly::Half> inline clamp(
    const Vectorized<torch::headeronly::Half>& a,
    const Vectorized<torch::headeronly::Half>& min,
    const Vectorized<torch::headeronly::Half>& max) {
  return minimum(max, maximum(min, a));
}

template <>
Vectorized<torch::headeronly::Half> inline clamp_max(
    const Vectorized<torch::headeronly::Half>& a,
    const Vectorized<torch::headeronly::Half>& max) {
  return minimum(max, a);
}

template <>
Vectorized<torch::headeronly::Half> inline clamp_min(
    const Vectorized<torch::headeronly::Half>& a,
    const Vectorized<torch::headeronly::Half>& min) {
  return maximum(min, a);
}

template <>
Vectorized<torch::headeronly::Half> inline operator&(
    const Vectorized<torch::headeronly::Half>& a,
    const Vectorized<torch::headeronly::Half>& b) {
  return Vectorized<torch::headeronly::Half>(vreinterpretq_f16_u16(
      vandq_u16(vreinterpretq_u16_f16(a), vreinterpretq_u16_f16(b))));
}

template <>
Vectorized<torch::headeronly::Half> inline operator|(
    const Vectorized<torch::headeronly::Half>& a,
    const Vectorized<torch::headeronly::Half>& b) {
  return Vectorized<torch::headeronly::Half>(vreinterpretq_f16_u16(
      vorrq_u16(vreinterpretq_u16_f16(a), vreinterpretq_u16_f16(b))));
}

template <>
Vectorized<torch::headeronly::Half> inline operator^(
    const Vectorized<torch::headeronly::Half>& a,
    const Vectorized<torch::headeronly::Half>& b) {
  return Vectorized<torch::headeronly::Half>(vreinterpretq_f16_u16(
      veorq_u16(vreinterpretq_u16_f16(a), vreinterpretq_u16_f16(b))));
}

inline Vectorized<torch::headeronly::Half> Vectorized<torch::headeronly::Half>::
    eq(const Vectorized<torch::headeronly::Half>& other) const {
  return (*this == other) & Vectorized<torch::headeronly::Half>(1);
}

inline Vectorized<torch::headeronly::Half> Vectorized<torch::headeronly::Half>::
    ne(const Vectorized<torch::headeronly::Half>& other) const {
  return (*this != other) & Vectorized<torch::headeronly::Half>(1);
}

inline Vectorized<torch::headeronly::Half> Vectorized<torch::headeronly::Half>::
    gt(const Vectorized<torch::headeronly::Half>& other) const {
  return (*this > other) & Vectorized<torch::headeronly::Half>(1);
}

inline Vectorized<torch::headeronly::Half> Vectorized<torch::headeronly::Half>::
    ge(const Vectorized<torch::headeronly::Half>& other) const {
  return (*this >= other) & Vectorized<torch::headeronly::Half>(1);
}

inline Vectorized<torch::headeronly::Half> Vectorized<torch::headeronly::Half>::
    lt(const Vectorized<torch::headeronly::Half>& other) const {
  return (*this < other) & Vectorized<torch::headeronly::Half>(1);
}

inline Vectorized<torch::headeronly::Half> Vectorized<torch::headeronly::Half>::
    le(const Vectorized<torch::headeronly::Half>& other) const {
  return (*this <= other) & Vectorized<torch::headeronly::Half>(1);
}

template <>
Vectorized<torch::headeronly::Half> inline fmadd(
    const Vectorized<torch::headeronly::Half>& a,
    const Vectorized<torch::headeronly::Half>& b,
    const Vectorized<torch::headeronly::Half>& c) {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
  return Vectorized<torch::headeronly::Half>(vfmaq_f16(c, a, b));
#else
  // Compute in float, where the product is exact, rather than round the
  // product to Half before adding.
  const auto [a_float_low, a_float_high] = convert_half_float(a);
  const auto [b_float_low, b_float_high] = convert_half_float(b);
  const auto [c_float_low, c_float_high] = convert_half_float(c);
  return convert_float_half(
      fmadd(a_float_low, b_float_low, c_float_low),
      fmadd(a_float_high, b_float_high, c_float_high));
#endif
}

// Without FP16 vector arithmetic, the generic fnmadd, fmsub and fnmsub call
// fmadd above.
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
template <>
Vectorized<torch::headeronly::Half> inline fnmadd(
    const Vectorized<torch::headeronly::Half>& a,
    const Vectorized<torch::headeronly::Half>& b,
    const Vectorized<torch::headeronly::Half>& c) {
  return Vectorized<torch::headeronly::Half>(vfmsq_f16(c, a, b));
}

template <>
Vectorized<torch::headeronly::Half> inline fmsub(
    const Vectorized<torch::headeronly::Half>& a,
    const Vectorized<torch::headeronly::Half>& b,
    const Vectorized<torch::headeronly::Half>& c) {
  return Vectorized<torch::headeronly::Half>(vnegq_f16(vfmsq_f16(c, a, b)));
}

template <>
Vectorized<torch::headeronly::Half> inline fnmsub(
    const Vectorized<torch::headeronly::Half>& a,
    const Vectorized<torch::headeronly::Half>& b,
    const Vectorized<torch::headeronly::Half>& c) {
  return Vectorized<torch::headeronly::Half>(vnegq_f16(vfmaq_f16(c, a, b)));
}
#endif

} // namespace CPU_CAPABILITY
} // namespace at::vec

#endif // defined(__aarch64__) && !defined(C10_MOBILE) &&
       // !defined(CPU_CAPABILITY_SVE256)
