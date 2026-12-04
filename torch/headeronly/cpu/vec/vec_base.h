#pragma once

// Include <ATen/cpu/vec/vec.h> to use these APIs. Including this header
// directly can instantiate the generic Vectorized template before the ISA
// specializations are visible. Mixing those instantiations with ISA
// specializations for the same CPU_CAPABILITY can violate the ODR.

#if defined(__GNUC__) && __GNUC__ == 10 && __GNUC_MINOR__ <= 2 && \
    defined(__ARM_FEATURE_SVE)
// Workaround for https: //gcc.gnu.org/bugzilla/show_bug.cgi?id=117161
#pragma GCC optimize("no-tree-vectorize")
#endif

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]
//
// Note [Do not compile initializers with AVX]
// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
// If you define a static initializer in this file, the initialization will use
// AVX instructions because these object files are compiled with AVX enabled.
// We need to avoid non-trivial global data in these architecture specific files
// because there's no way to guard the global initializers with CPU capability
// detection.
//
// See https://github.com/pytorch/pytorch/issues/37577 for an instance
// of this bug in the past.

#include <algorithm>
#include <array>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <ostream>
#include <type_traits>
#include <utility>

#include <torch/headeronly/cpu/vec/intrinsics.h>
#include <torch/headeronly/macros/Macros.h>
#include <torch/headeronly/native/Math.h>
#include <torch/headeronly/native/cpu/zmath.h>
#include <torch/headeronly/util/BFloat16-math.h>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/headeronly/util/Half.h>
#include <torch/headeronly/util/Load.h>
#include <torch/headeronly/util/MathConstants.h>
#include <torch/headeronly/util/NumericUtils.h>
#include <torch/headeronly/util/TypeCast.h>
#include <torch/headeronly/util/copysign.h>
#include <torch/headeronly/util/irange.h>
#include <torch/headeronly/util/qint32.h>
#include <torch/headeronly/util/qint8.h>
#include <torch/headeronly/util/quint8.h>

#if defined(__GNUC__)
#define __FORCE_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
#define __FORCE_INLINE __forceinline
#endif

#if defined(_MSC_FULL_VER)
/*
https://learn.microsoft.com/en-us/cpp/overview/compiler-versions?view=msvc-170
Use _MSC_FULL_VER to identify current compiler is msvc,
Windows llvm will not have this definition.
*/
#define __msvc_cl__
#endif

// These macros helped us unify vec_base.h
#ifdef CPU_CAPABILITY_AVX512
#if defined(__GNUC__)
#define __at_align__ __attribute__((aligned(64)))
#elif defined(_WIN32)
#define __at_align__ __declspec(align(64))
#else
#define __at_align__
#endif
#define VECTOR_WIDTH 64
#define int_vector __m512i
#elif (defined(__aarch64__) && !defined(CPU_CAPABILITY_SVE256)) || \
    defined(CPU_CAPABILITY_ZVECTOR) // CPU_CAPABILITY_AVX512
// SVE code expects 256-vectors; leave that set for SVE?
#if defined(__GNUC__)
#define __at_align__ __attribute__((aligned(16)))
#elif defined(_WIN32)
#define __at_align__ __declspec(align(16))
#else
#define __at_align__
#endif
#define VECTOR_WIDTH 16
#else // CPU_CAPABILITY_AVX512
#if defined(__GNUC__)
#define __at_align__ __attribute__((aligned(32)))
#elif defined(_WIN32)
#define __at_align__ __declspec(align(32))
#else
#define __at_align__
#endif
#define VECTOR_WIDTH 32
#define int_vector __m256i
#endif // CPU_CAPABILITY_AVX512

// See Note [CPU_CAPABILITY namespace]
// Keep the ATen type visible for ISA specializations. Hide the inline
// implementations exposed through the header-only aliases below.
namespace at::vec::inline CPU_CAPABILITY {
// Half and BFloat16 should be treated as floating point.
template <typename T>
struct is_floating_point
    : std::integral_constant<
          bool,
          std::is_floating_point_v<T> ||
              std::is_same_v<T, torch::headeronly::Half> ||
              std::is_same_v<T, torch::headeronly::BFloat16>> {};

template <typename T>
constexpr bool is_floating_point_v = is_floating_point<T>::value;

template <typename T>
constexpr bool is_integer_v = std::is_integral_v<T>;

template <typename T>
struct is_reduced_floating_point
    : std::integral_constant<
          bool,
          std::is_same_v<T, torch::headeronly::Half> ||
              std::is_same_v<T, torch::headeronly::BFloat16>> {};

template <typename T>
constexpr bool is_reduced_floating_point_v =
    is_reduced_floating_point<T>::value;

template <typename T>
struct is_8bit_integer
    : std::integral_constant<
          bool,
          std::is_same_v<T, unsigned char> || std::is_same_v<T, signed char>> {
};

template <typename T>
constexpr bool is_8bit_integer_v = is_8bit_integer<T>::value;

template <size_t n>
struct int_of_size;

#define DEFINE_INT_OF_SIZE(int_t)     \
  template <>                         \
  struct int_of_size<sizeof(int_t)> { \
    using type = int_t;               \
  }

DEFINE_INT_OF_SIZE(int64_t);
DEFINE_INT_OF_SIZE(int32_t);
DEFINE_INT_OF_SIZE(int16_t);
DEFINE_INT_OF_SIZE(int8_t);

#undef DEFINE_INT_OF_SIZE

template <typename T>
using int_same_size_t = typename int_of_size<sizeof(T)>::type;

/**
 * Detect at compile time whether Vectorized has an explicit
 * specialization for T. (You are required to specialize this type
 * whenever you specialize Vectorized). Useful for generic algorithms
 * to decide whether to rely on a specialization being fast. For
 * example, they might choose to handle reduced-precision floating
 * point types directly if they're supported, or convert through float
 * if not.
 */
#if defined(__s390x__)
template <class T, class TEMP = void>
#else
template <typename T>
#endif
struct is_vec_specialized_for : std::bool_constant<false> {
};

template <typename T>
constexpr bool is_vec_specialized_for_v = is_vec_specialized_for<T>::value;

// The result of comparing two Vectorized<T>. On SVE it is a predicate
// register, which compares produce and selects consume directly; elsewhere it
// is the Vectorized<T> itself, with every bit of a true lane set. A backend
// makes it a predicate by specializing VecBoolType for its type.
template <typename T>
struct VecBoolType;

template <typename T>
using VecBool = typename VecBoolType<T>::type;

// NOTE: If you specialize Vectorized on a type, you must define all
// operations!  You must also specialize is_vec_specialized_for for
// that type.

// emulates Vectorized types
#if defined(__s390x__)
template <class T, class TEMP = void>
#else
template <class T>
#endif
struct Vectorized {
 private:
  __at_align__ std::array<T, VECTOR_WIDTH / sizeof(T)> values{};

 public:
  using value_type = T;
  using size_type = int;

  C10_HIDDEN static constexpr size_type kSize = VECTOR_WIDTH / sizeof(T);
  C10_HIDDEN static constexpr size_type size() {
    return kSize;
  }
  C10_HIDDEN Vectorized() = default;
  C10_HIDDEN Vectorized(T val) {
    values.fill(val);
  }
  template <
      typename... Args,
      typename = std::enable_if_t<(sizeof...(Args) == size())>>
  C10_HIDDEN Vectorized(Args... vals) : values{vals...} {}
  C10_HIDDEN Vectorized(const T (&arr)[kSize]) { // NOLINT(*-avoid-c-arrays)
    std::copy(std::begin(arr), std::end(arr), values.begin());
  }
  // This also implies const T& operator[](int idx) const
  C10_HIDDEN inline operator const T*() const {
    return values.data();
  }
  // This also implies T& operator[](int idx)
  C10_HIDDEN inline operator T*() {
    return values.data();
  }
  // Return the values as char* for type punning
  C10_HIDDEN auto as_bytes() const -> const char* {
    return reinterpret_cast<const char*>(values.data());
  }
  template <int64_t mask_>
  C10_HIDDEN static Vectorized<T> blend(
      const Vectorized<T>& a,
      const Vectorized<T>& b) {
    int64_t mask = mask_;
    Vectorized vector;
    for (const auto i : torch::headeronly::irange(size())) {
      if (mask & 0x01) {
        vector[i] = b[i];
      } else {
        vector[i] = a[i];
      }
      mask = mask >> 1;
    }
    return vector;
  }
// Workaround for https: //gcc.gnu.org/bugzilla/show_bug.cgi?id=117001
#if __GNUC__ <= 12 && !defined(__clang__) && defined(__ARM_FEATURE_SVE)
  C10_HIDDEN static Vectorized<T> __attribute__((
      optimize("-fno-tree-loop-vectorize")))
  blendv(
      const Vectorized<T>& a,
#else
  C10_HIDDEN static Vectorized<T> blendv(
      const Vectorized<T>& a,
#endif
      const Vectorized<T>& b,
      const VecBool<T>& mask) {
    Vectorized vector;
    std::array<int_same_size_t<T>, size()> buffer{};
    mask.store(buffer.data());
    for (const auto i : torch::headeronly::irange(size())) {
      if (buffer[i] & 0x01) {
        vector[i] = b[i];
      } else {
        vector[i] = a[i];
      }
    }
    return vector;
  }
  template <typename step_t> // step sometimes requires a higher precision type
                             // (e.g., T=int, step_t=double)
  C10_HIDDEN static Vectorized<T> arange(
      T base = static_cast<T>(0),
      step_t step = static_cast<step_t>(1)) {
    Vectorized vector;
    for (const auto i : torch::headeronly::irange(size())) {
      vector.values[i] = base + i * step;
    }
    return vector;
  }
  C10_HIDDEN static Vectorized<T> set(
      const Vectorized<T>& a,
      const Vectorized<T>& b,
      int64_t count = size()) {
    Vectorized vector;
    for (const auto i : torch::headeronly::irange(size())) {
      if (i < count) {
        vector[i] = b[i];
      } else {
        vector[i] = a[i];
      }
    }
    return vector;
  }
  C10_HIDDEN static Vectorized<T> loadu(const void* ptr) {
    Vectorized vector;
    std::memcpy(vector.values.data(), ptr, VECTOR_WIDTH);
    return vector;
  }
  C10_HIDDEN static Vectorized<T> loadu(const void* ptr, int64_t count) {
    Vectorized vector;
    std::memcpy(
        vector.values.data(),
        ptr,
        std::min<int64_t>(count, size()) * sizeof(T));
    return vector;
  }
  C10_HIDDEN static Vectorized<T> loadu_one_fourth(const void* ptr) {
    static_assert(
        std::is_same_v<T, signed char> || std::is_same_v<T, unsigned char>,
        "For byte types only");
    return Vectorized::loadu(ptr, 8);
  }

  C10_HIDDEN void store(void* ptr, int count = size()) const {
    std::memcpy(
        ptr, values.data(), std::min<int64_t>(count, size()) * sizeof(T));
  }
  C10_HIDDEN int zero_mask() const {
    // returns an integer mask where all zero elements are translated to 1-bit
    // and others are translated to 0-bit
    int mask = 0;
    for (int i = 0; i < size(); ++i) {
      if (values[i] == static_cast<T>(0)) {
        mask |= (1 << i);
      }
    }
    return mask;
  }
  C10_HIDDEN VecBool<T> isnan() const {
    Vectorized<T> vector;
    for (int64_t i = 0; i != size(); i++) {
      if (torch::headeronly::_isnan(values[i])) {
        std::memset(&vector.values[i], 0xFF, sizeof(T));
      } else {
        std::memset(&vector.values[i], 0, sizeof(T));
      }
    }
    return vector;
  }
  C10_HIDDEN bool has_inf_nan() const {
    for (int64_t i = 0; i != size(); i++) {
      if (torch::headeronly::_isnan(values[i]) ||
          torch::headeronly::_isinf(values[i])) {
        return true;
      }
    }
    return false;
  }
// MSVC versions between 14.36 and 14.42 has a loop unrolling bug on Windows
// Arm64
//       See
//       https://developercommunity.visualstudio.com/t/MSVC-loop-unrolling-problem-194033813-/10720692
#if defined(_WIN32) && defined(__aarch64__) && \
    ((_MSVC_VER >= 1936) && (_MSVC_VER <= 1942))
  C10_HIDDEN Vectorized<T> map(T (*const f)(T)) const {
    Vectorized<T> ret;
    for (int64_t i = 0; i < size(); i++) {
      ret[i] = f(values[i]);
      if (++i < size())
        ret[i] = f(values[i]);
    }
    return ret;
  }
#else
  C10_HIDDEN Vectorized<T> map(T (*const f)(T)) const {
    Vectorized<T> ret;
    for (int64_t i = 0; i != size(); i++) {
      ret[i] = f(values[i]);
    }
    return ret;
  }
#endif
  C10_HIDDEN Vectorized<T> map(T (*const f)(const T&)) const {
    Vectorized<T> ret;
    for (int64_t i = 0; i != size(); i++) {
      ret[i] = f(values[i]);
    }
    return ret;
  }
  // Seeded with lane 0 rather than an identity element, so that `op` need not
  // have one.
  template <typename Op>
  C10_HIDDEN T reduce(Op op) const {
    T ret = values[0];
    for (int64_t i = 1; i != size(); i++) {
      ret = op(ret, values[i]);
    }
    return ret;
  }
  // A NaN (all bits set) where mask is true, this otherwise.
  C10_HIDDEN Vectorized<T> or_nan_if(const VecBool<T>& mask) const {
    Vectorized<T> vector;
    std::array<int_same_size_t<T>, size()> buffer{};
    mask.store(buffer.data());
    for (const auto i : torch::headeronly::irange(size())) {
      if (buffer[i] & 0x01) {
        std::memset(&vector.values[i], 0xFF, sizeof(T));
      } else {
        vector[i] = values[i];
      }
    }
    return vector;
  }
  template <
      typename other_t_abs = T,
      typename std::enable_if_t<
          !is_floating_point_v<other_t_abs> &&
              !torch::headeronly::is_complex<other_t_abs>::value,
          int> = 0>
  C10_HIDDEN Vectorized<T> abs() const {
    // other_t_abs is for SFINAE and clarity. Make sure it is not changed.
    static_assert(std::is_same_v<other_t_abs, T>, "other_t_abs must be T");
    return map([](T x) -> T { return x < static_cast<T>(0) ? -x : x; });
  }
  template <
      typename float_t_abs = T,
      typename std::enable_if_t<is_floating_point_v<float_t_abs>, int> = 0>
  C10_HIDDEN Vectorized<T> abs() const {
    // float_t_abs is for SFINAE and clarity. Make sure it is not changed.
    static_assert(std::is_same_v<float_t_abs, T>, "float_t_abs must be T");
    // Specifically deal with floating-point because the generic code above
    // won't handle -0.0 (which should result in 0.0) properly.
    return map([](T x) -> T { return std::abs(x); });
  }
  template <
      typename complex_t_abs = T,
      typename std::enable_if_t<
          torch::headeronly::is_complex<complex_t_abs>::value,
          int> = 0>
  C10_HIDDEN Vectorized<T> abs() const {
    // complex_t_abs is for SFINAE and clarity. Make sure it is not changed.
    static_assert(std::is_same_v<complex_t_abs, T>, "complex_t_abs must be T");
    // Specifically map() does not perform the type conversion needed by abs.
    return map([](T x) { return static_cast<T>(std::abs(x)); });
  }

  template <
      typename other_t_sgn = T,
      typename std::enable_if_t<
          torch::headeronly::is_complex<other_t_sgn>::value,
          int> = 0>
  C10_HIDDEN Vectorized<T> sgn() const {
    return map(torch::headeronly::native::sgn_impl);
  }

  template <
      typename other_t_angle = T,
      typename std::enable_if_t<
          !torch::headeronly::is_complex<other_t_angle>::value,
          int> = 0>
  C10_HIDDEN Vectorized<T> angle() const {
    // other_t_angle is for SFINAE and clarity. Make sure it is not changed.
    static_assert(std::is_same_v<other_t_angle, T>, "other_t_angle must be T");
    return map(
        torch::headeronly::native::angle_impl<T>); // compiler is unable to
                                                   // resolve the overload
                                                   // without <T>
  }
  template <
      typename complex_t_angle = T,
      typename std::enable_if_t<
          torch::headeronly::is_complex<complex_t_angle>::value,
          int> = 0>
  C10_HIDDEN Vectorized<T> angle() const {
    // complex_t_angle is for SFINAE and clarity. Make sure it is not changed.
    static_assert(
        std::is_same_v<complex_t_angle, T>, "complex_t_angle must be T");
    return map([](T x) { return static_cast<T>(std::arg(x)); });
  }
  template <
      typename other_t_real = T,
      typename std::enable_if_t<
          !torch::headeronly::is_complex<other_t_real>::value,
          int> = 0>
  C10_HIDDEN Vectorized<T> real() const {
    // other_t_real is for SFINAE and clarity. Make sure it is not changed.
    static_assert(std::is_same_v<other_t_real, T>, "other_t_real must be T");
    return *this;
  }
  template <
      typename complex_t_real = T,
      typename std::enable_if_t<
          torch::headeronly::is_complex<complex_t_real>::value,
          int> = 0>
  C10_HIDDEN Vectorized<T> real() const {
    // complex_t_real is for SFINAE and clarity. Make sure it is not changed.
    static_assert(
        std::is_same_v<complex_t_real, T>, "complex_t_real must be T");
    return map([](T x) { return static_cast<T>(x.real()); });
  }
  template <
      typename other_t_imag = T,
      typename std::enable_if_t<
          !torch::headeronly::is_complex<other_t_imag>::value,
          int> = 0>
  C10_HIDDEN Vectorized<T> imag() const {
    // other_t_imag is for SFINAE and clarity. Make sure it is not changed.
    static_assert(std::is_same_v<other_t_imag, T>, "other_t_imag must be T");
    return Vectorized(0);
  }
  template <
      typename complex_t_imag = T,
      typename std::enable_if_t<
          torch::headeronly::is_complex<complex_t_imag>::value,
          int> = 0>
  C10_HIDDEN Vectorized<T> imag() const {
    // complex_t_imag is for SFINAE and clarity. Make sure it is not changed.
    static_assert(
        std::is_same_v<complex_t_imag, T>, "complex_t_imag must be T");
    return map([](T x) { return static_cast<T>(x.imag()); });
  }
  template <
      typename other_t_conj = T,
      typename std::enable_if_t<
          !torch::headeronly::is_complex<other_t_conj>::value,
          int> = 0>
  C10_HIDDEN Vectorized<T> conj() const {
    // other_t_conj is for SFINAE and clarity. Make sure it is not changed.
    static_assert(std::is_same_v<other_t_conj, T>, "other_t_conj must be T");
    return *this;
  }
  template <
      typename complex_t_conj = T,
      typename std::enable_if_t<
          torch::headeronly::is_complex<complex_t_conj>::value,
          int> = 0>
  C10_HIDDEN Vectorized<T> conj() const {
    // complex_t_conj is for SFINAE and clarity. Make sure it is not changed.
    static_assert(
        std::is_same_v<complex_t_conj, T>, "complex_t_conj must be T");
    return map([](T x) { return static_cast<T>(std::conj(x)); });
  }
  C10_HIDDEN Vectorized<T> acos() const {
    return map(std::acos);
  }
  C10_HIDDEN Vectorized<T> acosh() const {
    return map(std::acosh);
  }
  C10_HIDDEN Vectorized<T> asin() const {
    return map(std::asin);
  }
  C10_HIDDEN Vectorized<T> asinh() const {
    return map(std::asinh);
  }
  C10_HIDDEN Vectorized<T> atan() const {
    return map(std::atan);
  }
  C10_HIDDEN Vectorized<T> atanh() const {
    return map(std::atanh);
  }
  C10_HIDDEN Vectorized<T> atan2(const Vectorized<T>& exp) const {
    Vectorized<T> ret;
    for (const auto i : torch::headeronly::irange(size())) {
      ret[i] = std::atan2(values[i], exp[i]);
    }
    return ret;
  }
  template <
      typename U = T,
      typename std::enable_if_t<is_floating_point_v<U>, int> = 0>
  C10_HIDDEN Vectorized<T> copysign(const Vectorized<T>& sign) const {
    Vectorized<T> ret;
    for (size_type i = 0; i < size(); i++) {
      ret[i] = torch::headeronly::copysign(values[i], sign[i]);
    }
    return ret;
  }
  C10_HIDDEN Vectorized<T> erf() const {
    return map(std::erf);
  }
  C10_HIDDEN Vectorized<T> erfc() const {
    return map(std::erfc);
  }
  C10_HIDDEN Vectorized<T> erfinv() const {
    return map(torch::headeronly::calc_erfinv);
  }
  C10_HIDDEN Vectorized<T> exp() const {
    return map(std::exp);
  }
  C10_HIDDEN Vectorized<T> exp2() const {
    return map(torch::headeronly::exp2_impl);
  }
  C10_HIDDEN Vectorized<T> expm1() const {
    return map(std::expm1);
  }
  C10_HIDDEN Vectorized<T> exp_u20() const {
    return map(std::exp);
  }
  C10_HIDDEN Vectorized<T> fexp_u20() const {
    return map(std::exp);
  }
  C10_HIDDEN Vectorized<T> frac() const {
    return *this - this->trunc();
  }
  template <
      typename U = T,
      typename std::enable_if_t<is_floating_point_v<U>, int> = 0>
  C10_HIDDEN Vectorized<T> fmod(const Vectorized<T>& q) const {
    // U is for SFINAE purposes only. Make sure it is not changed.
    static_assert(std::is_same_v<U, T>, "U must be T");
    Vectorized<T> ret;
    for (const auto i : torch::headeronly::irange(size())) {
      ret[i] = std::fmod(values[i], q[i]);
    }
    return ret;
  }
  C10_HIDDEN Vectorized<T> log() const {
    return map(std::log);
  }
  C10_HIDDEN Vectorized<T> log10() const {
    return map(std::log10);
  }
  C10_HIDDEN Vectorized<T> log1p() const {
    return map(std::log1p);
  }
  template <
      typename other_t_log2 = T,
      typename std::enable_if_t<
          !torch::headeronly::is_complex<other_t_log2>::value,
          int> = 0>
  C10_HIDDEN Vectorized<T> log2() const {
    // other_t_log2 is for SFINAE and clarity. Make sure it is not changed.
    static_assert(std::is_same_v<other_t_log2, T>, "other_t_log2 must be T");
    return map(std::log2);
  }
  template <
      typename complex_t_log2 = T,
      typename std::enable_if_t<
          torch::headeronly::is_complex<complex_t_log2>::value,
          int> = 0>
  C10_HIDDEN Vectorized<T> log2() const {
    // complex_t_log2 is for SFINAE and clarity. Make sure it is not changed.
    static_assert(
        std::is_same_v<complex_t_log2, T>, "complex_t_log2 must be T");
    constexpr auto log_2 = torch::headeronly::ln_2<T>;
    return Vectorized(map(std::log)) / Vectorized(log_2);
  }
  C10_HIDDEN Vectorized<T> ceil() const {
    return map(torch::headeronly::native::ceil_impl);
  }
  C10_HIDDEN Vectorized<T> cos() const {
    return map(std::cos);
  }
  C10_HIDDEN Vectorized<T> cosh() const {
    return map(std::cosh);
  }
  C10_HIDDEN Vectorized<T> floor() const {
    return map(torch::headeronly::native::floor_impl);
  }
  C10_HIDDEN Vectorized<T> hypot(const Vectorized<T>& b) const {
    Vectorized<T> ret;
    for (const auto i : torch::headeronly::irange(size())) {
      ret[i] = std::hypot(values[i], b[i]);
    }
    return ret;
  }
  C10_HIDDEN Vectorized<T> i0() const {
    return map(torch::headeronly::calc_i0);
  }
  C10_HIDDEN Vectorized<T> i0e() const {
    return map(torch::headeronly::calc_i0e);
  }
  C10_HIDDEN Vectorized<T> digamma() const {
    return map(torch::headeronly::calc_digamma);
  }
  C10_HIDDEN Vectorized<T> igamma(const Vectorized<T>& x) const {
    Vectorized<T> ret;
    for (const auto i : torch::headeronly::irange(size())) {
      ret[i] = torch::headeronly::calc_igamma(values[i], x[i]);
    }
    return ret;
  }
  C10_HIDDEN Vectorized<T> igammac(const Vectorized<T>& x) const {
    Vectorized<T> ret;
    for (const auto i : torch::headeronly::irange(size())) {
      ret[i] = torch::headeronly::calc_igammac(values[i], x[i]);
    }
    return ret;
  }
  C10_HIDDEN Vectorized<T> neg() const {
    // NB: the trailing return type is needed because we need to coerce the
    // return value back to T in the case of unary operator- incurring a
    // promotion
    return map([](T x) -> T { return -x; });
  }
  C10_HIDDEN Vectorized<T> nextafter(const Vectorized<T>& b) const {
    Vectorized<T> ret;
    for (const auto i : torch::headeronly::irange(size())) {
      ret[i] = std::nextafter(values[i], b[i]);
    }
    return ret;
  }
  C10_HIDDEN Vectorized<T> round() const {
    // We do not use std::round because we would like to round midway numbers to
    // the nearest even integer.
    return map(torch::headeronly::native::round_impl);
  }
  C10_HIDDEN Vectorized<T> sin() const {
    return map(std::sin);
  }
  C10_HIDDEN Vectorized<T> sinh() const {
    return map(std::sinh);
  }
  C10_HIDDEN Vectorized<T> tan() const {
    return map(std::tan);
  }
  C10_HIDDEN Vectorized<T> tanh() const {
    return map(std::tanh);
  }
  C10_HIDDEN Vectorized<T> trunc() const {
    return map(torch::headeronly::native::trunc_impl);
  }
  C10_HIDDEN Vectorized<T> lgamma() const {
    return map(std::lgamma);
  }
  C10_HIDDEN Vectorized<T> sqrt() const {
    return map(std::sqrt);
  }
  C10_HIDDEN Vectorized<T> reciprocal() const {
    return map([](T x) { return (T)1 / x; });
  }
  C10_HIDDEN Vectorized<T> rsqrt() const {
    return map([](T x) { return (T)1 / std::sqrt(x); });
  }
  C10_HIDDEN Vectorized<T> pow(const Vectorized<T>& exp) const {
    Vectorized<T> ret;
    for (const auto i : torch::headeronly::irange(size())) {
      ret[i] = std::pow(values[i], exp[i]);
    }
    return ret;
  }
  C10_HIDDEN T reduce_add() const {
    return reduce([](T x, T y) -> T { return x + y; });
  }
  // Propagates NaN, matching maximum() and torch.max. A NaN accumulator has to
  // be carried explicitly: every comparison against it is false, so the naive
  // ternary would let the next lane displace it.
  C10_HIDDEN T reduce_max() const {
    return reduce([](T x, T y) -> T {
      return (torch::headeronly::_isnan(x) || x > y) ? x : y;
    });
  }

 private:
  template <typename Op>
  C10_HIDDEN inline Vectorized<T> binary_pred(const Vectorized<T>& other, Op op)
      const {
    // All bits are set to 1 if the pred is true, otherwise 0.
    Vectorized<T> vector;
    for (int64_t i = 0; i != size(); i++) {
      if (op(values[i], other.values[i])) {
        std::memset(&vector.values[i], 0xFF, sizeof(T));
      } else {
        std::memset(&vector.values[i], 0, sizeof(T));
      }
    }
    return vector;
  }

 public:
  C10_HIDDEN VecBool<T> operator==(const Vectorized<T>& other) const {
    return binary_pred(other, std::equal_to<T>());
  }
  C10_HIDDEN VecBool<T> operator!=(const Vectorized<T>& other) const {
    return binary_pred(other, std::not_equal_to<T>());
  }
  C10_HIDDEN VecBool<T> operator>=(const Vectorized<T>& other) const {
    return binary_pred(other, std::greater_equal<T>());
  }
  C10_HIDDEN VecBool<T> operator<=(const Vectorized<T>& other) const {
    return binary_pred(other, std::less_equal<T>());
  }
  C10_HIDDEN VecBool<T> operator>(const Vectorized<T>& other) const {
    return binary_pred(other, std::greater<T>());
  }
  C10_HIDDEN VecBool<T> operator<(const Vectorized<T>& other) const {
    return binary_pred(other, std::less<T>());
  }

 private:
  template <typename Op>
  C10_HIDDEN inline Vectorized<T> binary_pred_bool(
      const Vectorized<T>& other,
      Op op) const {
    // 1 if the pred is true, otherwise 0.
    Vectorized<T> vector;
    for (int i = 0; i != size(); ++i) {
      vector[i] = static_cast<T>(op(values[i], other.values[i]));
    }
    return vector;
  }

 public:
  C10_HIDDEN Vectorized<T> eq(const Vectorized<T>& other) const {
    return binary_pred_bool(other, std::equal_to<T>());
  }
  C10_HIDDEN Vectorized<T> ne(const Vectorized<T>& other) const {
    return binary_pred_bool(other, std::not_equal_to<T>());
  }
  C10_HIDDEN Vectorized<T> gt(const Vectorized<T>& other) const {
    return binary_pred_bool(other, std::greater<T>());
  }
  C10_HIDDEN Vectorized<T> ge(const Vectorized<T>& other) const {
    return binary_pred_bool(other, std::greater_equal<T>());
  }
  C10_HIDDEN Vectorized<T> lt(const Vectorized<T>& other) const {
    return binary_pred_bool(other, std::less<T>());
  }
  C10_HIDDEN Vectorized<T> le(const Vectorized<T>& other) const {
    return binary_pred_bool(other, std::less_equal<T>());
  }
};

template <typename T>
struct VecBoolType {
  using type = Vectorized<T>;
};

template <class T>
C10_HIDDEN Vectorized<T> inline operator-(const Vectorized<T>& a) {
  return a.neg();
}

// There is an implicit conversion that would make this work if
// these operators weren't template functions, but they are template
// functions (and can't be moved to be non-member friends defined in
// the class body as suggested in
// https://stackoverflow.com/questions/9787593/implicit-type-conversion-with-template/9788255#9788255
// because we have a lot of disparate specializations of
// Vectorized). So, just explicitly make scalars work.
#define VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_FUNC(name)              \
  template <class T>                                                  \
  C10_HIDDEN inline Vectorized<T> name(const Vectorized<T>& a, T b) { \
    return name(a, Vectorized<T>(b));                                 \
  }                                                                   \
  template <class T>                                                  \
  C10_HIDDEN inline Vectorized<T> name(T a, const Vectorized<T>& b) { \
    return name(Vectorized<T>(a), b);                                 \
  }
#define VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_OP(op) \
  VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_FUNC(operator op)

template <class T>
C10_HIDDEN Vectorized<T> inline operator+(
    const Vectorized<T>& a,
    const Vectorized<T>& b) {
  Vectorized<T> c;
  for (int i = 0; i != Vectorized<T>::size(); i++) {
    c[i] = a[i] + b[i];
  }
  return c;
}

VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_OP(+)

template <class T>
C10_HIDDEN Vectorized<T> inline operator-(
    const Vectorized<T>& a,
    const Vectorized<T>& b) {
  Vectorized<T> c;
  for (int i = 0; i != Vectorized<T>::size(); i++) {
    c[i] = a[i] - b[i];
  }
  return c;
}

VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_OP(-)

template <class T>
C10_HIDDEN Vectorized<T> inline operator*(
    const Vectorized<T>& a,
    const Vectorized<T>& b) {
  Vectorized<T> c;
  for (int i = 0; i != Vectorized<T>::size(); i++) {
    c[i] = a[i] * b[i];
  }
  return c;
}

VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_OP(*)

template <class T>
C10_HIDDEN Vectorized<T> inline operator/(
    const Vectorized<T>& a,
    const Vectorized<T>& b) {
  Vectorized<T> c;
  for (int i = 0; i != Vectorized<T>::size(); i++) {
    c[i] = a[i] / b[i];
  }
  return c;
}

VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_OP(/)

template <class T, typename std::enable_if_t<!is_floating_point_v<T>, int> = 0>
C10_HIDDEN Vectorized<T> inline operator%(
    const Vectorized<T>& a,
    const Vectorized<T>& b) {
  return a - a / b * b;
}

VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_OP(%)

template <class T>
C10_HIDDEN Vectorized<T> inline operator||(
    const Vectorized<T>& a,
    const Vectorized<T>& b) {
  Vectorized<T> c;
  for (int i = 0; i != Vectorized<T>::size(); i++) {
    c[i] = a[i] || b[i];
  }
  return c;
}

VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_OP(||)

// Implements the IEEE 754 201X `maximum` operation, which propagates NaN if
// either input is a NaN.
template <
    class T,
    typename std::enable_if_t<!torch::headeronly::is_complex<T>::value, int> =
        0>
C10_HIDDEN Vectorized<T> inline maximum(
    const Vectorized<T>& a,
    const Vectorized<T>& b) {
  Vectorized<T> c;
  for (int i = 0; i != Vectorized<T>::size(); i++) {
    c[i] = (a[i] > b[i]) ? a[i] : b[i];
    if (torch::headeronly::_isnan(a[i])) {
      // If either input is NaN, propagate a NaN.
      // NOTE: The case where b[i] was NaN is handled correctly by the naive
      // ternary operator above.
      c[i] = a[i];
    }
  }
  return c;
}

template <
    class T,
    typename std::enable_if_t<torch::headeronly::is_complex<T>::value, int> = 0>
C10_HIDDEN Vectorized<T> inline maximum(
    const Vectorized<T>& a,
    const Vectorized<T>& b) {
  Vectorized<T> c;
  for (int i = 0; i != Vectorized<T>::size(); i++) {
    c[i] = (std::abs(a[i]) > std::abs(b[i])) ? a[i] : b[i];
    if (torch::headeronly::_isnan(a[i])) {
      // If either input is NaN, propagate a NaN.
      // NOTE: The case where b[i] was NaN is handled correctly by the naive
      // ternary operator above.
      c[i] = a[i];
    }
  }
  return c;
}

VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_FUNC(maximum)

// Implements the IEEE 754 201X `minimum` operation, which propagates NaN if
// either input is a NaN.
template <
    class T,
    typename std::enable_if_t<!torch::headeronly::is_complex<T>::value, int> =
        0>
C10_HIDDEN Vectorized<T> inline minimum(
    const Vectorized<T>& a,
    const Vectorized<T>& b) {
  Vectorized<T> c;
  for (int i = 0; i != Vectorized<T>::size(); i++) {
    c[i] = (a[i] < b[i]) ? a[i] : b[i];
    if (torch::headeronly::_isnan(a[i])) {
      // If either input is NaN, propagate a NaN.
      // NOTE: The case where b[i] was NaN is handled correctly by the naive
      // ternary operator above.
      c[i] = a[i];
    }
  }
  return c;
}

template <
    class T,
    typename std::enable_if_t<torch::headeronly::is_complex<T>::value, int> = 0>
C10_HIDDEN Vectorized<T> inline minimum(
    const Vectorized<T>& a,
    const Vectorized<T>& b) {
  Vectorized<T> c;
  for (int i = 0; i != Vectorized<T>::size(); i++) {
    c[i] = (std::abs(a[i]) < std::abs(b[i])) ? a[i] : b[i];
    if (torch::headeronly::_isnan(a[i])) {
      // If either input is NaN, propagate a NaN.
      // NOTE: The case where b[i] was NaN is handled correctly by the naive
      // ternary operator above.
      c[i] = a[i];
    }
  }
  return c;
}

VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_FUNC(minimum)

template <
    class T,
    typename std::enable_if_t<!torch::headeronly::is_complex<T>::value, int> =
        0>
C10_HIDDEN Vectorized<T> inline clamp(
    const Vectorized<T>& a,
    const Vectorized<T>& min_vec,
    const Vectorized<T>& max_vec) {
  Vectorized<T> c;
  for (int i = 0; i != Vectorized<T>::size(); i++) {
    c[i] = std::min(std::max(a[i], min_vec[i]), max_vec[i]);
  }
  return c;
}

#define VECTORIZED_SUPPORT_SCALARS_FOR_TERNARY_FUNC(name)                  \
  template <class T>                                                       \
  C10_HIDDEN inline Vectorized<T> name(                                    \
      const Vectorized<T>& a, const Vectorized<T>& b, T c) {               \
    return name(a, b, Vectorized<T>(c));                                   \
  }                                                                        \
                                                                           \
  template <class T>                                                       \
  C10_HIDDEN inline Vectorized<T> name(                                    \
      const Vectorized<T>& a, T b, const Vectorized<T>& c) {               \
    return name(a, Vectorized<T>(b), c);                                   \
  }                                                                        \
                                                                           \
  template <class T>                                                       \
  C10_HIDDEN inline Vectorized<T> name(const Vectorized<T>& a, T b, T c) { \
    return name(a, Vectorized<T>(b), Vectorized<T>(c));                    \
  }                                                                        \
                                                                           \
  template <class T>                                                       \
  C10_HIDDEN inline Vectorized<T> name(                                    \
      T a, const Vectorized<T>& b, const Vectorized<T>& c) {               \
    return name(Vectorized<T>(a), b, c);                                   \
  }                                                                        \
                                                                           \
  template <class T>                                                       \
  C10_HIDDEN inline Vectorized<T> name(T a, const Vectorized<T>& b, T c) { \
    return name(Vectorized<T>(a), b, Vectorized<T>(c));                    \
  }                                                                        \
                                                                           \
  template <class T>                                                       \
  C10_HIDDEN inline Vectorized<T> name(T a, T b, const Vectorized<T>& c) { \
    return name(Vectorized<T>(a), Vectorized<T>(b), c);                    \
  }

VECTORIZED_SUPPORT_SCALARS_FOR_TERNARY_FUNC(clamp)

template <
    class T,
    typename std::enable_if_t<!torch::headeronly::is_complex<T>::value, int> =
        0>
C10_HIDDEN Vectorized<T> inline clamp_max(
    const Vectorized<T>& a,
    const Vectorized<T>& max_vec) {
  Vectorized<T> c;
  for (int i = 0; i != Vectorized<T>::size(); i++) {
    c[i] = a[i] > max_vec[i] ? max_vec[i] : a[i];
  }
  return c;
}

VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_FUNC(clamp_max)

template <
    class T,
    typename std::enable_if_t<!torch::headeronly::is_complex<T>::value, int> =
        0>
C10_HIDDEN Vectorized<T> inline clamp_min(
    const Vectorized<T>& a,
    const Vectorized<T>& min_vec) {
  Vectorized<T> c;
  for (int i = 0; i != Vectorized<T>::size(); i++) {
    c[i] = a[i] < min_vec[i] ? min_vec[i] : a[i];
  }
  return c;
}

VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_FUNC(clamp_min)

struct Vectorizedi;

#if defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512)
template <class T, typename Op>
static inline Vectorized<T> bitwise_binary_op(
    const Vectorized<T>& a,
    const Vectorized<T>& b,
    Op op) {
  int_vector buffer;
#if defined(CPU_CAPABILITY_AVX2)
  int_vector a_buffer =
      _mm256_load_si256(reinterpret_cast<const int_vector*>((const T*)a));
  int_vector b_buffer =
      _mm256_load_si256(reinterpret_cast<const int_vector*>((const T*)b));
#elif defined(CPU_CAPABILITY_AVX512)
  int_vector a_buffer =
      _mm512_load_si512(reinterpret_cast<const int_vector*>((const T*)a));
  int_vector b_buffer =
      _mm512_load_si512(reinterpret_cast<const int_vector*>((const T*)b));
#endif
  buffer = op(a_buffer, b_buffer);
  __at_align__ std::array<T, Vectorized<T>::size()> results{};

#if defined(CPU_CAPABILITY_AVX2)
  _mm256_store_si256(reinterpret_cast<int_vector*>(results.data()), buffer);
#elif defined(CPU_CAPABILITY_AVX512)
  _mm512_store_si512(reinterpret_cast<int_vector*>(results.data()), buffer);
#endif
  return Vectorized<T>::loadu(results.data());
}

template <
    class T,
    typename std::
        enable_if_t<!std::is_base_of_v<Vectorizedi, Vectorized<T>>, int> = 0>
C10_HIDDEN inline Vectorized<T> operator&(
    const Vectorized<T>& a,
    const Vectorized<T>& b) {
  // We enclose _mm512_and_si512 or _mm256_and_si256 with lambda because it is
  // always_inline
#if defined(CPU_CAPABILITY_AVX2)
  return bitwise_binary_op(
      a, b, [](int_vector a, int_vector b) { return _mm256_and_si256(a, b); });
#elif defined(CPU_CAPABILITY_AVX512)
  return bitwise_binary_op(
      a, b, [](int_vector a, int_vector b) { return _mm512_and_si512(a, b); });
#endif
}
template <
    class T,
    typename std::
        enable_if_t<!std::is_base_of_v<Vectorizedi, Vectorized<T>>, int> = 0>
C10_HIDDEN inline Vectorized<T> operator|(
    const Vectorized<T>& a,
    const Vectorized<T>& b) {
  // We enclose _mm512_or_si512 or _mm256_or_si256 with lambda because it is
  // always_inline
#if defined(CPU_CAPABILITY_AVX2)
  return bitwise_binary_op(
      a, b, [](int_vector a, int_vector b) { return _mm256_or_si256(a, b); });
#elif defined(CPU_CAPABILITY_AVX512)
  return bitwise_binary_op(
      a, b, [](int_vector a, int_vector b) { return _mm512_or_si512(a, b); });
#endif
}
template <
    class T,
    typename std::
        enable_if_t<!std::is_base_of_v<Vectorizedi, Vectorized<T>>, int> = 0>
C10_HIDDEN inline Vectorized<T> operator^(
    const Vectorized<T>& a,
    const Vectorized<T>& b) {
  // We enclose _mm512_xor_si512 or _mm256_xor_si256 with lambda because it is
  // always_inline
#if defined(CPU_CAPABILITY_AVX2)
  return bitwise_binary_op(
      a, b, [](int_vector a, int_vector b) { return _mm256_xor_si256(a, b); });
#elif defined(CPU_CAPABILITY_AVX512)
  return bitwise_binary_op(
      a, b, [](int_vector a, int_vector b) { return _mm512_xor_si512(a, b); });
#endif
}

#else

template <typename T>
C10_HIDDEN auto load(char const* data) -> T {
  T ret;
  std::memcpy(&ret, data, sizeof(ret));
  return ret;
}

template <class T, typename Op>
static inline Vectorized<T> bitwise_binary_op(
    const Vectorized<T>& a,
    const Vectorized<T>& b,
    Op op) {
  static constexpr uint32_t element_no = VECTOR_WIDTH / sizeof(intmax_t);
  __at_align__ std::array<intmax_t, element_no> buffer{};
  static_assert(
      VECTOR_WIDTH % sizeof(intmax_t) == 0,
      "VECTOR_WIDTH not a multiple of sizeof(intmax_t)");
  static_assert(
      sizeof(buffer) == sizeof(Vectorized<T>),
      "sizeof(buffer) must match sizeof(Vectorized<T>)");
  // We should be using memcpy in order to respect the strict aliasing rule
  // see: https://github.com/pytorch/pytorch/issues/66119
  // Using char* is defined in the C11 standard 6.5 Expression paragraph 7
  // (http://www.open-std.org/jtc1/sc22/wg14/www/docs/n1570.pdf)
  const auto* a_data = a.as_bytes();
  const auto* b_data = b.as_bytes();
  // load each intmax_t chunk and process; increase pointers by sizeof(intmax_t)
  for (auto& out : buffer) {
    out = op(load<intmax_t>(a_data), load<intmax_t>(b_data));
    a_data += sizeof(intmax_t);
    b_data += sizeof(intmax_t);
  }
  assert(a_data == a.as_bytes() + sizeof(a));
  assert(b_data == b.as_bytes() + sizeof(b));
  return Vectorized<T>::loadu(buffer.data());
}

template <
    class T,
    typename std::
        enable_if_t<!std::is_base_of_v<Vectorizedi, Vectorized<T>>, int> = 0>
C10_HIDDEN inline Vectorized<T> operator&(
    const Vectorized<T>& a,
    const Vectorized<T>& b) {
  return bitwise_binary_op(a, b, std::bit_and<>());
}
template <
    class T,
    typename std::
        enable_if_t<!std::is_base_of_v<Vectorizedi, Vectorized<T>>, int> = 0>
C10_HIDDEN inline Vectorized<T> operator|(
    const Vectorized<T>& a,
    const Vectorized<T>& b) {
  return bitwise_binary_op(a, b, std::bit_or<>());
}
template <
    class T,
    typename std::
        enable_if_t<!std::is_base_of_v<Vectorizedi, Vectorized<T>>, int> = 0>
C10_HIDDEN inline Vectorized<T> operator^(
    const Vectorized<T>& a,
    const Vectorized<T>& b) {
  return bitwise_binary_op(a, b, std::bit_xor<>());
}

#endif // defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512)
#undef int_vector

VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_OP(&)
VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_OP(|)
VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_OP(^)

template <
    class T,
    typename std::
        enable_if_t<!std::is_base_of_v<Vectorizedi, Vectorized<T>>, int> = 0>
C10_HIDDEN inline Vectorized<T> operator~(const Vectorized<T>& a) {
  using int_t = int_same_size_t<T>;
  // All bits are 1.
  Vectorized<T> ones(torch::headeronly::bit_cast<T>((int_t)(~(int_t)0)));
  return a ^ ones;
}

template <class T>
C10_HIDDEN Vectorized<T> inline operator<<(
    const Vectorized<T>& a,
    const Vectorized<T>& b) {
  constexpr T max_shift = sizeof(T) * CHAR_BIT;
  Vectorized<T> c;
  for (int i = 0; i != Vectorized<T>::size(); i++) {
    T shift = b[i];
    if ((static_cast<std::make_signed_t<T>>(shift) < 0) ||
        (shift >= max_shift)) {
      c[i] = 0;
    } else {
      c[i] = static_cast<std::make_unsigned_t<T>>(a[i]) << shift;
    }
  }
  return c;
}

template <class T>
C10_HIDDEN Vectorized<T> inline operator>>(
    const Vectorized<T>& a,
    const Vectorized<T>& b) {
  // right shift value to retain sign bit for signed and no bits for unsigned
  constexpr T max_shift = sizeof(T) * CHAR_BIT - std::is_signed_v<T>;
  Vectorized<T> c;
  for (int i = 0; i != Vectorized<T>::size(); i++) {
    T shift = b[i];
    if ((static_cast<std::make_signed_t<T>>(shift) < 0) ||
        (shift >= max_shift)) {
      c[i] = a[i] >> max_shift;
    } else {
      c[i] = a[i] >> shift;
    }
  }
  return c;
}

template <typename T>
C10_HIDDEN inline Vectorized<T>& operator+=(
    Vectorized<T>& a,
    const Vectorized<T>& b) {
  a = a + b;
  return a;
}
template <typename T>
C10_HIDDEN inline Vectorized<T>& operator-=(
    Vectorized<T>& a,
    const Vectorized<T>& b) {
  a = a - b;
  return a;
}
template <typename T>
C10_HIDDEN inline Vectorized<T>& operator/=(
    Vectorized<T>& a,
    const Vectorized<T>& b) {
  a = a / b;
  return a;
}
template <typename T>
C10_HIDDEN inline Vectorized<T>& operator%=(
    Vectorized<T>& a,
    const Vectorized<T>& b) {
  a = a % b;
  return a;
}
template <typename T>
C10_HIDDEN inline Vectorized<T>& operator*=(
    Vectorized<T>& a,
    const Vectorized<T>& b) {
  a = a * b;
  return a;
}

template <typename T>
C10_HIDDEN inline Vectorized<T>& operator<<=(
    Vectorized<T>& a,
    const Vectorized<T>& b) {
  a = a << b;
  return a;
}

template <typename T>
C10_HIDDEN inline Vectorized<T>& operator>>=(
    Vectorized<T>& a,
    const Vectorized<T>& b) {
  a = a >> b;
  return a;
}

template <typename T>
C10_HIDDEN inline Vectorized<T> fmadd(
    const Vectorized<T>& a,
    const Vectorized<T>& b,
    const Vectorized<T>& c) {
  if constexpr (is_reduced_floating_point_v<T>) {
    // Compute in float with a fused multiply-add, like the specializations,
    // rather than round the product to T before adding.
    __at_align__ T va[Vectorized<T>::size()];
    __at_align__ T vb[Vectorized<T>::size()];
    __at_align__ T vc[Vectorized<T>::size()];
    a.store(va);
    b.store(vb);
    c.store(vc);
    for (int i = 0; i != Vectorized<T>::size(); i++) {
      va[i] = static_cast<T>(std::fma(
          static_cast<float>(va[i]),
          static_cast<float>(vb[i]),
          static_cast<float>(vc[i])));
    }
    return Vectorized<T>::loadu(va);
  } else {
    return a * b + c;
  }
}

VECTORIZED_SUPPORT_SCALARS_FOR_TERNARY_FUNC(fmadd)

// For reduced floating-point types, the other fused operations call fmadd with
// (exactly) negated operands, so that they share its specializations.

template <typename T>
C10_HIDDEN inline Vectorized<T> fnmadd(
    const Vectorized<T>& a,
    const Vectorized<T>& b,
    const Vectorized<T>& c) {
  if constexpr (is_reduced_floating_point_v<T>) {
    return fmadd(a.neg(), b, c);
  } else {
    return -(a * b) + c;
  }
}

VECTORIZED_SUPPORT_SCALARS_FOR_TERNARY_FUNC(fnmadd)

template <typename T>
C10_HIDDEN inline Vectorized<T> fmsub(
    const Vectorized<T>& a,
    const Vectorized<T>& b,
    const Vectorized<T>& c) {
  if constexpr (is_reduced_floating_point_v<T>) {
    return fmadd(a, b, c.neg());
  } else {
    return a * b - c;
  }
}

VECTORIZED_SUPPORT_SCALARS_FOR_TERNARY_FUNC(fmsub)

template <typename T>
C10_HIDDEN inline Vectorized<T> fnmsub(
    const Vectorized<T>& a,
    const Vectorized<T>& b,
    const Vectorized<T>& c) {
  if constexpr (is_reduced_floating_point_v<T>) {
    return fmadd(a.neg(), b, c.neg());
  } else {
    return -(a * b) - c;
  }
}

VECTORIZED_SUPPORT_SCALARS_FOR_TERNARY_FUNC(fnmsub)

template <typename T>
C10_HIDDEN Vectorized<T> inline operator&&(
    const Vectorized<T>& a,
    const Vectorized<T>& b) {
  Vectorized<T> ret;
  for (int i = 0; i != Vectorized<T>::size(); i++) {
    ret[i] = a[i] && b[i];
  }
  return ret;
}

VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_OP(&&)

template <int64_t scale = 1, typename T = void>
C10_HIDDEN std::enable_if_t<
    scale == 1 || scale == 2 || scale == 4 || scale == 8,
    Vectorized<
        T>> inline gather(T const* base_addr, const Vectorized<int_same_size_t<T>>& vindex) {
  static constexpr int size = Vectorized<T>::size();
  std::array<int_same_size_t<T>, size> index_arr{};
  vindex.store(index_arr.data());
  std::array<T, size> buffer{};
  for (const auto i : torch::headeronly::irange(size)) {
    buffer[i] = base_addr[index_arr[i] * scale / sizeof(T)];
  }
  return Vectorized<T>::loadu(buffer.data());
}

template <int64_t scale = 1, typename T = void>
C10_HIDDEN std::
    enable_if_t<scale == 1 || scale == 2 || scale == 4 || scale == 8, Vectorized<T>> inline mask_gather(
        const Vectorized<T>& src,
        T const* base_addr,
        const Vectorized<int_same_size_t<T>>& vindex,
        const Vectorized<T>& mask) {
  static constexpr int size = Vectorized<T>::size();
  std::array<T, size> src_arr{};
  // use int type so we can logical and
  std::array<int_same_size_t<T>, size> mask_arr{};
  std::array<int_same_size_t<T>, size> index_arr{};
  src.store(src_arr.data());
  mask.store(mask_arr.data());
  vindex.store(index_arr.data());
  std::array<T, size> buffer{};
  for (const auto i : torch::headeronly::irange(size)) {
    if (mask_arr[i] < 0) { // check the sign bit
      buffer[i] = base_addr[index_arr[i] * scale / sizeof(T)];
    } else {
      buffer[i] = src_arr[i];
    }
  }
  return Vectorized<T>::loadu(buffer.data());
}

// Cast a given vector to another type without changing the bits representation.
// So a Vectorized<double> of 512 bits containing all ones can be cast to a
// Vectorized<int64_t> of 512 bits containing all ones (i.e., eight negative
// 1s). A Vec<double> of 256 bits containing all ones can be cast to a
// Vec<int64_t> of 256 bits containing all ones (i.e., four negative 1s).
// There is a struct here because we don't have static_if and I can't
// partially specialize a templated function.
template <typename dst_t, typename src_t>
struct CastImpl {
  C10_HIDDEN static inline Vectorized<dst_t> apply(
      const Vectorized<src_t>& src) {
    std::array<src_t, Vectorized<src_t>::size()> src_arr{};
    src.store(src_arr.data());
    return Vectorized<dst_t>::loadu(src_arr.data());
  }
};

template <typename scalar_t>
struct CastImpl<scalar_t, scalar_t> {
  C10_HIDDEN static inline Vectorized<scalar_t> apply(
      const Vectorized<scalar_t>& src) {
    return src;
  }
};

template <typename dst_t, typename src_t>
C10_HIDDEN inline Vectorized<dst_t> cast(const Vectorized<src_t>& src) {
  return CastImpl<dst_t, src_t>::apply(src);
}

template <typename T, typename IntType = int_same_size_t<T>>
C10_HIDDEN inline Vectorized<IntType> convert_to_int_of_same_size(
    const Vectorized<T>& src) {
  static_assert(sizeof(T) == sizeof(IntType));
  static constexpr int size = Vectorized<T>::size();

  std::array<T, size> src_arr{};
  src.store(static_cast<void*>(src_arr.data()));
  std::array<IntType, size> buffer{};
  std::transform(
      src_arr.cbegin(), src_arr.cend(), buffer.begin(), [](const T& x) {
        return static_cast<IntType>(x);
      });
  return Vectorized<IntType>::loadu(static_cast<const void*>(buffer.data()));
}

template <typename T, typename IntType = int_same_size_t<T>>
C10_HIDDEN inline Vectorized<T> convert_to_fp_of_same_size(
    const Vectorized<IntType>& src) {
  static_assert(sizeof(T) == sizeof(IntType));
  static constexpr int size = Vectorized<T>::size();

  std::array<IntType, size> src_arr{};
  src.store(static_cast<void*>(src_arr.data()));
  std::array<T, size> buffer{};
  std::transform(
      src_arr.cbegin(), src_arr.cend(), buffer.begin(), [](const IntType& x) {
        return static_cast<T>(x);
      });
  return Vectorized<T>::loadu(static_cast<const void*>(buffer.data()));
}

// clang-format off
// Example inputs for AVX512:
// a   Vectorized<float>   = {a0, b0, a1, b1, a2, b2, a3, b3, a4, b4, a5, b5, a6, b6, a7, b7}
// b   Vectorized<float>   = {a8, b8, a9, b9, a10, b10, a11, b11, a12, b12, a13, b13, a14, b14, a15, b15}
// returns:
//           Vectorized<float>   = {a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15}
//           Vectorized<float>   = {b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15}
// Example inputs for AVX2: a           Vectorized<float>   = {a0, b0, a1, b1, a2, b2, a3, b3}
//               b                      Vectorized<float>   = {a4, b4, a5, b5, a6, b6, a7, b7}
//       returns:                       Vectorized<float>   = {a0, a1, a2, a3, a4, a5, a6, a7}
//                                      Vectorized<float>   = {b0, b1, b2, b3, b4, b5, b6, b7}
// clang-format on
template <typename T>
C10_HIDDEN inline std::enable_if_t<
    Vectorized<T>::size() % 2 == 0,
    std::pair<Vectorized<T>, Vectorized<T>>>
deinterleave2(const Vectorized<T>& a, const Vectorized<T>& b) {
  static constexpr int size = Vectorized<T>::size();
  static constexpr int half_size = size / 2;
  std::array<T, size> a_arr{};
  std::array<T, size> b_arr{};
  std::array<T, size> buffer1{};
  std::array<T, size> buffer2{};
  a.store(a_arr.data());
  b.store(b_arr.data());
  for (const auto i : torch::headeronly::irange(half_size)) {
    buffer1[i] = a_arr[i * 2];
    buffer1[half_size + i] = b_arr[i * 2];
    buffer2[i] = a_arr[i * 2 + 1];
    buffer2[half_size + i] = b_arr[i * 2 + 1];
  }
  return std::make_pair(
      Vectorized<T>::loadu(buffer1.data()),
      Vectorized<T>::loadu(buffer2.data()));
}

VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_FUNC(deinterleave2)

// clang-format off
// inverse operation of deinterleave2
// Example inputs for AVX512:
//  a       Vectorized<float>   = {a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15}
//  b       Vectorized<float>   = {b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15}
// returns, for AVX512:
//          Vectorized<float>   = {a0, b0, a1, b1, a2, b2, a3, b3, a4, b4, a5, b5, a6, b6, a7, b7}
//          Vectorized<float>   = {a8, b8, a9, b9, a10, b10, a11, b11, a12, b12, a13, b13, a14, b14, a15, b15}
// Example inputs for AVX2 : a           Vectorized<float>   = {a0, a1, a2, a3, a4, a5, a6, a7}
//                   b                   Vectorized<float>   = {b0, b1, b2, b3, b4, b5, b6, b7}
//       returns:            Vectorized<float>   = {a0, b0, a1, b1, a2, b2, a3, b3}
//                           Vectorized<float>   = {a4, b4, a5, b5, a6, b6, a7, b7}
// clang-format on
template <typename T>
C10_HIDDEN inline std::enable_if_t<
    Vectorized<T>::size() % 2 == 0,
    std::pair<Vectorized<T>, Vectorized<T>>>
interleave2(const Vectorized<T>& a, const Vectorized<T>& b) {
  static constexpr int size = Vectorized<T>::size();
  static constexpr int half_size = size / 2;
  std::array<T, size> a_arr{};
  std::array<T, size> b_arr{};
  std::array<T, size> buffer1{};
  std::array<T, size> buffer2{};
  a.store(a_arr.data());
  b.store(b_arr.data());
  for (const auto i : torch::headeronly::irange(half_size)) {
    buffer1[i * 2] = a_arr[i];
    buffer1[i * 2 + 1] = b_arr[i];
    buffer2[i * 2] = a_arr[half_size + i];
    buffer2[i * 2 + 1] = b_arr[half_size + i];
  }
  return std::make_pair(
      Vectorized<T>::loadu(buffer1.data()),
      Vectorized<T>::loadu(buffer2.data()));
}

VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_FUNC(interleave2)

#undef VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_FUNC
#undef VECTORIZED_SUPPORT_SCALARS_FOR_BINARY_OP
#undef VECTORIZED_SUPPORT_SCALARS_FOR_TERNARY_FUNC

template <typename src_T, typename dst_T>
C10_HIDDEN inline void convert(const src_T* src, dst_T* dst, int64_t n) {
#ifndef _MSC_VER
#pragma unroll
#endif
  for ([[maybe_unused]] const auto i : torch::headeronly::irange(n)) {
    *dst = torch::headeronly::convert<dst_T>(torch::headeronly::load(src));
    src++;
    dst++;
  }
}

template <typename T>
C10_HIDDEN inline Vectorized<T> flip(const Vectorized<T>& data) {
  static constexpr int size = Vectorized<T>::size();
  std::array<T, size> output{};
  std::array<T, size> buffer{};
  data.store(buffer.data());
  for (const auto i : torch::headeronly::irange(size)) {
    output[i] = buffer[size - i - 1];
  }
  return Vectorized<T>::loadu(output.data());
}

// Transpose the `src` buffer of type `T` and size (M,N) into the `dst` buffer.
// `ld_src` is the leading dimension of `src` and `ld_dst` is the leading
// dimension of `dst`.
template <typename T>
C10_HIDDEN inline void transpose_mxn(
    const T* src,
    int64_t ld_src,
    T* dst,
    int64_t ld_dst,
    int M,
    int N) {
  for (const auto i : torch::headeronly::irange(M)) {
    for (const auto j : torch::headeronly::irange(N)) {
      dst[j * ld_dst + i] = src[i * ld_src + j];
    }
  }
}

template <typename T, int M, int N>
C10_HIDDEN inline void transpose_mxn(
    const T* src,
    int64_t ld_src,
    T* dst,
    int64_t ld_dst) {
  transpose_mxn<T>(src, ld_src, dst, ld_dst, M, N);
}

C10_HIDDEN inline std::ostream& operator<<(
    std::ostream& stream,
    const torch::headeronly::qint32& val) {
  stream << val.val_;
  return stream;
}
C10_HIDDEN inline std::ostream& operator<<(
    std::ostream& stream,
    const torch::headeronly::qint8& val) {
  stream << static_cast<int>(val.val_);
  return stream;
}
C10_HIDDEN inline std::ostream& operator<<(
    std::ostream& stream,
    const torch::headeronly::quint8& val) {
  stream << static_cast<unsigned int>(val.val_);
  return stream;
}

template <typename T>
C10_HIDDEN std::ostream& operator<<(
    std::ostream& stream,
    const Vectorized<T>& vec) {
  std::array<T, Vectorized<T>::size()> buf{};
  vec.store(buf.data());
  stream << "vec[";
  for (int i = 0; i != Vectorized<T>::size(); i++) {
    if (i != 0) {
      stream << ", ";
    }
    stream << buf[i];
  }
  stream << ']';
  return stream;
}

} // namespace at::vec::inline CPU_CAPABILITY

HIDDEN_NAMESPACE_BEGIN(torch, headeronly, vec)
using at::vec::cast;
using at::vec::CastImpl;
using at::vec::clamp;
using at::vec::clamp_max;
using at::vec::clamp_min;
using at::vec::convert;
using at::vec::convert_to_fp_of_same_size;
using at::vec::convert_to_int_of_same_size;
using at::vec::deinterleave2;
using at::vec::flip;
using at::vec::fmadd;
using at::vec::fmsub;
using at::vec::fnmadd;
using at::vec::fnmsub;
using at::vec::gather;
using at::vec::int_of_size;
using at::vec::int_same_size_t;
using at::vec::interleave2;
using at::vec::is_8bit_integer;
using at::vec::is_8bit_integer_v;
using at::vec::is_floating_point;
using at::vec::is_floating_point_v;
using at::vec::is_integer_v;
using at::vec::is_reduced_floating_point;
using at::vec::is_reduced_floating_point_v;
using at::vec::is_vec_specialized_for;
using at::vec::is_vec_specialized_for_v;
using at::vec::mask_gather;
using at::vec::maximum;
using at::vec::minimum;
using at::vec::transpose_mxn;
using at::vec::VecBool;
using at::vec::VecBoolType;
using at::vec::Vectorized;
using at::vec::operator+;
using at::vec::operator-;
using at::vec::operator*;
using at::vec::operator/;
using at::vec::operator%;
using at::vec::operator||;
using at::vec::operator&&;
using at::vec::operator&;
using at::vec::operator|;
using at::vec::operator^;
using at::vec::operator~;
using at::vec::operator<<;
using at::vec::operator>>;
using at::vec::operator+=;
using at::vec::operator-=;
using at::vec::operator*=;
using at::vec::operator/=;
using at::vec::operator%=;
using at::vec::operator<<=;
using at::vec::operator>>=;
HIDDEN_NAMESPACE_END(torch, headeronly, vec)
