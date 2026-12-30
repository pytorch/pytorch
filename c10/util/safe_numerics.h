#pragma once
#include <c10/macros/Macros.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

// GCC has __builtin_mul_overflow from before it supported __has_builtin
#ifdef _MSC_VER
#define C10_HAS_BUILTIN_OVERFLOW() (0)
#include <c10/util/llvmMathExtras.h>
#include <intrin.h>
#else
#define C10_HAS_BUILTIN_OVERFLOW() (1)
#endif

namespace c10 {

template <typename T, typename std::enable_if_t<std::is_integral_v<T>, int> = 0>
C10_ALWAYS_INLINE bool add_overflows(T a, T b, T* out) {
#if C10_HAS_BUILTIN_OVERFLOW()
  return __builtin_add_overflow(a, b, out);
#else
  if constexpr (std::is_signed_v<T>) {
    // For signed types, detect overflow by checking sign changes
    volatile T tmp = a + b;
    *out = tmp;

    // If both operands have the same sign, check if result changed sign
    // unexpectedly.
    if ((a > 0) == (b > 0)) {
      if ((a > 0) && (tmp <= 0)) {
        return true; // Positive overflow
      }
      if ((a < 0) && (tmp >= 0)) {
        return true; // Negative overflow
      }
    }
    return false;
  } else {
    // For unsigned types, overflow causes wrap-around
    volatile T tmp = a + b;
    *out = tmp;
    return (tmp < a || tmp < b);
  }
#endif
}

C10_ALWAYS_INLINE bool add_overflows(uint64_t a, uint64_t b, uint64_t* out) {
  return add_overflows<uint64_t>(a, b, out);
}

template <typename T, typename std::enable_if_t<std::is_integral_v<T>, int> = 0>
C10_ALWAYS_INLINE bool mul_overflows(T a, T b, T* out) {
#if C10_HAS_BUILTIN_OVERFLOW()
  return __builtin_mul_overflow(a, b, out);
#else
  if constexpr (std::is_signed_v<T>) {
    // For signed types, use the division-based check
    volatile T tmp = a * b;
    *out = tmp;
    if (a == 0 || b == 0) {
      return false;
    }
    return !(a == tmp / b);
  } else {
    // For unsigned types, use leading zeros approach
    // This test isn't exact, but avoids doing integer division
    *out = a * b;
    constexpr size_t bits = sizeof(T) * 8;
    return (c10::llvm::countLeadingZeros(a) + c10::llvm::countLeadingZeros(b)) <
        bits;
  }
#endif
}

C10_ALWAYS_INLINE bool mul_overflows(uint64_t a, uint64_t b, uint64_t* out) {
  return mul_overflows<uint64_t>(a, b, out);
}

template <typename It>
bool safe_multiplies_u64(It first, It last, uint64_t* out) {
  uint64_t prod = 1;
  bool overflow = false;
  for (; first != last; ++first) {
#if C10_HAS_BUILTIN_OVERFLOW()
    overflow |= c10::mul_overflows(prod, *first, &prod);
#else
    const auto x = static_cast<uint64_t>(*first);
    if (x == 0) {
      *out = 0;
      return false;
    }
#if defined(_M_X64) || defined(_M_ARM64)
    overflow |= __umulh(prod, x) != 0;
#else
    overflow |= prod > UINT64_MAX / x;
#endif
    prod *= x;
#endif
  }
  *out = prod;
  return overflow;
}

template <typename Container>
bool safe_multiplies_u64(const Container& c, uint64_t* out) {
  return safe_multiplies_u64(c.begin(), c.end(), out);
}

} // namespace c10
