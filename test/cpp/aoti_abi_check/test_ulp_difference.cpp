#include <gtest/gtest.h>

#include <torch/headeronly/util/BFloat16.h>
#include <torch/headeronly/util/Float8_e4m3fn.h>
#include <torch/headeronly/util/Float8_e4m3fnuz.h>
#include <torch/headeronly/util/Float8_e5m2.h>
#include <torch/headeronly/util/Float8_e5m2fnuz.h>
#include <torch/headeronly/util/Float8_e5m3fnu.h>
#include <torch/headeronly/util/Float8_e8m0fnu.h>
#include <torch/headeronly/util/Half.h>
#include <torch/headeronly/util/ulp_difference.h>

#include <cstdint>
#include <limits>

namespace {

using torch::headeronly::Float8_e4m3fnuz;
using torch::headeronly::Float8_e8m0fnu;
using torch::headeronly::ulp_difference;

constexpr auto kMaxDistance = std::numeric_limits<int64_t>::max();

template <typename T>
class TestUlpDifference : public ::testing::Test {};

using FloatTypes = ::testing::Types<
    float,
    double,
    torch::headeronly::Half,
    torch::headeronly::BFloat16,
    torch::headeronly::Float8_e4m3fn,
    Float8_e4m3fnuz,
    torch::headeronly::Float8_e5m2,
    torch::headeronly::Float8_e5m2fnuz,
    torch::headeronly::Float8_e5m3fnu,
    Float8_e8m0fnu>;
TYPED_TEST_SUITE(TestUlpDifference, FloatTypes);

TYPED_TEST(TestUlpDifference, EqualValuesAreZeroApart) {
  using T = TypeParam;
  EXPECT_EQ(ulp_difference(T(2.0f), T(2.0f)), 0);
}

TYPED_TEST(TestUlpDifference, CountsEveryValueInABinade) {
  using T = TypeParam;
  using limits = std::numeric_limits<T>;
  // [1, 2) holds 2^(digits - 1) values, all one ULP apart.
  const auto values_per_binade = int64_t{1} << (limits::digits - 1);
  EXPECT_EQ(ulp_difference(T(1.0f), T(2.0f)), values_per_binade);
  EXPECT_EQ(ulp_difference(T(2.0f), T(1.0f)), values_per_binade);
  if constexpr (limits::is_signed) {
    EXPECT_EQ(ulp_difference(T(-1.0f), T(-2.0f)), values_per_binade);
  }
}

TYPED_TEST(TestUlpDifference, CrossesZero) {
  using T = TypeParam;
  using limits = std::numeric_limits<T>;
  if constexpr (limits::is_signed) {
    const auto tiny = limits::denorm_min();
    EXPECT_EQ(ulp_difference(T(0.0f), T(-0.0f)), 0);
    EXPECT_EQ(ulp_difference(T(0.0f), tiny), 1);
    EXPECT_EQ(ulp_difference(T(-tiny), tiny), 2);
  }
}

TYPED_TEST(TestUlpDifference, InfinityIsOneUlpPastMax) {
  using T = TypeParam;
  using limits = std::numeric_limits<T>;
  if constexpr (limits::has_infinity) {
    EXPECT_EQ(ulp_difference(limits::max(), limits::infinity()), 1);
    EXPECT_EQ(ulp_difference(limits::lowest(), T(-limits::infinity())), 1);
  }
}

TYPED_TEST(TestUlpDifference, NanIsInfinitelyFar) {
  using T = TypeParam;
  const auto nan = std::numeric_limits<T>::quiet_NaN();
  EXPECT_EQ(ulp_difference(nan, T(1.0f)), kMaxDistance);
  EXPECT_EQ(ulp_difference(T(1.0f), nan), kMaxDistance);
  EXPECT_EQ(ulp_difference(nan, nan), kMaxDistance);
}

TEST(TestUlpDifferenceEncodings, FnuzNanIsNotNegativeZero) {
  // The fnuz formats store NaN in the encoding other formats use for -0.
  const auto nan = Float8_e4m3fnuz(0x80, Float8_e4m3fnuz::from_bits());
  EXPECT_EQ(ulp_difference(nan, Float8_e4m3fnuz(0.0f)), kMaxDistance);
}

TEST(TestUlpDifferenceEncodings, UnsignedFormatCountsPowersOfTwo) {
  // Float8_e8m0fnu holds only powers of two, so 1 and 8 are three ULPs apart.
  EXPECT_EQ(ulp_difference(Float8_e8m0fnu(1.0f), Float8_e8m0fnu(8.0f)), 3);
}

TEST(TestUlpDifferenceEncodings, SaturatesAtInt64Max) {
  constexpr auto inf = std::numeric_limits<double>::infinity();
  // Positive doubles from +0 to +inf take 0x7FF0000000000000 steps, so the
  // full range is about 2^64 ULPs wide.
  EXPECT_EQ(ulp_difference(0.0, inf), 0x7FF0000000000000);
  EXPECT_EQ(ulp_difference(-inf, inf), kMaxDistance);
}

} // namespace
