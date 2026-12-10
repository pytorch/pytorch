#include <c10/util/ulp_difference.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>

namespace {

using c10::ulp_difference;

constexpr auto kMaxDistance = std::numeric_limits<int64_t>::max();

template <typename T>
class UlpDifferenceTest : public ::testing::Test {};

using FloatTypes = ::testing::Types<float, double, c10::Half, c10::BFloat16>;
TYPED_TEST_SUITE(UlpDifferenceTest, FloatTypes);

TYPED_TEST(UlpDifferenceTest, EqualValuesAreZeroApart) {
  using T = TypeParam;
  EXPECT_EQ(ulp_difference(T(1.5f), T(1.5f)), 0);
  EXPECT_EQ(ulp_difference(T(0.0f), T(-0.0f)), 0);
}

TYPED_TEST(UlpDifferenceTest, CountsEveryValueInABinade) {
  using T = TypeParam;
  // [1, 2) holds 2^(digits - 1) values, all one ULP apart.
  const auto values_per_binade = int64_t{1}
      << (std::numeric_limits<T>::digits - 1);
  EXPECT_EQ(ulp_difference(T(1.0f), T(2.0f)), values_per_binade);
  EXPECT_EQ(ulp_difference(T(2.0f), T(1.0f)), values_per_binade);
  EXPECT_EQ(ulp_difference(T(-1.0f), T(-2.0f)), values_per_binade);
}

TYPED_TEST(UlpDifferenceTest, CrossesZero) {
  using T = TypeParam;
  const auto tiny = std::numeric_limits<T>::denorm_min();
  EXPECT_EQ(ulp_difference(T(0.0f), tiny), 1);
  EXPECT_EQ(ulp_difference(T(-tiny), tiny), 2);
}

TYPED_TEST(UlpDifferenceTest, InfinityIsOneUlpPastMax) {
  using T = TypeParam;
  using limits = std::numeric_limits<T>;
  EXPECT_EQ(ulp_difference(limits::max(), limits::infinity()), 1);
  EXPECT_EQ(ulp_difference(limits::lowest(), T(-limits::infinity())), 1);
}

TYPED_TEST(UlpDifferenceTest, NanIsInfinitelyFar) {
  using T = TypeParam;
  const auto nan = std::numeric_limits<T>::quiet_NaN();
  EXPECT_EQ(ulp_difference(nan, T(1.0f)), kMaxDistance);
  EXPECT_EQ(ulp_difference(T(1.0f), nan), kMaxDistance);
  EXPECT_EQ(ulp_difference(nan, nan), kMaxDistance);
}

TEST(UlpDifference, SaturatesAtInt64Max) {
  constexpr auto inf = std::numeric_limits<double>::infinity();
  // Positive doubles from +0 to +inf take 0x7FF0000000000000 steps, so the
  // full range is about 2^64 ULPs wide.
  EXPECT_EQ(ulp_difference(0.0, inf), 0x7FF0000000000000);
  EXPECT_EQ(ulp_difference(-inf, inf), kMaxDistance);
}

} // namespace
