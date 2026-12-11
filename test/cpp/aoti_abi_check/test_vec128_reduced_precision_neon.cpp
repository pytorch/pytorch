#include <gtest/gtest.h>

#include <torch/headeronly/cpu/vec/vec128/vec128.h>

#include <array>
#include <cmath>
#include <limits>

#if defined(__aarch64__) && !defined(C10_MOBILE) && \
    !defined(CPU_CAPABILITY_SVE256) && !defined(AT_VEC_CUSTOM_MATH)
namespace torch::aot_inductor {

namespace headeronly_vec = torch::headeronly::vec;

template <typename Vec>
class TestVec128ReducedPrecisionNeon : public testing::Test {};

using NeonReducedTypes = testing::Types<
    headeronly_vec::Vectorized<torch::headeronly::Half>,
    headeronly_vec::Vectorized<torch::headeronly::BFloat16>>;
TYPED_TEST_SUITE(TestVec128ReducedPrecisionNeon, NeonReducedTypes);

TYPED_TEST(TestVec128ReducedPrecisionNeon, PartialLoadAndStore) {
  using Vec = TypeParam;
  using Scalar = typename Vec::value_type;
  const std::array<Scalar, 3> input{Scalar(1.0f), Scalar(-2.0f), Scalar(3.0f)};
  const Vec loaded = Vec::loadu(input.data(), input.size());
  std::array<Scalar, Vec::size()> output;
  loaded.store(output.data());
  for (size_t i = 0; i < output.size(); ++i) {
    EXPECT_FLOAT_EQ(
        static_cast<float>(output[i]),
        i < input.size() ? static_cast<float>(input[i]) : 0.0f);
  }

  output.fill(Scalar(9.0f));
  loaded.store(output.data(), input.size());
  for (size_t i = 0; i < output.size(); ++i) {
    EXPECT_FLOAT_EQ(
        static_cast<float>(output[i]),
        i < input.size() ? static_cast<float>(input[i]) : 9.0f);
  }
}

TYPED_TEST(TestVec128ReducedPrecisionNeon, FusedArithmeticAndFloatMath) {
  using Vec = TypeParam;
  using Scalar = typename Vec::value_type;
  const Vec two(Scalar(2.0f));
  const Vec one = Vec(Scalar(0.0f)).cos();
  const Vec result = headeronly_vec::fmadd(two, two, one);
  std::array<Scalar, Vec::size()> output;
  result.store(output.data());
  for (auto lane : output) {
    EXPECT_FLOAT_EQ(static_cast<float>(lane), 5.0f);
  }
  EXPECT_FLOAT_EQ(
      static_cast<float>(headeronly_vec::fnmadd(two, two, one)[0]), -3.0f);
  EXPECT_FLOAT_EQ(
      static_cast<float>(headeronly_vec::fmsub(two, two, one)[0]), 3.0f);
  EXPECT_FLOAT_EQ(
      static_cast<float>(headeronly_vec::fnmsub(two, two, one)[0]), -5.0f);
  EXPECT_FLOAT_EQ(static_cast<float>((two + one)[0]), 3.0f);
}

TYPED_TEST(TestVec128ReducedPrecisionNeon, MinMaxAndClamp) {
  using Vec = TypeParam;
  using Scalar = typename Vec::value_type;
  const Vec lo(Scalar(1.0f));
  const Vec mid(Scalar(2.0f));
  const Vec hi(Scalar(3.0f));
  EXPECT_FLOAT_EQ(
      static_cast<float>(headeronly_vec::maximum(lo, mid)[0]), 2.0f);
  EXPECT_FLOAT_EQ(
      static_cast<float>(headeronly_vec::minimum(mid, hi)[0]), 2.0f);
  EXPECT_FLOAT_EQ(
      static_cast<float>(headeronly_vec::clamp(lo, mid, hi)[0]), 2.0f);
  EXPECT_FLOAT_EQ(
      static_cast<float>(headeronly_vec::clamp_min(lo, mid)[0]), 2.0f);
  EXPECT_FLOAT_EQ(
      static_cast<float>(headeronly_vec::clamp_max(hi, mid)[0]), 2.0f);
}

TEST(TestVec128NeonConversions, HalfRoundTrip) {
  using FloatVec = headeronly_vec::Vectorized<float>;
  const auto packed =
      headeronly_vec::convert_float_half(FloatVec(-2.0f), FloatVec(3.0f));
  const auto [lo, hi] = headeronly_vec::convert_half_float(packed);
  std::array<float, FloatVec::size()> low;
  std::array<float, FloatVec::size()> high;
  lo.store(low.data());
  hi.store(high.data());
  for (int i = 0; i < FloatVec::size(); ++i) {
    EXPECT_FLOAT_EQ(low[i], -2.0f);
    EXPECT_FLOAT_EQ(high[i], 3.0f);
  }
}

TEST(TestVec128NeonConversions, BFloat16RoundingAndNaN) {
  using FloatVec = headeronly_vec::Vectorized<float>;
  const auto packed = headeronly_vec::convert_float_bfloat16(
      FloatVec(
          1.00390625f,
          1.01171875f,
          -2.0f,
          std::numeric_limits<float>::quiet_NaN()),
      FloatVec(3.0f));
  const auto [lo, hi] = headeronly_vec::convert_bfloat16_float(packed);
  std::array<float, FloatVec::size()> low;
  std::array<float, FloatVec::size()> high;
  lo.store(low.data());
  hi.store(high.data());
  EXPECT_FLOAT_EQ(low[0], 1.0f);
  EXPECT_FLOAT_EQ(low[1], 1.015625f);
  EXPECT_FLOAT_EQ(low[2], -2.0f);
  EXPECT_TRUE(std::isnan(low[3]));
  for (float lane : high) {
    EXPECT_FLOAT_EQ(lane, 3.0f);
  }
}

} // namespace torch::aot_inductor
#endif
