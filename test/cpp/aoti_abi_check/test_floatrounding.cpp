#include <gtest/gtest.h>

#include <torch/headeronly/util/FloatRounding.h>

#include <cmath>
#include <limits>

namespace torch {
namespace aot_inductor {

using namespace torch::headeronly;

constexpr auto kNearest = RoundingMode::ToNearestEven;
constexpr auto kZero = RoundingMode::TowardZero;
constexpr auto kUp = RoundingMode::TowardPositive;
constexpr auto kDown = RoundingMode::TowardNegative;
constexpr float kInfinity = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

template <typename T>
float value(T v) {
  return static_cast<float>(v);
}

TEST(TestFloatRounding, TestConvertWithRounding) {
  // 1 + 2^-11 + 2^-40 is just above the midpoint between 1 and the next
  // float16, 1 + 2^-10.
  const double x = 1.0 + 0x1p-11 + 0x1p-40;
  EXPECT_EQ(value(convert_with_rounding<Half>(x, kNearest)), 1.0f + 0x1p-10f);
  EXPECT_EQ(value(convert_with_rounding<Half>(x, kZero)), 1.0f);
  EXPECT_EQ(value(convert_with_rounding<Half>(-x, kUp)), -1.0f);
  EXPECT_EQ(value(convert_with_rounding<Half>(-x, kDown)), -1.0f - 0x1p-10f);
  EXPECT_EQ(value(convert_with_rounding<Float8_e8m0fnu>(2.5f, kNearest)), 2.0f);
  EXPECT_EQ(value(convert_with_rounding<Float8_e8m0fnu>(2.5f, kUp)), 4.0f);
}

// The other destinations: rounding just above midpoints (from double and float
// for float32 and bfloat16), then overflow, infinity and NaN, which depend on
// the format.
TEST(TestFloatRounding, TestConvertWithRoundingFormats) {
  // Just above midpoints.
  const double d = 1.0 + 0x1p-24 + 0x1p-40;
  EXPECT_EQ(convert_with_rounding<float>(d, kNearest), 1.0f + 0x1p-23f);
  EXPECT_EQ(convert_with_rounding<float>(d, kZero), 1.0f);
  // float's format.
  constexpr float kMax = std::numeric_limits<float>::max();
  EXPECT_EQ(convert_with_rounding<float>(1e300, kNearest), kInfinity);
  EXPECT_EQ(convert_with_rounding<float>(1e300, kZero), kMax);
  EXPECT_EQ(convert_with_rounding<float>(-1e300, kZero), -kMax);
  // The quiet NaN.
  const float nan = convert_with_rounding<float>(double(kNaN), kZero);
  EXPECT_EQ(detail::cast_bits<uint32_t>(nan), 0x7FC00000u);
  const float f = 1.0f + 0x1p-8f + 0x1p-20f;
  EXPECT_EQ(
      value(convert_with_rounding<BFloat16>(f, kNearest)), 1.0f + 0x1p-7f);
  EXPECT_EQ(value(convert_with_rounding<BFloat16>(f, kZero)), 1.0f);

  // Saturates.
  EXPECT_EQ(
      value(convert_with_rounding<Float8_e4m3fn>(1e6f, kNearest)), 448.0f);
  EXPECT_EQ(
      value(convert_with_rounding<Float8_e4m3fn>(-kInfinity, kZero)), -448.0f);
  EXPECT_TRUE(
      std::isnan(value(convert_with_rounding<Float8_e4m3fn>(kNaN, kZero))));
  // Has infinity.
  EXPECT_EQ(
      value(convert_with_rounding<Float8_e5m2>(1e6f, kNearest)), kInfinity);
  EXPECT_EQ(value(convert_with_rounding<Float8_e5m2>(1e6f, kZero)), 57344.0f);
  EXPECT_EQ(
      value(convert_with_rounding<Float8_e5m2>(-kInfinity, kZero)), -kInfinity);
  // NaN on overflow, and no negative zero.
  EXPECT_TRUE(std::isnan(
      value(convert_with_rounding<Float8_e4m3fnuz>(1e6f, kNearest))));
  EXPECT_EQ(value(convert_with_rounding<Float8_e4m3fnuz>(1e6f, kZero)), 240.0f);
  EXPECT_EQ(convert_with_rounding<Float8_e4m3fnuz>(-0.0f, kNearest).x, 0);
  EXPECT_EQ(convert_with_rounding<Float8_e4m3fnuz>(-0x1p-12f, kNearest).x, 0);
  EXPECT_TRUE(std::isnan(
      value(convert_with_rounding<Float8_e5m2fnuz>(kInfinity, kZero))));
  EXPECT_EQ(
      value(convert_with_rounding<Float8_e5m2fnuz>(1e6f, kZero)), 57344.0f);
  EXPECT_EQ(convert_with_rounding<Float8_e5m2fnuz>(-0.0f, kNearest).x, 0);
  EXPECT_EQ(convert_with_rounding<Float8_e5m2fnuz>(-0x1p-19f, kNearest).x, 0);
  // Unsigned: the magnitude is rounded, and saturates.
  EXPECT_EQ(value(convert_with_rounding<Float8_e5m3fnu>(-2.1f, kDown)), 2.0f);
  EXPECT_EQ(
      value(convert_with_rounding<Float8_e5m3fnu>(kInfinity, kNearest)),
      114688.0f);
  EXPECT_TRUE(
      std::isnan(value(convert_with_rounding<Float8_e5m3fnu>(kNaN, kZero))));
}

TEST(TestFloatRounding, TestConvertToFormat) {
  // The destination as a runtime value, e.g. a kernel argument (read through
  // volatile, so that the compiler cannot fold it in), at exact ties and on
  // overflow.
  using detail::convert_to_format;
  using detail::FloatFormatOf;

  const detail::FloatFormat formats[] = {
      FloatFormatOf<BFloat16>::value,
      FloatFormatOf<Float8_e4m3fn>::value,
      FloatFormatOf<Float8_e8m0fnu>::value};
  volatile int index = 0;
  const auto format = [&](int i) {
    index = i;
    return formats[index];
  };
  // 1 + 2^-8 is halfway between the bfloat16 values 1 and 1 + 2^-7.
  const float bf16_tie = 1.0f + 0x1p-8f;
  EXPECT_EQ(convert_to_format(bf16_tie, format(0), kNearest), 0x3F80u);
  EXPECT_EQ(convert_to_format(bf16_tie, format(0), kUp), 0x3F81u);
  // 400 is halfway between the float8_e4m3fn values 384 and 416, and 432
  // between 416 and 448: ties go to the even one, below or above.
  EXPECT_EQ(convert_to_format(400.0f, format(1), kNearest), 0x7Cu);
  EXPECT_EQ(convert_to_format(400.0f, format(1), kUp), 0x7Du);
  EXPECT_EQ(convert_to_format(432.0f, format(1), kNearest), 0x7Eu);
  // Past its largest value, 448, float8_e4m3fn saturates.
  EXPECT_EQ(convert_to_format(-464.0f, format(1), kDown), 0xFEu);
  // 3 is halfway between the float8_e8m0fnu values 2 and 4: ties round up.
  EXPECT_EQ(convert_to_format(3.0f, format(2), kNearest), 0x81u);
  EXPECT_EQ(convert_to_format(3.0f, format(2), kZero), 0x80u);
}

} // namespace aot_inductor
} // namespace torch
