#include <gtest/gtest.h>

#include <torch/headeronly/cpu/vec/sve/vec_float.h>

#include <array>

namespace torch::aot_inductor {

namespace vec = torch::headeronly::vec;

#if defined(CPU_CAPABILITY_SVE128) || defined(CPU_CAPABILITY_SVE256)
TEST(TestVecFloat, SveFloatExponential) {
  const auto zero = svdup_n_f32(0.0f);
  EXPECT_EQ(svlastb_f32(svptrue_b32(), vec::exp_u20_fast_path(zero)), 1.0f);
  EXPECT_EQ(svlastb_f32(svptrue_b32(), vec::fexp_u20(zero)), 1.0f);
}
#endif

#if defined(CPU_CAPABILITY_SVE256) && !defined(AT_VEC_CUSTOM_MATH)
TEST(TestVecFloat, SveFloatAlias) {
  using Vec = vec::VectorizedSveF32;
  static_assert(Vec::size() == 8);

  const std::array<float, 3> input{1.0f, 2.0f, 3.0f};
  const auto value = Vec::loadu(input.data(), input.size());
  EXPECT_FLOAT_EQ(value.reduce_add(), 6.0f);

  std::array<float, 4> output{0.0f, 0.0f, 0.0f, -1.0f};
  value.store(output.data(), input.size());
  const std::array<float, 4> expected{1.0f, 2.0f, 3.0f, -1.0f};
  EXPECT_EQ(output, expected);
}

TEST(TestVecFloat, SveFloatOperations) {
  using Vec = vec::VectorizedSveF32;
  const Vec one(1.0f);
  const Vec two(2.0f);
  const Vec three(3.0f);
  const auto expect = [](const Vec& actual, float value) {
    std::array<float, Vec::size()> output{};
    std::array<float, Vec::size()> expected{};
    actual.store(output.data());
    expected.fill(value);
    EXPECT_EQ(output, expected);
  };

  expect(vec::operator+(one, two), 3.0f);
  expect(vec::operator-(two, one), 1.0f);
  expect(vec::operator*(two, three), 6.0f);
  expect(vec::operator/(three, two), 1.5f);
  expect(vec::operator&(one, one), 1.0f);
  expect(vec::operator|(one, Vec(0.0f)), 1.0f);
  expect(vec::operator^(one, one), 0.0f);
  expect(vec::maximum(one, two), 2.0f);
  expect(vec::minimum(one, two), 1.0f);
  expect(vec::clamp(three, one, two), 2.0f);
  expect(vec::clamp_min(one, two), 2.0f);
  expect(vec::clamp_max(three, two), 2.0f);
  expect(vec::fmadd(two, three, one), 7.0f);
  expect(vec::fnmadd(two, three, one), -5.0f);
  expect(vec::fmsub(two, three, one), 5.0f);
  expect(vec::fnmsub(two, three, one), -7.0f);
  expect(Vec(0.0f).exp(), 1.0f);
}

TEST(TestVecFloat, SveFloatConvert) {
  const std::array<float, 3> input{1.0f, 2.0f, 3.0f};
  std::array<float, input.size()> output{};
  std::array<torch::headeronly::Half, input.size()> halves{};
  vec::convert(input.data(), output.data(), output.size());
  EXPECT_EQ(output, input);
  vec::convert(input.data(), halves.data(), halves.size());
  output.fill(0.0f);
  vec::convert(halves.data(), output.data(), output.size());
  EXPECT_EQ(output, input);

  const std::array<bool, input.size()> flags{true, false, true};
  const std::array<float, input.size()> expected{1.0f, 0.0f, 1.0f};
  vec::convert(flags.data(), output.data(), output.size());
  EXPECT_EQ(output, expected);
}
#endif

} // namespace torch::aot_inductor
