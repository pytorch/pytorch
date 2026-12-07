#include <gtest/gtest.h>

#include <torch/headeronly/cpu/vec/sve/vec_float.h>

#include <array>

namespace torch::aot_inductor {

namespace vec = torch::headeronly::vec;

#if defined(__ARM_FEATURE_SVE)
TEST(TestVecFloat, SveFloatExponential) {
  const auto zero = svdup_n_f32(0.0f);
  EXPECT_EQ(svlastb_f32(svptrue_b32(), vec::exp_u20_fast_path(zero)), 1.0f);
  EXPECT_EQ(svlastb_f32(svptrue_b32(), vec::fexp_u20(zero)), 1.0f);
}
#endif

#if defined(CPU_CAPABILITY_SVE256)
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

TEST(TestVecFloat, SveFloatVector) {
  using Vec = vec::VectorizedSveF32;
  static_assert(Vec::size() == 8 && at::vec::is_vec_specialized_for_v<float>);

  constexpr int count = Vec::size() - 1;
  std::array<float, count> values{};
  std::array<torch::headeronly::Half, count> halves{};
  const Vec input = Vec::loadu(values.data(), count);
  const Vec result = at::vec::fmadd(input, Vec(2.0f), input).exp();
  result.store(values.data(), count);
  at::vec::convert(values.data(), halves.data(), count);
  values.fill(0.0f);
  at::vec::convert(halves.data(), values.data(), count);
  for (const float value : values) {
    EXPECT_EQ(value, 1.0f);
  }
}
#endif

} // namespace torch::aot_inductor
