#include <gtest/gtest.h>

#include <torch/headeronly/cpu/vec/functional_base.h>
#include <torch/headeronly/cpu/vec/vec_base.h>
#include <torch/headeronly/cpu/vec/vec_convert.h>
#include <torch/headeronly/cpu/vec/vec_mask.h>
#include <torch/headeronly/cpu/vec/vec_n.h>

#include <array>
#include <cstdint>
#include <functional>
#include <type_traits>
#include <vector>

namespace torch {
namespace aot_inductor {

namespace vec = torch::headeronly::vec;

template <typename T>
void ExpectVecEqual(
    const torch::headeronly::vec::Vectorized<T>& expected,
    const torch::headeronly::vec::Vectorized<T>& actual) {
  using Vec = torch::headeronly::vec::Vectorized<T>;
  std::vector<T> expected_data(Vec::size());
  std::vector<T> actual_data(Vec::size());

  expected.store(expected_data.data());
  actual.store(actual_data.data());

  for (int i = 0; i < Vec::size(); i++) {
    EXPECT_EQ(expected_data[i], actual_data[i]);
  }
}

TEST(TestVecBase, TestAdd) {
  using Vec = torch::headeronly::vec::Vectorized<int>;
  std::vector<int> a(1024, 1);
  std::vector<int> b(1024, 2);
  Vec a_vec = Vec::loadu(a.data());
  Vec b_vec = Vec::loadu(b.data());
  Vec actual_vec = a_vec + b_vec;
  std::vector<int> expected(1024, 3);
  Vec expected_vec = Vec::loadu(expected.data());

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVecBase, TestMax) {
  using Vec = torch::headeronly::vec::Vectorized<int>;
  std::vector<int> a(1024, -1);
  std::vector<int> b(1024, 2);
  Vec a_vec = Vec::loadu(a.data());
  Vec b_vec = Vec::loadu(b.data());
  Vec actual_vec = torch::headeronly::vec::maximum(a_vec, b_vec);
  Vec expected_vec = b_vec;

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVecBase, TestMin) {
  using Vec = torch::headeronly::vec::Vectorized<int>;
  std::vector<int> a(1024, -1);
  std::vector<int> b(1024, 2);
  Vec a_vec = Vec::loadu(a.data());
  Vec b_vec = Vec::loadu(b.data());
  Vec actual_vec = torch::headeronly::vec::minimum(a_vec, b_vec);
  Vec expected_vec = a_vec;

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVecBase, TestClamp) {
  using Vec = torch::headeronly::vec::Vectorized<float>;
  std::vector<float> a(1024, 2.0);
  std::vector<float> min(1024, -1.0);
  std::vector<float> max(1024, 1.0);
  Vec a_vec = Vec::loadu(a.data());
  Vec min_vec = Vec::loadu(min.data());
  Vec max_vec = Vec::loadu(max.data());
  Vec actual_vec = torch::headeronly::vec::clamp(a_vec, min_vec, max_vec);
  Vec expected_vec = max_vec;

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVecBase, TestClampMax) {
  using Vec = torch::headeronly::vec::Vectorized<float>;
  std::vector<float> a(1024, 2.0);
  std::vector<float> max(1024, 1.0);
  Vec a_vec = Vec::loadu(a.data());
  Vec max_vec = Vec::loadu(max.data());
  Vec actual_vec = torch::headeronly::vec::clamp_max(a_vec, max_vec);
  Vec expected_vec = max_vec;

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVecBase, TestClampMin) {
  using Vec = torch::headeronly::vec::Vectorized<float>;
  std::vector<float> a(1024, -2.0);
  std::vector<float> min(1024, -1.0);
  Vec a_vec = Vec::loadu(a.data());
  Vec min_vec = Vec::loadu(min.data());
  Vec actual_vec = torch::headeronly::vec::clamp_min(a_vec, min_vec);
  Vec expected_vec = min_vec;

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVecBase, TestFmadd) {
  using Vec = torch::headeronly::vec::Vectorized<int>;
  std::vector<int> a(1024, 2);
  std::vector<int> b(1024, 3);
  std::vector<int> c(1024, 4);
  Vec a_vec = Vec::loadu(a.data());
  Vec b_vec = Vec::loadu(b.data());
  Vec c_vec = Vec::loadu(c.data());
  Vec actual_vec = torch::headeronly::vec::fmadd(a_vec, b_vec, c_vec);
  std::vector<int> expected(1024, 10);
  Vec expected_vec = Vec::loadu(expected.data());

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVecBase, TestFnmadd) {
  using Vec = torch::headeronly::vec::Vectorized<int>;
  std::vector<int> a(1024, 2);
  std::vector<int> b(1024, 3);
  std::vector<int> c(1024, 4);
  Vec a_vec = Vec::loadu(a.data());
  Vec b_vec = Vec::loadu(b.data());
  Vec c_vec = Vec::loadu(c.data());
  Vec actual_vec = torch::headeronly::vec::fnmadd(a_vec, b_vec, c_vec);
  std::vector<int> expected(1024, -2);
  Vec expected_vec = Vec::loadu(expected.data());

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVecBase, TestFmsub) {
  using Vec = torch::headeronly::vec::Vectorized<int>;
  std::vector<int> a(1024, 2);
  std::vector<int> b(1024, 3);
  std::vector<int> c(1024, 4);
  Vec a_vec = Vec::loadu(a.data());
  Vec b_vec = Vec::loadu(b.data());
  Vec c_vec = Vec::loadu(c.data());
  Vec actual_vec = torch::headeronly::vec::fmsub(a_vec, b_vec, c_vec);
  std::vector<int> expected(1024, 2);
  Vec expected_vec = Vec::loadu(expected.data());

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVecBase, TestFnmsub) {
  using Vec = torch::headeronly::vec::Vectorized<int>;
  std::vector<int> a(1024, 2);
  std::vector<int> b(1024, 3);
  std::vector<int> c(1024, 4);
  Vec a_vec = Vec::loadu(a.data());
  Vec b_vec = Vec::loadu(b.data());
  Vec c_vec = Vec::loadu(c.data());
  Vec actual_vec = torch::headeronly::vec::fnmsub(a_vec, b_vec, c_vec);
  std::vector<int> expected(1024, -10);
  Vec expected_vec = Vec::loadu(expected.data());

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVecBase, TestSpecializationTraits) {
  EXPECT_EQ(
      torch::headeronly::vec::is_vec_specialized_for<int>::value,
      torch::headeronly::vec::is_vec_specialized_for_v<int>);
}

TEST(TestVecBase, TestNamedTraits) {
  using Vec = vec::Vectorized<int32_t>;
  static_assert(std::is_same_v<vec::VecBool<int32_t>, Vec>);
  static_assert(std::is_same_v<vec::VecBoolType<int32_t>::type, Vec>);
  static_assert(std::is_same_v<vec::int_of_size<4>::type, int32_t>);
  static_assert(std::is_same_v<vec::int_same_size_t<float>, int32_t>);
  static_assert(vec::is_8bit_integer<int8_t>::value);
  static_assert(vec::is_8bit_integer_v<uint8_t>);
  static_assert(vec::is_floating_point<float>::value);
  static_assert(vec::is_floating_point_v<torch::headeronly::Half>);
  static_assert(vec::is_integer_v<int>);
  static_assert(vec::is_reduced_floating_point<torch::headeronly::Half>::value);
  static_assert(vec::is_reduced_floating_point_v<torch::headeronly::BFloat16>);
}

TEST(TestVecBase, TestNamedVectorOperations) {
  using Vec = vec::Vectorized<int32_t>;
  using FloatVec = vec::Vectorized<float>;
  const Vec filled(3);
  ExpectVecEqual(filled, vec::CastImpl<int32_t, int32_t>::apply(filled));
  ExpectVecEqual(filled, vec::cast<int32_t>(filled));
  ExpectVecEqual(filled, vec::convert_to_int_of_same_size(FloatVec(3.0f)));
  ExpectVecEqual(
      FloatVec(3.0f), vec::convert_to_fp_of_same_size<float>(filled));

  const Vec ascending = Vec::arange(0, 1);
  const Vec descending = Vec::arange(Vec::size() - 1, -1);
  ExpectVecEqual(descending, vec::flip(ascending));
  const auto [left, right] = vec::interleave2(ascending, descending);
  const auto [unpacked_a, unpacked_b] = vec::deinterleave2(left, right);
  ExpectVecEqual(ascending, unpacked_a);
  ExpectVecEqual(descending, unpacked_b);

  const std::array<int32_t, 2> data{5, 7};
  ExpectVecEqual(Vec(7), vec::gather<sizeof(int32_t)>(data.data(), Vec(1)));
  ExpectVecEqual(
      filled,
      vec::mask_gather<sizeof(int32_t)>(filled, data.data(), Vec(1), Vec(0)));

  const std::array<int32_t, 6> matrix{1, 2, 3, 4, 5, 6};
  const std::array<int32_t, 6> expected{1, 4, 2, 5, 3, 6};
  std::array<int32_t, 6> transposed{};
  vec::transpose_mxn(matrix.data(), 3, transposed.data(), 2, 2, 3);
  EXPECT_EQ(expected, transposed);
  transposed.fill(0);
  vec::transpose_mxn<int32_t, 2, 3>(matrix.data(), 3, transposed.data(), 2);
  EXPECT_EQ(expected, transposed);
}

TEST(TestVecBase, TestNamedMaskOperations) {
  using Mask = vec::VecMask<int, 2>;
  using VecN = vec::VectorizedN<int, 2>;
  using Vec = vec::Vectorized<int>;
  const auto mask = Mask::from(true);
  const auto cast = vec::VecMaskCast<int, 2, int, 2>::apply(mask);
  EXPECT_TRUE((vec::VecMaskCheck<int, 2>::all_masked(cast)));
  const auto ones = vec::VecMaskTo<int, 2, int, 2>::apply(mask);
  ExpectVecEqual(Vec(1), VecN(ones)[0]);
  ExpectVecEqual(Vec(1), VecN(ones)[1]);

  std::array<int, VecN::size()> data;
  data.fill(7);
  const auto loaded =
      vec::VecMaskLoad<int, 2, int, 2>::apply(data.data(), mask);
  ExpectVecEqual(Vec(7), loaded[0]);
  ExpectVecEqual(Vec(7), loaded[1]);
}

TEST(TestVecBase, TestNamedReduction) {
  using Vec = vec::Vectorized<int>;
  const Vec input(2);
  const std::plus<Vec> add;
  EXPECT_EQ(
      (vec::VecReduceAllSIMD<int, std::plus<Vec>>::apply(add, input)),
      2 * Vec::size());
  EXPECT_EQ(vec::vec_reduce_all(add, input), 2 * Vec::size());
  EXPECT_EQ(vec::vec_reduce_all(add, input, 2), 4);
}

TEST(TestVecBase, TestVectorizedNAndMask) {
  using namespace torch::headeronly::vec;
  using Vec = Vectorized<int>;
  using VecN = VectorizedN<int, 2>;
  const VecN value(Vec(2), Vec(3));
  EXPECT_EQ(
      vec::vec_reduce_all(
          [](const Vec& a, const Vec& b) { return a + b; }, value),
      5 * Vec::size());

  const auto mask = VecMask<int, 2>::from(true);
  EXPECT_TRUE(mask.all_masked());
  EXPECT_TRUE((~mask).all_zero());
}

TEST(TestVecBase, TestStandaloneConversions) {
  using namespace torch::headeronly::vec;
  using FloatVec = Vectorized<float>;
  using HalfVec = Vectorized<torch::headeronly::Half>;
  const auto [lo, hi] =
      vec::convert_to_float(HalfVec(torch::headeronly::Half(2.0f)));
  ExpectVecEqual(FloatVec(2.0f), lo);
  ExpectVecEqual(FloatVec(2.0f), hi);
  ExpectVecEqual(
      HalfVec(torch::headeronly::Half(2.0f)),
      vec::convert_from_float<torch::headeronly::Half>(lo, hi));
  using IntVecN = vec::VectorizedN<int, 1>;
  const IntVecN input(Vectorized<int>(3));
  ExpectVecEqual(FloatVec(3.0f), vec::convert<float>(Vectorized<int>(3)));
  ExpectVecEqual(
      FloatVec(3.0f), vec::VecConvert<float, 1, int, 1>::apply(input)[0]);
  ExpectVecEqual(
      Vectorized<int>(3),
      vec::VecRoundConvert<int, 1, float, 1>::apply(
          vec::VectorizedN<float, 1>(FloatVec(2.75f)))[0]);
  ExpectVecEqual(Vectorized<int>(3), vec::round_convert<int>(FloatVec(2.75f)));
}

} // namespace aot_inductor
} // namespace torch
