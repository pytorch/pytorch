#include <gtest/gtest.h>

#include <ATen/cpu/vec/vec.h>

#include "test_utils.h"

#include <array>
#include <cstdint>
#include <functional>
#include <type_traits>
#include <vector>

namespace torch {
namespace aot_inductor {

namespace headeronly_vec = torch::headeronly::vec;

TEST(TestVecBase, TestClamp) {
  using Vec = headeronly_vec::Vectorized<float>;
  std::vector<float> a(1024, 2.0);
  std::vector<float> min(1024, -1.0);
  std::vector<float> max(1024, 1.0);
  Vec a_vec = Vec::loadu(a.data());
  Vec min_vec = Vec::loadu(min.data());
  Vec max_vec = Vec::loadu(max.data());
  Vec actual_vec = headeronly_vec::clamp(a_vec, min_vec, max_vec);
  Vec expected_vec = max_vec;

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVecBase, TestClampMax) {
  using Vec = headeronly_vec::Vectorized<float>;
  std::vector<float> a(1024, 2.0);
  std::vector<float> max(1024, 1.0);
  Vec a_vec = Vec::loadu(a.data());
  Vec max_vec = Vec::loadu(max.data());
  Vec actual_vec = headeronly_vec::clamp_max(a_vec, max_vec);
  Vec expected_vec = max_vec;

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVecBase, TestClampMin) {
  using Vec = headeronly_vec::Vectorized<float>;
  std::vector<float> a(1024, -2.0);
  std::vector<float> min(1024, -1.0);
  Vec a_vec = Vec::loadu(a.data());
  Vec min_vec = Vec::loadu(min.data());
  Vec actual_vec = headeronly_vec::clamp_min(a_vec, min_vec);
  Vec expected_vec = min_vec;

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVecBase, TestFmadd) {
  using Vec = headeronly_vec::Vectorized<int>;
  std::vector<int> a(1024, 2);
  std::vector<int> b(1024, 3);
  std::vector<int> c(1024, 4);
  Vec a_vec = Vec::loadu(a.data());
  Vec b_vec = Vec::loadu(b.data());
  Vec c_vec = Vec::loadu(c.data());
  Vec actual_vec = headeronly_vec::fmadd(a_vec, b_vec, c_vec);
  std::vector<int> expected(1024, 10);
  Vec expected_vec = Vec::loadu(expected.data());

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVecBase, TestFnmadd) {
  using Vec = headeronly_vec::Vectorized<int>;
  std::vector<int> a(1024, 2);
  std::vector<int> b(1024, 3);
  std::vector<int> c(1024, 4);
  Vec a_vec = Vec::loadu(a.data());
  Vec b_vec = Vec::loadu(b.data());
  Vec c_vec = Vec::loadu(c.data());
  Vec actual_vec = headeronly_vec::fnmadd(a_vec, b_vec, c_vec);
  std::vector<int> expected(1024, -2);
  Vec expected_vec = Vec::loadu(expected.data());

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVecBase, TestFmsub) {
  using Vec = headeronly_vec::Vectorized<int>;
  std::vector<int> a(1024, 2);
  std::vector<int> b(1024, 3);
  std::vector<int> c(1024, 4);
  Vec a_vec = Vec::loadu(a.data());
  Vec b_vec = Vec::loadu(b.data());
  Vec c_vec = Vec::loadu(c.data());
  Vec actual_vec = headeronly_vec::fmsub(a_vec, b_vec, c_vec);
  std::vector<int> expected(1024, 2);
  Vec expected_vec = Vec::loadu(expected.data());

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVecBase, TestFnmsub) {
  using Vec = headeronly_vec::Vectorized<int>;
  std::vector<int> a(1024, 2);
  std::vector<int> b(1024, 3);
  std::vector<int> c(1024, 4);
  Vec a_vec = Vec::loadu(a.data());
  Vec b_vec = Vec::loadu(b.data());
  Vec c_vec = Vec::loadu(c.data());
  Vec actual_vec = headeronly_vec::fnmsub(a_vec, b_vec, c_vec);
  std::vector<int> expected(1024, -10);
  Vec expected_vec = Vec::loadu(expected.data());

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVecBase, TestSpecializationTraits) {
  EXPECT_EQ(
      headeronly_vec::is_vec_specialized_for<int>::value,
      headeronly_vec::is_vec_specialized_for_v<int>);
}

TEST(TestVecBase, TestNamedTraits) {
  using Vec = headeronly_vec::Vectorized<int32_t>;
  // Comparison results can be predicates on SVE.
  using ComparisonResult = decltype(Vec(0) == Vec(0));
  static_assert(
      std::is_same_v<headeronly_vec::VecBool<int32_t>, ComparisonResult>);
  static_assert(std::is_same_v<
                headeronly_vec::VecBoolType<int32_t>::type,
                ComparisonResult>);
  static_assert(std::is_same_v<headeronly_vec::int_of_size<4>::type, int32_t>);
  static_assert(
      std::is_same_v<headeronly_vec::int_same_size_t<float>, int32_t>);
  static_assert(headeronly_vec::is_8bit_integer<int8_t>::value);
  static_assert(headeronly_vec::is_8bit_integer_v<uint8_t>);
  static_assert(headeronly_vec::is_floating_point<float>::value);
  static_assert(headeronly_vec::is_floating_point_v<torch::headeronly::Half>);
  static_assert(headeronly_vec::is_integer_v<int>);
  static_assert(headeronly_vec::is_reduced_floating_point<
                torch::headeronly::Half>::value);
  static_assert(
      headeronly_vec::is_reduced_floating_point_v<torch::headeronly::BFloat16>);
}

TEST(TestVecBase, TestNamedVectorOperations) {
  using Vec = headeronly_vec::Vectorized<int32_t>;
  using FloatVec = headeronly_vec::Vectorized<float>;
  const Vec filled(3);
  ExpectVecEqual(filled, headeronly_vec::maximum(filled, Vec(2)));
  ExpectVecEqual(filled, headeronly_vec::minimum(filled, Vec(4)));
  ExpectVecEqual(
      filled, headeronly_vec::CastImpl<int32_t, int32_t>::apply(filled));
  ExpectVecEqual(filled, headeronly_vec::cast<int32_t>(filled));
  ExpectVecEqual(
      filled, headeronly_vec::convert_to_int_of_same_size(FloatVec(3.0f)));
  ExpectVecEqual(
      FloatVec(3.0f),
      headeronly_vec::convert_to_fp_of_same_size<float>(filled));

  const Vec ascending = Vec::arange(0, 1);
  const Vec descending = Vec::arange(Vec::size() - 1, -1);
  ExpectVecEqual(descending, headeronly_vec::flip(ascending));
  const auto [left, right] = headeronly_vec::interleave2(ascending, descending);
  const auto [unpacked_a, unpacked_b] =
      headeronly_vec::deinterleave2(left, right);
  ExpectVecEqual(ascending, unpacked_a);
  ExpectVecEqual(descending, unpacked_b);

  const std::array<int32_t, 2> data{5, 7};
  ExpectVecEqual(
      Vec(7), headeronly_vec::gather<sizeof(int32_t)>(data.data(), Vec(1)));
  ExpectVecEqual(
      filled,
      headeronly_vec::mask_gather<sizeof(int32_t)>(
          filled, data.data(), Vec(1), Vec(0)));

  const std::array<int32_t, 6> matrix{1, 2, 3, 4, 5, 6};
  const std::array<int32_t, 6> expected{1, 4, 2, 5, 3, 6};
  std::array<int32_t, 6> transposed{};
  headeronly_vec::transpose_mxn(matrix.data(), 3, transposed.data(), 2, 2, 3);
  EXPECT_EQ(expected, transposed);
  transposed.fill(0);
  headeronly_vec::transpose_mxn<int32_t, 2, 3>(
      matrix.data(), 3, transposed.data(), 2);
  EXPECT_EQ(expected, transposed);
}

TEST(TestVecBase, TestBitwiseOperations) {
  using Vec = headeronly_vec::Vectorized<uint32_t>;
  const Vec a(6);
  const Vec b(3);
  ExpectVecEqual(Vec(2), headeronly_vec::operator&(a, b));
  ExpectVecEqual(Vec(7), headeronly_vec::operator|(a, b));
  ExpectVecEqual(Vec(5), headeronly_vec::operator^(a, b));
}

TEST(TestVecBase, TestNamedMaskOperations) {
  using Mask = headeronly_vec::VecMask<int, 2>;
  using VecN = headeronly_vec::VectorizedN<int, 2>;
  using Vec = headeronly_vec::Vectorized<int>;
  const auto mask = Mask::from(true);
  const auto cast = headeronly_vec::VecMaskCast<int, 2, int, 2>::apply(mask);
  EXPECT_TRUE((headeronly_vec::VecMaskCheck<int, 2>::all_masked(cast)));
  const auto ones = headeronly_vec::VecMaskTo<int, 2, int, 2>::apply(mask);
  ExpectVecEqual(Vec(1), VecN(ones)[0]);
  ExpectVecEqual(Vec(1), VecN(ones)[1]);

  std::array<int, VecN::size()> data;
  data.fill(7);
  const auto loaded =
      headeronly_vec::VecMaskLoad<int, 2, int, 2>::apply(data.data(), mask);
  ExpectVecEqual(Vec(7), loaded[0]);
  ExpectVecEqual(Vec(7), loaded[1]);
}

TEST(TestVecBase, TestNamedReduction) {
  using Vec = headeronly_vec::Vectorized<int>;
  const Vec input(2);
  const std::plus<Vec> add;
  EXPECT_EQ(
      (headeronly_vec::VecReduceAllSIMD<int, std::plus<Vec>>::apply(
          add, input)),
      2 * Vec::size());
  EXPECT_EQ(headeronly_vec::vec_reduce_all(add, input), 2 * Vec::size());
  EXPECT_EQ(headeronly_vec::vec_reduce_all(add, input, 2), 4);
}

TEST(TestVecBase, TestVectorizedNAndMask) {
  using Vec = headeronly_vec::Vectorized<int>;
  using VecN = headeronly_vec::VectorizedN<int, 2>;
  const VecN value(Vec(2), Vec(3));
  EXPECT_EQ(
      headeronly_vec::vec_reduce_all(
          [](const Vec& a, const Vec& b) { return a + b; }, value),
      5 * Vec::size());

  const auto mask = headeronly_vec::VecMask<int, 2>::from(true);
  EXPECT_TRUE(mask.all_masked());
  EXPECT_TRUE((~mask).all_zero());
}

TEST(TestVecBase, TestVectorizedNOperations) {
  using Vec = headeronly_vec::Vectorized<int>;
  using VecN = headeronly_vec::VectorizedN<int, 2>;
  const VecN input(Vec(2), Vec(8));
  const VecN lo(Vec(3), Vec(3));
  const VecN hi(Vec(5), Vec(5));
  const auto clamped = headeronly_vec::clamp(input, lo, hi);
  const auto capped = headeronly_vec::clamp_max(input, hi);
  const auto floored = headeronly_vec::clamp_min(input, lo);
  const auto maximum = headeronly_vec::maximum(input, lo);
  const auto minimum = headeronly_vec::minimum(input, hi);
  const auto added = headeronly_vec::fmadd(input, lo, hi);
  const auto subtracted = headeronly_vec::fmsub(input, lo, hi);

  ExpectVecEqual(Vec(3), clamped[0]);
  ExpectVecEqual(Vec(5), clamped[1]);
  ExpectVecEqual(Vec(2), capped[0]);
  ExpectVecEqual(Vec(5), capped[1]);
  ExpectVecEqual(Vec(3), floored[0]);
  ExpectVecEqual(Vec(8), floored[1]);
  ExpectVecEqual(Vec(3), maximum[0]);
  ExpectVecEqual(Vec(8), maximum[1]);
  ExpectVecEqual(Vec(2), minimum[0]);
  ExpectVecEqual(Vec(5), minimum[1]);
  ExpectVecEqual(Vec(11), added[0]);
  ExpectVecEqual(Vec(29), added[1]);
  ExpectVecEqual(Vec(1), subtracted[0]);
  ExpectVecEqual(Vec(19), subtracted[1]);
}

TEST(TestVecBase, TestVectorizedNConversions) {
  using Vec = headeronly_vec::Vectorized<int>;
  using FloatVec = headeronly_vec::Vectorized<float>;
  using FloatVecN = headeronly_vec::VectorizedN<float, 2>;

  const FloatVecN input(FloatVec(2.75f), FloatVec(-3.75f));
  const auto converted = headeronly_vec::convert<int, 2>(input);
  const auto rounded = headeronly_vec::round_convert<int, 2>(input);
  ExpectVecEqual(Vec(2), converted[0]);
  ExpectVecEqual(Vec(-3), converted[1]);
  ExpectVecEqual(Vec(3), rounded[0]);
  ExpectVecEqual(Vec(-4), rounded[1]);
  ExpectVecEqual(Vec(2), headeronly_vec::convert<int, 1>(input));
  ExpectVecEqual(Vec(3), headeronly_vec::round_convert<int, 1>(input));
}

TEST(TestVecBase, TestPointerConvert) {
  const std::array<int, 3> input{2, -3, 4};
  std::array<float, input.size()> output{};
  headeronly_vec::convert(input.data(), output.data(), input.size());
  const std::array<float, input.size()> expected{2.0f, -3.0f, 4.0f};
  EXPECT_EQ(expected, output);
}

TEST(TestVecBase, TestStandaloneConversions) {
  using Vec = headeronly_vec::Vectorized<int>;
  using FloatVec = headeronly_vec::Vectorized<float>;
  using IntVecN = headeronly_vec::VectorizedN<int, 1>;
  const IntVecN input(Vec(3));
  ExpectVecEqual(Vec(3), headeronly_vec::convert<int>(Vec(3)));
  ExpectVecEqual(Vec(3), headeronly_vec::round_convert<int>(Vec(3)));
  ExpectVecEqual(FloatVec(3.0f), headeronly_vec::convert<float>(Vec(3)));
  ExpectVecEqual(
      FloatVec(3.0f),
      headeronly_vec::VecConvert<float, 1, int, 1>::apply(input)[0]);
  ExpectVecEqual(
      Vec(3),
      headeronly_vec::VecRoundConvert<int, 1, float, 1>::apply(
          headeronly_vec::VectorizedN<float, 1>(FloatVec(2.75f)))[0]);
  ExpectVecEqual(Vec(3), headeronly_vec::round_convert<int>(FloatVec(2.75f)));
}

} // namespace aot_inductor
} // namespace torch
