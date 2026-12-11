#include <gtest/gtest.h>

#include <torch/headeronly/cpu/vec/vec128/vec128.h>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#if defined(__aarch64__) && !defined(CPU_CAPABILITY_SVE256)
namespace vec = torch::headeronly::vec;

TEST(TestVec128, DoubleAndIntegerVectors) {
  using Double = vec::Vectorized<double>;
  using Int = vec::Vectorized<int32_t>;
  using UInt = vec::Vectorized<uint8_t>;
  static_assert(Double::size() == 2 && Int::size() == 4 && UInt::size() == 16);
  static_assert(vec::is_vec_specialized_for<Double::value_type>::value);
  static_assert(vec::is_vec_specialized_for_v<int32_t>);
  static_assert(
      std::is_same_v<vec::VecBool<float>, vec::VecBoolType<float>::type>);

  std::array<double, Double::size()> doubles;
  (Double(2.0) * Double(3.0)).store(doubles.data());
  EXPECT_EQ(doubles, (std::array{6.0, 6.0}));

  std::array<int32_t, Int::size()> ints;
  (Int(4) + Int(3)).store(ints.data());
  EXPECT_EQ(ints, (std::array<int32_t, 4>{7, 7, 7, 7}));

  std::array<uint8_t, UInt::size()> uints;
  (UInt(250) + UInt(10)).store(uints.data());
  std::array<uint8_t, UInt::size()> expected;
  expected.fill(4);
  EXPECT_EQ(uints, expected);
}

TEST(TestVec128, CastAndConvert) {
  using Float = vec::Vectorized<float>;
  using Int = vec::Vectorized<int32_t>;
  const Float values(1.0f, -2.0f, 3.0f, 4.0f);
  const Int bits = vec::cast<int32_t>(values);
  std::array<float, Float::size()> round_trip;
  vec::cast<float>(bits).store(round_trip.data());
  EXPECT_EQ(round_trip, (std::array{1.0f, -2.0f, 3.0f, 4.0f}));

  std::array<uint8_t, Float::size()> bytes;
  vec::convert(round_trip.data(), bytes.data(), bytes.size());
  EXPECT_EQ(bytes, (std::array<uint8_t, 4>{1, 254, 3, 4}));

  const vec::VectorizedN<float, 1> source(values);
  const auto doubles = vec::VecConvert<double, 2, float, 1>::apply(source);
  std::array<double, Float::size()> converted;
  doubles.store(converted.data());
  EXPECT_EQ(converted, (std::array{1.0, -2.0, 3.0, 4.0}));

  const vec::VectorizedN<float, 1> fractions(Float(1.4f, -1.5f, 2.5f, -2.4f));
  const auto rounded =
      vec::VecRoundConvert<int32_t, 1, float, 1>::apply(fractions);
  std::array<int32_t, Int::size()> integers;
  rounded.store(integers.data());
  EXPECT_EQ(integers, (std::array<int32_t, 4>{1, -2, 3, -2}));
  vec::round_convert<int32_t>(Float(1.4f, -1.5f, 2.5f, -2.4f))
      .store(integers.data());
  EXPECT_EQ(integers, (std::array<int32_t, 4>{1, -2, 3, -2}));
}

TEST(TestVec128, QualifiedBaseOperations) {
  using Float = vec::Vectorized<float>;
  using Int = vec::Vectorized<int32_t>;
  const std::array input{1.0f, 2.0f, 3.0f, 4.0f};
  const Float values = Float::loadu(input.data());
  const Int reverse(3, 2, 1, 0);
  std::array<float, Float::size()> output;
  vec::gather<sizeof(float)>(input.data(), reverse).store(output.data());
  EXPECT_EQ(output, (std::array{4.0f, 3.0f, 2.0f, 1.0f}));
  const Float mask = values > Float(2.0f);
  vec::mask_gather<sizeof(float)>(values, input.data(), reverse, mask)
      .store(output.data());
  EXPECT_EQ(output, (std::array{1.0f, 2.0f, 2.0f, 1.0f}));

  const auto [a, b] = vec::interleave2(values, vec::flip(values));
  const auto [left, right] = vec::deinterleave2(a, b);
  vec::convert_to_fp_of_same_size<float>(vec::convert_to_int_of_same_size(left))
      .store(output.data());
  EXPECT_EQ(output, input);
  right.store(output.data());
  EXPECT_EQ(output, (std::array{4.0f, 3.0f, 2.0f, 1.0f}));
  vec::transpose_mxn<float, 2, 2>(input.data(), 2, output.data(), 2);
  EXPECT_EQ(output, (std::array{1.0f, 3.0f, 2.0f, 4.0f}));
}
#elif defined(CPU_CAPABILITY_ZVECTOR)
namespace vec = torch::headeronly::vec;

TEST(TestVec128, ZVectorArithmetic) {
  using Float = vec::Vectorized<float>;
  std::array<float, Float::size()> result;
  const auto sum = Float(1.0f) + Float(2.0f);
  const auto bytes = vec::convert_float_to_int8<uint8_t>(sum);
  vec::convert_int8_to_float(bytes).store(result.data());
  for (float lane : result) {
    EXPECT_FLOAT_EQ(lane, 3.0f);
  }
}

TEST(TestVec128, ZVectorComplexOrderingThrows) {
  using Vec = vec::Vectorized<torch::headeronly::complex<float>>;
  const Vec value(torch::headeronly::complex<float>{1.0f, 0.0f});
  EXPECT_THROW((void)(value < value), std::runtime_error);
  EXPECT_THROW((void)(value <= value), std::runtime_error);
  EXPECT_THROW((void)(value > value), std::runtime_error);
  EXPECT_THROW((void)(value >= value), std::runtime_error);
  EXPECT_THROW((void)value.lt(value), std::runtime_error);
  EXPECT_THROW((void)value.le(value), std::runtime_error);
  EXPECT_THROW((void)value.gt(value), std::runtime_error);
  EXPECT_THROW((void)value.ge(value), std::runtime_error);
}
#endif
