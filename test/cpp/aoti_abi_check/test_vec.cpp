#include <gtest/gtest.h>

#if defined(AT_VEC_CUSTOM_MATH)
#include <ATen/cpu/vec/vec.h>
#else
#include <torch/headeronly/cpu/vec/vec.h>
#endif

namespace torch {
namespace aot_inductor {

#if defined(AT_VEC_CUSTOM_MATH)
namespace test_vec = at::vec;
#else
namespace test_vec = torch::headeronly::vec;
#endif

template <typename T>
void ExpectVecEqual(
    const test_vec::Vectorized<T>& expected,
    const test_vec::Vectorized<T>& actual) {
  using Vec = test_vec::Vectorized<T>;
  // Have to use std::vector for comparison because test_vec::Vectorized doesn't
  // support operator[] on aarch64
  std::vector<T> expected_data(Vec::size());
  std::vector<T> actual_data(Vec::size());

  expected.store(expected_data.data());
  actual.store(actual_data.data());

  for (int i = 0; i < Vec::size(); i++) {
    EXPECT_EQ(expected_data[i], actual_data[i]);
  }
}

TEST(TestVec, TestAdd) {
  using Vec = test_vec::Vectorized<int>;
  std::vector<int> a(1024, 1);
  std::vector<int> b(1024, 2);
  Vec a_vec = Vec::loadu(a.data());
  Vec b_vec = Vec::loadu(b.data());
  Vec actual_vec = a_vec + b_vec;
  std::vector<int> expected(1024, 3);
  Vec expected_vec = Vec::loadu(expected.data());

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVec, TestMax) {
  using Vec = test_vec::Vectorized<int>;
  std::vector<int> a(1024, -1);
  std::vector<int> b(1024, 2);
  Vec a_vec = Vec::loadu(a.data());
  Vec b_vec = Vec::loadu(b.data());
  Vec actual_vec = test_vec::maximum(a_vec, b_vec);
  Vec expected_vec = b_vec;

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVec, TestMin) {
  using Vec = test_vec::Vectorized<int>;
  std::vector<int> a(1024, -1);
  std::vector<int> b(1024, 2);
  Vec a_vec = Vec::loadu(a.data());
  Vec b_vec = Vec::loadu(b.data());
  Vec actual_vec = test_vec::minimum(a_vec, b_vec);
  Vec expected_vec = a_vec;

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVec, TestConvert) {
  std::vector<int> a(1024, -1);
  std::vector<float> b(1024, -1.0);
  test_vec::Vectorized<int> a_vec = test_vec::Vectorized<int>::loadu(a.data());
  test_vec::Vectorized<float> b_vec =
      test_vec::Vectorized<float>::loadu(b.data());
  auto actual_vec = test_vec::convert<float>(a_vec);
  auto expected_vec = b_vec;

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVec, TestClampMin) {
  using Vec = test_vec::Vectorized<float>;
  std::vector<float> a(1024, -2.0);
  std::vector<float> min(1024, -1.0);
  Vec a_vec = Vec::loadu(a.data());
  Vec min_vec = Vec::loadu(min.data());
  Vec actual_vec = test_vec::clamp_min(a_vec, min_vec);
  Vec expected_vec = min_vec;

  ExpectVecEqual(expected_vec, actual_vec);
}

} // namespace aot_inductor
} // namespace torch
