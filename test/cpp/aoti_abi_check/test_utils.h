#pragma once

#include <gtest/gtest.h>

#include <ATen/cpu/vec/vec.h>

#include <vector>

namespace torch::aot_inductor {

template <typename T>
void ExpectVecEqual(
    const at::vec::Vectorized<T>& expected,
    const at::vec::Vectorized<T>& actual) {
  using Vec = at::vec::Vectorized<T>;
  // Have to use std::vector for comparison because at::vec::Vectorized doesn't
  // support operator[] on aarch64
  std::vector<T> expected_data(Vec::size());
  std::vector<T> actual_data(Vec::size());

  expected.store(expected_data.data());
  actual.store(actual_data.data());

  for (int i = 0; i < Vec::size(); i++) {
    EXPECT_EQ(expected_data[i], actual_data[i]);
  }
}

} // namespace torch::aot_inductor
