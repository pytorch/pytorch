#include <gtest/gtest.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <ATen/cuda/detail/TensorInfo.cuh>
#include <ATen/cuda/CUDAContext.h>
#ifdef USE_ROCM
#include <ATen/ATen.h>
#include <ATen/native/cuda/GridSampler.h>
#include <c10/util/env.h>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#endif
#define ASSERT_EQ_CUDA(X, Y) \
  {                          \
    bool _isEQ = X == Y;     \
    ASSERT_TRUE(_isEQ);      \
  }
/*
   Tests related to tensor indexing and applying operations.
*/
#ifndef _WIN32

// CATCH_TEST_CASE("2D Contiguous", "Collapses a 2D contiguous tensor to 1D
// contiguous") {
TEST(ApplyTest, Contiguous2D) {
  if (!at::cuda::is_available()) return;
  int sizes[] = {4, 4};
  int strides[] = {4, 1};
  ::at::cuda::detail::TensorInfo<void, int> ti{nullptr, 2, sizes, strides};
  ti.collapseDims();
  ASSERT_EQ_CUDA(ti.dims, 1);
  ASSERT_EQ_CUDA(ti.sizes[0], (4 * 4));
}

// CATCH_TEST_CASE("3D Contiguous", "Collapses a 3D contiguous tensor to a 1D
// contiguous") {
TEST(ApplyTest, Contiguous3D) {
  if (!at::cuda::is_available()) return;
  int sizes[] = {6, 3, 7};
  int strides[] = {3 * 7, 7, 1};
  ::at::cuda::detail::TensorInfo<void, int> ti{nullptr, 3, sizes, strides};
  ti.collapseDims();
  ASSERT_EQ_CUDA(ti.dims, 1);
  ASSERT_EQ_CUDA(ti.sizes[0], (6 * 3 * 7));
}
// CATCH_TEST_CASE("3D Partial Collapse", "Collapses a 3D noncontiguous tensor
// to a 2D tensor") {
TEST(ApplyTest, PartialCollapse3D) {
  if (!at::cuda::is_available()) return;
  int sizes[] = {4, 3, 2};
  int strides[] = {3 * 3, 3, 1};
  ::at::cuda::detail::TensorInfo<void, int> ti{nullptr, 3, sizes, strides};
  ti.collapseDims();
  ASSERT_EQ_CUDA(ti.dims, 2);
  ASSERT_EQ_CUDA(ti.sizes[0], (4 * 3));
  ASSERT_EQ_CUDA(ti.sizes[1], 2);
}

// Collapses a 2D skip contiguous tensor to a 1D skip contiguous tensor
TEST(ApplyTest, StridedCollapse2D) {
  if (!at::cuda::is_available()) return;
  int sizes[] = {3, 2};
  int strides[] = {2 * 2, 2};
  ::at::cuda::detail::TensorInfo<void, int> ti{nullptr, 2, sizes, strides};
  ti.collapseDims();
  ASSERT_EQ_CUDA(ti.dims, 1);
  ASSERT_EQ_CUDA(ti.sizes[0], (3 * 2));
  ASSERT_EQ_CUDA(ti.strides[0], 2);
}

// Collapses a 4D tensor to a 2D tensor
TEST(ApplyTest, PartialStridedCollapse4D) {
  if (!at::cuda::is_available()) return;
  int sizes[] = {3, 6, 5, 2};
  int strides[] = {6 * 22, 22, 2 * 2, 2};
  ::at::cuda::detail::TensorInfo<void, int> ti{nullptr, 4, sizes, strides};
  ti.collapseDims();
  ASSERT_EQ_CUDA(ti.dims, 2);
  ASSERT_EQ_CUDA(ti.sizes[0], (3 * 6));
  ASSERT_EQ_CUDA(ti.strides[0], 22);
  ASSERT_EQ_CUDA(ti.sizes[1], (5 * 2));
  ASSERT_EQ_CUDA(ti.strides[1], 2);
}

// Collapses a 5D tensor to a 1D tensor
TEST(ApplyTest, CollapsesZerosAndOnes) {
  if (!at::cuda::is_available()) return;
  int sizes[] = {1, 10, 1, 5, 4};
  int strides[] = {4, 0, 16, 0, 1};
  ::at::cuda::detail::TensorInfo<void, int> ti{nullptr, 5, sizes, strides};
  ti.collapseDims();
  ASSERT_EQ_CUDA(ti.dims, 2);
  ASSERT_EQ_CUDA(ti.sizes[0], (10 * 5));
  ASSERT_EQ_CUDA(ti.strides[0], 0);
  ASSERT_EQ_CUDA(ti.sizes[1], 4);
  ASSERT_EQ_CUDA(ti.strides[1], 1);
}

// Collapses a 3D tensor to a point tensor
TEST(ApplyTest, CollapseToPointTensor) {
  if (!at::cuda::is_available()) return;
  int sizes[] = {1, 1, 1};
  int strides[] = {17, 12, 3};
  ::at::cuda::detail::TensorInfo<void, int> ti{nullptr, 3, sizes, strides};
  ASSERT_EQ_CUDA(ti.collapseDims(), 0);
  ASSERT_EQ_CUDA(ti.dims, 1);
  ASSERT_EQ_CUDA(ti.sizes[0], 1);
  ASSERT_EQ_CUDA(ti.strides[0], 1);
}

// Collapses a 4D tensor to a 3D tensor
TEST(ApplyTest, ExcludingInContiguous4D) {
  if (!at::cuda::is_available()) return;
  int sizes[] = {3, 6, 5, 2};
  int strides[] = {6 * 22, 22, 2 * 2, 2};
  ::at::cuda::detail::TensorInfo<void, int> ti{nullptr, 4, sizes, strides};
  ASSERT_EQ_CUDA(ti.collapseDims(1), 1);
  ASSERT_EQ_CUDA(ti.dims, 3);
  ASSERT_EQ_CUDA(ti.sizes[0], 3);
  ASSERT_EQ_CUDA(ti.strides[0], (6 * 22));
  ASSERT_EQ_CUDA(ti.sizes[1], 6);
  ASSERT_EQ_CUDA(ti.strides[1], 22);
  ASSERT_EQ_CUDA(ti.sizes[2], (5 * 2));
  ASSERT_EQ_CUDA(ti.strides[2], 2);
}

// Collapses a 4D tensor to a 3D tensor
TEST(ApplyTest, RovingExclusion) {
  if (!at::cuda::is_available()) return;
  int sizes[] = {3, 6, 5, 2};
  int strides[] = {6 * 22, 22, 2 * 2, 2};
  ::at::cuda::detail::TensorInfo<void, int> ti{nullptr, 4, sizes, strides};
  ASSERT_EQ_CUDA(ti.collapseDims(2), 1);
  ASSERT_EQ_CUDA(ti.dims, 3);
  ASSERT_EQ_CUDA(ti.sizes[0], (3 * 6));
  ASSERT_EQ_CUDA(ti.strides[0], 22);
  ASSERT_EQ_CUDA(ti.sizes[1], 5);
  ASSERT_EQ_CUDA(ti.strides[1], 4);
  ASSERT_EQ_CUDA(ti.sizes[2], 2);
  ASSERT_EQ_CUDA(ti.strides[2], 2);
}

// Attempts to exclude a nonexisting dimension
TEST(ApplyTest, InvalidExclusion) {
  if (!at::cuda::is_available()) return;
  int sizes[] = {1, 1, 1};
  int strides[] = {17, 12, 3};
  ::at::cuda::detail::TensorInfo<void, int> ti{nullptr, 3, sizes, strides};
  ASSERT_ANY_THROW(ti.collapseDims(5));
}
#ifdef USE_ROCM

// The ROCm grid_sampler_2d backward channel-parallel kernel advances each
// lane's channel counter by the lane count, so 32-bit indexing also needs
// C - 1 + lanes to fit. Meta tensors keep this host-only: no GPU or large
// allocation is needed.
TEST(ApplyTest, GridSampler2dBackwardChannelLaneIndexWidth) {
  using at::native::canUse32BitIndexMath;
  using at::native::rocm_grid_sampler_2d_backward_channel_lane_use_32bit_index;
  const auto meta = at::TensorOptions().device(at::kMeta).dtype(at::kBFloat16);
  const auto grid = at::empty({1, 1, 1, 2}, meta);
  const int64_t int32_max = std::numeric_limits<int32_t>::max();
  // Lanes: the next power of two, at least 1 and at most 256.
  const std::pair<int64_t, int64_t> lane_cases[] = {
      {0, 1}, {1, 1}, {2, 2}, {3, 4}, {64, 64}, {65, 128}, {256, 256},
      {257, 256}, {int32_max, 256}, {std::numeric_limits<int64_t>::max(), 256},
  };
  for (const auto& [C, lanes] : lane_cases) {
    EXPECT_EQ(at::native::rocm_grid_sampler_2d_backward_lanes(C), lanes)
        << "C=" << C;
  }
  // (C, expected selection); the large C use scalar-expanded tensors.
  const std::pair<int64_t, bool> cases[] = {
      {257, true},
      {int32_max - 255, true},
      {int32_max - 254, false},
      {(int64_t{1} << 31) - 128, false},
  };
  for (const auto& [C, use_32bit] : cases) {
    const auto input = at::empty({1, 1, 1, 1}, meta).expand({1, C, 1, 1});
    const auto grad_output = at::empty({1, 1, 1, 1}, meta).expand({1, C, 1, 1});
    // The tensor-offset checks alone accept every case.
    ASSERT_TRUE(canUse32BitIndexMath(input));
    ASSERT_TRUE(canUse32BitIndexMath(grid));
    ASSERT_TRUE(canUse32BitIndexMath(grad_output));
    EXPECT_EQ(
        rocm_grid_sampler_2d_backward_channel_lane_use_32bit_index(
            input, grid, grad_output),
        use_32bit)
        << "C=" << C;
  }
  // A tensor offset beyond the 32-bit range still selects 64-bit indexing.
  const auto strided =
      at::empty_strided({1, 4, 1, 1}, {4, int64_t{1} << 31, 1, 1}, meta);
  ASSERT_FALSE(canUse32BitIndexMath(strided));
  EXPECT_FALSE(rocm_grid_sampler_2d_backward_channel_lane_use_32bit_index(
      strided, grid, at::empty({1, 4, 1, 1}, meta)));
}

namespace {
// Sets an environment variable for the guard's lifetime, then restores it.
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value)
      : name_(name), saved_(c10::utils::get_env(name)) {
    if (value) {
      c10::utils::set_env(name_, value);
    } else {
      c10::utils::unset_env(name_);
    }
  }
  ~ScopedEnv() {
    if (saved_.has_value()) {
      c10::utils::set_env(name_, saved_->c_str());
    } else {
      c10::utils::unset_env(name_);
    }
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  const char* name_;
  std::optional<std::string> saved_;
};
} // namespace

TEST(ApplyTest, GridSampler2dBackwardChannelLaneDispatchInputs) {
  const auto meta = at::TensorOptions().device(at::kMeta);
  const auto input = at::empty({1, 32, 2, 2}, meta)
                         .contiguous(at::MemoryFormat::ChannelsLast);
  const auto grid = at::empty({1, 1, 1, 2}, meta);
  const auto cpu_input = at::empty_like(input, at::device(at::kCPU));
  const auto cpu_grid = at::empty_like(grid, at::device(at::kCPU));
  const auto sparse = meta.layout(at::kSparse);
  for (const char* value : std::array<const char*, 3>{nullptr, "invalid", "1"}) {
    const ScopedEnv override("PYTORCH_ROCM_GRID_SAMPLER_CHANNEL_LANE", value);
    auto check = [](const at::Tensor& inp, const at::Tensor& g, bool eligible = false) {
      const auto dispatch = at::native::rocm_grid_sampler_2d_backward_dispatch(
          inp, g, /*interpolation_mode=*/0, /*input_requires_grad=*/true);
      EXPECT_EQ(dispatch.channel_lane, eligible);
      EXPECT_EQ(dispatch.scratch, eligible);
    };
    SCOPED_TRACE(value ? value : "unset");
    check({}, grid);
    check(input, {});
    check(at::empty(input.sizes(), sparse), grid);
    check(input, at::empty(grid.sizes(), sparse));
    check(cpu_input, cpu_grid);
    check(input, cpu_grid);
    check(cpu_input, grid);
    check(input, grid, value && std::string_view(value) == "1");
  }
}

// Both sides of the channel-parallel kernel's launch bound: HIP limits
// gridDim.x * blockDim.x to UINT32_MAX, and C = 5 uses 8 lanes, so
// (2**32 - 1) / 8 output locations is the last eligible launch and one more is
// the first ineligible one. Forcing the override selects the kernel for every
// eligible call on any architecture; channels-last input that requests
// grad_input is eligible from C = 3. Meta tensors need no storage and the
// dispatch launches nothing.
TEST(ApplyTest, GridSampler2dBackwardChannelLaneLaunchBound) {
  const ScopedEnv force("PYTORCH_ROCM_GRID_SAMPLER_CHANNEL_LANE", "1");
  const auto meta = at::TensorOptions().device(at::kMeta).dtype(at::kFloat);
  const auto input = at::empty({1, 5, 8, 8}, meta)
                         .contiguous(at::MemoryFormat::ChannelsLast);
  ASSERT_TRUE(input.is_contiguous(at::MemoryFormat::ChannelsLast));
  ASSERT_EQ(at::native::rocm_grid_sampler_2d_backward_lanes(5), 8);
  const int64_t last_eligible =
      int64_t{std::numeric_limits<uint32_t>::max()} / 8;
  ASSERT_EQ(last_eligible, 536870911);
  const auto select = [&](int64_t width) {
    return at::native::rocm_grid_sampler_2d_backward_dispatch(
        input, at::empty({1, 1, width, 2}, meta),
        /*interpolation_mode=*/0, /*input_requires_grad=*/true);
  };
  const auto last = select(last_eligible);
  EXPECT_TRUE(last.channel_lane);
  EXPECT_TRUE(last.scratch);
  const auto first_ineligible = select(last_eligible + 1);
  EXPECT_FALSE(first_ineligible.channel_lane);
  EXPECT_FALSE(first_ineligible.scratch);
}
#endif
#endif
