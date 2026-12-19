#define TORCH_ASSERT_ONLY_METHOD_OPERATORS

#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/Mxfp4MM.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstring>
#include <limits>

#if defined(AT_CUDA_MXFP4_SM12X_ENABLED)
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/numeric_types.h>
#include <cutlass/util/packed_stride.hpp>

namespace {

using Input = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
using Output = cutlass::bfloat16_t;
using Arch = cutlass::arch::Sm120;
using Operator = cutlass::arch::OpClassBlockScaledTensorOp;
using TileShape = cute::Shape<cute::Int<128>, cute::Int<128>, cute::Int<128>>;
using ClusterShape = cute::Shape<cute::Int<1>, cute::Int<1>, cute::Int<1>>;
using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    Arch, Operator, TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    float, float, Output, cutlass::layout::RowMajor, 8,
    Output, cutlass::layout::RowMajor, 8,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    Arch, Operator, Input, cutlass::layout::RowMajor, 32,
    Input, cutlass::layout::ColumnMajor, 32, float, TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename Epilogue::SharedStorage))>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<
    cute::Shape<int, int, int, int>, Mainloop, Epilogue>;

static_assert(Mainloop::SFVecSize == 32);
static_assert(alignof(Kernel::Params) >= 128);
static_assert(sizeof(Kernel::Params) + sizeof(void*) <= 4096);

struct SerializedParams {
  unsigned char bytes[sizeof(Kernel::Params)];
};

__global__ void mxfp4_initialize_params(
    SerializedParams serialized, Kernel::Params* parameters) {
  auto destination = reinterpret_cast<unsigned char*>(parameters);
  for (int offset = threadIdx.x; offset < sizeof(Kernel::Params);
       offset += blockDim.x) {
    destination[offset] = serialized.bytes[offset];
  }
  __syncthreads();
  cute::tma_descriptor_fence_release();
}

__global__
__launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void mxfp4_sm120_kernel(const Kernel::Params* parameters) {
  cute::tma_descriptor_fence_acquire(
      parameters->mainloop.tma_load_a.get_tma_descriptor());
  cute::tma_descriptor_fence_acquire(
      parameters->mainloop.tma_load_b.get_tma_descriptor());
  cute::tma_descriptor_fence_acquire(
      parameters->mainloop.tma_load_sfa.get_tma_descriptor());
  cute::tma_descriptor_fence_acquire(
      parameters->mainloop.tma_load_sfb.get_tma_descriptor());
  cute::tma_descriptor_fence_acquire(
      parameters->epilogue.tma_load_c.get_tma_descriptor());
  cute::tma_descriptor_fence_acquire(
      parameters->epilogue.tma_store_d.get_tma_descriptor());
  extern __shared__ char shared_storage[];
  Kernel operation;
  operation(*parameters, shared_storage);
}

}
#endif

namespace at::native {

bool mxfp4_sm12x_supported(c10::DeviceIndex device) {
#if defined(AT_CUDA_MXFP4_SM12X_ENABLED)
  const auto* properties = at::cuda::getDeviceProperties(device);
  if (properties->major != 12) {
    return false;
  }
#if defined(AT_CUDA_MXFP4_SM120_ENABLED)
  if (properties->minor == 0) {
    return true;
  }
#endif
#if defined(AT_CUDA_MXFP4_SM121_ENABLED)
  if (properties->minor == 1) {
    return true;
  }
#endif
#endif
  return false;
}

Tensor& scaled_mxfp4_sm120(
    const Tensor& mat_a,
    const Tensor& mat_b,
    const Tensor& scale_a,
    const Tensor& scale_b,
    Tensor& out) {
#if defined(AT_CUDA_MXFP4_SM12X_ENABLED)
  const c10::cuda::CUDAGuard device_guard(mat_a.device());
  auto properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK_NOT_IMPLEMENTED(
      mxfp4_sm12x_supported(mat_a.get_device()),
      "Native SM12 MXFP4 requires a compatible SM120/SM121 kernel image");
  TORCH_CHECK_VALUE(
      mat_a.scalar_type() == at::kFloat4_e2m1fn_x2 &&
          mat_b.scalar_type() == at::kFloat4_e2m1fn_x2,
      "mat_a and mat_b must be fp4 types");
  TORCH_CHECK_VALUE(
      scale_a.scalar_type() == at::kFloat8_e8m0fnu &&
          scale_b.scalar_type() == at::kFloat8_e8m0fnu,
      "MXFP4 scales must have dtype float8_e8m0fnu");
  TORCH_CHECK_VALUE(
      out.scalar_type() == at::kBFloat16,
      "MXFP4 on SM12 only supports BFloat16 output");
  TORCH_CHECK_VALUE(
      mat_a.dim() == 2 && mat_b.dim() == 2 && out.dim() == 2,
      "MXFP4 matrices must be two-dimensional");
  TORCH_CHECK_VALUE(
      mat_b.device() == mat_a.device() &&
          scale_a.device() == mat_a.device() &&
          scale_b.device() == mat_a.device() && out.device() == mat_a.device(),
      "MXFP4 matrices, scales and output must be on the same CUDA device");
  TORCH_CHECK_VALUE(
      mat_a.is_contiguous() && mat_b.transpose(0, 1).is_contiguous() &&
          out.is_contiguous(),
      "MXFP4 on SM12 requires row-major A, column-major B and row-major output");
  TORCH_CHECK_VALUE(
      scale_a.is_contiguous() && scale_b.is_contiguous(),
      "For Blockwise scaling both scales should be contiguous");
  const auto rows_a = mat_a.size(0);
  const auto columns_b = mat_b.size(1);
  const auto reduction = mat_a.size(1) * 2;
  TORCH_CHECK_VALUE(
      mat_a.size(1) == mat_b.size(0) && out.size(0) == rows_a &&
          out.size(1) == columns_b,
      "MXFP4 matrix and output shapes do not match");
  TORCH_CHECK_VALUE(reduction % 32 == 0,
      "MXFP4 reduction dimension must be divisible by 32");
  TORCH_CHECK_VALUE(
      rows_a <= std::numeric_limits<int>::max() &&
          columns_b <= std::numeric_limits<int>::max() &&
          reduction <= std::numeric_limits<int>::max(),
      "MXFP4 dimensions must fit in a 32-bit integer");
  const auto padded_scale_columns = ((reduction / 32 + 3) / 4) * 4;
  const auto scale_a_elements = ((rows_a + 127) / 128) * 128 * padded_scale_columns;
  const auto scale_b_elements =
      ((columns_b + 127) / 128) * 128 * padded_scale_columns;
  TORCH_CHECK_VALUE(scale_a.numel() == scale_a_elements,
      "For Blockwise scaling with SWIZZLE_32_4_4 scale_a should have ",
      scale_a_elements, " elements, got: ", scale_a.numel());
  TORCH_CHECK_VALUE(scale_b.numel() == scale_b_elements,
      "For Blockwise scaling with SWIZZLE_32_4_4 scale_b should have ",
      scale_b_elements, " elements, got: ", scale_b.numel());
  if (rows_a == 0 || columns_b == 0) {
    return out;
  }
  if (reduction == 0) {
    return out.zero_();
  }
  TORCH_CHECK_VALUE(
      reinterpret_cast<uintptr_t>(mat_a.const_data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(mat_b.const_data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(scale_a.const_data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(scale_b.const_data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(out.const_data_ptr()) % 16 == 0,
      "MXFP4 matrices, scales and output pointers must be 16-byte aligned");

  auto shape = cute::make_shape(static_cast<int>(rows_a),
      static_cast<int>(columns_b), static_cast<int>(reduction), 1);
  auto stride_a = cutlass::make_cute_packed_stride(
      typename Kernel::StrideA{}, cute::select<0, 2, 3>(shape));
  auto stride_b = cutlass::make_cute_packed_stride(
      typename Kernel::StrideB{}, cute::select<1, 2, 3>(shape));
  auto stride_output = cutlass::make_cute_packed_stride(
      typename Kernel::StrideD{}, cute::select<0, 1, 3>(shape));
  auto layout_scale_a =
      Mainloop::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(shape);
  auto layout_scale_b =
      Mainloop::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(shape);
  Kernel::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm, shape,
      {static_cast<const typename Input::DataType*>(mat_a.const_data_ptr()),
       stride_a,
       static_cast<const typename Input::DataType*>(mat_b.const_data_ptr()),
       stride_b,
       static_cast<const typename Input::ScaleFactorType*>(scale_a.const_data_ptr()),
       layout_scale_a,
       static_cast<const typename Input::ScaleFactorType*>(scale_b.const_data_ptr()),
       layout_scale_b},
      {{1.0f, 0.0f}, static_cast<const Output*>(out.const_data_ptr()),
       stride_output, static_cast<Output*>(out.mutable_data_ptr()), stride_output}};
  arguments.hw_info.device_id = mat_a.get_device();
  arguments.hw_info.sm_count = properties->multiProcessorCount;
  TORCH_CHECK_VALUE(Kernel::can_implement(arguments),
      "CUTLASS SM12 MXFP4 rejected the matrix layout or alignment");

  auto stream = at::cuda::getCurrentCUDAStream();
  const auto workspace_bytes = Kernel::get_workspace_size(arguments);
  auto workspace = at::empty(
      {static_cast<int64_t>(workspace_bytes)}, mat_a.options().dtype(at::kByte));
  auto workspace_pointer = workspace_bytes ? workspace.mutable_data_ptr() : nullptr;
  TORCH_CHECK(Kernel::initialize_workspace(arguments, workspace_pointer, stream) ==
          cutlass::Status::kSuccess,
      "CUTLASS SM12 MXFP4 workspace initialization failed");
  auto parameters = Kernel::to_underlying_arguments(arguments, workspace_pointer);
  auto parameter_storage = at::empty(
      {static_cast<int64_t>(sizeof(Kernel::Params))},
      mat_a.options().dtype(at::kByte));
  auto parameter_pointer =
      static_cast<Kernel::Params*>(parameter_storage.mutable_data_ptr());
  TORCH_INTERNAL_ASSERT(reinterpret_cast<uintptr_t>(parameter_pointer) %
          alignof(Kernel::Params) == 0);
  SerializedParams serialized;
  std::memcpy(serialized.bytes, &parameters, sizeof(parameters));
  mxfp4_initialize_params<<<1, 128, 0, stream>>>(serialized, parameter_pointer);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  C10_CUDA_CHECK(cudaFuncSetAttribute(mxfp4_sm120_kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize, Kernel::SharedStorageSize));
  mxfp4_sm120_kernel<<<Kernel::get_grid_shape(parameters),
      Kernel::get_block_shape(), Kernel::SharedStorageSize, stream>>>(parameter_pointer);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
#else
  TORCH_CHECK_NOT_IMPLEMENTED(false,
      "Native SM12 MXFP4 requires CUDA 12.8 or later and an SM12a/SM12f kernel image");
#endif
}

}
