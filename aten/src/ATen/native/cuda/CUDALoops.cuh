#pragma once

// This file provides two functions to help write GPU elementwise kernels:
//
//   gpu_kernel(TensorIterator iter, <lambda>)
//   gpu_kernel_with_scalars(TensorIterator iter, <lambda>)
//
// The gpu_kernel_with_scalars generates specializations that support a
// single scalar CPU argument, such as from `cuda_tensor + 5`. The CPU scalar
// is lifted to a kernel parameter instead of copying to device memory.
// This should be  used in conjunction with TensorIterator::allow_cpu_scalars_,
// which is the default for TensorIterator::binary_op. Otherwise, all inputs
// and the output must be on the GPU.
//
// For example, to write a reciprocal kernel for GPU float Tensors:
//
//   gpu_kernel(iter, []GPU_LAMBDA(float a) {
//    return 1.0f / a;
//   });
//
// To write a multiplication kernel for GPU float Tensors where one argument
// may be a CPU scalar:
//
//   gpu_kernel_with_scalars(iter, []GPU_LAMBDA(float a, float b) {
//     return a * b;
//   });
//
// See BinaryOpsKernel.cu for the complete implementation
//

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <optional>
#include <tuple>
#include <type_traits>

#include <ATen/ceil_div.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/detail/ROCmArch.h>
#include <ATen/detail/FunctionTraits.h>
#include <ATen/native/TensorIterator.h>
#include <c10/core/DynamicCast.h>
#include <c10/core/ScalarType.h>
#include <c10/macros/Macros.h>
#include <c10/util/CallOnce.h>
#include <c10/util/TypeCast.h>

#ifdef __NVCC__
#define ASSERT_HOST_DEVICE_LAMBDA(type)                       \
  static_assert(                                              \
      __nv_is_extended_host_device_lambda_closure_type(type), \
      #type " must be a __host__ __device__ lambda")
#else
#define ASSERT_HOST_DEVICE_LAMBDA(type)
#endif

namespace at::native {

#ifdef USE_ROCM
// Custom configuration for vectorized elementwise kernel
// with template instantiation.
namespace vectorized_templated_config {
constexpr int num_threads() {
  return 512;
}

constexpr int elems_per_thread() {
  return 32;
}

constexpr int block_work_size() {
  return elems_per_thread() * num_threads();
}
} // namespace vectorized_templated_config
#endif

template <typename args_t, size_t... Is>
constexpr auto sum_of_sizes(args_t args, std::index_sequence<Is...>) {
    if constexpr (sizeof...(Is) == 0) {
      return 0;
    } else {
      return (sizeof(std::tuple_element_t<Is, args_t>) + ...);
    }
}

template <typename args_t, size_t... Is>
constexpr size_t max_of_sizes(args_t, std::index_sequence<Is...>) {
  size_t max_size = 0;
  ((max_size = std::max(max_size, sizeof(std::tuple_element_t<Is, args_t>))),
   ...);
  return max_size;
}

#ifdef USE_ROCM
template <int io_sizes>
constexpr auto elems_per_thread(){
  if constexpr (io_sizes == 1) {
    return 16;
  } else if constexpr (io_sizes < 4) {
    return 8;
  } else {
    return 4;
  }
}
#else
template <int io_sizes>
constexpr auto elems_per_thread(){
  if constexpr (io_sizes == 1) {
    return 16;
  } else {
    return 8;
  }
}

// Rubin (SM 10.7) supports 1024 resident threads per SM. Target 128 bytes of
// input per thread to keep roughly 128 KiB in flight per SM.
template <size_t input_size>
constexpr auto elems_per_thread_128b(size_t output_size) {
  if constexpr (input_size == 0) {
    // note: without inputs, we simply double the number of elements per thread
    // for SM 10.7 as there are half the number of threads per SM compared
    // to previous generations.
    return output_size == 1 ? 32 : 16;
  } else if constexpr (input_size >= 128) {
    return 1;
  } else {
    constexpr auto rounded_input_size = std::bit_ceil(input_size);
    return static_cast<int>(128 / rounded_input_size);
  }
}
#endif


//thread work size of 8 regresses the perf of elementwise kernel on cuda
//this doesn't change ROCm behavior as thread_work_size is already 4 on ROCm
constexpr int elementwise_thread_work_size() {return 4;}
constexpr int elementwise_block_work_size() {
  return elementwise_thread_work_size() * num_threads();
}

#ifdef USE_ROCM
template <typename args_t, size_t... Is>
constexpr auto input_size(args_t args, std::index_sequence<Is...>) {
  if constexpr (sizeof...(Is) == 0) {
    return 0;
  } else {
    return sizeof(std::tuple_element_t<0, args_t>);
  }
}

template <int vec_size, int io_size>
constexpr auto calc_optimal_vec_size() {
  static_assert(vec_size != 0);
  static_assert(io_size != 0);
  if constexpr (io_size == 1 && vec_size >= 16) {
    return 16;
  } else if constexpr (io_size <= 2 && vec_size >= 8) {
    return 8;
  } else if constexpr (io_size <= 4 && vec_size >= 4) {
    return 4;
  } else if constexpr (vec_size >= 4) {
    return 4;
  } else if constexpr (vec_size >= 2) {
    return 2;
  } else {
    return 1;
  }
}
#endif

template <typename func_t>
constexpr auto calc_io_size(){
  using traits = function_traits<func_t>;
  using args_t = typename traits::ArgsTuple;
#ifdef USE_ROCM
  constexpr auto input_size = at::native::input_size(args_t{}, std::make_index_sequence<std::tuple_size_v<args_t>>{});
  constexpr auto output_size = sizeof(typename traits::result_type);
  return (input_size > 0) ? ((input_size < output_size) ? input_size : output_size) : output_size;
#else
  constexpr auto input_size = at::native::sum_of_sizes(args_t{}, std::make_index_sequence<std::tuple_size_v<args_t>>{});
  constexpr auto output_size = sizeof(typename traits::result_type);
  return input_size + output_size;
#endif
}

#ifdef USE_ROCM
// Work per thread of vectorized_elementwise_kernel_multi_vector, launched
// instead of vectorized_elementwise_kernel for large launches on gfx1250:
// kMultiVectorsPerThread vectors of kMultiVectorBytes of the widest operand, or
// elems_per_thread() if that is more. elems_per_thread() is sized by
// calc_io_size() (on ROCm the smaller of the first input and the output): one
// 16-byte vector for 2- and 4-byte sizes, which on gfx1250 (wave32) keeps too
// few bytes in flight per thread.
constexpr int kMultiVectorBytes = 16;
constexpr int kMultiVectorsPerThread = 2;
// Launches with fewer elements per CU keep elems_per_thread(): their grid is
// too small to hide latency with fewer, larger blocks.
constexpr int64_t kMultiVectorMinNumelPerCU = 32768;

// Elements of the widest operand in one kMultiVectorBytes vector.
template <typename func_t>
constexpr int multi_vector_vec_size() {
  using traits = function_traits<func_t>;
  using args_t = typename traits::ArgsTuple;
  constexpr size_t widest_size = std::max(
      max_of_sizes(args_t{}, std::make_index_sequence<std::tuple_size_v<args_t>>{}),
      sizeof(typename traits::result_type));
  return widest_size >= kMultiVectorBytes ? 1 : kMultiVectorBytes / widest_size;
}

template <typename func_t>
constexpr int multi_vector_elems_per_thread() {
  return std::max<int>(elems_per_thread<calc_io_size<func_t>()>(), kMultiVectorsPerThread * multi_vector_vec_size<func_t>());
}

// Whether vectorized_elementwise_kernel_multi_vector<vec_size, func_t> is
// instantiated: it must do more work per thread than elems_per_thread(), and
// vec_size must be one full kMultiVectorBytes vector of the widest operand
// (smaller vectors, from misaligned operands, keep vectorized_elementwise_kernel).
// 1-byte calc_io_size() functors (32 elements per thread) are excluded because
// they measured slower than one vector per thread.
template <typename func_t, int vec_size>
constexpr bool has_multi_vector_kernel() {
  constexpr auto io_size = calc_io_size<func_t>();
  return io_size > 1 && vec_size == multi_vector_vec_size<func_t>() &&
      multi_vector_elems_per_thread<func_t>() != elems_per_thread<io_size>();
}

// Per-device inputs of the tws choice in launch_vectorized_kernel, read once
// per device. Non-template, so one cache serves every functor.
struct MultiVectorDeviceInfo {
  // Smallest launch that gets vectorized_elementwise_kernel_multi_vector;
  // INT64_MAX off gfx1250.
  int64_t min_numel;
  bool is_gfx942;
};

inline const MultiVectorDeviceInfo& multi_vector_device_info(
    c10::DeviceIndex device) {
  TORCH_INTERNAL_ASSERT(device >= 0 && device < C10_COMPILE_TIME_MAX_GPUS);
  static std::array<c10::once_flag, C10_COMPILE_TIME_MAX_GPUS> once_flags;
  static std::array<MultiVectorDeviceInfo, C10_COMPILE_TIME_MAX_GPUS> infos{};
  c10::call_once(once_flags[device], [device] {
    const auto& hooks = at::detail::getCUDAHooks();
    infos[device].min_numel = at::cuda::detail::is_gfx1250(device)
        ? kMultiVectorMinNumelPerCU *
            at::cuda::getDeviceProperties(device)->multiProcessorCount
        : std::numeric_limits<int64_t>::max();
    infos[device].is_gfx942 = hooks.isGPUArch({"gfx942"}, device);
  });
  return infos[device];
}
#endif

#ifndef USE_ROCM
// To save on binary size of libtorch_cuda.so, we split the vectorized_elementwise_kernel
// into three: one targeting 128 bytes per thread (and only vec_size=8), one for
// vec_size=8, and one for vec_size=[2, 4]. vec_size=8 is only used on sm_90
// and sm_10x, and the 128-byte-per-thread configuration is only used on sm_10x.
template <int vec_size, int tws, typename func_t, typename array_t>
__forceinline__ __device__ void vectorized_elementwise_kernel_impl(
    int N,
    func_t f,
    array_t data) {
  using traits = function_traits<func_t>;
  static_assert(tws > 0, "Thread work size must be positive");
  constexpr int bws = tws * num_threads();
  int remaining = N - bws * blockIdx.x;

  // The compiler generally preserves source order, so keep the hot path first
  // to improve instruction cache use.
  if (remaining >= bws) {
    elementwise_kernel_helper(
        f, memory::policies::vectorized<vec_size, array_t, tws>(data));
  } else {
    auto input_calc = TrivialOffsetCalculator<traits::arity>();
    auto output_calc = TrivialOffsetCalculator<1>();
    auto loader = memory::LoadWithoutCast();
    auto storer = memory::StoreWithoutCast();
    auto policy = memory::policies::unroll<
        array_t,
        decltype(input_calc),
        decltype(output_calc),
        memory::LoadWithoutCast,
        memory::StoreWithoutCast,
        tws>(data, remaining, input_calc, output_calc, loader, storer);
    elementwise_kernel_helper(f, policy);
  }
}

template <
    int vec_size,
    typename func_t,
    typename array_t,
    bool use_128b_tws = false>
C10_LAUNCH_BOUNDS_1(num_threads())
__global__ void vectorized_elementwise_kernel(int N, func_t f, array_t data) {
  if constexpr (vec_size == 8 && use_128b_tws) {
#if __CUDA_ARCH__ / 100 == 10
    using output_t = typename function_traits<func_t>::result_type;
    constexpr auto input_size = calc_io_size<func_t>() - sizeof(output_t);
    constexpr auto tws_128b = elems_per_thread_128b<input_size>(sizeof(output_t));
    vectorized_elementwise_kernel_impl<vec_size, tws_128b>(N, f, data);
#else
    CUDA_KERNEL_ASSERT(
        false &&
        "Fatal! vectorized_elementwise_kernel<8,...> with 128-byte-per-thread "
        "work size supports only sm_10x. Please report an issue on GitHub.");
#endif
  } else if constexpr (vec_size == 8) {
#if __CUDA_ARCH__ / 100 == 9 || __CUDA_ARCH__ / 100 == 10
    constexpr auto io_size = calc_io_size<func_t>();
    constexpr auto tws = elems_per_thread<io_size>();
    vectorized_elementwise_kernel_impl<vec_size, tws>(N, f, data);
#else
    CUDA_KERNEL_ASSERT(
      false && "Fatal! vectorized_elementwise_kernel<8,...> supports only "
      "sm_90 and sm_10x. Please report an issue on GitHub.");
#endif // __CUDA_ARCH__ / 100 == 9 || __CUDA_ARCH__ / 100 == 10
  } else {
    constexpr auto io_size = calc_io_size<func_t>();
    constexpr auto tws = elems_per_thread<io_size>();
    vectorized_elementwise_kernel_impl<vec_size, tws>(N, f, data);
  }
}

#else // USE_ROCM
// Trivial offsets plus a constant shift, so the remainder block of a wide
// block_work_size can be processed with a narrower unroll policy.
template <int NARGS>
struct ShiftedTrivialOffsetCalculator {
  using offset_type = std::array<uint32_t, std::max<int>(NARGS, 1)>;
  uint32_t shift;

  C10_HOST_DEVICE offset_type get(uint32_t linear_idx) const {
    offset_type offsets;
#pragma unroll
    for (int arg = 0; arg < NARGS; arg++) {
      offsets[arg] = linear_idx + shift;
    }
    return offsets;
  }
};

template <
    int tws,
    int nt = num_threads(),
    bool reverted_idx = false,
    typename loader_t = memory::LoadWithoutCast,
    typename storer_t = memory::StoreWithoutCast,
    typename func_t,
    typename array_t>
__device__ inline void unrolled_remainder(func_t f, array_t data, int remaining, uint32_t shift) {
  using traits = function_traits<func_t>;
  auto input_calc = ShiftedTrivialOffsetCalculator<traits::arity>{shift};
  auto output_calc = ShiftedTrivialOffsetCalculator<1>{shift};
  auto policy = memory::policies::unroll_base<
      nt,
      array_t,
      decltype(input_calc),
      decltype(output_calc),
      loader_t,
      storer_t,
      tws>(data, remaining, input_calc, output_calc, loader_t(), storer_t());
  elementwise_kernel_helper<reverted_idx>(f, policy);
}

template <int vec_size, int tws, typename func_t, typename array_t>
__forceinline__ __device__ void vectorized_elementwise_kernel_impl(int N, func_t f, array_t data) {
  using traits = function_traits<func_t>;
  constexpr auto io_size = calc_io_size<func_t>();
  constexpr int bws = tws * num_threads();
  int remaining = N - bws * blockIdx.x;

  // The unroll policy guards every element, so with a large tws a short
  // remainder pays for many empty steps. Use a narrower unroll when it fits.
  // Not narrower than 4: with a single functor call per thread the compiler
  // emits different floating-point code for some ops (atan2, complex pow), and
  // results would depend on n.
  constexpr int nt = num_threads();
  if (tws > 4 && remaining <= 4 * nt) {
    unrolled_remainder<4>(f, data, remaining, (bws - 4 * nt) * blockIdx.x);
  } else if (remaining < bws) { // if this block handles the reminder,
                                       // just do a naive unrolled loop
    auto input_calc = TrivialOffsetCalculator<traits::arity>();
    auto output_calc = TrivialOffsetCalculator<1>();
    auto loader = memory::LoadWithoutCast();
    auto storer = memory::StoreWithoutCast();
    auto policy = memory::policies::unroll<
        array_t,
        decltype(input_calc),
        decltype(output_calc),
        memory::LoadWithoutCast,
        memory::StoreWithoutCast,
        tws>(
        data, remaining, input_calc, output_calc, loader, storer);
    elementwise_kernel_helper(f, policy);
  } else { // if this block has a full `block_work_size` data to handle, use
           // vectorized memory access
    constexpr auto optimal_vec_size = calc_optimal_vec_size<vec_size, io_size>();
    elementwise_kernel_helper(
        f, memory::policies::vectorized<optimal_vec_size, array_t, tws>(data));
  }
}

template <int vec_size, typename func_t, typename array_t>
C10_LAUNCH_BOUNDS_1(num_threads())
__global__ void vectorized_elementwise_kernel(int N, func_t f, array_t data) {
  constexpr auto io_size = calc_io_size<func_t>();
  constexpr auto tws_942 = 16;
  constexpr auto tws = elems_per_thread<io_size>();
  if (__builtin_amdgcn_processor_is("gfx942"))
    return vectorized_elementwise_kernel_impl<vec_size, tws_942>(N, f, data);

  vectorized_elementwise_kernel_impl<vec_size, tws>(N, f, data);
}

// Launched only on gfx1250, by launch_rocm_vectorized_elementwise_kernel.
template <int vec_size, typename func_t, typename array_t>
C10_LAUNCH_BOUNDS_1(num_threads())
__global__ void vectorized_elementwise_kernel_multi_vector(int N, func_t f, array_t data) {
#if defined(__gfx1250__) || defined(__gfx1250_strict__) || defined(__SPIRV__)
  vectorized_elementwise_kernel_impl<vec_size, multi_vector_elems_per_thread<func_t>()>(N, f, data);
#else
  CUDA_KERNEL_ASSERT(
      false &&
      "Fatal! vectorized_elementwise_kernel_multi_vector supports only gfx1250. "
      "Please report an issue on GitHub.");
#endif
}

// multi_vector: launch_vectorized_kernel sized the grid for
// multi_vector_elems_per_thread(); it sets it only if the functor has the kernel.
template <int vec_size, typename func_t, typename array_t>
static inline void launch_rocm_vectorized_elementwise_kernel(
    int64_t grid,
    cudaStream_t stream,
    int N,
    const func_t& f,
    const array_t& data,
    bool multi_vector) {
  if constexpr (has_multi_vector_kernel<func_t, vec_size>()) {
    if (multi_vector) {
      vectorized_elementwise_kernel_multi_vector<vec_size, func_t, array_t>
          <<<grid, num_threads(), 0, stream>>>(N, f, data);
      return;
    }
  }
  vectorized_elementwise_kernel<vec_size, func_t, array_t>
      <<<grid, num_threads(), 0, stream>>>(N, f, data);
}
#endif // USE_ROCM

template <
    typename func_t,
    typename array_t,
    int elems_per_thread,
    typename inp_calc_t,
    typename out_calc_t,
    typename loader_t,
    typename storer_t>
C10_LAUNCH_BOUNDS_1(num_threads())
__global__ void unrolled_elementwise_kernel(
    int N,
    func_t f,
    array_t data,
    inp_calc_t ic,
    out_calc_t oc,
    loader_t l,
    storer_t s) {
  int remaining = N - elems_per_thread * num_threads() * blockIdx.x;
  auto policy = memory::policies::
      unroll<array_t, inp_calc_t, out_calc_t, loader_t, storer_t, elems_per_thread>(
          data, remaining, ic, oc, l, s);
  elementwise_kernel_helper(f, policy);
}

// this function assume trivial 1d and no dynamic casting
template <typename func_t, typename array_t>
static inline void launch_vectorized_kernel(
    int64_t N,
    const func_t& f,
    array_t data) {
  TORCH_INTERNAL_ASSERT(N > 0 && N <= std::numeric_limits<int32_t>::max());
  using traits = function_traits<func_t>;
  constexpr auto io_size = calc_io_size<func_t>();
  auto stream = at::cuda::getCurrentCUDAStream();
#ifdef USE_ROCM
  int vec_size = memory::can_vectorize_up_to<func_t>(data);
  c10::DeviceIndex curDevice = -1;
  AT_CUDA_CHECK(c10::cuda::GetDevice(&curDevice));
  const auto& device_info = multi_vector_device_info(curDevice);
  // Similar check in vectorized_elementwise_kernel() as well. Both should be in sync.
  int tws = device_info.is_gfx942 ? 16 : elems_per_thread<io_size>();
  bool multi_vector = false;
  constexpr int multi_vec_size = multi_vector_vec_size<func_t>();
  if constexpr (has_multi_vector_kernel<func_t, multi_vec_size>()) {
    constexpr int multi_tws = multi_vector_elems_per_thread<func_t>();
    // A last block of more than 4 * num_threads() elements that is not full
    // takes the per-element unroll path of vectorized_elementwise_kernel_impl
    // (any tws > 4). With 16 elements per thread that path measured slower
    // than the larger blocks save, so those sizes keep elems_per_thread(); with
    // 8 the larger blocks measured faster even then.
    multi_vector = vec_size == multi_vec_size &&
        N >= device_info.min_numel &&
        (multi_tws <= 8 || N % (multi_tws * num_threads()) <= 4 * num_threads());
    if (multi_vector) {
      tws = multi_tws;
    }
  }
#else
  using cpp_type = typename function_traits<func_t>::result_type;
  const uint16_t max_vec_size = memory::can_vectorize_up_to<func_t>(data);
  uint16_t vec_size = 16 / static_cast<uint16_t>(sizeof(cpp_type));
  cudaDeviceProp* p = at::cuda::getDeviceProperties(stream.device().index());
  // Empirical benchmarking set this threshold; retain the existing path for
  // smaller workloads to avoid performance regressions
  // (the larger thread work size decreases thread level parallelism,
  // which is important for small footprints).
  constexpr int64_t min_sm107_io_size = 16 * 1024 * 1024;
  const bool use_sm107_optimizations =
      p->major == 10 && p->minor == 7 && N * io_size >= min_sm107_io_size;
  if (use_sm107_optimizations) {
    using args_t = typename function_traits<func_t>::ArgsTuple;
    constexpr auto max_input_size = at::native::max_of_sizes(
        args_t{}, std::make_index_sequence<std::tuple_size_v<args_t>>{});
    vec_size = 32 / static_cast<uint16_t>(std::max(sizeof(cpp_type), max_input_size));
  }
  vec_size = std::min<uint16_t>(vec_size, max_vec_size);
  // due to excessive binary size the `vectorized_elementwise_kernel` of
  // the size 8 is compiled for sm_90 and sm_10x only.
  // TODO: Lift this limitation when CUDA 12.x support is fully dropped
  if (p->major != 9 && p->major != 10) {
    vec_size = std::min<uint16_t>(vec_size, 4);
  }
#if !defined(CUDA_VERSION) || CUDA_VERSION < 12080
  if constexpr (sizeof(cpp_type) < 2) {
    vec_size = std::min<uint16_t>(vec_size, 4);
  }
#endif
  int tws = elems_per_thread<io_size>();
  constexpr auto input_size = io_size - sizeof(cpp_type);
  constexpr auto tws_128b = elems_per_thread_128b<input_size>(sizeof(cpp_type));
  if (tws_128b >= 8 && use_sm107_optimizations && vec_size == 8) {
    tws = tws_128b;
  }
#endif
  int bws = tws * num_threads();
  int64_t grid = (N + bws - 1) / bws;
  switch (vec_size) {
#ifdef USE_ROCM
    case 16:
      launch_rocm_vectorized_elementwise_kernel<16>(grid, stream, N, f, data, multi_vector);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      break;
#endif
    case 8:
#ifdef USE_ROCM
      launch_rocm_vectorized_elementwise_kernel<8>(grid, stream, N, f, data, multi_vector);
#else
      if (use_sm107_optimizations) {
        vectorized_elementwise_kernel<8, func_t, array_t, tws_128b >= 8>
            <<<grid, num_threads(), 0, stream>>>(N, f, data);
      } else {
        vectorized_elementwise_kernel<8, func_t, array_t>
            <<<grid, num_threads(), 0, stream>>>(N, f, data);
      }
#endif
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      break;
    case 4:
#ifdef USE_ROCM
      launch_rocm_vectorized_elementwise_kernel<4>(grid, stream, N, f, data, multi_vector);
#else
      vectorized_elementwise_kernel<4, func_t, array_t>
          <<<grid, num_threads(), 0, stream>>>(N, f, data);
#endif
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      break;
    case 2:
#ifdef USE_ROCM
      launch_rocm_vectorized_elementwise_kernel<2>(grid, stream, N, f, data, multi_vector);
#else
      vectorized_elementwise_kernel<2, func_t, array_t>
          <<<grid, num_threads(), 0, stream>>>(N, f, data);
#endif
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      break;
    case 1: {
      auto input_calc = TrivialOffsetCalculator<traits::arity>();
      auto output_calc = TrivialOffsetCalculator<1>();
      auto loader = memory::LoadWithoutCast();
      auto storer = memory::StoreWithoutCast();
      int64_t grid_unrolled = (N + elementwise_block_work_size() - 1) / elementwise_block_work_size();
      unrolled_elementwise_kernel<func_t, array_t, elementwise_thread_work_size()>
          <<<grid_unrolled, num_threads(), 0, stream>>>(
              N, f, data, input_calc, output_calc, loader, storer);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      break;
    }
    default:
      TORCH_INTERNAL_ASSERT(false, "Unexpected vectorization size");
  }
}

#ifdef USE_ROCM
// Vectorized kernel for 2-D elementwise iterations in which the output is
// contiguous along the inner dim and every input is either contiguous or
// broadcast (stride 0) along it, e.g. a bias add `[N] + [M, N]` or
// `where(cond[M, 1], x, y)`. gpu_kernel_impl_nocast uses it only on gfx1250
// (wave32), where the per-element OffsetCalculator kernel's narrow scalar
// accesses are limited by the memory instruction rate.
//
// Launch geometry: the output is split into vectors of
// kInnerBroadcastVectorBytes (inner_broadcast_vec_size elements of the widest
// operand; 8 bytes for 1-byte operands whose rows do not allow 16). Each of
// the num_threads() threads of a block handles up to thread_work_size()
// vectors; inner_broadcast_grid chooses the vectors per block.
// One IntDivider divmod turns a vector index into (row, vector within the row);
// a contiguous operand loads one vector, a broadcast operand loads one scalar.

// Bytes per vectorized load and store, the widest memory::aligned_vector access.
constexpr int kInnerBroadcastVectorBytes = 16;

// Elements per vector: kInnerBroadcastVectorBytes over the widest operand (1 if
// it is that wide).
template <typename func_t>
constexpr int inner_broadcast_vec_size() {
  using traits = function_traits<func_t>;
  using args_t = typename traits::ArgsTuple;
  constexpr size_t widest = std::max(
      sizeof(typename traits::result_type),
      max_of_sizes(args_t{}, std::make_index_sequence<std::tuple_size_v<args_t>>{}));
  return widest >= kInnerBroadcastVectorBytes ? 1 : static_cast<int>(kInnerBroadcastVectorBytes / widest);
}

// Functors that take the inner-broadcast kernels: binary functors whose inputs
// and output are one type T (bool, Half, BFloat16 or float; e.g. add, mul, div,
// logical and bitwise ops on masks) and where-shaped (bool, T, T) -> T
// functors, with at least 4 elements per vector. 8-byte operands (2 per
// vector) measured slower than the OffsetCalculator kernel; other functors are
// left out to bound the number of kernel instantiations.
template <typename func_t>
constexpr bool use_inner_broadcast_kernels() {
  using traits = function_traits<func_t>;
  using out_t = typename traits::result_type;
  if constexpr (inner_broadcast_vec_size<func_t>() < 4) {
    return false;
  } else if constexpr (traits::arity == 2) {
    using a_t = std::decay_t<typename traits::template arg<0>::type>;
    using b_t = std::decay_t<typename traits::template arg<1>::type>;
    return std::is_same_v<a_t, out_t> && std::is_same_v<b_t, out_t> &&
        (std::is_same_v<out_t, bool> || std::is_same_v<out_t, c10::Half> ||
         std::is_same_v<out_t, c10::BFloat16> || std::is_same_v<out_t, float>);
  } else if constexpr (traits::arity == 3) {
    using cond_t = std::decay_t<typename traits::template arg<0>::type>;
    using a_t = std::decay_t<typename traits::template arg<1>::type>;
    using b_t = std::decay_t<typename traits::template arg<2>::type>;
    return std::is_same_v<cond_t, bool> && std::is_same_v<a_t, out_t> && std::is_same_v<b_t, out_t>;
  } else {
    return false;
  }
}

// Blocks of num_threads() threads that one CU runs at a time.
constexpr int64_t kInnerBroadcastBlocksPerCU = 8;

// kInnerBroadcastBlocksPerCU blocks per CU of `device` (the blocks the device
// runs at a time) on gfx1250, 0 elsewhere (the inner-broadcast kernels are not
// launched); read once per device.
inline int64_t inner_broadcast_resident_blocks(c10::DeviceIndex device) {
  TORCH_INTERNAL_ASSERT(device >= 0 && device < C10_COMPILE_TIME_MAX_GPUS);
  static std::array<c10::once_flag, C10_COMPILE_TIME_MAX_GPUS> once_flags;
  static std::array<int64_t, C10_COMPILE_TIME_MAX_GPUS> resident_blocks{};
  c10::call_once(once_flags[device], [device] {
    resident_blocks[device] = at::cuda::detail::is_gfx1250(device)
        ? kInnerBroadcastBlocksPerCU * at::cuda::getDeviceProperties(device)->multiProcessorCount
        : 0;
  });
  return resident_blocks[device];
}

// Vectors per block of the inner-broadcast kernels, packed into one 32-bit
// kernel argument: blocks [0, tail_block) take vecs_per_thread * num_threads()
// vectors each, the blocks after them tail_vecs_per_thread * num_threads()
// (the last one possibly fewer). A grid has fewer than 2^24 blocks because
// num_vectors fits in 32 bits and every block takes at least num_threads().
struct InnerBroadcastBlocks {
  uint32_t tail_block : 24;
  uint32_t vecs_per_thread : 4;
  uint32_t tail_vecs_per_thread : 4;
};

struct InnerBroadcastGrid {
  int64_t blocks;
  InnerBroadcastBlocks block_vecs;
};

// Each thread takes thread_work_size() vectors, halved (to 2, then 1) while the
// grid would have fewer than resident_blocks blocks: with so few blocks the
// per-thread load latency dominates. The vectors left after the whole rounds of
// resident_blocks blocks are split over up to resident_blocks blocks of the
// fewest multiples of num_threads() vectors, so that the last round does not
// run a few full-length blocks on a mostly idle GPU.
inline InnerBroadcastGrid inner_broadcast_grid(int64_t num_vectors, int64_t resident_blocks) {
  int64_t vecs_per_block = block_work_size();
  while (vecs_per_block > num_threads() && num_vectors < resident_blocks * vecs_per_block) {
    vecs_per_block /= 2;
  }
  const int64_t full_blocks = num_vectors / (resident_blocks * vecs_per_block) * resident_blocks;
  const int64_t rest = num_vectors - full_blocks * vecs_per_block;
  int64_t tail_vecs_per_block = vecs_per_block;
  if (full_blocks > 0 && rest > 0) {
    const int64_t per_block = at::ceil_div(rest, resident_blocks);
    tail_vecs_per_block = std::min(vecs_per_block, at::ceil_div(per_block, int64_t{num_threads()}) * num_threads());
  }
  const InnerBroadcastBlocks block_vecs{static_cast<uint32_t>(full_blocks), static_cast<uint32_t>(vecs_per_block / num_threads()), static_cast<uint32_t>(tail_vecs_per_block / num_threads())};
  return {full_blocks + at::ceil_div(rest, tail_vecs_per_block), block_vecs};
}

template <int vec, typename traits, size_t I, typename args_t>
__device__ __forceinline__ void inner_broadcast_load_arg(args_t (&args)[vec], const char* row_base, bool broadcast, uint32_t vec_in_row) {
  using arg_t = std::tuple_element_t<I, typename traits::ArgsTuple>;
  if (broadcast) {
    const arg_t s = c10::load<arg_t>(reinterpret_cast<const arg_t*>(row_base));
#pragma unroll
    for (int j = 0; j < vec; j++) {
      std::get<I>(args[j]) = s;
    }
  } else {
    const auto v = memory::load_vector<vec>(reinterpret_cast<const arg_t*>(row_base), vec_in_row);
#pragma unroll
    for (int j = 0; j < vec; j++) {
      std::get<I>(args[j]) = v.val[j];
    }
  }
}

template <int vec, typename traits, typename args_t, typename array_t, size_t N, size_t... I>
__device__ __forceinline__ void inner_broadcast_load_args(args_t (&args)[vec], const array_t& data, const std::array<uint32_t, N>& row_strides, uint32_t broadcast_mask, uint32_t row, uint32_t vec_in_row, std::index_sequence<I...>) {
  (inner_broadcast_load_arg<vec, traits, I>(args, data[I + 1] + row * row_strides[I + 1], (broadcast_mask >> I) & 1u, vec_in_row), ...);
}

// data[0] is the output; bit i of broadcast_mask marks input i (data[i + 1]) as
// broadcast along the inner dim; row_strides are in bytes.
template <int vec, typename func_t, typename array_t, size_t N>
C10_LAUNCH_BOUNDS_1(num_threads())
__global__ void inner_broadcast_vectorized_elementwise_kernel(uint32_t num_vectors, InnerBroadcastBlocks block_vecs, at::cuda::detail::IntDivider<uint32_t> vecs_per_row, func_t f, array_t data, std::array<uint32_t, N> row_strides, uint32_t broadcast_mask) {
  // Launched only on gfx1250.
#if defined(__gfx1250__) || defined(__gfx1250_strict__) || defined(__SPIRV__)
  using traits = function_traits<func_t>;
  using args_t = typename traits::ArgsTuple;
  using out_t = typename traits::result_type;
  const uint32_t block = blockIdx.x;
  const uint32_t tail_block = block_vecs.tail_block;
  const uint32_t head = std::min(block, tail_block);
  const uint32_t block_start = (head * block_vecs.vecs_per_thread + (block - head) * block_vecs.tail_vecs_per_thread) * num_threads();
  const uint32_t block_end = std::min(num_vectors, block_start + (block < tail_block ? block_vecs.vecs_per_thread : block_vecs.tail_vecs_per_thread) * num_threads());
  uint32_t vec_idx = block_start + threadIdx.x;
#pragma unroll
  for (int i = 0; i < thread_work_size(); i++, vec_idx += num_threads()) {
    if (vec_idx >= block_end) {
      return;
    }
    const auto pos = vecs_per_row.divmod(vec_idx);
    args_t args[vec];
    inner_broadcast_load_args<vec, traits>(args, data, row_strides, broadcast_mask, pos.div, pos.mod, std::make_index_sequence<traits::arity>{});
    memory::aligned_vector<out_t, vec> out;
#pragma unroll
    for (int j = 0; j < vec; j++) {
      out.val[j] = c10::guts::apply(f, args[j]);
    }
    reinterpret_cast<memory::aligned_vector<out_t, vec>*>(data[0] + pos.div * row_strides[0])[pos.mod] = out;
  }
#else
  CUDA_KERNEL_ASSERT(false && "inner_broadcast_vectorized_elementwise_kernel is gfx1250-only");
#endif
}

// True if the iteration is 2-D and non-empty with the inner size a multiple of
// the vector size, every row stride fits in 32 bits, and the output and every
// non-broadcast input are contiguous along the inner dim with base pointer and
// row stride multiples of the vector size in bytes.
template <typename func_t, int vec = inner_broadcast_vec_size<func_t>(), typename array_t>
static inline bool can_use_inner_broadcast_vectorized(const TensorIteratorBase& iter, const array_t& data) {
  using traits = function_traits<func_t>;
  static_assert(traits::arity > 0 && vec >= 2);
  if (iter.ndim() != 2 || iter.numel() == 0 || iter.shape()[0] % vec != 0) {
    return false;
  }
  for (int i = 0; i < traits::arity + 1; i++) {
    const int64_t elem_size = iter.element_size(i);
    const int64_t inner_stride = iter.strides(i)[0];
    const int64_t row_stride = iter.strides(i)[1];
    if (row_stride < 0 || row_stride > std::numeric_limits<uint32_t>::max()) {
      return false;
    }
    const bool broadcast_input = i > 0 && inner_stride == 0;
    const int64_t vector_bytes = vec * elem_size;
    if (!broadcast_input && (inner_stride != elem_size || row_stride % vector_bytes != 0 || reinterpret_cast<uintptr_t>(data[i]) % vector_bytes != 0)) {
      return false;
    }
  }
  return true;
}

// Requires can_use_inner_broadcast_vectorized(iter, data); resident_blocks is
// inner_broadcast_resident_blocks(device).
template <typename func_t, int vec = inner_broadcast_vec_size<func_t>(), typename array_t>
static inline void launch_inner_broadcast_vectorized_kernel(const TensorIteratorBase& iter, const func_t& f, const array_t& data, int64_t resident_blocks) {
  using traits = function_traits<func_t>;
  static_assert(traits::arity > 0 && vec >= 2);
  constexpr int ntensors = traits::arity + 1;
  uint32_t broadcast_mask = 0;
  std::array<uint32_t, ntensors> row_strides;
  for (int i = 0; i < ntensors; i++) {
    row_strides[i] = static_cast<uint32_t>(iter.strides(i)[1]);
    if (i > 0 && iter.strides(i)[0] == 0) {
      broadcast_mask |= 1u << (i - 1);
    }
  }
  const int64_t num_vectors = iter.numel() / vec;
  const auto grid = inner_broadcast_grid(num_vectors, resident_blocks);
  auto stream = at::cuda::getCurrentCUDAStream();
  inner_broadcast_vectorized_elementwise_kernel<vec, func_t, array_t, ntensors><<<grid.blocks, num_threads(), 0, stream>>>(
      static_cast<uint32_t>(num_vectors), grid.block_vecs, at::cuda::detail::IntDivider<uint32_t>(static_cast<uint32_t>(iter.shape()[0] / vec)), f, data, row_strides, broadcast_mask);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// N-D variant for iterations with more than two dims after coalescing, e.g. a
// condition broadcast along a middle dim or `[M, 4, 4, 1] * [M, 1, 4, C]`.
// Same operand rules, vector size and launch geometry as the 2-D kernel; the
// iterator's OffsetCalculator with dim 0 counted in vectors turns a vector
// index into per-tensor byte offsets, one divmod chain per vector.
template <int vec, typename traits, typename args_t, typename array_t, typename offsets_t, size_t... I>
__device__ __forceinline__ void inner_broadcast_nd_load_args(args_t (&args)[vec], const array_t& data, const offsets_t& offsets, uint32_t broadcast_mask, std::index_sequence<I...>) {
  (inner_broadcast_load_arg<vec, traits, I>(args, data[I + 1] + offsets[I + 1], (broadcast_mask >> I) & 1u, 0), ...);
}

// data[0] is the output; bit i of broadcast_mask marks input i (data[i + 1]) as
// broadcast along the inner dim.
template <int vec, typename func_t, typename array_t, typename offset_calc_t>
C10_LAUNCH_BOUNDS_1(num_threads())
__global__ void inner_broadcast_vectorized_nd_elementwise_kernel(uint32_t num_vectors, InnerBroadcastBlocks block_vecs, func_t f, array_t data, offset_calc_t offset_calc, uint32_t broadcast_mask) {
  // Launched only on gfx1250.
#if defined(__gfx1250__) || defined(__gfx1250_strict__) || defined(__SPIRV__)
  using traits = function_traits<func_t>;
  using args_t = typename traits::ArgsTuple;
  using out_t = typename traits::result_type;
  const uint32_t block = blockIdx.x;
  const uint32_t tail_block = block_vecs.tail_block;
  const uint32_t head = std::min(block, tail_block);
  const uint32_t block_start = (head * block_vecs.vecs_per_thread + (block - head) * block_vecs.tail_vecs_per_thread) * num_threads();
  const uint32_t block_end = std::min(num_vectors, block_start + (block < tail_block ? block_vecs.vecs_per_thread : block_vecs.tail_vecs_per_thread) * num_threads());
  uint32_t vec_idx = block_start + threadIdx.x;
#pragma unroll
  for (int i = 0; i < thread_work_size(); i++, vec_idx += num_threads()) {
    if (vec_idx >= block_end) {
      return;
    }
    const auto offsets = offset_calc.get(vec_idx);
    args_t args[vec];
    inner_broadcast_nd_load_args<vec, traits>(args, data, offsets, broadcast_mask, std::make_index_sequence<traits::arity>{});
    memory::aligned_vector<out_t, vec> out;
#pragma unroll
    for (int j = 0; j < vec; j++) {
      out.val[j] = c10::guts::apply(f, args[j]);
    }
    *reinterpret_cast<memory::aligned_vector<out_t, vec>*>(data[0] + offsets[0]) = out;
  }
#else
  CUDA_KERNEL_ASSERT(false && "inner_broadcast_vectorized_nd_elementwise_kernel is gfx1250-only");
#endif
}

// True if the iteration is more than 2-D and non-empty with the inner size a
// multiple of the vector size, the output and every non-broadcast input are
// contiguous along the inner dim with base pointer and every outer stride (of
// dims with size > 1) multiples of the tensor's vector bytes, and every other
// input is broadcast (stride 0) along the inner dim. The caller guarantees
// 32-bit indexing (gpu_kernel_impl_nocast asserts it).
template <typename func_t, int vec = inner_broadcast_vec_size<func_t>(), typename array_t>
static inline bool can_use_inner_broadcast_vectorized_nd(const TensorIteratorBase& iter, const array_t& data) {
  using traits = function_traits<func_t>;
  static_assert(traits::arity > 0 && vec >= 2);
  const int ndim = iter.ndim();
  if (ndim <= 2 || iter.numel() == 0 || iter.shape()[0] % vec != 0) {
    return false;
  }
  for (int i = 0; i < traits::arity + 1; i++) {
    const int64_t elem_size = iter.element_size(i);
    const int64_t inner_stride = iter.strides(i)[0];
    if (i > 0 && inner_stride == 0) {
      continue;
    }
    const int64_t vector_bytes = vec * elem_size;
    if (inner_stride != elem_size || reinterpret_cast<uintptr_t>(data[i]) % vector_bytes != 0) {
      return false;
    }
    for (int d = 1; d < ndim; d++) {
      if (iter.shape()[d] > 1 && iter.strides(i)[d] % vector_bytes != 0) {
        return false;
      }
    }
  }
  return true;
}

// Requires can_use_inner_broadcast_vectorized_nd(iter, data); resident_blocks is
// inner_broadcast_resident_blocks(device).
template <typename func_t, int vec = inner_broadcast_vec_size<func_t>(), typename array_t>
static inline void launch_inner_broadcast_vectorized_nd_kernel(const TensorIteratorBase& iter, const func_t& f, const array_t& data, int64_t resident_blocks) {
  using traits = function_traits<func_t>;
  static_assert(traits::arity > 0 && vec >= 2);
  constexpr int ntensors = traits::arity + 1;
  uint32_t broadcast_mask = 0;
  for (int i = 1; i < ntensors; i++) {
    if (iter.strides(i)[0] == 0) {
      broadcast_mask |= 1u << (i - 1);
    }
  }
  // The iterator's byte offsets, except dim 0 counts vectors instead of elements.
  auto offset_calc = ::make_offset_calculator<ntensors>(iter);
  offset_calc.sizes_[0] = at::cuda::detail::IntDivider<uint32_t>(static_cast<uint32_t>(iter.shape()[0] / vec));
  for (int i = 0; i < ntensors; i++) {
    offset_calc.strides_[0][i] = static_cast<uint32_t>(vec * iter.strides(i)[0]);
  }
  const int64_t num_vectors = iter.numel() / vec;
  const auto grid = inner_broadcast_grid(num_vectors, resident_blocks);
  auto stream = at::cuda::getCurrentCUDAStream();
  inner_broadcast_vectorized_nd_elementwise_kernel<vec><<<grid.blocks, num_threads(), 0, stream>>>(static_cast<uint32_t>(num_vectors), grid.block_vecs, f, data, offset_calc, broadcast_mask);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif

#ifdef USE_ROCM
template <
    int vec_size,
    typename func_t,
    typename array_t,
    typename OutputType,
    typename... InputTypes>
C10_LAUNCH_BOUNDS_1(vectorized_templated_config::num_threads())
__global__ void vectorized_templated_elementwise_kernel(
    int N,
    func_t f,
    array_t data) {
  constexpr int nt = vectorized_templated_config::num_threads();
  constexpr int tws = vectorized_templated_config::elems_per_thread();
  constexpr int bws = vectorized_templated_config::block_work_size();
  constexpr bool reverted_idx = true;
  using loader_t = memory::LoadWithStaticCast<InputTypes...>;
  using storer_t = memory::StoreWithStaticCast<OutputType>;
  // Blocks run in reverse, so block 0 handles the remainder.
  const int idx = gridDim.x - blockIdx.x - 1;
  int remaining = N - bws * idx;

  // The remainder loads and stores the dtypes known at compile time. As in
  // vectorized_elementwise_kernel_impl, use a narrower unroll (not narrower
  // than 4) when it fits.
  if (remaining <= 4 * nt) {
    unrolled_remainder<4, nt, reverted_idx, loader_t, storer_t>(
        f, data, remaining, (bws - 4 * nt) * idx);
  } else if (remaining < bws) {
    unrolled_remainder<tws, nt, reverted_idx, loader_t, storer_t>(
        f, data, remaining, 0);
  } else { // if this block has a full `block_work_size` data to handle, use
           // vectorized memory access
    auto policy = memory::policies::vectorized_templated<
        vec_size,
        array_t,
        tws,
        nt,
        OutputType,
        InputTypes...>(data);
    elementwise_kernel_helper<reverted_idx>(f, policy);
  }
}

// This function assume trivial 1d and supports template specialization
// to avoid dynamic casting.
// Input vectorization size is based on runtime information, i.e.
// the actual data types of the input and output tensor and cannot
// be determined using the functor type, as in regular non-templated
// vectorized kernels. The caller is in charge of selecting the correct input
// vectorization length.
template <
    typename func_t,
    typename array_t,
    typename OutputType,
    typename... InputTypes>
static inline void launch_vectorized_templated_kernel(
    int64_t N,
    const func_t& f,
    array_t data) {
  TORCH_INTERNAL_ASSERT(N > 0 && N <= std::numeric_limits<int32_t>::max());
  int64_t grid = (N + vectorized_templated_config::block_work_size() - 1) /
      vectorized_templated_config::block_work_size();
  auto stream = at::cuda::getCurrentCUDAStream();
  int vec_size = memory::can_vectorize_up_to<func_t>(data);
  switch (vec_size) {
    case 8:
      vectorized_templated_elementwise_kernel<
          8,
          func_t,
          array_t,
          OutputType,
          InputTypes...>
          <<<grid, vectorized_templated_config::num_threads(), 0, stream>>>(
              N, f, data);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      break;
    case 4:
      vectorized_templated_elementwise_kernel<
          4,
          func_t,
          array_t,
          OutputType,
          InputTypes...>
          <<<grid, vectorized_templated_config::num_threads(), 0, stream>>>(
              N, f, data);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      break;
    case 2:
      vectorized_templated_elementwise_kernel<
          2,
          func_t,
          array_t,
          OutputType,
          InputTypes...>
          <<<grid, vectorized_templated_config::num_threads(), 0, stream>>>(
              N, f, data);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      break;
    default:
      // vector size 1 is not handled as part of vectorize_templated kernel
      TORCH_INTERNAL_ASSERT(false, "Unexpected vectorization size");
  }
}
#endif

template <
    typename func_t,
    typename array_t,
    typename inp_calc_t,
    typename out_calc_t,
    typename loader_t,
    typename storer_t>
static inline void launch_unrolled_kernel(
    int64_t N,
    const func_t& f,
    array_t data,
    inp_calc_t ic,
    out_calc_t oc,
    loader_t l,
    storer_t s) {
  TORCH_INTERNAL_ASSERT(N > 0 && N <= std::numeric_limits<int32_t>::max());

  int64_t grid = (N + elementwise_block_work_size() - 1) / elementwise_block_work_size();
  auto stream = at::cuda::getCurrentCUDAStream();
  unrolled_elementwise_kernel<func_t, array_t, elementwise_thread_work_size()>
      <<<grid, num_threads(), 0, stream>>>(N, f, data, ic, oc, l, s);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int nt, int vt, typename func_t>
C10_LAUNCH_BOUNDS_2(nt, 4)
__global__ void elementwise_kernel(int N, func_t f) {
  int tid = threadIdx.x;
  int nv = nt * vt;
  int idx = nv * blockIdx.x + tid;
#pragma unroll
  for (int i = 0; i < vt; i++) {
    if (idx < N) {
      f(idx);
      idx += nt;
    }
  }
}

template <int nt, int vt, typename func_t>
static void launch_legacy_kernel(int64_t N, const func_t& f) {
  TORCH_INTERNAL_ASSERT(N >= 0 && N <= std::numeric_limits<int32_t>::max());
  if (N == 0) {
    return;
  }
  dim3 block(nt);
  dim3 grid((N + block.x * vt - 1) / (block.x * vt));
  auto stream = at::cuda::getCurrentCUDAStream();
  elementwise_kernel<nt, vt, func_t><<<grid, block, 0, stream>>>(N, f);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#ifdef USE_ROCM
template <int nt, int vt, typename func_t>
C10_LAUNCH_BOUNDS_2(nt, 4)
__global__ void elementwise_kernel_manual_unroll(int N, func_t f) {
  int tid = threadIdx.x;
  constexpr int nv = nt * vt;
  int idx = nv * blockIdx.x + tid;
  if ((idx + nt*(vt-1)) < N) {
    f(idx, true);
  } else {
#pragma unroll
    for (int i = 0; i < vt; i++) {
      if (idx < N) {
        f(idx, false);
        idx += nt;
      }
    }
  }
}

template <int nt, int vt, typename func_t>
static void launch_legacy_kernel_manual_unroll(int64_t N, const func_t& f) {
  TORCH_INTERNAL_ASSERT(N >= 0 && N <= std::numeric_limits<int32_t>::max());
  if (N == 0) {
    return;
  }
  dim3 block(nt);
  dim3 grid((N + block.x * vt - 1) / (block.x * vt));
  auto stream = at::cuda::getCurrentCUDAStream();
  elementwise_kernel_manual_unroll<nt, vt, func_t><<<grid, block, 0, stream>>>(N, f);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif

template <typename traits, typename func_t, typename index_t, size_t... INDEX>
C10_HOST_DEVICE typename traits::result_type invoke_impl(
    const func_t& f,
    char* const C10_RESTRICT data[],
    const index_t strides[],
    int i,
    std::index_sequence<INDEX...>) {
  (void)strides;
  (void)i;
  return f(c10::load<typename traits::template arg<INDEX>::type>(
      data[INDEX] + i * strides[INDEX])...);
}

template <
    typename func_t,
    typename index_t,
    typename traits = function_traits<func_t>>
C10_HOST_DEVICE typename traits::result_type invoke(
    const func_t& f,
    char* const C10_RESTRICT data[],
    const index_t strides[],
    int i) {
  using Indices = std::make_index_sequence<traits::arity>;
  return invoke_impl<traits>(f, data, strides, i, Indices{});
}

template <typename traits, typename func_t, typename index_t, size_t... I>
C10_HOST_DEVICE typename traits::result_type invoke_impl(
    const func_t& f,
    char* const C10_RESTRICT data[],
    const index_t strides[],
    const ScalarType dtypes[],
    int i,
    std::index_sequence<I...>) {
  (void)strides;
  (void)i;
  return f(c10::fetch_and_cast<typename traits::template arg<I>::type>(
      dtypes[I], data[I] + i * strides[I])...);
}

template <
    typename func_t,
    typename index_t,
    typename traits = function_traits<func_t>>
C10_HOST_DEVICE typename traits::result_type invoke(
    const func_t& f,
    char* const C10_RESTRICT data[],
    const index_t strides[],
    const ScalarType dtypes[],
    int i) {
  using Indices = std::make_index_sequence<traits::arity>;
  return invoke_impl<traits>(f, data, strides, dtypes, i, Indices{});
}

#ifdef USE_ROCM
// Non-contiguous iterators whose innermost dimension is unit-stride for every
// operand (e.g. chunk/slice views) otherwise pay a full offset computation and
// a 2-byte access per element, which is issue-bound for 16-bit types.
template <int vec_size, int arg_index, typename args_t, typename array_t, typename offsets_t>
__device__ __forceinline__ void inner_contiguous_load_arg(
    args_t* args,
    const array_t& data,
    const offsets_t& offsets) {
  using arg_t = std::tuple_element_t<arg_index, args_t>;
  using vec_t = memory::aligned_vector<arg_t, vec_size>;
  // Plain vector load avoids memory::load_vector's gfx942 nontemporal path, which hurts unary ops.
  const vec_t v = *reinterpret_cast<const vec_t*>(
      data[arg_index + 1] + offsets[arg_index + 1]);
#pragma unroll
  for (int j = 0; j < vec_size; j++) {
    std::get<arg_index>(args[j]) = v.val[j];
  }
}

template <int vec_size, typename args_t, typename array_t, typename offsets_t, size_t... I>
__device__ __forceinline__ void inner_contiguous_load(
    args_t* args,
    const array_t& data,
    const offsets_t& offsets,
    std::index_sequence<I...>) {
  (inner_contiguous_load_arg<vec_size, I>(args, data, offsets), ...);
}

template <int vec_size, typename func_t, typename array_t, typename offset_calc_t>
C10_LAUNCH_BOUNDS_1(num_threads())
__global__ void inner_contiguous_elementwise_kernel(
    int N,
    func_t f,
    array_t data,
    offset_calc_t offset_calc) {
  using traits = function_traits<func_t>;
  using return_t = typename traits::result_type;
  using args_t = typename traits::ArgsTuple;
  using out_vec_t = memory::aligned_vector<return_t, vec_size>;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N) {
    return;
  }
  const auto offsets = offset_calc.get(idx);
  args_t args[vec_size];
  inner_contiguous_load<vec_size>(
      args, data, offsets, std::make_index_sequence<traits::arity>{});
  out_vec_t out;
#pragma unroll
  for (int j = 0; j < vec_size; j++) {
    out.val[j] = c10::guts::apply(f, args[j]);
  }
  *reinterpret_cast<out_vec_t*>(data[0] + offsets[0]) = out;
}

template <typename T>
constexpr bool inner_contiguous_16bit_float_v =
    std::is_same_v<std::decay_t<T>, c10::Half> || std::is_same_v<std::decay_t<T>, c10::BFloat16>;

template <typename traits, size_t... I>
constexpr bool inner_contiguous_eligible(std::index_sequence<I...>) {
  return (traits::arity == 1 || traits::arity == 2) &&
      inner_contiguous_16bit_float_v<typename traits::result_type> &&
      (inner_contiguous_16bit_float_v<typename traits::template arg<I>::type> && ...);
}

// Launches the vectorized kernel and returns true only for a unary or binary
// functor whose arguments and result are all Half or BFloat16, on an iterator
// with at least 2 dims whose first dim is unit-stride for every operand and a
// multiple of 8 elements, and whose base pointers and outer strides are 16-byte
// aligned. Returns false (nothing launched) otherwise. Wider types are already
// bandwidth-bound on the generic path, and so are ops reading three or more
// tensors; the restriction also bounds the number of extra instantiations.
template <typename func_t, typename array_t>
static bool try_launch_inner_contiguous_kernel(
    const TensorIteratorBase& iter,
    const func_t& f,
    const array_t& data) {
  using traits = function_traits<func_t>;
  constexpr int ntensors = traits::arity + 1;
  if constexpr (!inner_contiguous_eligible<traits>(
                    std::make_index_sequence<traits::arity>{})) {
    return false;
  } else {
    constexpr int vec_size = 8;
    constexpr int64_t vec_bytes = vec_size * sizeof(typename traits::result_type);
    const int ndim = iter.ndim();
    if (ndim < 2 || !iter.has_contiguous_first_dim() || iter.shape()[0] % vec_size != 0) {
      return false;
    }
    uint64_t alignment = 0;
    for (int i = 0; i < ntensors; i++) {
      alignment |= reinterpret_cast<uintptr_t>(data[i]);
      for (int d = 1; d < ndim; d++) {
        if (iter.shape()[d] > 1) {
          alignment |= iter.strides(i)[d];
        }
      }
    }
    if (alignment % vec_bytes != 0) {
      return false;
    }
    // The iterator's byte offsets, except dim 0 counts vectors instead of elements.
    auto offset_calc = ::make_offset_calculator<ntensors>(iter);
    offset_calc.sizes_[0] = at::cuda::detail::IntDivider<uint32_t>(iter.shape()[0] / vec_size);
    for (int i = 0; i < ntensors; i++) {
      offset_calc.strides_[0][i] = vec_bytes;
    }
    const int64_t N = iter.numel() / vec_size;
    const int64_t grid = (N + num_threads() - 1) / num_threads();
    auto stream = at::cuda::getCurrentCUDAStream();
    inner_contiguous_elementwise_kernel<vec_size>
        <<<grid, num_threads(), 0, stream>>>(N, f, data, offset_calc);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
  }
}
#endif

namespace detail {

template <
    typename func_t,
    typename indices_t =
        std::make_index_sequence<function_traits<func_t>::arity>>
struct InnerDimVectorizingFunctor;

template <typename func_t, size_t... I>
struct InnerDimVectorizingFunctor<func_t, std::index_sequence<I...>> {
  using traits = function_traits<func_t>;
  __device__ typename traits::result_type operator()(
      typename traits::template arg<I>::type... args) const {
    return f(args...);
  }
  func_t f;
};

template <typename scalar_t>
struct WhereFunctor {
  C10_HOST_DEVICE scalar_t
  operator()(bool condition, scalar_t self, scalar_t other) const {
    return condition ? self : other;
  }
};

template <typename func_t>
struct is_inner_dim_vectorizing_where : std::false_type {};

template <typename scalar_t, typename indices_t>
struct is_inner_dim_vectorizing_where<
    InnerDimVectorizingFunctor<WhereFunctor<scalar_t>, indices_t>>
    : std::true_type {};

} // namespace detail

template <typename func_t>
struct is_inner_dim_vectorizing : std::false_type {};

template <typename func_t, typename indices_t>
struct is_inner_dim_vectorizing<
    detail::InnerDimVectorizingFunctor<func_t, indices_t>>
    : std::true_type {};

#ifdef USE_ROCM
template <typename func_t>
func_t vectorize_inner_dim(const func_t& f) {
  return f;
}
#else
namespace detail {

template <typename func_t, size_t... I>
constexpr bool are_all_args_of_result_type(std::index_sequence<I...>) {
  using traits = function_traits<func_t>;
  using scalar_t = typename traits::result_type;
  return (
      std::is_same_v<
          std::decay_t<typename traits::template arg<I>::type>,
          scalar_t> &&
      ...);
}

template <typename func_t>
constexpr bool can_vectorize_inner_dim() {
  using traits = function_traits<func_t>;
  using scalar_t = typename traits::result_type;
  if constexpr (is_inner_dim_vectorizing_where<func_t>::value) {
    // NVCC before CUDA 12.8 miscompiles 8-element vectors of 1-byte types, so
    // the condition gets at most 4 elements per vector there.
#if !defined(CUDA_VERSION) || CUDA_VERSION < 12080
    return sizeof(scalar_t) >= 4 && sizeof(scalar_t) <= 8;
#else
    return sizeof(scalar_t) <= 8;
#endif
  } else if constexpr (
      is_inner_dim_vectorizing<func_t>::value &&
      (std::is_same_v<scalar_t, float> || std::is_same_v<scalar_t, at::Half> ||
       std::is_same_v<scalar_t, at::BFloat16>) &&
      (traits::arity == 1 || traits::arity == 2)) {
    return are_all_args_of_result_type<func_t>(
        std::make_index_sequence<traits::arity>{});
  }
  return false;
}

} // namespace detail

template <typename func_t>
auto vectorize_inner_dim(const func_t& f) {
  using vectorizing_func_t = detail::InnerDimVectorizingFunctor<func_t>;
  if constexpr (detail::can_vectorize_inner_dim<vectorizing_func_t>()) {
    return vectorizing_func_t{f};
  } else {
    return f;
  }
}

namespace detail {

template <int vec_size, typename scalar_t, bool is_inner_broadcast>
__device__ memory::aligned_vector<scalar_t, vec_size> load_inner_vector(
    const char* ptr) {
  if constexpr (is_inner_broadcast) {
    memory::aligned_vector<scalar_t, vec_size> vector;
    scalar_t value = c10::load<scalar_t>(ptr);
#pragma unroll
    for (int i = 0; i < vec_size; i++) {
      vector.val[i] = value;
    }
    return vector;
  } else {
    return memory::load_vector<vec_size>(
        reinterpret_cast<const scalar_t*>(ptr), 0);
  }
}

template <
    int vec_size,
    bool... is_inner_broadcast,
    typename func_t,
    typename array_t,
    typename offsets_t,
    size_t... I>
__device__ void apply_to_inner_vector(
    const func_t& f,
    const array_t& data,
    const offsets_t& offsets,
    std::index_sequence<I...>) {
  using traits = function_traits<func_t>;
  using scalar_t = typename traits::result_type;
  const std::tuple<memory::aligned_vector<
      std::decay_t<typename traits::template arg<I>::type>,
      vec_size>...>
      inputs{load_inner_vector<
          vec_size,
          std::decay_t<typename traits::template arg<I>::type>,
          is_inner_broadcast>(data[I + 1] + offsets[I + 1])...};
  memory::aligned_vector<scalar_t, vec_size> results;
#pragma unroll
  for (int i = 0; i < vec_size; i++) {
    results.val[i] = f(std::get<I>(inputs).val[i]...);
  }
  *reinterpret_cast<memory::aligned_vector<scalar_t, vec_size>*>(
      data[0] + offsets[0]) = results;
}

template <
    int vec_size,
    bool is_self_broadcast,
    bool is_other_broadcast,
    typename scalar_t,
    typename array_t,
    typename offsets_t>
__device__ void where_inner_vector(
    const array_t& data,
    const offsets_t& offsets) {
  using vector_t = memory::aligned_vector<scalar_t, vec_size>;
  alignas(vector_t) static const char never_written_zeros[sizeof(vector_t)] = {};
  const auto condition =
      load_inner_vector<vec_size, bool, false>(data[1] + offsets[1]);
  bool is_self_selected = false;
  bool is_other_selected = false;
#pragma unroll
  for (int i = 0; i < vec_size; i++) {
    is_self_selected |= condition.val[i];
    is_other_selected |= !condition.val[i];
  }
  const auto self = load_inner_vector<vec_size, scalar_t, is_self_broadcast>(
      is_self_selected ? data[2] + offsets[2] : never_written_zeros);
  const auto other = load_inner_vector<vec_size, scalar_t, is_other_broadcast>(
      is_other_selected ? data[3] + offsets[3] : never_written_zeros);
  vector_t results;
#pragma unroll
  for (int i = 0; i < vec_size; i++) {
    results.val[i] = condition.val[i] ? self.val[i] : other.val[i];
  }
  *reinterpret_cast<vector_t*>(data[0] + offsets[0]) = results;
}

template <int vec_size, typename func_t, typename array_t, typename offsets_t>
__device__ void apply_where_to_inner_vector(
    const func_t& f,
    const array_t& data,
    const offsets_t& offsets,
    const std::array<bool, 3>& is_inner_broadcast) {
  using scalar_t = typename function_traits<func_t>::result_type;
  if (is_inner_broadcast[0]) {
    const bool condition = c10::load<bool>(data[1] + offsets[1]);
    const char* selected =
        condition ? data[2] + offsets[2] : data[3] + offsets[3];
    auto* results = reinterpret_cast<memory::aligned_vector<scalar_t, vec_size>*>(
        data[0] + offsets[0]);
    if (condition ? is_inner_broadcast[1] : is_inner_broadcast[2]) {
      *results = load_inner_vector<vec_size, scalar_t, true>(selected);
    } else {
      *results = load_inner_vector<vec_size, scalar_t, false>(selected);
    }
  } else if (is_inner_broadcast[1] && is_inner_broadcast[2]) {
    apply_to_inner_vector<vec_size, false, true, true>(
        f, data, offsets, std::make_index_sequence<3>{});
  } else if (is_inner_broadcast[1]) {
    where_inner_vector<vec_size, true, false, scalar_t>(data, offsets);
  } else if (is_inner_broadcast[2]) {
    where_inner_vector<vec_size, false, true, scalar_t>(data, offsets);
  } else {
    where_inner_vector<vec_size, false, false, scalar_t>(data, offsets);
  }
}

template <typename func_t>
constexpr bool is_4_byte_binary_op() {
  using traits = function_traits<func_t>;
  return sizeof(typename traits::result_type) == 4 && traits::arity == 2;
}

// 4-byte binary ops run slower with vectors than without on sm_80. 32-byte
// vectors run faster than 16-byte ones on sm_100 and sm_103; later architectures
// get them too, but have not been measured.
template <typename func_t>
constexpr bool should_vectorize_inner_dim_on_arch(
    int cuda_arch,
    int vector_bytes) {
  if (vector_bytes == 32) {
    return cuda_arch >= 1000;
  }
  return cuda_arch != 800 || !is_4_byte_binary_op<func_t>();
}

template <typename func_t>
constexpr bool should_vectorize_inner_dim_on_every_arch(int vector_bytes) {
  return vector_bytes == 16 && !is_4_byte_binary_op<func_t>();
}

} // namespace detail

template <
    int vec_size,
    typename func_t,
    typename array_t,
    typename offset_calc_t,
    typename broadcasts_t>
C10_LAUNCH_BOUNDS_1(num_threads())
__global__ void inner_vectorized_elementwise_kernel(
    int num_vectors,
    func_t f,
    array_t data,
    offset_calc_t offset_calc,
    broadcasts_t is_inner_broadcast) {
#ifdef __CUDA_ARCH__
  constexpr int vector_bytes =
      vec_size * sizeof(typename function_traits<func_t>::result_type);
  if constexpr (detail::should_vectorize_inner_dim_on_arch<func_t>(
                    __CUDA_ARCH__, vector_bytes)) {
    int vector_index = blockIdx.x * num_threads() + threadIdx.x;
    if (vector_index >= num_vectors) {
      return;
    }
    const auto offsets = offset_calc.get(vector_index * vec_size);
    constexpr int arity = function_traits<func_t>::arity;
    constexpr auto inputs = std::make_index_sequence<arity>{};
    if constexpr (detail::is_inner_dim_vectorizing_where<func_t>::value) {
      detail::apply_where_to_inner_vector<vec_size>(
          f, data, offsets, is_inner_broadcast);
    } else if constexpr (arity == 1) {
      if (is_inner_broadcast[0]) {
        detail::apply_to_inner_vector<vec_size, true>(f, data, offsets, inputs);
      } else {
        detail::apply_to_inner_vector<vec_size, false>(f, data, offsets, inputs);
      }
    } else if (is_inner_broadcast[0] && is_inner_broadcast[1]) {
      detail::apply_to_inner_vector<vec_size, true, true>(f, data, offsets, inputs);
    } else if (is_inner_broadcast[0]) {
      detail::apply_to_inner_vector<vec_size, true, false>(f, data, offsets, inputs);
    } else if (is_inner_broadcast[1]) {
      detail::apply_to_inner_vector<vec_size, false, true>(f, data, offsets, inputs);
    } else {
      detail::apply_to_inner_vector<vec_size, false, false>(f, data, offsets, inputs);
    }
  } else {
    CUDA_KERNEL_ASSERT(
        false &&
        "Fatal! inner_vectorized_elementwise_kernel supports neither 32-byte "
        "vectors before sm_100 nor 4-byte binary ops on sm_80. Please report "
        "an issue on GitHub.");
  }
#endif
}

namespace detail {

template <auto kernel>
int get_compiled_cuda_arch() {
  static std::array<std::atomic<int>, C10_COMPILE_TIME_MAX_GPUS>
      device_to_cuda_arch{};
  const c10::DeviceIndex device = c10::cuda::current_device();
  TORCH_INTERNAL_ASSERT(device >= 0 && device < C10_COMPILE_TIME_MAX_GPUS);
  std::atomic<int>& cuda_arch = device_to_cuda_arch[device];
  if (cuda_arch.load(std::memory_order_relaxed) == 0) {
    cudaFuncAttributes attributes;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
    cuda_arch.store(attributes.ptxVersion * 10, std::memory_order_relaxed);
  }
  return cuda_arch.load(std::memory_order_relaxed);
}

inline std::pair<uintptr_t, uintptr_t> get_byte_range(
    const TensorIteratorBase& iter,
    int arg) {
  const auto begin = reinterpret_cast<uintptr_t>(iter.data_ptr(arg));
  auto end = begin + iter.element_size(arg);
  for (int dim = 0; dim < iter.ndim(); dim++) {
    end += (iter.shape()[dim] - 1) * iter.strides(arg)[dim];
  }
  return {begin, end};
}

inline bool do_byte_ranges_intersect(
    std::pair<uintptr_t, uintptr_t> a,
    std::pair<uintptr_t, uintptr_t> b) {
  return a.first < b.second && b.first < a.second;
}

inline bool is_same_view_as_output(const TensorIteratorBase& iter, int arg) {
  return iter.data_ptr(arg) == iter.data_ptr(0) &&
      iter.strides(arg).equals(iter.strides(0));
}

inline bool is_output_free_of_internal_overlap(const TensorIteratorBase& iter) {
  int64_t extent_bytes = iter.element_size(0);
  for (int dim = 0; dim < iter.ndim(); dim++) {
    if (iter.strides(0)[dim] < extent_bytes) {
      return false;
    }
    extent_bytes += (iter.shape()[dim] - 1) * iter.strides(0)[dim];
  }
  return true;
}

inline std::optional<std::array<bool, 3>> get_inner_broadcasts_if_vectorizable(
    const TensorIteratorBase& iter,
    int vec_size) {
  std::array<bool, 3> is_inner_broadcast{};
  for (int arg = 0; arg < iter.ntensors(); arg++) {
    const int64_t element_size_bytes = iter.element_size(arg);
    const int64_t vector_bytes = vec_size * element_size_bytes;
    auto strides = iter.strides(arg);
    if (arg > 0 && strides[0] == 0) {
      is_inner_broadcast[arg - 1] = true;
      continue;
    }
    if (strides[0] != element_size_bytes ||
        reinterpret_cast<uintptr_t>(iter.data_ptr(arg)) % vector_bytes != 0) {
      return std::nullopt;
    }
    for (int dim = 1; dim < iter.ndim(); dim++) {
      if (strides[dim] % vector_bytes != 0) {
        return std::nullopt;
      }
    }
  }
  if (!is_output_free_of_internal_overlap(iter)) {
    return std::nullopt;
  }
  const auto output_byte_range = get_byte_range(iter, 0);
  for (int arg = 1; arg < iter.ntensors(); arg++) {
    if (iter.device(arg) != iter.device(0)) {
      return std::nullopt;
    }
    if (!is_same_view_as_output(iter, arg) &&
        do_byte_ranges_intersect(get_byte_range(iter, arg), output_byte_range)) {
      return std::nullopt;
    }
  }
  return is_inner_broadcast;
}

} // namespace detail

template <
    int vector_bytes,
    typename func_t,
    typename array_t,
    typename offset_calc_t>
bool maybe_launch_inner_vectorized_kernel(
    TensorIteratorBase& iter,
    const func_t& f,
    const array_t& data,
    const offset_calc_t& offset_calc) {
  using traits = function_traits<func_t>;
  using scalar_t = typename traits::result_type;
  constexpr int vec_size = vector_bytes / sizeof(scalar_t);
  using broadcasts_t = std::array<bool, traits::arity>;
  constexpr auto kernel = inner_vectorized_elementwise_kernel<
      vec_size, func_t, array_t, offset_calc_t, broadcasts_t>;
  // Smaller calls have too few vectors to keep the GPU busy and can run slower
  // than without vectors, or with 32-byte vectors slower than with 16-byte ones.
  constexpr int64_t min_elements_for_16_byte_vectors = 512;
  constexpr int64_t min_bytes_for_32_byte_vectors = 4 * 1024 * 1024;
  constexpr int64_t min_elements = vector_bytes == 32
      ? min_bytes_for_32_byte_vectors / sizeof(scalar_t)
      : min_elements_for_16_byte_vectors;
  if (iter.numel() < min_elements || iter.shape()[0] % vec_size != 0) {
    return false;
  }
  const auto inner_broadcasts =
      detail::get_inner_broadcasts_if_vectorizable(iter, vec_size);
  if (!inner_broadcasts) {
    return false;
  }
  if constexpr (!detail::should_vectorize_inner_dim_on_every_arch<func_t>(vector_bytes)) {
    if (!detail::should_vectorize_inner_dim_on_arch<func_t>(
            detail::get_compiled_cuda_arch<kernel>(), vector_bytes)) {
      return false;
    }
  }
  broadcasts_t is_inner_broadcast{};
  std::copy_n(inner_broadcasts->begin(), traits::arity, is_inner_broadcast.begin());
  int num_vectors = iter.numel() / vec_size;
  int64_t grid = (num_vectors + num_threads() - 1) / num_threads();
  kernel<<<grid, num_threads(), 0, at::cuda::getCurrentCUDAStream()>>>(
      num_vectors, f, data, offset_calc, is_inner_broadcast);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return true;
}
#endif

template <typename func_t>
void gpu_kernel_impl_nocast(TensorIteratorBase& iter, const func_t& f) {
  using traits = function_traits<func_t>;
  using arg0_t = typename traits::result_type;
  constexpr int ntensors = traits::arity + 1;

  TORCH_INTERNAL_ASSERT(iter.can_use_32bit_indexing());
  TORCH_INTERNAL_ASSERT(iter.ninputs() == traits::arity);
  TORCH_INTERNAL_ASSERT(iter.noutputs() == 1);

  std::array<char*, ntensors> data;
  for (int i = 0; i < ntensors; i++) {
    data[i] = (char*)iter.data_ptr(i);
  }

  int64_t numel = iter.numel();

  bool contiguous = iter.is_contiguous();

  if (contiguous) {
    return launch_vectorized_kernel(numel, f, data);
  }
#ifdef USE_ROCM
  if constexpr (use_inner_broadcast_kernels<func_t>()) {
    // Must not pass a device outside the kernels' device gate (__gfx1250__,
    // __gfx1250_strict__ or __SPIRV__), whose stubs assert.
    const int64_t resident_blocks = inner_broadcast_resident_blocks(iter.device(0).index());
    if (resident_blocks > 0) {
      if (can_use_inner_broadcast_vectorized<func_t>(iter, data)) {
        return launch_inner_broadcast_vectorized_kernel(iter, f, data, resident_blocks);
      }
      if (can_use_inner_broadcast_vectorized_nd<func_t>(iter, data)) {
        return launch_inner_broadcast_vectorized_nd_kernel(iter, f, data, resident_blocks);
      }
      // 1-byte operands whose inner size or strides are multiples of 8 but not of
      // 16 bytes (e.g. 5000-element rows) take 8-byte vectors.
      if constexpr (inner_broadcast_vec_size<func_t>() == 16) {
        if (can_use_inner_broadcast_vectorized<func_t, 8>(iter, data)) {
          return launch_inner_broadcast_vectorized_kernel<func_t, 8>(iter, f, data, resident_blocks);
        }
        if (can_use_inner_broadcast_vectorized_nd<func_t, 8>(iter, data)) {
          return launch_inner_broadcast_vectorized_nd_kernel<func_t, 8>(iter, f, data, resident_blocks);
        }
      }
    }
  }
  if (try_launch_inner_contiguous_kernel(iter, f, data)) {
    return;
  }
#endif
  auto offset_calc = ::make_offset_calculator<traits::arity + 1>(iter);
#ifndef USE_ROCM
  if constexpr (detail::can_vectorize_inner_dim<func_t>()) {
    if (maybe_launch_inner_vectorized_kernel<32>(iter, f, data, offset_calc) ||
        maybe_launch_inner_vectorized_kernel<16>(iter, f, data, offset_calc)) {
      return;
    }
  }
  constexpr int unroll_factor = sizeof(arg0_t) >= 4 ? 2 : 4;
  launch_legacy_kernel<128, unroll_factor>(numel, [=] GPU_LAMBDA(int idx) {
    auto offsets = offset_calc.get(idx);
    arg0_t* out = (arg0_t*)(data[0] + offsets[0]);
    *out = invoke(f, &data[1], &offsets[1], 1);
  });
#else
  constexpr int unroll_factor = sizeof(arg0_t) >= 4 ? 4 : 8;
  constexpr int grp_sz = 128;
  launch_legacy_kernel_manual_unroll<grp_sz, unroll_factor>(numel, [=] GPU_LAMBDA(int idx, bool unrl) {
    if (unrl) {
      if constexpr (unroll_factor == 4) {
        auto offsets0 = offset_calc.get(idx);
        auto offsets1 = offset_calc.get(idx+grp_sz);
        auto offsets2 = offset_calc.get(idx+grp_sz*2);
        auto offsets3 = offset_calc.get(idx+grp_sz*3);
        arg0_t* out0 = (arg0_t*)(data[0] + offsets0[0]);
        arg0_t* out1 = (arg0_t*)(data[0] + offsets1[0]);
        arg0_t* out2 = (arg0_t*)(data[0] + offsets2[0]);
        arg0_t* out3 = (arg0_t*)(data[0] + offsets3[0]);
        auto tmp0 = invoke(f, &data[1], &offsets0[1], 1);
        auto tmp1 = invoke(f, &data[1], &offsets1[1], 1);
        auto tmp2 = invoke(f, &data[1], &offsets2[1], 1);
        auto tmp3 = invoke(f, &data[1], &offsets3[1], 1);
        *out0 = tmp0;
        *out1 = tmp1;
        *out2 = tmp2;
        *out3 = tmp3;
      } else {
        auto offsets0 = offset_calc.get(idx);
        auto offsets1 = offset_calc.get(idx+grp_sz);
        auto offsets2 = offset_calc.get(idx+grp_sz*2);
        auto offsets3 = offset_calc.get(idx+grp_sz*3);
        auto offsets4 = offset_calc.get(idx+grp_sz*4);
        auto offsets5 = offset_calc.get(idx+grp_sz*5);
        auto offsets6 = offset_calc.get(idx+grp_sz*6);
        auto offsets7 = offset_calc.get(idx+grp_sz*7);
        arg0_t* out0 = (arg0_t*)(data[0] + offsets0[0]);
        arg0_t* out1 = (arg0_t*)(data[0] + offsets1[0]);
        arg0_t* out2 = (arg0_t*)(data[0] + offsets2[0]);
        arg0_t* out3 = (arg0_t*)(data[0] + offsets3[0]);
        arg0_t* out4 = (arg0_t*)(data[0] + offsets4[0]);
        arg0_t* out5 = (arg0_t*)(data[0] + offsets5[0]);
        arg0_t* out6 = (arg0_t*)(data[0] + offsets6[0]);
        arg0_t* out7 = (arg0_t*)(data[0] + offsets7[0]);
        auto tmp0 = invoke(f, &data[1], &offsets0[1], 1);
        auto tmp1 = invoke(f, &data[1], &offsets1[1], 1);
        auto tmp2 = invoke(f, &data[1], &offsets2[1], 1);
        auto tmp3 = invoke(f, &data[1], &offsets3[1], 1);
        auto tmp4 = invoke(f, &data[1], &offsets4[1], 1);
        auto tmp5 = invoke(f, &data[1], &offsets5[1], 1);
        auto tmp6 = invoke(f, &data[1], &offsets6[1], 1);
        auto tmp7 = invoke(f, &data[1], &offsets7[1], 1);
        *out0 = tmp0;
        *out1 = tmp1;
        *out2 = tmp2;
        *out3 = tmp3;
        *out4 = tmp4;
        *out5 = tmp5;
        *out6 = tmp6;
        *out7 = tmp7;
      }
    } else {
      auto offsets = offset_calc.get(idx);
      arg0_t* out = (arg0_t*)(data[0] + offsets[0]);
      *out = invoke(f, &data[1], &offsets[1], 1);
    }
  });
#endif
}

#ifdef USE_ROCM
namespace {
template <
    typename TupleLike,
    typename FirstParamTy,
    typename SecondParamTy,
    size_t arity,
    size_t arg_num = 0>
struct check_binary_functor_types_for_specialization {
  constexpr static inline bool check() {
    if constexpr (arity != 2)
      return false;
    if constexpr (arg_num == 0) {
      using SelectedType = std::tuple_element_t<arg_num, TupleLike>;
      if constexpr (std::is_same_v<FirstParamTy, SelectedType>)
        return check_binary_functor_types_for_specialization<
            TupleLike,
            FirstParamTy,
            SecondParamTy,
            arity,
            arg_num + 1>::check();
    } else if constexpr (arg_num == 1) {
      using SelectedType2 = std::tuple_element_t<arg_num, TupleLike>;
      if constexpr (std::is_same_v<SecondParamTy, SelectedType2>)
        return check_binary_functor_types_for_specialization<
            TupleLike,
            FirstParamTy,
            SecondParamTy,
            arity,
            arg_num + 1>::check();
    }
    return false;
  }
};

// Bottom case: if we got this far, assume correct type matching except
// when there are no arguments (arity == 0).
template <
    typename TupleLike,
    typename FirstParamTy,
    typename SecondParamTy,
    size_t arity>
struct check_binary_functor_types_for_specialization<
    TupleLike,
    FirstParamTy,
    SecondParamTy,
    arity,
    arity> {
  constexpr static inline bool check() {
    if constexpr (arity != 0)
      return true;
    return false;
  }
};

template <typename TupleLike, typename FirstParamTy, typename SecondParamTy>
struct check_binary_functor_types_for_specialization<
    TupleLike,
    FirstParamTy,
    SecondParamTy,
    0,
    0> {
  constexpr static inline bool check() {
    return false;
  }
};

// The following is a list of type specializations for vectorized_templated
// elementwise kernel. The three types refer to runtime types of the output
// tensor, first tensor argument, and the second tensor argument used for a
// binary functor.
constexpr std::array rt_binary_specializations = {
    std::array<c10::ScalarType, 3>(
        {c10::CppTypeToScalarType<float>::value,
         c10::CppTypeToScalarType<float>::value,
         c10::CppTypeToScalarType<BFloat16>::value}),
    std::array<c10::ScalarType, 3>(
        {c10::CppTypeToScalarType<float>::value,
         c10::CppTypeToScalarType<BFloat16>::value,
         c10::CppTypeToScalarType<float>::value}),
    std::array<c10::ScalarType, 3>(
        {c10::CppTypeToScalarType<BFloat16>::value,
         c10::CppTypeToScalarType<BFloat16>::value,
         c10::CppTypeToScalarType<float>::value}),
    std::array<c10::ScalarType, 3>(
        {c10::CppTypeToScalarType<float>::value,
         c10::CppTypeToScalarType<float>::value,
         c10::CppTypeToScalarType<Half>::value}),
    std::array<c10::ScalarType, 3>(
        {c10::CppTypeToScalarType<float>::value,
         c10::CppTypeToScalarType<Half>::value,
         c10::CppTypeToScalarType<float>::value}),
    std::array<c10::ScalarType, 3>(
        {c10::CppTypeToScalarType<Half>::value,
         c10::CppTypeToScalarType<Half>::value,
         c10::CppTypeToScalarType<float>::value})};

bool check_binary_rt_types_for_specialization(TensorIteratorBase& iter) {
  if (iter.ninputs() != 2)
    return false;
  for (auto spec : rt_binary_specializations)
    if (iter.dtype(0) == spec[0] && iter.input_dtype(0) == spec[1] &&
        iter.input_dtype(1) == spec[2])
      return true;
  return false;
}

template <int arg_index>
struct type_specialized_kernel_launcher {
  template <typename func_t, typename array_t>
  static void apply(
      ScalarType ret_t,
      ScalarType arg0_t,
      ScalarType arg1_t,
      int64_t numel,
      func_t f,
      array_t data) {
    constexpr ScalarType sret_t = rt_binary_specializations[arg_index][0];
    constexpr ScalarType sarg0_t = rt_binary_specializations[arg_index][1];
    constexpr ScalarType sarg1_t = rt_binary_specializations[arg_index][2];
    if (ret_t == sret_t && arg0_t == sarg0_t && arg1_t == sarg1_t) {
      using cret_t = c10::impl::ScalarTypeToCPPTypeT<sret_t>;
      using carg0_t = c10::impl::ScalarTypeToCPPTypeT<sarg0_t>;
      using carg1_t = c10::impl::ScalarTypeToCPPTypeT<sarg1_t>;
      launch_vectorized_templated_kernel<
          func_t,
          array_t,
          cret_t,
          carg0_t,
          carg1_t>(numel, f, data);
    }
  }
};

template <int arg_index>
struct type_specialized_broadcast_kernel_launcher {
  template <
      typename func_t,
      typename array_t,
      typename dtypes_t,
      typename calc_t>
  static void apply(
      int64_t numel,
      func_t f,
      array_t data,
      dtypes_t dtypes,
      calc_t offset_calc) {
        using traits = function_traits<func_t>;
        using ret_t = typename traits::result_type;
        using arg0_t = typename traits::template arg<0>::type;
        using arg1_t = typename traits::template arg<1>::type;
        if (dtypes[0] == rt_binary_specializations[arg_index][0] &&
          dtypes[1] == rt_binary_specializations[arg_index][1] &&
          dtypes[2] == rt_binary_specializations[arg_index][2]) {
            using ret_cpp_t = c10::impl::ScalarTypeToCPPTypeT<rt_binary_specializations[arg_index][0]>;
            using arg0_cpp_t = c10::impl::ScalarTypeToCPPTypeT<rt_binary_specializations[arg_index][1]>;
            using arg1_cpp_t = c10::impl::ScalarTypeToCPPTypeT<rt_binary_specializations[arg_index][2]>;
            constexpr int grp_sz = 128;
            launch_legacy_kernel_manual_unroll<grp_sz, 4>(numel, [=] GPU_LAMBDA(int idx, bool unrl) {
              if (unrl) {
                auto offsets0 = offset_calc.get(idx);
                auto offsets1 = offset_calc.get(idx + grp_sz);
                auto offsets2 = offset_calc.get(idx + grp_sz * 2);
                auto offsets3 = offset_calc.get(idx + grp_sz * 3);
                void* out0 = data[0] + offsets0[0];
                void* out1 = data[0] + offsets1[0];
                void* out2 = data[0] + offsets2[0];
                void* out3 = data[0] + offsets3[0];
                auto u = c10::load<arg0_cpp_t>(data[1] + offsets0[1]);
                auto v = c10::load<arg1_cpp_t>(data[2] + offsets0[2]);
                ret_t result0 = f(c10::convert<arg0_t>(u), c10::convert<arg1_t>(v));
                auto u1 = c10::load<arg0_cpp_t>(data[1] + offsets1[1]);
                auto v1 = c10::load<arg1_cpp_t>(data[2]+ offsets1[2]);
                ret_t result1 = f(c10::convert<arg0_t>(u1), c10::convert<arg1_t>(v1));
                auto u2 = c10::load<arg0_cpp_t>(data[1] + offsets2[1]);
                auto v2 = c10::load<arg1_cpp_t>(data[2] + offsets2[2]);
                ret_t result2 = f(c10::convert<arg0_t>(u2), c10::convert<arg1_t>(v2));
                auto u3 = c10::load<arg0_cpp_t>(data[1] + offsets3[1]);
                auto v3 = c10::load<arg1_cpp_t>(data[2] + offsets3[2]);
                ret_t result3 = f(c10::convert<arg0_t>(u3), c10::convert<arg1_t>(v3));
                *(ret_cpp_t*)out0 = c10::convert<ret_cpp_t>(result0);
                *(ret_cpp_t*)out1 = c10::convert<ret_cpp_t>(result1);
                *(ret_cpp_t*)out2 = c10::convert<ret_cpp_t>(result2);
                *(ret_cpp_t*)out3 = c10::convert<ret_cpp_t>(result3);
              } else {
                auto offsets = offset_calc.get(idx);
                void* out = data[0] + offsets[0];
                auto u = c10::load<arg0_cpp_t>(data[1] + offsets[1]);
                auto v = c10::load<arg1_cpp_t>(data[2] + offsets[2]);
                ret_t result = f(c10::convert<arg0_t>(u), c10::convert<arg1_t>(v));
                *(ret_cpp_t*)out = c10::convert<ret_cpp_t>(result);
              }
            });
        }
      }
};

} // namespace
#endif

template <typename func_t>
void gpu_kernel_impl(TensorIteratorBase& iter, const func_t& f) {
  if (!needs_dynamic_casting<func_t>::check(iter)) {
    return gpu_kernel_impl_nocast(iter, f);
  }
  using traits = function_traits<func_t>;
  using arg0_t = typename traits::result_type;
  constexpr int ntensors = traits::arity + 1;

  TORCH_INTERNAL_ASSERT(iter.can_use_32bit_indexing());
  TORCH_INTERNAL_ASSERT(iter.ninputs() == traits::arity);
  TORCH_INTERNAL_ASSERT(iter.noutputs() == 1);

  std::array<char*, ntensors> data;
  for (int i = 0; i < ntensors; i++) {
    data[i] = (char*)iter.data_ptr(i);
  }

  int64_t numel = iter.numel();

  bool contiguous = iter.is_contiguous();

  if (contiguous) {
#ifdef USE_ROCM
    // Attempt to call specialized vectorized elementwise kernel
    // that enables interleaving.
    if (check_binary_rt_types_for_specialization(iter) &&
        memory::can_vectorize_up_to<func_t>(data) > 1) {
      // constexpr to reduce the amount of kernels generated for
      // vectorized templated elementwise and limit which functors are actually
      // applied to the load and store at compile time.
      using func_tuple = typename traits::ArgsTuple;
      if constexpr (
          std::is_same_v<float, arg0_t> && traits::arity == 2 &&
          check_binary_functor_types_for_specialization<
              func_tuple,
              float,
              float,
              traits::arity,
              /*arg_num=*/0>::check()) {
        // If we got here, we know we are in one of the specialized cases. We
        // need to translate the runtime type to a statically known type. This
        // is effectively hoisting to the host the switch over runtime type in
        // the kernel in fetch_and_cast.
        memory::detail::static_unroll<
            type_specialized_kernel_launcher,
            rt_binary_specializations.size()>::
            with_args(
                iter.dtype(0),
                iter.input_dtype(0),
                iter.input_dtype(1),
                numel,
                f,
                data);
        return;
      }
    }
    std::array<ScalarType, ntensors> dtypes;
    auto inner_strides = iter.get_inner_strides();
    std::array<int, ntensors> strides;
    for (int i = 0; i < ntensors; i++) {
      dtypes[i] = iter.dtype(i);
      strides[i] = inner_strides[i];
    }
    constexpr int grp_sz = 128;
    launch_legacy_kernel_manual_unroll<grp_sz, 4>(numel, [=] GPU_LAMBDA(int idx, bool unrl) {
      if (unrl) {
        void* out0 = data[0] + strides[0] * idx;
        void* out1 = data[0] + strides[0] * (idx + grp_sz);
        void* out2 = data[0] + strides[0] * (idx + grp_sz * 2);
        void* out3 = data[0] + strides[0] * (idx + grp_sz * 3);
        arg0_t result0 = invoke(f, &data[1], &strides[1], &dtypes[1], idx);
        arg0_t result1 = invoke(f, &data[1], &strides[1], &dtypes[1], (idx + grp_sz));
        arg0_t result2 = invoke(f, &data[1], &strides[1], &dtypes[1], (idx + grp_sz * 2));
        arg0_t result3 = invoke(f, &data[1], &strides[1], &dtypes[1], (idx + grp_sz * 3));
        c10::cast_and_store<arg0_t>(dtypes[0], out0, result0);
        c10::cast_and_store<arg0_t>(dtypes[0], out1, result1);
        c10::cast_and_store<arg0_t>(dtypes[0], out2, result2);
        c10::cast_and_store<arg0_t>(dtypes[0], out3, result3);
      } else {
        void* out = data[0] + strides[0] * idx;
        arg0_t result = invoke(f, &data[1], &strides[1], &dtypes[1], idx);
        c10::cast_and_store<arg0_t>(dtypes[0], out, result);
      }
    });
#else
    auto loader = memory::LoadWithCast<traits::arity>(iter);
    auto storer = memory::StoreWithCast<1>(iter);
    auto input_offset_calculator = TrivialOffsetCalculator<traits::arity>();
    auto output_offset_calculator = TrivialOffsetCalculator<1>();
    launch_unrolled_kernel(
        numel,
        f,
        data,
        input_offset_calculator,
        output_offset_calculator,
        loader,
        storer);
#endif
  } else {
    std::array<ScalarType, ntensors> dtypes;
    for (int i = 0; i < ntensors; i++) {
      dtypes[i] = iter.dtype(i);
    }
    auto offset_calc = ::make_offset_calculator<traits::arity + 1>(iter);
#ifdef USE_ROCM
    if (check_binary_rt_types_for_specialization(iter)) {
      // constexpr to reduce the amount of kernels generated for
      // broadcast elementwise with mexed dtypes and limit which functors are actually
      // applied to the load and store at compile time.
      using func_tuple = typename traits::ArgsTuple;
      if constexpr (
        std::is_same_v<float, arg0_t> && traits::arity == 2 &&
        check_binary_functor_types_for_specialization<
          func_tuple,
          float,
          float,
          traits::arity,
          /*arg_num=*/0>::check()) {
            memory::detail::static_unroll<
              type_specialized_broadcast_kernel_launcher,
              rt_binary_specializations.size()>::with_args(
                numel,
                f,
                data,
                dtypes,
                offset_calc
            );
            return;
      }
    }

    constexpr int grp_sz = 128;
    launch_legacy_kernel_manual_unroll<grp_sz, 4>(numel, [=] GPU_LAMBDA(int idx, bool unrl) {
      if (unrl) {
        auto offsets0 = offset_calc.get(idx);
        auto offsets1 = offset_calc.get(idx + grp_sz);
        auto offsets2 = offset_calc.get(idx + grp_sz * 2);
        auto offsets3 = offset_calc.get(idx + grp_sz * 3);
        void* out0 = data[0] + offsets0[0];
        void* out1 = data[0] + offsets1[0];
        void* out2 = data[0] + offsets2[0];
        void* out3 = data[0] + offsets3[0];
        arg0_t result0 = invoke(f, &data[1], &offsets0[1], &dtypes[1], 1);
        arg0_t result1 = invoke(f, &data[1], &offsets1[1], &dtypes[1], 1);
        arg0_t result2 = invoke(f, &data[1], &offsets2[1], &dtypes[1], 1);
        arg0_t result3 = invoke(f, &data[1], &offsets3[1], &dtypes[1], 1);
        c10::cast_and_store<arg0_t>(dtypes[0], out0, result0);
        c10::cast_and_store<arg0_t>(dtypes[0], out1, result1);
        c10::cast_and_store<arg0_t>(dtypes[0], out2, result2);
        c10::cast_and_store<arg0_t>(dtypes[0], out3, result3);
      } else {
        auto offsets = offset_calc.get(idx);
        void* out = data[0] + offsets[0];
        arg0_t result = invoke(f, &data[1], &offsets[1], &dtypes[1], 1);
        c10::cast_and_store<arg0_t>(dtypes[0], out, result);
      }
    });
#else
    launch_legacy_kernel<128, 4>(numel, [=] GPU_LAMBDA(int idx) {
      auto offsets = offset_calc.get(idx);
      void* out = data[0] + offsets[0];
      arg0_t result = invoke(f, &data[1], &offsets[1], &dtypes[1], 1);
      c10::cast_and_store<arg0_t>(dtypes[0], out, result);
    });
#endif
  }
}

} // namespace at::native
