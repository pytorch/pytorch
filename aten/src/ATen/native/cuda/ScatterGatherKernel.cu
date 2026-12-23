#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/native/TensorAdvancedIndexing.h>
#include <ATen/core/Tensor.h>
#include <ATen/Dispatch.h>
#include <ATen/Dispatch_v2.h>
#include <ATen/OpMathType.h>
#include <ATen/ceil_div.h>
#include <ATen/MemoryOverlap.h>

#include <ATen/native/ScatterGatherChecks.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <ATen/native/cuda/IndexKernelUtils.h>
#include <ATen/native/cuda/Loops.cuh>
#include <ATen/native/cuda/KernelUtils.cuh>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <ATen/cuda/detail/OffsetCalculator.cuh>
#include <ATen/cuda/Atomic.cuh>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/detail/ROCmArch.h>

#include <algorithm>
#include <array>

namespace at::native {

// Implement as functors since lambdas don't get optimized.
class ReduceMultiply {
public:
  template <typename scalar_t>
  constexpr C10_DEVICE void operator() (scalar_t* self_data_start, int64_t index, int64_t numel, const scalar_t * src_data) const {
    (void)numel; // suppress unused warning
    gpuAtomicMul(self_data_start + index, *src_data);
  }
};
static ReduceMultiply reduce_multiply;

class ReduceAdd {
 public:
  template <typename scalar_t>
  constexpr C10_DEVICE void operator() (scalar_t* self_data_start, int64_t index, int64_t numel, const scalar_t * src_data) const {
#if defined(USE_ROCM)
    // TODO: this check is too coarse, revisit, we should only be checking for
    //       the availability of the builtins required by the implementation, at
    //       most.
    if (__builtin_amdgcn_processor_is("gfx942") ||
        __builtin_amdgcn_processor_is("gfx950"))
      return opportunistic_fastAtomicAdd(self_data_start, index, numel, *src_data);
    fastAtomicAdd(self_data_start, index, numel, *src_data, true);
  #else
    fastAtomicAdd(self_data_start, index, numel, *src_data, true);
  #endif
  }
};
static ReduceAdd reduce_add;

class ReduceMean {
public:
  template <typename scalar_t>
  constexpr C10_DEVICE void operator() (scalar_t* self_data_start, int64_t index, int64_t numel, const scalar_t * src_data) const {
    fastAtomicAdd(self_data_start, index, numel, *src_data, true);
  }
};
static ReduceMean reduce_mean;

class ReduceMinimum {
public:
  template <typename scalar_t>
  constexpr C10_DEVICE void operator() (scalar_t* self_data_start, int64_t index, int64_t numel, const scalar_t * src_data) const {
    (void)numel; // suppress unused warning
    gpuAtomicMin(self_data_start + index, *src_data);
  }
};
static ReduceMinimum reduce_minimum;

class ReduceMaximum {
public:
  template <typename scalar_t>
  constexpr C10_DEVICE void operator() (scalar_t* self_data_start, int64_t index, int64_t numel, const scalar_t * src_data) const {
    (void)numel; // suppress unused warning
    gpuAtomicMax(self_data_start + index, *src_data);
  }
};
static ReduceMaximum reduce_maximum;

class TensorAssign {
public:
  template <typename scalar_t>
  constexpr C10_DEVICE void operator() (scalar_t* self_data_start, int64_t index, int64_t numel, const scalar_t * src_data) const {
    (void)numel; // suppress unused warning
    *(self_data_start + index) = *src_data;
  }
};
static TensorAssign tensor_assign;

// The kernels are implemented on an opaque,
// self-aligned type of the correct size,
// to avoid redundant kernels for different types
// of the same size.
template <int N> struct alignas(N) OpaqueType { char data[N]; };

// essentially rewritten related to legacy::launch_kernel parts
template <int nt, int vt, typename func_t>
C10_LAUNCH_BOUNDS_2(nt, vt)
__global__ void _scatter_gather_elementwise_kernel(int N, func_t f) {
  constexpr int nv = nt * vt;
  int idx = nv * blockIdx.x + threadIdx.x;

  #pragma unroll
  for (int i = 0; i < vt; ++i) {
    if (idx < N) {
      f(idx);
      idx += nt;
    }
  }
}

template <int nt, int vt, typename func_t>
static void _launch_scatter_gather_kernel(int64_t N, const func_t& f) {
  TORCH_INTERNAL_ASSERT(N >= 0 && N <= std::numeric_limits<int32_t>::max());
  if (N == 0) {
    return;
  }

  const dim3 block(nt);
  const dim3 grid((N + block.x * vt - 1) / (block.x * vt));
  const auto stream = at::cuda::getCurrentCUDAStream();
  _scatter_gather_elementwise_kernel<nt, vt, func_t><<<grid, block, 0, stream>>>(N, f);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool is_scatter_like, typename scalar_t, typename index_t>
struct _cuda_scatter_gather_internal_kernel {
  template <typename func_t>
  void operator() (
    TensorIterator& iter,
    int64_t index_size,
    int64_t index_stride,
    int64_t numel,  // Do not use `const` qualifier here as it may cause issue in cuda 11.6.x. See #75434, #75545
    const func_t& f
  ) {
    if (!iter.can_use_32bit_indexing()) {
      for (auto& sub_iter : iter.with_32bit_indexing()) {
        _cuda_scatter_gather_internal_kernel<is_scatter_like, scalar_t, index_t>()(
          sub_iter, index_size, index_stride, numel, f
        );
      }
      return;
    }

    char* self_ptr = (char*)iter.data_ptr(0);
    char* src_ptr = (char*)iter.data_ptr(1);
    char* index_ptr = (char*)iter.data_ptr(2);

    if constexpr (!is_scatter_like) {
      // we can go to faster path if we are indexing on the first dim
      // the dst and src are contiguous and all the dims and pts are multiple of 16
      constexpr size_t element_size = sizeof(scalar_t);
      constexpr size_t alignment = 16;
#ifdef USE_ROCM
      if (iter.ndim() == 2 && iter.strides(2)[1] != static_cast<int64_t>(iter.element_size(2)) &&
          at::cuda::detail::is_gfx1250(iter.device(0).index()) &&
          at::native::fast_gather_kernel_eligible<alignment>(iter, self_ptr, src_ptr, index_stride * element_size, element_size, /*allow_strided_index=*/true) &&
          at::native::can_use_vectorized_gather_strided_index<alignment>(iter.device(0).index(), iter.shape()[0] * element_size, iter.shape()[1])) {
        const auto idx_stride = iter.strides(2)[1] / static_cast<int64_t>(iter.element_size(2));
        at::native::launch_vectorized_gather_strided_index_kernel<alignment, index_t>(self_ptr, src_ptr, (index_t*)index_ptr, idx_stride,
            iter.shape()[1], iter.shape()[0] * element_size, index_size, index_stride * element_size, iter.strides(0)[1], /*allow_neg_indices=*/false);
        return;
      }
#endif
      if (at::native::fast_gather_kernel_eligible<alignment>(iter, self_ptr, src_ptr, index_stride * element_size, element_size)) {
        auto slice_size = iter.shape()[0] * element_size;
        auto num_ind = iter.shape()[1];
        auto ind_dim_size = index_size;
        auto inp_stride_bytes = index_stride * element_size;
        auto out_stride_bytes = iter.strides(0)[1];
        if (iter.numel() == 0) return;
        at::native::vectorized_gather_kernel_launch<alignment, index_t>(self_ptr, src_ptr, (index_t*)index_ptr, num_ind, slice_size, ind_dim_size, inp_stride_bytes, out_stride_bytes);
        return;
      }
#ifdef USE_ROCM
      // gfx1250: gathers that neither row gather above takes run as batched
      // gathers instead of _scatter_gather_elementwise_kernel: a row gather
      // when the index is constant along the inner dim (e.g. expanded along
      // the last dim, with rows of any 2-byte alignment and more than two
      // dims), else an element gather.
      if constexpr (std::is_same_v<func_t, TensorAssign>) {
        if (at::cuda::detail::is_gfx1250(iter.device(0).index())) {
          const auto index_stride_bytes = index_stride * static_cast<int64_t>(element_size);
          if (at::native::can_use_batched_row_gather(iter, index_stride_bytes)) {
            at::native::launch_batched_row_gather_kernel(iter, index_size, index_stride_bytes, /*allow_neg_indices=*/false);
            return;
          }
          if (at::native::can_use_batched_element_gather(iter, index_size, index_stride_bytes)) {
            at::native::launch_batched_element_gather_kernel(iter, index_size, index_stride_bytes, /*allow_neg_indices=*/false);
            return;
          }
        }
      }
#endif
    }

    if constexpr (is_scatter_like && std::is_same_v<func_t, TensorAssign>) {
      constexpr size_t element_size = sizeof(scalar_t);
      constexpr size_t alignment = 16;
      if (at::native::fast_scatter_kernel_eligible<alignment>(
              iter, self_ptr, src_ptr, index_stride * element_size, element_size)) {
        if (iter.numel() == 0) return;
        at::native::vectorized_scatter_kernel_launch<
            at::native::ScatterCopyOp, alignment, char, index_t>(
            self_ptr, src_ptr, reinterpret_cast<index_t*>(index_ptr),
            iter.shape()[1], iter.shape()[0] * element_size, index_size,
            index_stride * element_size, iter.strides(1)[1]);
        return;
      }
    }

#if !defined(USE_ROCM)
    if constexpr (is_scatter_like && std::is_same_v<func_t, ReduceAdd> &&
        (std::is_same_v<scalar_t, float> || std::is_same_v<scalar_t, double> ||
         std::is_same_v<scalar_t, c10::Half> || std::is_same_v<scalar_t, c10::BFloat16>)) {
      constexpr size_t element_size = sizeof(scalar_t);
      constexpr size_t alignment = 16;
      if (at::native::fast_scatter_kernel_eligible<alignment>(iter, self_ptr, src_ptr, index_stride * element_size, element_size)) {
        auto slice_size = iter.shape()[0] * element_size;
        auto num_ind = iter.shape()[1];
        auto self_stride_bytes = index_stride * element_size;
        auto src_stride_bytes = iter.strides(1)[1];
        if (iter.numel() == 0) return;
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12080
        if (at::cuda::getCurrentDeviceProperties()->major >= 9) {
          at::native::tma_scatter_kernel_launch<at::native::ScatterAddOp, scalar_t, index_t>(
              reinterpret_cast<scalar_t*>(self_ptr),
              reinterpret_cast<const scalar_t*>(src_ptr),
              reinterpret_cast<index_t*>(index_ptr),
              num_ind, static_cast<int>(iter.shape()[0]), index_size,
              self_stride_bytes, src_stride_bytes);
          return;
        }
#endif
        at::native::vectorized_scatter_kernel_launch<
            at::native::ScatterAddOp, alignment, scalar_t, index_t>(
            reinterpret_cast<scalar_t*>(self_ptr),
            reinterpret_cast<const scalar_t*>(src_ptr),
            reinterpret_cast<index_t*>(index_ptr),
            num_ind, slice_size, index_size,
            self_stride_bytes, src_stride_bytes);
        return;
      }
    }
#endif
#if !defined(USE_ROCM) && defined(CUDA_VERSION) && CUDA_VERSION >= 11000
    if constexpr (is_scatter_like &&
        (std::is_same_v<func_t, ReduceMinimum> ||
         std::is_same_v<func_t, ReduceMaximum>) &&
        (std::is_same_v<scalar_t, c10::Half> ||
         std::is_same_v<scalar_t, c10::BFloat16>)) {
      constexpr size_t element_size = sizeof(scalar_t);
      constexpr size_t alignment = 16;
      if (at::native::fast_scatter_kernel_eligible<alignment>(
              iter, self_ptr, src_ptr, index_stride * element_size, element_size)) {
        auto slice_size = iter.shape()[0] * element_size;
        auto num_ind = iter.shape()[1];
        auto self_stride_bytes = index_stride * element_size;
        auto src_stride_bytes = iter.strides(1)[1];
        auto ind_dim_size = index_size;
        if (iter.numel() == 0) return;
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12080
        if (at::cuda::getCurrentDeviceProperties()->major >= 9) {
          if constexpr (std::is_same_v<func_t, ReduceMaximum>) {
            at::native::tma_scatter_kernel_launch<at::native::ScatterMaxOp, scalar_t, index_t>(
                reinterpret_cast<scalar_t*>(self_ptr),
                reinterpret_cast<const scalar_t*>(src_ptr),
                reinterpret_cast<index_t*>(index_ptr), num_ind,
                static_cast<int>(iter.shape()[0]), ind_dim_size,
                self_stride_bytes, src_stride_bytes);
          } else {
            at::native::tma_scatter_kernel_launch<at::native::ScatterMinOp, scalar_t, index_t>(
                reinterpret_cast<scalar_t*>(self_ptr),
                reinterpret_cast<const scalar_t*>(src_ptr),
                reinterpret_cast<index_t*>(index_ptr), num_ind,
                static_cast<int>(iter.shape()[0]), ind_dim_size,
                self_stride_bytes, src_stride_bytes);
          }
          return;
        }
#endif
        if constexpr (std::is_same_v<func_t, ReduceMaximum>) {
          at::native::vectorized_scatter_kernel_launch<at::native::ScatterMaxOp, alignment, scalar_t, index_t>(
              reinterpret_cast<scalar_t*>(self_ptr),
              reinterpret_cast<const scalar_t*>(src_ptr),
              reinterpret_cast<index_t*>(index_ptr), num_ind, slice_size,
              ind_dim_size, self_stride_bytes, src_stride_bytes);
        } else {
          at::native::vectorized_scatter_kernel_launch<at::native::ScatterMinOp, alignment, scalar_t, index_t>(
              reinterpret_cast<scalar_t*>(self_ptr),
              reinterpret_cast<const scalar_t*>(src_ptr),
              reinterpret_cast<index_t*>(index_ptr), num_ind, slice_size,
              ind_dim_size, self_stride_bytes, src_stride_bytes);
        }
        return;
      }
    }
#endif
    auto offset_calc = make_offset_calculator<3>(iter);
    auto loop = [=]C10_DEVICE(int i) {
      auto offsets = offset_calc.get(i);

      int64_t idx_dim = *(index_t*)(index_ptr + offsets[2]);
      CUDA_KERNEL_ASSERT_VERBOSE(idx_dim >= 0 && idx_dim < index_size
        && "scatter gather kernel index out of bounds", "Expected 0 <= idx_dim < index_size (%ld), but got idx_dim = %ld", index_size, idx_dim);

      f(
        (scalar_t*)(self_ptr + offsets[0]),
        is_scatter_like ? idx_dim * index_stride : 0,
        numel,
        (scalar_t*)(src_ptr + offsets[1]) + (is_scatter_like ? 0 : idx_dim * index_stride)
      );
    };

    _launch_scatter_gather_kernel<num_threads(), thread_work_size()>(iter.numel(), loop);

  }
}; // struct _cuda_scatter_gather_internal_kernel

template <bool is_scatter_like = true, bool cast_to_opaque = true>
struct cuda_scatter_gather_base_kernel {
  void operator()(
    const Tensor& self, int64_t dim,
    const Tensor& index, const Tensor& src,
    const std::string& method_name,
    const ReduceAdd& f
  ) {
    at::assert_no_internal_overlap(self);

    auto index_sizes = ensure_nonempty_vec(index.sizes().vec());
    auto self_strides = ensure_nonempty_vec(self.strides().vec());
    auto src_strides = ensure_nonempty_vec(src.strides().vec());

    // restride self and src such that
    // self.shape = src.shape = index.shape
    //
    // restride stride[dim] such that
    // if (is_scatter_like) self.stride[dim] = 0
    // else src.stride[dim] = 0
    auto self_restrided = is_scatter_like ?
        restride_dim(self, dim, index_sizes)
      : self.as_strided(index_sizes, self_strides);
    auto src_restrided = is_scatter_like ?
        src.as_strided(index_sizes, src_strides)
      : restride_dim(src, dim, index_sizes);

    auto iter = TensorIteratorConfig()
      .set_check_mem_overlap(false)
      .check_all_same_dtype(false)
      .resize_outputs(false)
      .add_output(self_restrided)
      .add_const_input(src_restrided)
      .add_const_input(index)
      .build();

    auto self_dim_stride = ensure_nonempty_stride(self, dim);
    auto self_dim_size = ensure_nonempty_size(self, dim);

    auto src_dim_stride = ensure_nonempty_stride(src, dim);
    auto src_dim_size = ensure_nonempty_size(src, dim);

    auto index_size = is_scatter_like ? self_dim_size : src_dim_size;
    auto index_stride = is_scatter_like ? self_dim_stride : src_dim_stride;


    AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(
      at::ScalarType::Half, at::ScalarType::Bool, at::ScalarType::BFloat16,
      iter.dtype(),
      "cuda_scatter_gather_base_kernel_func", [&] {
        using dtype = std::conditional_t<cast_to_opaque,
          OpaqueType<sizeof(scalar_t)>, scalar_t>;

        AT_DISPATCH_INDEX_TYPES(index.scalar_type(), "cuda_scatter_gather_base_kernel_func", [&] () {
          _cuda_scatter_gather_internal_kernel<is_scatter_like, dtype, index_t>()(
            iter, index_size, index_stride, self.numel(), f
          );
        });
      }
    );
  }

  void operator()(
    const Tensor& self, int64_t dim,
    const Tensor& index, const Tensor& src,
    const std::string& method_name,
    const TensorAssign& f
  ) {
    at::assert_no_internal_overlap(self);

    auto index_sizes = ensure_nonempty_vec(index.sizes().vec());
    auto self_strides = ensure_nonempty_vec(self.strides().vec());
    auto src_strides = ensure_nonempty_vec(src.strides().vec());

    // restride self and src such that
    // self.shape = src.shape = index.shape
    //
    // restride stride[dim] such that
    // if (is_scatter_like) self.stride[dim] = 0
    // else src.stride[dim] = 0
    auto self_restrided = is_scatter_like ?
        restride_dim(self, dim, index_sizes)
      : self.as_strided(index_sizes, self_strides);
    auto src_restrided = is_scatter_like ?
        src.as_strided(index_sizes, src_strides)
      : restride_dim(src, dim, index_sizes);

    auto iter = TensorIteratorConfig()
      .set_check_mem_overlap(false)
      .check_all_same_dtype(false)
      .resize_outputs(false)
      .add_output(self_restrided)
      .add_const_input(src_restrided)
      .add_const_input(index)
      .build();

    auto self_dim_stride = ensure_nonempty_stride(self, dim);
    auto self_dim_size = ensure_nonempty_size(self, dim);

    auto src_dim_stride = ensure_nonempty_stride(src, dim);
    auto src_dim_size = ensure_nonempty_size(src, dim);

    auto index_size = is_scatter_like ? self_dim_size : src_dim_size;
    auto index_stride = is_scatter_like ? self_dim_stride : src_dim_stride;

    if (self.is_quantized()) {
      TORCH_CHECK(
          self.qscheme() == kPerTensorAffine,
          "Only per_tensor quantized quantized tensors are supported by gather.")
      AT_DISPATCH_QINT_TYPES(iter.dtype(), "gather_quant_cuda", [&] {
        using dtype = std::conditional_t<cast_to_opaque,
            OpaqueType<sizeof(scalar_t)>, scalar_t>;
        AT_DISPATCH_INDEX_TYPES(index.scalar_type(), "cuda_scatter_gather_base_kernel_func", [&] () {
          _cuda_scatter_gather_internal_kernel<is_scatter_like, dtype, index_t>()(
            iter, index_size, index_stride, self.numel(), f
          );
        });
      });
    } else {
      AT_DISPATCH_V2(
          iter.dtype(),
          "gather_cuda",
          AT_WRAP([&] {
            using dtype = std::conditional_t<cast_to_opaque,
                OpaqueType<sizeof(scalar_t)>, scalar_t>;
            AT_DISPATCH_INDEX_TYPES(index.scalar_type(), "cuda_scatter_gather_base_kernel_func", [&] () {
              _cuda_scatter_gather_internal_kernel<is_scatter_like, dtype, index_t>()(
                iter, index_size, index_stride, self.numel(), f
              );
            });
          }),
          AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
          AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES),
          AT_EXPAND(AT_FLOAT8_TYPES),
          kComplexHalf,
          kBComplex32,
          kHalf,
          kBool,
          kBFloat16);
    }
  }

  template <typename func_t>
  void operator()(
    const Tensor& self, int64_t dim,
    const Tensor& index, const Tensor& src,
    const std::string& method_name,
    const func_t& f
  ) {
    at::assert_no_internal_overlap(self);

    auto index_sizes = ensure_nonempty_vec(index.sizes().vec());
    auto self_strides = ensure_nonempty_vec(self.strides().vec());
    auto src_strides = ensure_nonempty_vec(src.strides().vec());

    // restride self and src such that
    // self.shape = src.shape = index.shape
    //
    // restride stride[dim] such that
    // if (is_scatter_like) self.stride[dim] = 0
    // else src.stride[dim] = 0
    auto self_restrided = is_scatter_like ?
        restride_dim(self, dim, index_sizes)
      : self.as_strided(index_sizes, self_strides);
    auto src_restrided = is_scatter_like ?
        src.as_strided(index_sizes, src_strides)
      : restride_dim(src, dim, index_sizes);

    auto iter = TensorIteratorConfig()
      .set_check_mem_overlap(false)
      .check_all_same_dtype(false)
      .resize_outputs(false)
      .add_output(self_restrided)
      .add_const_input(src_restrided)
      .add_const_input(index)
      .build();

    auto self_dim_stride = ensure_nonempty_stride(self, dim);
    auto self_dim_size = ensure_nonempty_size(self, dim);

    auto src_dim_stride = ensure_nonempty_stride(src, dim);
    auto src_dim_size = ensure_nonempty_size(src, dim);

    auto index_size = is_scatter_like ? self_dim_size : src_dim_size;
    auto index_stride = is_scatter_like ? self_dim_stride : src_dim_stride;

    AT_DISPATCH_ALL_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      iter.dtype(),
      "cuda_scatter_gather_base_kernel_func", [&] {
        using dtype = std::conditional_t<cast_to_opaque,
          OpaqueType<sizeof(scalar_t)>, scalar_t>;

        AT_DISPATCH_INDEX_TYPES(index.scalar_type(), "cuda_scatter_gather_base_kernel_func", [&] () {
          _cuda_scatter_gather_internal_kernel<is_scatter_like, dtype, index_t>()(
            iter, index_size, index_stride, self.numel(), f
          );
        });
      }
    );
  }
}; // struct cuda_scatter_gather_base_kernel

template <typename scalar_t, typename index_t>
struct _cuda_scatter_fill_internal_kernel {
  template <typename func_t>
  void operator()(
    TensorIterator& iter,
    scalar_t src_val,
    int64_t index_size,
    int64_t index_stride,
    int64_t numel,  // Do not use `const` qualifier here as it may cause issue in cuda 11.6.x. See #75434, #75545
    const func_t& f
  ) {
    if (!iter.can_use_32bit_indexing()) {
      for (auto& sub_iter : iter.with_32bit_indexing()) {
        _cuda_scatter_fill_internal_kernel<scalar_t, index_t>()(
          sub_iter, src_val, index_size, index_stride, numel, f
        );
      }
      return;
    }

    char* self_ptr = (char*)iter.data_ptr(0);
    char* index_ptr = (char*)iter.data_ptr(1);

    auto offset_calc = make_offset_calculator<2>(iter);
    auto loop = [=]C10_DEVICE(int i) {
      auto offsets = offset_calc.get(i);

      int64_t idx_dim = *(index_t*)(index_ptr + offsets[1]);
      CUDA_KERNEL_ASSERT_VERBOSE(idx_dim >= 0 && idx_dim < index_size
        && "index out of bounds", "Expected 0 <= idx_dim < index_size (%ld), but got idx_dim = %ld", index_size, idx_dim);

      f(
        (scalar_t*)(self_ptr + offsets[0]),
        idx_dim * index_stride,
        numel,
        (scalar_t*)&src_val
      );
    };

    _launch_scatter_gather_kernel<num_threads(), thread_work_size()>(iter.numel(), loop);
  }
}; // struct _cuda_scatter_fill_internal_kernel

template <bool cast_to_opaque = true>
struct cuda_scatter_fill_base_kernel {
  template <typename func_t>
  void operator()(
    const Tensor& self, int64_t dim,
    const Tensor& index, Scalar src,
    const std::string& method_name,
    const func_t& f
  ) {
    at::assert_no_internal_overlap(self);

    auto index_sizes = ensure_nonempty_vec(index.sizes().vec());

    // restride self such that
    // self.shape = index.shape and
    // self.stride[dim] = 0
    auto self_restrided = restride_dim(self, dim, index_sizes);

    auto iter = TensorIteratorConfig()
      .set_check_mem_overlap(false)
      .check_all_same_dtype(false)
      .resize_outputs(false)
      .add_output(self_restrided)
      .add_const_input(index)
      .build();

    auto index_size = ensure_nonempty_size(self, dim);
    auto index_stride = ensure_nonempty_stride(self, dim);

    AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(
      at::ScalarType::Half, at::ScalarType::Bool, at::ScalarType::BFloat16,
      iter.dtype(),
      "cuda_scatter_fill_base_kernel_func", [&] {
        using dtype = std::conditional_t<cast_to_opaque,
          OpaqueType<sizeof(scalar_t)>, scalar_t>;

        auto src_scalar_val = src.to<scalar_t>();
        auto src_val = *(dtype*)&src_scalar_val;

        AT_DISPATCH_INDEX_TYPES(index.scalar_type(), "cuda_scatter_fill_base_kernel_func", [&] () {
          _cuda_scatter_fill_internal_kernel<dtype, index_t>()(
            iter, src_val, index_size, index_stride, self.numel(), f
          );
        });
      }
    );
  }

  void operator()(
    const Tensor& self, int64_t dim,
    const Tensor& index, Scalar src,
    const std::string& method_name,
    const TensorAssign& f
  ) {
    at::assert_no_internal_overlap(self);

    auto index_sizes = ensure_nonempty_vec(index.sizes().vec());
    auto self_restrided = restride_dim(self, dim, index_sizes);

    auto iter = TensorIteratorConfig()
      .set_check_mem_overlap(false)
      .check_all_same_dtype(false)
      .resize_outputs(false)
      .add_output(self_restrided)
      .add_const_input(index)
      .build();

    auto index_size = ensure_nonempty_size(self, dim);
    auto index_stride = ensure_nonempty_stride(self, dim);

    AT_DISPATCH_V2(
      iter.dtype(),
      "cuda_scatter_fill_base_kernel_func",
      AT_WRAP([&] {
        using dtype = std::conditional_t<cast_to_opaque,
          OpaqueType<sizeof(scalar_t)>, scalar_t>;

        const auto src_scalar_val = src.to<scalar_t>();
        const auto src_val = *reinterpret_cast<const dtype*>(&src_scalar_val);

        AT_DISPATCH_INDEX_TYPES(index.scalar_type(), "cuda_scatter_fill_base_kernel_func", [&] () {
          _cuda_scatter_fill_internal_kernel<dtype, index_t>()(
            iter, src_val, index_size, index_stride, self.numel(), f
          );
        });
      }),
      AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
      AT_EXPAND(AT_FLOAT8_TYPES),
      kHalf, kBool, kBFloat16);
  }

  void operator()(
    const Tensor& self, int64_t dim,
    const Tensor& index, Scalar src,
    const std::string& method_name,
    const ReduceMultiply& f
  ) {
    at::assert_no_internal_overlap(self);

    auto index_sizes = ensure_nonempty_vec(index.sizes().vec());

    // restride self such that
    // self.shape = index.shape and
    // self.stride[dim] = 0
    auto self_restrided = restride_dim(self, dim, index_sizes);

    auto iter = TensorIteratorConfig()
      .set_check_mem_overlap(false)
      .check_all_same_dtype(false)
      .resize_outputs(false)
      .add_output(self_restrided)
      .add_const_input(index)
      .build();

    auto index_size = ensure_nonempty_size(self, dim);
    auto index_stride = ensure_nonempty_stride(self, dim);

    AT_DISPATCH_ALL_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      iter.dtype(),
      "cuda_scatter_fill_base_kernel_reduce_multiply", [&] {
        using dtype = std::conditional_t<cast_to_opaque,
          OpaqueType<sizeof(scalar_t)>, scalar_t>;

        auto src_scalar_val = src.to<scalar_t>();
        auto src_val = *(dtype*)&src_scalar_val;

        AT_DISPATCH_INDEX_TYPES(index.scalar_type(), "cuda_scatter_fill_base_kernel_reduce_multiply", [&] () {
          _cuda_scatter_fill_internal_kernel<dtype, index_t>()(
            iter, src_val, index_size, index_stride, self.numel(), f
          );
        });
      }
    );
  }
}; // struct cuda_scatter_fill_base_kernel

void gather_cuda_kernel(const Tensor& result, const Tensor& self, int64_t dim, const Tensor& index) {
  cuda_scatter_gather_base_kernel</*is_scatter_like=*/false>()(
    result, dim, index, self,
    "gather_out_cuda", tensor_assign);
}

void scatter_cuda_kernel(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& src) {
  // When indices are not unique, the behavior is non-deterministic
  globalContext().alertNotDeterministic("scatter_cuda_");
  cuda_scatter_gather_base_kernel<>()(
    self, dim, index, src,
    "scatter_cuda_", tensor_assign);
}

void scatter_fill_cuda_kernel(const Tensor& self, int64_t dim, const Tensor& index, const Scalar& src) {
  cuda_scatter_fill_base_kernel<>()(
    self, dim, index, src,
    "scatter_fill_cuda_", tensor_assign);
}

void scatter_add_cuda_kernel(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& src) {
  cuda_scatter_gather_base_kernel</*is_scatter_like=*/true, /*cast_to_opaque=*/false>()(
    self, dim, index, src,
    "scatter_add_cuda_", reduce_add);
}

namespace {

// Slice layout, passed to the N-D kernel by value. It avoids the host cost of a
// TensorIterator. 2D last-dim uses a dedicated division-free kernel below.
struct ScatterSliceMeta {
  static constexpr int MAX_DIMS = 12;
  int64_t slice_sizes[MAX_DIMS];
  int64_t out_strides[MAX_DIMS];
  int64_t idx_strides[MAX_DIMS];
  int64_t src_strides[MAX_DIMS];
  int64_t out_dim_stride;
  int64_t idx_dim_stride;
  int64_t src_dim_stride;
  int64_t self_dim_size;
  int64_t index_dim_size;
  int num_slice_dims;
};

// Scatters one slice in order k = 0..K-1, so every run gives the same bits.
// When opmath_t is wider than scalar_t (Half, BFloat16), an add sums all
// duplicates of an index in opmath_t and rounds once, like the CPU kernel.
// Example: bf16 out = 1.0, src = [0.003] * 32, all to one index:
//   rounding after each add -> 1.0 (0.003 is under half a bf16 step at 1.0)
//   rounding once           -> 1.09375, the CPU result
template <typename scalar_t, bool Accumulate>
__device__ __forceinline__ void scatter_deterministic_one_slice(
    scalar_t* __restrict__ out,
    int64_t out_dim_stride,
    const int64_t* __restrict__ index,
    int64_t idx_dim_stride,
    const scalar_t* __restrict__ src,
    int64_t src_dim_stride,
    int64_t self_dim_size,
    int64_t index_dim_size) {
  using acc_t = at::opmath_type<scalar_t>;
  for (int64_t k = 0; k < index_dim_size; ++k) {
    const int64_t dst_index = index[k * idx_dim_stride];
    CUDA_KERNEL_ASSERT_VERBOSE(
        dst_index >= 0 && dst_index < self_dim_size &&
            "scatter gather kernel index out of bounds",
        "Expected 0 <= idx_dim < index_size (%ld), but got idx_dim = %ld",
        self_dim_size,
        dst_index);
    scalar_t* dst_ptr = out + dst_index * out_dim_stride;
    if constexpr (!Accumulate) {
      *dst_ptr = src[k * src_dim_stride];
    } else if constexpr (std::is_same_v<acc_t, scalar_t>) {
      *dst_ptr = *dst_ptr + src[k * src_dim_stride];
    } else {
      // Skip k if an earlier k had the same index: that one summed both.
      bool seen = false;
      for (int64_t j = 0; j < k && !seen; ++j) {
        seen = index[j * idx_dim_stride] == dst_index;
      }
      if (seen) {
        continue;
      }

      acc_t sum = static_cast<acc_t>(*dst_ptr) +
          static_cast<acc_t>(src[k * src_dim_stride]);
      for (int64_t j = k + 1; j < index_dim_size; ++j) {
        if (index[j * idx_dim_stride] == dst_index) {
          sum += static_cast<acc_t>(src[j * src_dim_stride]);
        }
      }
      *dst_ptr = static_cast<scalar_t>(sum);
    }
  }
}

// Deterministic 2D last-dim fast path: each thread owns one independent row
// and processes k = 0..K-1 in order with zero atomics.
template <typename scalar_t, bool Accumulate>
__global__ void scatter_deterministic_2d_lastdim_kernel(
    scalar_t* __restrict__ out,
    const int64_t* __restrict__ index,
    const scalar_t* __restrict__ src,
    int64_t num_rows,
    int64_t self_dim_size,
    int64_t index_dim_size,
    int64_t out_row_stride,
    int64_t idx_row_stride,
    int64_t src_row_stride) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       r < num_rows;
       r += stride) {
    scatter_deterministic_one_slice<scalar_t, Accumulate>(
        out + r * out_row_stride,
        /*out_dim_stride=*/1,
        index + r * idx_row_stride,
        /*idx_dim_stride=*/1,
        src + r * src_row_stride,
        /*src_dim_stride=*/1,
        self_dim_size,
        index_dim_size);
  }
}

// General N-D slice-parallel deterministic scatter / scatter_add: each thread
// owns one independent slice across all dims != dim and loops k = 0..K-1 in
// order.
template <typename scalar_t, bool Accumulate>
__global__ void scatter_deterministic_slice_nd_kernel(
    scalar_t* __restrict__ out,
    const int64_t* __restrict__ index,
    const scalar_t* __restrict__ src,
    int64_t num_slices,
    ScatterSliceMeta meta) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t s = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       s < num_slices;
       s += stride) {
    int64_t rem = s;
    int64_t out_off = 0;
    int64_t idx_off = 0;
    int64_t src_off = 0;
    for (int d = meta.num_slice_dims - 1; d >= 0; --d) {
      const int64_t sz = meta.slice_sizes[d];
      const int64_t coord = rem % sz;
      rem /= sz;
      out_off += coord * meta.out_strides[d];
      idx_off += coord * meta.idx_strides[d];
      src_off += coord * meta.src_strides[d];
    }
    scatter_deterministic_one_slice<scalar_t, Accumulate>(
        out + out_off,
        meta.out_dim_stride,
        index + idx_off,
        meta.idx_dim_stride,
        src + src_off,
        meta.src_dim_stride,
        meta.self_dim_size,
        meta.index_dim_size);
  }
}

// The dtypes of the kernels above. index_put_ handles the others.
#define SCATTER_SLICE_ADD_TYPES \
  AT_EXPAND(AT_FLOATING_TYPES), AT_EXPAND(AT_COMPLEX_TYPES), kHalf, kBFloat16
#define SCATTER_SLICE_COPY_TYPES \
  AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX), kHalf, kBFloat16, kBool

// scatter_meta_impl already checked that self, index and src have the same number
// of dims, and that self and src have the same dtype.
bool can_use_deterministic_slice_scatter(
    const Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& src,
    bool accumulate) {
  constexpr std::array add_types = {SCATTER_SLICE_ADD_TYPES};
  constexpr std::array copy_types = {SCATTER_SLICE_COPY_TYPES};
  const auto st = self.scalar_type();
  const auto has_kernel = [st](const auto& types) {
    return std::find(types.begin(), types.end(), st) != types.end();
  };
  if (!(accumulate ? has_kernel(add_types) : has_kernel(copy_types)) ||
      index.scalar_type() != kLong) {
    return false;
  }

  if (self.dim() < 2 || self.dim() > ScatterSliceMeta::MAX_DIMS) {
    return false;
  }

  // Per-op K caps independent of slice count so path selection is
  // batch-invariant for every layout. Half/BFloat16 adds sum duplicates in fp32
  // (O(K^2)): K <= 16.
  int64_t max_k = 256;
  if (accumulate) {
    max_k = at::isReducedFloatingType(st) ? 16 : 128;
  }
  if (index.size(dim) > max_k) {
    return false;
  }

  if (at::has_internal_overlap(self) != MemOverlap::No) {
    return false;
  }

  // Check storage aliasing first so non-overlapping broadcast or sliced
  // src/index tensors (where get_overlap_status returns TooHard) still take
  // the slice-parallel fast path.
  const auto may_overlap = [&self](const Tensor& t) {
    return self.is_alias_of(t) &&
        at::get_overlap_status(self, t) != MemOverlapStatus::No;
  };
  return !may_overlap(src) && !may_overlap(index);
}

template <bool Accumulate>
void launch_scatter_deterministic_slice(
    const Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& src) {
  const int64_t ndim = self.dim();
  TORCH_INTERNAL_ASSERT(ndim >= 2 && ndim <= ScatterSliceMeta::MAX_DIMS);
  const int64_t index_dim_size = index.size(dim);
  TORCH_INTERNAL_ASSERT(index_dim_size > 0);
  const int64_t num_slices = index.numel() / index_dim_size;
  constexpr int BLOCK = 256;
  const int grid = static_cast<int>(
      std::min<int64_t>((num_slices + BLOCK - 1) / BLOCK, 65535));
  const auto stream = at::cuda::getCurrentCUDAStream();

  const bool fast_2d_lastdim = ndim == 2 && dim == 1 && self.stride(1) == 1 &&
      index.stride(1) == 1 && src.stride(1) == 1;

  ScatterSliceMeta meta{};
  if (!fast_2d_lastdim) {
    meta.out_dim_stride = self.stride(dim);
    meta.idx_dim_stride = index.stride(dim);
    meta.src_dim_stride = src.stride(dim);
    meta.self_dim_size = self.size(dim);
    meta.index_dim_size = index_dim_size;
    int sd = 0;
    for (int64_t d = 0; d < ndim; ++d) {
      if (d == dim) {
        continue;
      }
      meta.slice_sizes[sd] = index.size(d);
      meta.out_strides[sd] = self.stride(d);
      meta.idx_strides[sd] = index.stride(d);
      meta.src_strides[sd] = src.stride(d);
      ++sd;
    }
    meta.num_slice_dims = sd;
  }

  auto launch = [&](auto elem) {
    using elem_t = decltype(elem);
    auto* self_data = static_cast<elem_t*>(self.mutable_data_ptr());
    const auto* src_data = static_cast<const elem_t*>(src.const_data_ptr());
    if (fast_2d_lastdim) {
      scatter_deterministic_2d_lastdim_kernel<elem_t, Accumulate>
          <<<grid, BLOCK, 0, stream>>>(
              self_data,
              index.const_data_ptr<int64_t>(),
              src_data,
              num_slices,
              self.size(1),
              index_dim_size,
              self.stride(0),
              index.stride(0),
              src.stride(0));
    } else {
      scatter_deterministic_slice_nd_kernel<elem_t, Accumulate>
          <<<grid, BLOCK, 0, stream>>>(
              self_data,
              index.const_data_ptr<int64_t>(),
              src_data,
              num_slices,
              meta);
    }
  };

  if constexpr (Accumulate) {
    AT_DISPATCH_V2(
        self.scalar_type(),
        "scatter_add_deterministic_slice_cuda",
        AT_WRAP([&] { launch(scalar_t{}); }),
        AT_EXPAND(SCATTER_SLICE_ADD_TYPES));
  } else {
    // A copy only needs the element size.
    AT_DISPATCH_V2(
        self.scalar_type(),
        "scatter_src_deterministic_slice_cuda",
        AT_WRAP([&] { launch(OpaqueType<sizeof(scalar_t)>{}); }),
        AT_EXPAND(SCATTER_SLICE_COPY_TYPES));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#undef SCATTER_SLICE_ADD_TYPES
#undef SCATTER_SLICE_COPY_TYPES

} // namespace

bool try_scatter_deterministic_cuda_kernel(
    const Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& src,
    bool accumulate) {
  if (!can_use_deterministic_slice_scatter(self, dim, index, src, accumulate)) {
    return false;
  }
  if (accumulate) {
    launch_scatter_deterministic_slice</*Accumulate=*/true>(
        self, dim, index, src);
  } else {
    launch_scatter_deterministic_slice</*Accumulate=*/false>(
        self, dim, index, src);
  }
  return true;
}

void scatter_reduce_cuda_kernel(const Tensor& self, const int64_t dim, const Tensor& index,
                               const Tensor& src, const ReductionType& reduce) {
  // See Note [Writing Nondeterministic Operations]
  // Nondeterministic because of atomicAdd/AtomicMul usage
  globalContext().alertNotDeterministic("scatter_reduce_cuda_kernel");
  switch (reduce) {
  case ReductionType::SUM :
    cuda_scatter_gather_base_kernel<true, false>()(self, dim, index, src,
                                       "scatter_reduce_cuda_add_", reduce_add);
    break;
  case ReductionType::PROD :
    cuda_scatter_gather_base_kernel<true, false>()(self, dim, index, src,
                                       "scatter_reduce_cuda_multiply_", reduce_multiply);
    break;
  default :
    break;
  }
}

void scatter_reduce_two_cuda_kernel(const Tensor& self, const int64_t dim, const Tensor& index,
                                    const Tensor& src, const ReductionType& reduce) {
  switch (reduce) {
  case ReductionType::SUM :
    cuda_scatter_gather_base_kernel<true, false>()(self, dim, index, src,
            "scatter_reduce_cuda_sum_", reduce_add);
    break;
  case ReductionType::PROD :
    globalContext().alertNotDeterministic("scatter_reduce_cuda_prod_");
    cuda_scatter_gather_base_kernel<true, false>()(self, dim, index, src,
            "scatter_reduce_cuda_prod_", reduce_multiply);
    break;
  case ReductionType::MAX :
    cuda_scatter_gather_base_kernel<true, false>()(self, dim, index, src,
            "scatter_reduce_cuda_amax_", reduce_maximum);
    break;
  case ReductionType::MIN :
    cuda_scatter_gather_base_kernel<true, false>()(self, dim, index, src,
            "scatter_reduce_cuda_amin_", reduce_minimum);
    break;
  case ReductionType::MEAN :
    cuda_scatter_gather_base_kernel<true, false>()(self, dim, index, src,
            "scatter_reduce_cuda_mean_", reduce_mean);
    break;
  }
}

void scatter_scalar_reduce_cuda_kernel(const Tensor& self, const int64_t dim, const Tensor& index,
                               const Scalar& value, const ReductionType& reduce) {
  switch (reduce) {
  case ReductionType::SUM :
    cuda_scatter_fill_base_kernel<false>()(self, dim, index, value,
                                      "scatter_fill_cuda_add_", reduce_add);
    break;
  case ReductionType::PROD :
    cuda_scatter_fill_base_kernel<false>()(self, dim, index, value,
                                      "scatter_fill_cuda_multiply_", reduce_multiply);
    break;
  default :
    break;
  }
}


REGISTER_DISPATCH(gather_stub, &gather_cuda_kernel)
REGISTER_DISPATCH(scatter_stub, &scatter_cuda_kernel)
REGISTER_DISPATCH(scatter_fill_stub, &scatter_fill_cuda_kernel)
REGISTER_DISPATCH(scatter_add_stub, &scatter_add_cuda_kernel)
REGISTER_DISPATCH(scatter_reduce_stub, &scatter_reduce_cuda_kernel)
REGISTER_DISPATCH(scatter_scalar_reduce_stub, &scatter_scalar_reduce_cuda_kernel)
REGISTER_DISPATCH(scatter_reduce_two_stub, &scatter_reduce_two_cuda_kernel)
REGISTER_DISPATCH(try_scatter_deterministic_stub, &try_scatter_deterministic_cuda_kernel)

} // namespace at::native
