#define TORCH_ASSERT_NO_OPERATORS
#include <ATen/NumericUtils.h>
#include <ATen/Dispatch.h>
#include <ATen/Dispatch_v2.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/DispatchStub.h>
#include <ATen/native/TensorCompare.h>
#include <ATen/native/cuda/Loops.cuh>
#include <c10/core/Scalar.h>
#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>


namespace at::native {

namespace {

void where_kernel_impl(TensorIterator &iter) {
  AT_DISPATCH_V2(opaqueScalarType(iter.dtype()), "where_cuda", [&] {
      gpu_kernel_opaque(
        iter,
        [=] GPU_LAMBDA (bool cond_val, scalar_t self_val, scalar_t other_val) -> scalar_t {
          return cond_val ? self_val : other_val;
        });
  }, AT_EXPAND(AT_OPAQUE_TYPES));
}

void isposinf_kernel_impl(TensorIteratorBase &iter) {
  AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, iter.input_dtype(), "isposinf_cuda", [&]() {
    gpu_kernel(
      iter,
      [] GPU_LAMBDA (scalar_t a) -> bool { return a == std::numeric_limits<scalar_t>::infinity(); }
    );
  });
}

void isneginf_kernel_impl(TensorIteratorBase &iter) {
  AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, iter.input_dtype(), "isneginf_cuda", [&]() {
    gpu_kernel(
      iter,
      [] GPU_LAMBDA (scalar_t a) -> bool { return a == -std::numeric_limits<scalar_t>::infinity(); }
    );
  });
}

void clamp_kernel_impl(TensorIteratorBase& iter) {
  AT_DISPATCH_V2(iter.common_dtype(), "clamp_cuda", AT_WRAP([&] {
    gpu_kernel(iter, []GPU_LAMBDA(scalar_t v, scalar_t lower, scalar_t upper) -> scalar_t {
      scalar_t result = (v < lower) ? lower : v;
      result = (upper < result) ? upper : result;

      if constexpr (std::numeric_limits<scalar_t>::has_quiet_NaN) {
        result = at::_isnan(upper) ? upper : result;
        result = at::_isnan(lower) ? lower : result;
        result = at::_isnan(v) ? v : result;
      }

      return result;
    });
  }), AT_EXPAND(AT_ALL_TYPES), AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES), kHalf, kBFloat16);
}

void inline launch_clamp_scalar(TensorIteratorBase& iter, Scalar lim0, Scalar lim1, at::native::detail::ClampLimits minmax){
  AT_DISPATCH_V2(iter.common_dtype(), "clamp_scalar_cuda", AT_WRAP([&] {
    using opmath_t = at::opmath_type<scalar_t>;
    auto lim0_val = lim0.to<opmath_t>();
    auto lim1_val = lim1.to<opmath_t>();

    gpu_kernel(iter, [=]GPU_LAMBDA(scalar_t v) -> scalar_t {
      opmath_t val = static_cast<opmath_t>(v);
      // Propagate nan, which doesn't propagate automatically for ROCm
      if (_isnan(static_cast<opmath_t>(v))) {
        return v;
      } else if (minmax==at::native::detail::ClampLimits::Min){
        if (val == lim0_val)
          return v;
        return (val < lim0_val) ? static_cast<scalar_t>(lim0_val) : v;
      } else if (minmax==at::native::detail::ClampLimits::Max){
        if (val == lim0_val)
          return v;
        return (val > lim0_val) ? static_cast<scalar_t>(lim0_val) : v;
      } else {
        // The following replaces std::clamp(val, low, high) and is a viable solution for
        // both CUDA and ROCm since std::clamp and this replacement generates the same PTX.
        // The replacement should generate the same PTX as std::clamp. See https://godbolt.org/z/Wde9KW3v4
        opmath_t result = (val < lim0_val) ? lim0_val : val;
        return scalar_t((lim1_val < result) ? lim1_val : result);
      }
    });
  }), AT_EXPAND(AT_ALL_TYPES), AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES), kHalf, kBFloat16);
}


void clamp_scalar_kernel_impl(TensorIteratorBase& iter, const Scalar& min, const Scalar& max) {
  launch_clamp_scalar(iter, min, max, at::native::detail::ClampLimits::MinMax);
}

void clamp_min_scalar_kernel_impl(TensorIteratorBase& iter, Scalar min) {
  launch_clamp_scalar(iter, min, min, at::native::detail::ClampLimits::Min);
}

void clamp_max_scalar_kernel_impl(TensorIteratorBase& iter, Scalar max) {
  launch_clamp_scalar(iter, max, max, at::native::detail::ClampLimits::Max);
}

} // anonymous namespace


REGISTER_DISPATCH(where_kernel, &where_kernel_impl)
REGISTER_DISPATCH(isposinf_stub, &isposinf_kernel_impl)
REGISTER_DISPATCH(isneginf_stub, &isneginf_kernel_impl)
REGISTER_DISPATCH(clamp_stub, &clamp_kernel_impl)
REGISTER_DISPATCH(clamp_scalar_stub, &clamp_scalar_kernel_impl)
REGISTER_DISPATCH(clamp_min_scalar_stub, &clamp_min_scalar_kernel_impl)
REGISTER_DISPATCH(clamp_max_scalar_stub, &clamp_max_scalar_kernel_impl)

struct Msg {
 static constexpr size_t MAX_MSG_LENGTH = 256;
 char msg[MAX_MSG_LENGTH];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && defined(__grid_constant__)
#define ASSERT_ASYNC_GRID_CONSTANT __grid_constant__
#else
#define ASSERT_ASYNC_GRID_CONSTANT
#endif

template <typename scalar_t>
__global__ void _assert_async_cuda_kernel(const scalar_t* input, const ASSERT_ASYNC_GRID_CONSTANT Msg msg) {
  CUDA_KERNEL_ASSERT_MSG(input[0] != 0, msg.msg);
}

__global__ void _assert_async_cuda_kernel(const c10::complex<float>* input, const ASSERT_ASYNC_GRID_CONSTANT Msg msg) {
  CUDA_KERNEL_ASSERT_MSG(input[0] != c10::complex<float>(0, 0), msg.msg);
}
__global__ void _assert_async_cuda_kernel(const c10::complex<double>* input, const ASSERT_ASYNC_GRID_CONSTANT Msg msg) {
  CUDA_KERNEL_ASSERT_MSG(input[0] != c10::complex<double>(0, 0), msg.msg);
}

void _assert_async_msg_cuda(const Tensor& self_tensor, std::string_view assert_msg) {
  const TensorBase &self = get_tensor_base(self_tensor);
  auto n = self.numel();
  TORCH_CHECK(n != 0, "Boolean value of Tensor with no values is ambiguous");
  TORCH_CHECK(n < 2, "Boolean value of Tensor with more than one value is ambiguous");
  auto stream = at::cuda::getCurrentCUDAStream();
  Msg msg;
  size_t copy_length = assert_msg.length();
  TORCH_CHECK(copy_length < Msg::MAX_MSG_LENGTH - 1, "Message length must be smaller than " + std::to_string(Msg::MAX_MSG_LENGTH - 1));
  std::copy_n(assert_msg.data(), copy_length, msg.msg);
  msg.msg[copy_length] = '\0';  // Ensure null-termination
  AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(at::ScalarType::Half, at::ScalarType::Bool, at::ScalarType::BFloat16, self.scalar_type(), "_assert_async_cuda", [&] {
    _assert_async_cuda_kernel<<<1, 1, 0, stream>>>(self.const_data_ptr<scalar_t>(), msg);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
}

void _assert_async_cuda(const Tensor& self_tensor) {
  _assert_async_msg_cuda(self_tensor, "");
}

namespace {

template <typename scalar_t>
__global__ void isin_lds_scan_kernel(
    const scalar_t* __restrict__ elements,
    int64_t numel,
    const scalar_t* __restrict__ test_elements,
    int64_t test_numel,
    bool invert,
    bool* __restrict__ out) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  scalar_t* s_test = reinterpret_cast<scalar_t*>(smem_raw);
  for (int64_t j = threadIdx.x; j < test_numel; j += blockDim.x) {
    s_test[j] = test_elements[j];
  }
  __syncthreads();

  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (; idx < numel; idx += stride) {
    scalar_t val = elements[idx];
    bool found = false;
    int64_t j = 0;
    for (; j + 4 <= test_numel; j += 4) {
      if (val == s_test[j] || val == s_test[j + 1] || val == s_test[j + 2] ||
          val == s_test[j + 3]) {
        found = true;
        break;
      }
    }
    if (!found) {
      for (; j < test_numel; ++j) {
        if (val == s_test[j]) {
          found = true;
          break;
        }
      }
    }
    out[idx] = invert ? !found : found;
  }
}

template <typename scalar_t>
__device__ __forceinline__ bool isin_nan_is_negative(scalar_t x) {
  if constexpr (std::is_same_v<scalar_t, float>) {
    return (__float_as_uint(x) & 0x80000000u) != 0;
  } else if constexpr (std::is_same_v<scalar_t, double>) {
    return __double_as_longlong(x) < 0;
  } else if constexpr (
      std::is_same_v<scalar_t, c10::Half> ||
      std::is_same_v<scalar_t, c10::BFloat16>) {
    return (x.x & 0x8000) != 0;
  } else {
    return false;
  }
}

template <typename scalar_t>
__global__ void isin_sorted_bsearch_kernel(
    const scalar_t* __restrict__ elements,
    int64_t numel,
    const scalar_t* __restrict__ sorted_test,
    int64_t test_numel,
    bool invert,
    bool* __restrict__ out) {
  constexpr bool is_float = std::is_floating_point_v<scalar_t> ||
      std::is_same_v<scalar_t, c10::Half> ||
      std::is_same_v<scalar_t, c10::BFloat16>;
  // Bitonic sort places all NaNs at the tail; CUB/rocPRIM radix sort places
  // negative NaNs at the head and positive NaNs at the tail. Reading
  // sorted_test[0] once lets binary search step past leading -NaNs and
  // trailing +NaNs without an extra NaN-replacement pass.
  bool has_leading_nan = false;
  if constexpr (is_float) {
    has_leading_nan = at::_isnan(sorted_test[0]);
  }

  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (; idx < numel; idx += stride) {
    scalar_t val = elements[idx];
    int64_t lo = 0;
    int64_t hi = test_numel;
    while (lo < hi) {
      int64_t mid = lo + ((hi - lo) >> 1);
      scalar_t mid_val = sorted_test[mid];
      bool go_right;
      if constexpr (is_float) {
        if (has_leading_nan && at::_isnan(mid_val)) {
          go_right = isin_nan_is_negative(mid_val);
        } else {
          go_right = mid_val < val;
        }
      } else {
        go_right = mid_val < val;
      }
      if (go_right) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    bool found = (lo < test_numel) && (sorted_test[lo] == val);
    out[idx] = invert ? !found : found;
  }
}

} // anonymous namespace

void isin_lds_scan_cuda(
    const TensorBase& elements,
    const TensorBase& test_elements,
    bool invert,
    const TensorBase& out) {
  const int64_t numel = elements.numel();
  const int64_t test_numel = test_elements.numel();
  constexpr int threads = 256;
  const int blocks =
      static_cast<int>(std::min<int64_t>((numel + threads - 1) / threads, 65535));
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_V2(
      elements.scalar_type(),
      "isin_lds_scan_cuda",
      AT_WRAP([&] {
        const size_t smem = static_cast<size_t>(test_numel) * sizeof(scalar_t);
        isin_lds_scan_kernel<scalar_t><<<blocks, threads, smem, stream>>>(
            elements.const_data_ptr<scalar_t>(),
            numel,
            test_elements.const_data_ptr<scalar_t>(),
            test_numel,
            invert,
            out.mutable_data_ptr<bool>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }),
      AT_EXPAND(AT_ALL_TYPES),
      AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES),
      kHalf,
      kBFloat16);
}

void isin_sorted_bsearch_cuda(
    const TensorBase& elements,
    const TensorBase& sorted_test,
    bool invert,
    const TensorBase& out) {
  const int64_t numel = elements.numel();
  const int64_t test_numel = sorted_test.numel();
  constexpr int threads = 256;
  const int blocks =
      static_cast<int>(std::min<int64_t>((numel + threads - 1) / threads, 65535));
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_V2(
      elements.scalar_type(),
      "isin_sorted_bsearch_cuda",
      AT_WRAP([&] {
        isin_sorted_bsearch_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            elements.const_data_ptr<scalar_t>(),
            numel,
            sorted_test.const_data_ptr<scalar_t>(),
            test_numel,
            invert,
            out.mutable_data_ptr<bool>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }),
      AT_EXPAND(AT_ALL_TYPES),
      AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES),
      kHalf,
      kBFloat16);
}

} // namespace at::native
