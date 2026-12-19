#define TORCH_ASSERT_NO_OPERATORS
#include <ATen/NumericUtils.h>
#include <ATen/OpMathType.h>
#include <ATen/Dispatch.h>
#include <ATen/Dispatch_v2.h>
#include <ATen/native/DispatchStub.h>
#include <ATen/native/TensorCompare.h>
#include <ATen/native/cuda/Loops.cuh>
#include <c10/core/Scalar.h>
#include <c10/core/ScalarType.h>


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

// See Note [clamp.Tensor backward subgradient] in TensorCompare.cpp
void clamp_tensor_backward_kernel_impl(TensorIteratorBase& iter) {
  AT_DISPATCH_V2(iter.common_dtype(), "clamp_tensor_backward_cuda", AT_WRAP([&] {
    using opmath_t = at::opmath_type<scalar_t>;
    gpu_kernel(iter, []GPU_LAMBDA(scalar_t grad, scalar_t v, scalar_t lower, scalar_t upper) -> scalar_t {
      if (v < lower || v > upper) {
        return scalar_t(0);
      }
      if ((v == lower || v == upper) && lower < upper) {
        return static_cast<scalar_t>(static_cast<opmath_t>(grad) / opmath_t(2));
      }
      return grad;
    });
  }), AT_EXPAND(AT_FLOATING_TYPES), kHalf, kBFloat16);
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
REGISTER_DISPATCH(clamp_tensor_backward_stub, &clamp_tensor_backward_kernel_impl)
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

} // namespace at::native
