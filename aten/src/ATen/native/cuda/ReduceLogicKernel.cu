#define TORCH_ASSERT_NO_OPERATORS
#include <ATen/native/TensorIterator.h>
#include <ATen/native/cuda/Reduce.cuh>
#include <ATen/native/DispatchStub.h>
#include <ATen/native/SharedReduceOps.h>
#include <ATen/native/ReduceOps.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/detail/ROCmArch.h>

namespace at::native {

namespace {

#ifdef USE_ROCM
// Elements per input vector for any/all of a 1-byte scalar_t along one dim
// that is unit-stride in the input (TensorIterator places the reduced dim at
// dim 0) with more than one output on gfx1250, or 0 to keep the default: 16
// (a 16-byte load, the widest) for rows of at least 256 elements, 8 for rows
// of 128 to 255, since setReduceConfig vectorizes the input only for rows of
// at least max(128, vec * vec) elements. The gate is the arch, not the warp
// size: gfx1250 is the only wave32 GPU this was measured on.
int contiguous_logic_reduce_vec_size(const TensorIterator& iter) {
  const int64_t in = iter.ntensors() - 1;
  const bool contiguous_inner_reduction = iter.num_reduce_dims() == 1 &&
      iter.ndim() >= 1 && iter.strides(in)[0] == iter.element_size(in) &&
      (iter.ndim() == 1 || iter.strides(in)[0] < iter.strides(in)[1]);
  if (!contiguous_inner_reduction || iter.num_output_elements() <= 1 ||
      iter.shape()[0] < 128 || !at::cuda::detail::is_gfx1250(iter.device(0).index())) {
    return 0;
  }
  return iter.shape()[0] >= 256 ? 16 : 8;
}
#endif

template <typename scalar_t, typename func_t>
void launch_logic_reduce_kernel(
    TensorIterator& iter,
    const func_t& f,
    bool ident) {
#ifdef USE_ROCM
  if constexpr (sizeof(scalar_t) == 1) {
    switch (contiguous_logic_reduce_vec_size(iter)) {
      case 16:
        gpu_reduce_kernel<scalar_t, bool, /*vt0=*/4, /*input_vec_size=*/16, func_t, bool, /*gfx1250_only=*/true>(
            iter, f, ident);
        return;
      case 8:
        gpu_reduce_kernel<scalar_t, bool, /*vt0=*/4, /*input_vec_size=*/8, func_t, bool, /*gfx1250_only=*/true>(
            iter, f, ident);
        return;
    }
  }
#endif
  gpu_reduce_kernel<scalar_t, bool>(iter, f, ident);
}

} // namespace

void and_kernel_cuda(TensorIterator& iter) {
  AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(
      kHalf, kBFloat16, kBool, iter.common_dtype(), "and_cuda", [&]() {
        launch_logic_reduce_kernel<scalar_t>(
            iter,
            func_wrapper<bool>([] GPU_LAMBDA(bool acc, scalar_t val) -> bool {
              return (acc && static_cast<bool>(val));
            }),
            true);
      });
}

void or_kernel_cuda(TensorIterator& iter) {
  AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(
      kHalf, kBFloat16, kBool, iter.common_dtype(), "or_cuda", [&]() {
        launch_logic_reduce_kernel<scalar_t>(
            iter,
            func_wrapper<bool>([] GPU_LAMBDA(bool acc, scalar_t val) -> bool {
              return (acc || static_cast<bool>(val));
            }),
            false);
      });
}

REGISTER_DISPATCH(and_stub, &and_kernel_cuda)
REGISTER_DISPATCH(or_stub, &or_kernel_cuda)

} // namespace at::native
