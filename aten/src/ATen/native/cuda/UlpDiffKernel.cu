#define TORCH_ASSERT_NO_OPERATORS
#include <ATen/Dispatch_v2.h>
#include <ATen/native/BinaryOps.h>
#include <ATen/native/DispatchStub.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/cuda/Loops.cuh>
#include <torch/headeronly/util/ulp_difference.h>

// NOTE: CUDA on Windows requires that the enclosing function
// of a __device__ lambda not have internal linkage.

namespace at::native {

void ulp_diff_kernel_cuda(TensorIteratorBase& iter) {
  AT_DISPATCH_V2(
      iter.input_dtype(),
      "ulp_diff_cuda",
      AT_WRAP([&]() {
        gpu_kernel_with_scalars(
            iter, [] GPU_LAMBDA(scalar_t a, scalar_t b) -> int64_t {
              return torch::headeronly::ulp_difference(a, b);
            });
      }),
      AT_EXPAND(AT_FLOATING_TYPES),
      kBFloat16,
      kHalf,
      AT_EXPAND(AT_FLOAT8_TYPES));
}

REGISTER_DISPATCH(ulp_diff_stub, &ulp_diff_kernel_cuda)

} // namespace at::native
