#define TORCH_ASSERT_NO_OPERATORS
#include <ATen/Dispatch.h>
#include <ATen/native/BinaryOps.h>
#include <ATen/native/DispatchStub.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/cuda/Loops.cuh>
#include <c10/util/ulp_difference.h>

// NOTE: CUDA on Windows requires that the enclosing function
// of a __device__ lambda not have internal linkage.

namespace at::native {

void ulp_diff_kernel_cuda(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      kBFloat16, kHalf, iter.input_dtype(), "ulp_diff_cuda", [&]() {
        gpu_kernel(iter, []GPU_LAMBDA(scalar_t a, scalar_t b) -> int64_t {
          return c10::ulp_difference(a, b);
        });
      });
}

REGISTER_DISPATCH(ulp_diff_stub, &ulp_diff_kernel_cuda)

} // namespace at::native
