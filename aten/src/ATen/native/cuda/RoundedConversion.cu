#define TORCH_ASSERT_NO_OPERATORS
#include <ATen/native/RoundedConversion.h>

#include <ATen/native/TensorIterator.h>
#include <ATen/native/cuda/Loops.cuh>
#include <c10/core/DynamicCast.h>

namespace at::native {
namespace {

using torch::headeronly::detail::convert_to_format;
using torch::headeronly::detail::FloatFormat;

// A single kernel for every pair of dtypes: the destination format is an
// argument rather than a template parameter, and the kernel reads the source
// and stores the result with their dtypes at run time.
void to_dtype_rounded_kernel_cuda(
    TensorIteratorBase& iter,
    FloatFormat dst,
    ScalarType bits_dtype,
    c10::FloatRoundingMode mode) {
  if (iter.numel() == 0) {
    return;
  }
  if (!iter.can_use_32bit_indexing()) {
    for (auto& sub_iter : iter.with_32bit_indexing()) {
      to_dtype_rounded_kernel_cuda(sub_iter, dst, bits_dtype, mode);
    }
    return;
  }
  const ScalarType src_dtype = iter.input_dtype();
  const int64_t dst_size = iter.element_size(0);
  const int64_t src_size = iter.element_size(1);
  // Contiguous tensors skip the offset calculator's divisions.
  const bool contiguous = iter.is_contiguous();
  const auto offsets = make_offset_calculator<2>(iter);
  char* out = static_cast<char*>(iter.data_ptr(0));
  const char* in = static_cast<const char*>(iter.data_ptr(1));
  launch_legacy_kernel<128, 4>(iter.numel(), [=] GPU_LAMBDA(int idx) {
    int64_t out_offset = idx * dst_size;
    int64_t in_offset = idx * src_size;
    if (!contiguous) {
      const auto offset = offsets.get(idx);
      out_offset = offset[0];
      in_offset = offset[1];
    }
    const char* x = in + in_offset;
    // Narrower floating-point dtypes widen to float exactly.
    const uint32_t bits = src_dtype == kDouble
        ? convert_to_format(*reinterpret_cast<const double*>(x), dst, mode)
        : convert_to_format(c10::fetch_and_cast<float>(src_dtype, x), dst, mode);
    c10::cast_and_store(bits_dtype, out + out_offset, bits);
  });
}

} // namespace

REGISTER_DISPATCH(to_dtype_rounded_stub, &to_dtype_rounded_kernel_cuda)

} // namespace at::native
