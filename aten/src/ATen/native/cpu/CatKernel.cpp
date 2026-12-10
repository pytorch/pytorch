#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/core/Tensor.h>

#include <ATen/Dispatch.h>
#include <ATen/Dispatch_v2.h>
#include <ATen/cpu/vec/functional.h>
#include <ATen/cpu/vec/vec.h>
#include <ATen/native/cpu/CatKernel.h>
#include <c10/util/irange.h>

#include <cstring>

namespace at::native {

namespace {

struct InputMeta {
  const void* data_ptr;
  int64_t inner_size;

  InputMeta(const Tensor& t, int64_t dim, int64_t inner)
      : data_ptr(t.const_data_ptr()), inner_size(t.sizes()[dim] * inner) {}
};

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || \
    defined(_M_IX86)
// On x86 this measured faster than memcpy for the small chunks cat usually
// copies.
template <typename scalar_t>
inline void copy_chunk(scalar_t* dst, const scalar_t* src, int64_t n) {
  using Vec = vec::Vectorized<scalar_t>;
  int64_t d = 0;
  for (; d < n - (n % Vec::size()); d += Vec::size()) {
    Vec::loadu(src + d).store(dst + d);
  }
  if (d == n) {
    return;
  }
  if (n >= Vec::size()) {
    // Final vector overlaps already-copied elements.
    const int64_t tail = n - Vec::size();
    Vec::loadu(src + tail).store(dst + tail);
    return;
  }
  static_assert(
      Vec::size() * sizeof(scalar_t) <= 64,
      "the sub-vector copy below handles fewer than 64 bytes");
  char* dst_bytes = reinterpret_cast<char*>(dst);
  const char* src_bytes = reinterpret_cast<const char*>(src);
  const size_t bytes = static_cast<size_t>(n) * sizeof(scalar_t);
  if (bytes >= 32) {
    std::memcpy(dst_bytes, src_bytes, 32);
    std::memcpy(dst_bytes + bytes - 32, src_bytes + bytes - 32, 32);
  } else if (bytes >= 16) {
    std::memcpy(dst_bytes, src_bytes, 16);
    std::memcpy(dst_bytes + bytes - 16, src_bytes + bytes - 16, 16);
  } else if (bytes >= 8) {
    std::memcpy(dst_bytes, src_bytes, 8);
    std::memcpy(dst_bytes + bytes - 8, src_bytes + bytes - 8, 8);
  } else if (bytes >= 4) {
    std::memcpy(dst_bytes, src_bytes, 4);
    std::memcpy(dst_bytes + bytes - 4, src_bytes + bytes - 4, 4);
  } else if (bytes >= 2) {
    std::memcpy(dst_bytes, src_bytes, 2);
    std::memcpy(dst_bytes + bytes - 2, src_bytes + bytes - 2, 2);
  } else {
    *dst_bytes = *src_bytes;
  }
}
#else
template <typename scalar_t>
inline void copy_chunk(scalar_t* dst, const scalar_t* src, int64_t n) {
  std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(scalar_t));
}
#endif

template <typename scalar_t>
void cat_serial_kernel_impl(
    const Tensor& result,
    const MaterializedITensorListRef& tensors,
    int64_t dim) {
  TORCH_INTERNAL_ASSERT_DEBUG_ONLY(
      dim >= 0 && dim < result.dim(),
      "dim out of range in cat_serial_kernel_impl");
  int64_t outer =
      result.numel() / (result.sizes()[dim] * result.strides()[dim]);
  scalar_t* result_data = result.data_ptr<scalar_t>();
  std::vector<InputMeta> inputs;
  inputs.reserve(tensors.size());
  for (const Tensor& tensor : tensors) {
    // Empty inputs contribute nothing and may have a null data pointer; with
    // them skipped, every chunk below is non-empty with non-null pointers.
    if (tensor.sizes()[dim] != 0) {
      inputs.emplace_back(tensor, dim, result.strides()[dim]);
    }
  }
  const int64_t ninputs = static_cast<int64_t>(inputs.size());

  scalar_t* result_ptr = result_data;
  for (const auto i : c10::irange(outer)) {
    for (const auto j : c10::irange(ninputs)) {
      int64_t local_inner = inputs[j].inner_size;
      const scalar_t* input_ptr =
          (const scalar_t*)(inputs[j].data_ptr) + i * local_inner;
      copy_chunk(result_ptr, input_ptr, local_inner);
      result_ptr += local_inner;
    }
  }
}

void cat_serial_kernel(
    const Tensor& result,
    const MaterializedITensorListRef& tensors,
    int64_t dim) {
  AT_DISPATCH_V2(
      result.scalar_type(),
      "cat_serial_kernel",
      AT_WRAP(
          [&]() { cat_serial_kernel_impl<scalar_t>(result, tensors, dim); }),
      AT_EXPAND(AT_FLOATING_TYPES),
      kBFloat16,
      kHalf,
      AT_EXPAND(AT_FLOAT8_TYPES));
}

} // anonymous namespace

REGISTER_DISPATCH(cat_serial_stub, &cat_serial_kernel)

} // namespace at::native
