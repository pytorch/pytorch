#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/core/Tensor.h>
#include <ATen/native/cuda/TensorCompare.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/empty.h>
#include <ATen/ops/isin_native.h>
#include <ATen/ops/result_type.h>
#endif

namespace at::native {

namespace {

bool isin_lds_scan_supports_dtype(ScalarType dtype) {
  switch (dtype) {
    case ScalarType::Byte:
    case ScalarType::Char:
    case ScalarType::Short:
    case ScalarType::Int:
    case ScalarType::Long:
    case ScalarType::Float:
    case ScalarType::Double:
    case ScalarType::Half:
    case ScalarType::BFloat16:
    case ScalarType::UInt16:
    case ScalarType::UInt32:
    case ScalarType::UInt64:
      return true;
    default:
      return false;
  }
}

bool isin_sorting_supports_dtype(ScalarType dtype) {
  switch (dtype) {
    case ScalarType::Byte:
    case ScalarType::Char:
    case ScalarType::Short:
    case ScalarType::Int:
    case ScalarType::Long:
    case ScalarType::Float:
    case ScalarType::Double:
    case ScalarType::Half:
    case ScalarType::BFloat16:
      return true;
    default:
      return false;
  }
}

// Composite op implementation for small elements with medium test_elements
// where a 1-thread-per-element scan under-utilizes the GPU and sorting
// test_elements costs more than the small broadcast reduction, and as a
// fallback for dtypes not dispatched by the fused/sort kernels (e.g. float8,
// complex32, and mid-size unsigned integer inputs).
void isin_default_kernel_gpu(
    const Tensor& elements, const Tensor& test_elements, bool invert, const Tensor& out) {
  std::vector<int64_t> bc_shape(elements.dim(), 1);
  bc_shape.push_back(-1);
  out.copy_(
      invert ? elements.unsqueeze(-1).ne(test_elements.view(bc_shape)).all(-1)
             : elements.unsqueeze(-1).eq(test_elements.view(bc_shape)).any(-1));
}

template <typename Fn>
void isin_run_fused(
    const Tensor& elements,
    const Tensor& test_elements,
    ScalarType common_dtype,
    const Tensor& out,
    Fn&& launch) {
  Tensor elements_contig = elements.to(common_dtype).contiguous();
  Tensor test_contig = test_elements.to(common_dtype).contiguous();
  const bool needs_out_copy = !out.is_contiguous() ||
      out.is_alias_of(elements_contig) || out.is_alias_of(test_contig);
  Tensor out_buf =
      needs_out_copy ? at::empty(out.sizes(), out.options()) : out;
  launch(elements_contig, test_contig, out_buf);
  if (needs_out_copy) {
    out.copy_(out_buf);
  }
}

// Single-kernel unsorted shared-memory scan for small test_elements.
void isin_lds_scan(
    const Tensor& elements,
    const Tensor& test_elements,
    ScalarType common_dtype,
    bool invert,
    const Tensor& out) {
  isin_run_fused(
      elements,
      test_elements,
      common_dtype,
      out,
      [invert](
          const Tensor& elements_contig,
          const Tensor& test_contig,
          const Tensor& out_buf) {
        isin_lds_scan_cuda(elements_contig, test_contig, invert, out_buf);
      });
}

// Sorts test_elements, then runs a single fused binary-search lookup kernel
// directly into out (avoiding searchsorted/clamp/index_select/eq/copy
// temporaries and the floating-point NaN-replacement pass).
void isin_sorting(
    const Tensor& elements,
    const Tensor& test_elements,
    ScalarType common_dtype,
    bool invert,
    const Tensor& out) {
  isin_run_fused(
      elements,
      test_elements,
      common_dtype,
      out,
      [invert](
          const Tensor& elements_contig,
          const Tensor& test_contig,
          const Tensor& out_buf) {
        Tensor sorted_test = std::get<0>(test_contig.ravel().sort());
        isin_sorted_bsearch_cuda(
            elements_contig, sorted_test, invert, out_buf);
      });
}

} // anonymous namespace

TORCH_IMPL_FUNC(isin_Tensor_Tensor_out_cuda)
(const Tensor& elements,
 const Tensor& test_elements,
 bool /*assume_unique*/,
 bool invert,
 const Tensor& out) {
  const int64_t elem_numel = elements.numel();
  if (elem_numel == 0) {
    return;
  }
  const int64_t test_numel = test_elements.numel();
  if (test_numel == 0) {
    out.fill_(invert);
    return;
  }

  const ScalarType common_dtype = at::result_type(elements, test_elements);
  // kMaxBruteForceNumel tuned on NVIDIA and AMD GPUs, see
  // https://github.com/pytorch/pytorch/pull/193198#issuecomment-7396335896.
  // Fused LDS-scan thresholds tuned on RDNA4 (see #209861).
  constexpr int64_t kSmallElementsCutoff = 4096;
  constexpr int64_t kMaxLdsScanTestNumel = 256;
  constexpr int64_t kSmallElementsLdsCap = 128;
  constexpr int64_t kAlwaysLdsScanTestNumel = 8;
  constexpr int64_t kMaxLdsScanWork = 32000000;
  constexpr int64_t kMaxBruteForceNumel = 6000000;

  if (!isin_lds_scan_supports_dtype(common_dtype)) {
    if (test_numel <= 1 || test_numel < kMaxBruteForceNumel / elem_numel) {
      isin_default_kernel_gpu(elements, test_elements, invert, out);
    } else {
      isin_sorting(elements, test_elements, common_dtype, invert, out);
    }
    return;
  }

  // Path 1: single-kernel shared-memory scan (no sort, no intermediate tensor).
  // At most 256 test_elements (<= 2 KiB smem even for 8-byte dtypes) so
  // occupancy stays full; bound total scan work so large inputs switch to
  // O(N log M) binary search once it wins.
  const int64_t lds_cap = elem_numel < kSmallElementsCutoff
      ? kSmallElementsLdsCap
      : kMaxLdsScanTestNumel;
  if (test_numel <= lds_cap &&
      (test_numel <= kAlwaysLdsScanTestNumel ||
       test_numel <= kMaxLdsScanWork / elem_numel)) {
    isin_lds_scan(elements, test_elements, common_dtype, invert, out);
  } else if (
      (elem_numel < kSmallElementsCutoff ||
       !isin_sorting_supports_dtype(common_dtype)) &&
      test_numel < kMaxBruteForceNumel / elem_numel) {
    isin_default_kernel_gpu(elements, test_elements, invert, out);
  } else {
    isin_sorting(elements, test_elements, common_dtype, invert, out);
  }
}

} // namespace at::native
