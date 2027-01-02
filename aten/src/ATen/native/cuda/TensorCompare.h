#pragma once

namespace at {
class TensorBase;
} // namespace at

namespace at::native {

// Fused CUDA kernels for torch.isin.
// Caller contract for both launchers:
// - `elements` and `test_elements` / `sorted_test` are contiguous CUDA tensors
//   sharing the same supported scalar_type, with `elements.numel() > 0` and
//   `test_elements.numel() > 0` (the binary search reads `sorted_test[0]`
//   unconditionally to detect leading -NaNs).
// - `out` is a contiguous bool CUDA tensor of the same numel that does not
//   alias the input tensors.
// - For `isin_lds_scan_cuda`, `test_elements.numel() * sizeof(scalar_t)` must
//   fit in dynamic shared memory.
// - `isin_sorted_bsearch_cuda` supports the isin-allowed CUDA-sortable dtypes
//   (AT_ALL_TYPES + Half + BFloat16; Bool is rejected by isin's meta check);
//   `isin_lds_scan_cuda` additionally supports AT_BAREBONES_UNSIGNED_TYPES.
void isin_lds_scan_cuda(
    const TensorBase& elements,
    const TensorBase& test_elements,
    bool invert,
    const TensorBase& out);

void isin_sorted_bsearch_cuda(
    const TensorBase& elements,
    const TensorBase& sorted_test,
    bool invert,
    const TensorBase& out);

} // namespace at::native
