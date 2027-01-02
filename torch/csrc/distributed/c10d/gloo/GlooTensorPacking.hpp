#pragma once

#include <ATen/MemoryOverlap.h>
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <c10/util/Exception.h>

#include <limits>
#include <vector>

namespace c10d::detail {

inline bool canUseGlooStorage(const at::Tensor& tensor) {
  return tensor.is_contiguous() && !tensor.is_conj() && !tensor.is_neg();
}

// Gloo sees pointers and lengths, so the wire order must be logical row-major
// order even when ranks supply tensors with different physical layouts.
inline at::Tensor packGlooInput(
    const at::Tensor& tensor,
    bool forceCopy = false) {
  if (!forceCopy && canUseGlooStorage(tensor)) {
    return tensor;
  }
  return at::empty(tensor.sizes(), tensor.options()).copy_(tensor);
}

inline at::Tensor packGlooTensorList(const std::vector<at::Tensor>& tensors) {
  if (tensors.size() == 1) {
    return packGlooInput(tensors.front()).view({-1});
  }
  int64_t elements = 0;
  for (const auto& tensor : tensors) {
    TORCH_CHECK(
        tensor.numel() <= std::numeric_limits<int64_t>::max() - elements,
        "Gloo packed input size overflow");
    elements += tensor.numel();
  }
  auto flat = at::empty({elements}, tensors.front().options());
  int64_t offset = 0;
  for (const auto& tensor : tensors) {
    flat.narrow(0, offset, tensor.numel()).view(tensor.sizes()).copy_(tensor);
    offset += tensor.numel();
  }
  return flat;
}

class GlooPackedOutput {
 public:
  explicit GlooPackedOutput(const at::Tensor& destination)
      : destination_(destination),
        staged_(!canUseGlooStorage(destination)),
        buffer_(staged_ ? at::empty(destination.sizes(), destination.options())
                        : destination) {}

  at::Tensor& buffer() {
    return buffer_;
  }

  void finish() {
    if (staged_) {
      destination_.copy_(buffer_);
    }
  }

 private:
  at::Tensor destination_;
  bool staged_;
  at::Tensor buffer_;
};

} // namespace c10d::detail
