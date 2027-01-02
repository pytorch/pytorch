#pragma once

#include <ATen/core/Tensor.h>
#include <c10/util/Optional.h>

namespace at::native {

inline void bump_fused_optimizer_version(const Tensor& tensor) {
  if (tensor.defined()) {
    tensor.unsafeGetTensorImpl()->bump_version();
  }
}

inline void bump_fused_optimizer_versions(TensorList tensors) {
  for (const auto& tensor : tensors) {
    bump_fused_optimizer_version(tensor);
  }
}

// GradScaler skips the fused update when found_inf is set. Do not bump in that
// case: the parameters and optimizer state were left unchanged.
inline bool fused_optimizer_step_skipped(
    const std::optional<Tensor>& found_inf) {
  return found_inf.has_value() && found_inf->item<float>() == 1.0;
}

inline void bump_fused_adam_versions(
    TensorList params,
    TensorList grads,
    TensorList exp_avgs,
    TensorList exp_avg_sqs,
    TensorList max_exp_avg_sqs,
    TensorList state_steps,
    bool amsgrad,
    bool bumped_grads) {
  bump_fused_optimizer_versions(params);
  bump_fused_optimizer_versions(exp_avgs);
  bump_fused_optimizer_versions(exp_avg_sqs);
  bump_fused_optimizer_versions(state_steps);
  if (amsgrad) {
    bump_fused_optimizer_versions(max_exp_avg_sqs);
  }
  if (bumped_grads) {
    bump_fused_optimizer_versions(grads);
  }
}

} // namespace at::native
