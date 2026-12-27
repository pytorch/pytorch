#pragma once

#include <torch/csrc/stable/c/shim.h>
#include <torch/csrc/stable/version.h>
#include <torch/headeronly/macros/Macros.h>

HIDDEN_NAMESPACE_BEGIN(torch, stable)

/**
 * @brief ABI-stable counterpart to c10::GradMode in c10/core/GradMode.h.
 *
 * Queries and sets reverse-mode AD on the current thread.
 *
 * Minimum compatible version: PyTorch 2.9.
 * Build time minimum version: PyTorch 2.17.
 */
struct GradMode {
  /// Returns whether reverse-mode AD is enabled on the current thread.
  static bool is_enabled() {
    return aoti_torch_grad_mode_is_enabled();
  }

  /// Enables or disables reverse-mode AD on the current thread.
  static void set_enabled(bool enabled) {
    aoti_torch_grad_mode_set_enabled(enabled);
  }
};

/**
 * @brief ABI-stable counterpart to c10::AutoGradMode in c10/core/GradMode.h.
 *
 * Enables or disables reverse-mode AD for the current scope.
 *
 * Restores the previous mode on destruction. Destroy guards on the thread
 * that created them, in reverse construction order.
 *
 * Minimum compatible version: PyTorch 2.9.
 * Build time minimum version: PyTorch 2.17.
 */
struct AutoGradMode {
  AutoGradMode(bool enabled) : prev_mode(GradMode::is_enabled()) {
    GradMode::set_enabled(enabled);
  }
  AutoGradMode(const AutoGradMode&) = delete;
  AutoGradMode(AutoGradMode&&) = delete;
  AutoGradMode& operator=(const AutoGradMode&) = delete;
  AutoGradMode& operator=(AutoGradMode&&) = delete;
  ~AutoGradMode() {
    GradMode::set_enabled(prev_mode);
  }
  bool prev_mode;
};

/**
 * @brief ABI-stable counterpart to c10::NoGradGuard in c10/core/GradMode.h.
 *
 * Disables reverse-mode AD without affecting forward-mode AD.
 *
 * Restores the previous mode on destruction. Destroy guards on the thread
 * that created them, in reverse construction order.
 *
 * Minimum compatible version: PyTorch 2.9.
 * Build time minimum version: PyTorch 2.17.
 */
struct NoGradGuard : public AutoGradMode {
  NoGradGuard() : AutoGradMode(/*enabled=*/false) {}
};

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_17_0

/**
 * @brief ABI-stable counterpart to c10::AutoFwGradMode in c10/core/GradMode.h.
 *
 * Enables or disables forward-mode AD for the current scope.
 *
 * Restores the previous mode on destruction. Destroy guards on the thread
 * that created them, in reverse construction order.
 *
 * Minimum compatible version: PyTorch 2.17.
 * Build time minimum version: PyTorch 2.17.
 */
struct AutoFwGradMode {
  AutoFwGradMode(bool enabled) : prev_mode(torch_is_fw_grad_mode_enabled()) {
    torch_set_fw_grad_mode_enabled(enabled);
  }
  AutoFwGradMode(const AutoFwGradMode&) = delete;
  AutoFwGradMode(AutoFwGradMode&&) = delete;
  AutoFwGradMode& operator=(const AutoFwGradMode&) = delete;
  AutoFwGradMode& operator=(AutoFwGradMode&&) = delete;
  ~AutoFwGradMode() {
    torch_set_fw_grad_mode_enabled(prev_mode);
  }
  bool prev_mode;
};

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_17_0

HIDDEN_NAMESPACE_END(torch, stable)
