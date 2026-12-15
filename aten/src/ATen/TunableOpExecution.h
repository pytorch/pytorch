#pragma once

#include <c10/macros/Export.h>

#include <cstdint>
#include <memory>
#include <utility>

// Managed TunableOp. Experimental: this interface may change without notice.
//
// Managed mode is for serving processes that run several models, or several
// versions of one model, at the same time. Each call decides whether it may
// use TunableOp results and which read-only results table it uses, instead of
// the process-wide switch and table.
//
// Call order:
//   1. InitializeManagedTunableOp(), once, before serving starts. The switch
//      is irreversible: managed mode stays on for the life of the process.
//   2. at::cuda::tunable::LoadServingTunableOpResults() for each results file.
//      It throws if managed mode is not on yet.
//   3. TunableOpExecutionGuard around each call, holding a binding with the
//      permission, the device and the loaded table.
//
// See "Managed (serving) mode" in aten/src/ATen/cuda/tunable/README.md.

namespace at {

namespace cuda::tunable {
class ServingTunableOpResults;
}

enum class TunableOpPermission { Disabled, Enabled };

// Whether the current call may use TunableOp results, on which device, and
// which read-only results table it uses.
// A serving engine installs its binding for the duration of each call; the
// binding follows the call into PyTorch worker threads through
// ThreadLocalState.
struct TORCH_API TunableOpExecutionBinding {
  TunableOpPermission permission{TunableOpPermission::Disabled};
  int device{-1};
  uint64_t generation{0};
  std::shared_ptr<const cuda::tunable::ServingTunableOpResults> results;
};

using TunableOpBinding = std::shared_ptr<const TunableOpExecutionBinding>;

// Once called, TunableOp reads the per-call binding instead of the
// process-wide enable switch, and never tunes or writes results. Warns once
// if TunableOp was enabled through torch.cuda.tunable.enable() /
// TuningContext::EnableTunableOp(), or if any PYTORCH_TUNABLEOP_* variable that
// managed mode ignores is set (whatever its value), because those settings
// stop applying.
TORCH_API void InitializeManagedTunableOp();
TORCH_API bool IsManagedTunableOp();
TORCH_API const TunableOpBinding& GetTunableOpBinding();
TORCH_API void SetTunableOpBinding(TunableOpBinding binding);
TORCH_API TunableOpBinding DisabledTunableOpBinding();

namespace detail {
// Records the latest TuningContext::EnableTunableOp() value so that
// InitializeManagedTunableOp() can warn about a setting it overrides.
TORCH_API void SetLegacyTunableOpRequested(bool value);
} // namespace detail

class TORCH_API TunableOpExecutionGuard {
 public:
  explicit TunableOpExecutionGuard(TunableOpBinding binding)
      : previous_(GetTunableOpBinding()) {
    SetTunableOpBinding(std::move(binding));
  }
  ~TunableOpExecutionGuard() {
    SetTunableOpBinding(std::move(previous_));
  }
  TunableOpExecutionGuard(const TunableOpExecutionGuard&) = delete;
  TunableOpExecutionGuard& operator=(const TunableOpExecutionGuard&) = delete;
  TunableOpExecutionGuard(TunableOpExecutionGuard&&) = delete;
  TunableOpExecutionGuard& operator=(TunableOpExecutionGuard&&) = delete;

 private:
  TunableOpBinding previous_;
};

} // namespace at
