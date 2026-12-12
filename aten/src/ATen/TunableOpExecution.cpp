#include <ATen/TunableOpExecution.h>

#include <c10/util/Exception.h>
#include <c10/util/env.h>

#include <atomic>
#include <string>

namespace at {

namespace {

std::atomic<bool> managed_tunableop{false};
std::atomic<bool> legacy_tunableop_requested{false};
thread_local TunableOpBinding tunableop_binding;

// The environment variables that managed mode ignores.
std::string IgnoredTunableOpEnvVars() {
  std::string names;
  for (const char* name :
       {"PYTORCH_TUNABLEOP_ENABLED",
        "PYTORCH_TUNABLEOP_TUNING",
        "PYTORCH_TUNABLEOP_RECORD_UNTUNED",
        "PYTORCH_TUNABLEOP_WILDCARD_FALLBACK",
        "PYTORCH_TUNABLEOP_FILENAME",
        "PYTORCH_TUNABLEOP_UNTUNED_FILENAME"}) {
    if (c10::utils::has_env(name)) {
      names += names.empty() ? name : std::string(", ") + name;
    }
  }
  return names;
}

} // namespace

void InitializeManagedTunableOp() {
  if (managed_tunableop.exchange(true, std::memory_order_acq_rel)) {
    return;
  }
  const auto env_vars = IgnoredTunableOpEnvVars();
  if (legacy_tunableop_requested.load(std::memory_order_relaxed) ||
      !env_vars.empty()) {
    TORCH_WARN_ONCE(
        "Managed TunableOp is now on for this process. Each call's "
        "TunableOpExecutionBinding decides whether TunableOp results are used. "
        "TunableOp settings made before this point no longer apply",
        env_vars.empty() ? "" : " (environment: " + env_vars + ")",
        ".");
  }
}

bool IsManagedTunableOp() {
  return managed_tunableop.load(std::memory_order_acquire);
}

const TunableOpBinding& GetTunableOpBinding() {
  return tunableop_binding;
}

void SetTunableOpBinding(TunableOpBinding binding) {
  tunableop_binding = std::move(binding);
}

TunableOpBinding DisabledTunableOpBinding() {
  static const auto disabled =
      std::make_shared<const TunableOpExecutionBinding>();
  return disabled;
}

namespace detail {
void SetLegacyTunableOpRequested(bool value) {
  legacy_tunableop_requested.store(value, std::memory_order_relaxed);
}
} // namespace detail

} // namespace at
