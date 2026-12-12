#include <torch/csrc/autograd/utils/warnings.h>

#include <torch/csrc/autograd/anomaly_mode.h>
#include <torch/csrc/autograd/node.h>

#include <utility>

namespace torch::autograd::utils {

DelayWarningHandler::DelayWarningHandler() = default;
DelayWarningHandler::~DelayWarningHandler() = default;

void DelayWarningHandler::process(const c10::Warning& warning) {
  auto node = AnomalyMode::is_enabled() ? get_current_node() : nullptr;
  std::lock_guard<std::mutex> lock(mutex_);
  warnings_.push_back({warning, std::move(node)});
}

void DelayWarningHandler::replay_warnings() {
  TORCH_INTERNAL_ASSERT(
      c10::WarningUtils::get_warning_handler() != this,
      "DelayWarningHandler cannot replay warnings into itself, this will cause a deadlock");
  std::vector<DelayedWarning> warnings;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    warnings.swap(warnings_);
  }
  for (const auto& warning : warnings) {
    if (warning.node) {
      warning.node->metadata()->print_stack(
          warning.node->name(), /*is_warning=*/true);
    }
    c10::warn(warning.warning);
  }
}

} // namespace torch::autograd::utils
