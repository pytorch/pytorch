#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace at::mps {

// Nested ATen calls report launches on the innermost active operator.
// A scope can be closed out of order or on another thread, so each thread
// shares ownership of its scopes and drops the closed ones itself.
class MetalKernelNames {
 public:
  MetalKernelNames() {
    dropClosed();
    scopes_.push_back(scope_);
  }
  MetalKernelNames(const MetalKernelNames&) = delete;
  MetalKernelNames& operator=(const MetalKernelNames&) = delete;
  ~MetalKernelNames() {
    close();
  }

  std::vector<std::string> close() {
    std::lock_guard<std::mutex> lock(scope_->mutex);
    scope_->closed = true;
    return std::exchange(scope_->names, {});
  }

  static bool active() {
    dropClosed();
    return !scopes_.empty();
  }

  static void record(const std::string& name) {
    if (!active()) {
      return;
    }
    auto& scope = *scopes_.back();
    std::lock_guard<std::mutex> lock(scope.mutex);
    if (!scope.closed) {
      scope.names.push_back(name);
    }
  }

 private:
  struct Scope {
    std::mutex mutex;
    std::atomic<bool> closed{false};
    std::vector<std::string> names;
  };

  static void dropClosed() {
    std::erase_if(scopes_, [](const auto& s) { return s->closed.load(); });
  }

  static inline thread_local std::vector<std::shared_ptr<Scope>> scopes_;
  std::shared_ptr<Scope> scope_ = std::make_shared<Scope>();
};

} // namespace at::mps
