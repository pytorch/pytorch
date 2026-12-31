#pragma once
#include <c10/util/Exception.h>
#include <c10/util/intrusive_ptr.h>
#include <torch/csrc/Export.h>

#include <mutex>
#include <vector>

namespace torch::autograd {

struct Node;

namespace utils {

// Warning handler for multi-threaded contexts. Gather warnings from
// all threads into a single queue, then process together at the end
// in the main thread.
class TORCH_API DelayWarningHandler : public at::WarningHandler {
 public:
  DelayWarningHandler();
  ~DelayWarningHandler() override;
  void replay_warnings();

 private:
  struct DelayedWarning {
    c10::Warning warning;
    c10::intrusive_ptr<Node> node;
  };

  void process(const c10::Warning& warning) override;

  std::vector<DelayedWarning> warnings_;
  std::mutex mutex_;
};

} // namespace utils
} // namespace torch::autograd
