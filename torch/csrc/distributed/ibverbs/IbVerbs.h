#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <c10/macros/Export.h>
#include <c10/util/Exception.h>
#include <torch/csrc/distributed/ibverbs/IbVerbsAbi.h>

namespace torch::distributed::ibverbs {

// A failed verbs call, with its errno. Python bindings in _distributed_ibverbs
// translate it to IbVerbsError, which inherits OSError and
// torch.distributed.DistNetworkError.
class TORCH_API IbVerbsError : public c10::DistNetworkError {
 public:
  IbVerbsError(int errnum, std::string message)
      : c10::DistNetworkError(std::move(message)), errnum_(errnum) {}

  int errnum() const {
    return errnum_;
  }

 private:
  int errnum_;
};

TORCH_API bool isAvailable();
TORCH_API std::string unavailableReason();
TORCH_API bool hasDmabuf();

} // namespace torch::distributed::ibverbs
