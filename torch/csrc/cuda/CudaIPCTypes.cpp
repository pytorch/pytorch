#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/csrc/IPCTypes.h>

namespace c10 {
namespace {
class CudaIPCCollectCallback : public FreeMemoryCallback {
 public:
  bool Execute() override {
    return torch::IPCCollect();
  }
};

REGISTER_FREE_MEMORY_CALLBACK("cuda_ipc_collect", CudaIPCCollectCallback)
} // namespace
} // namespace c10
