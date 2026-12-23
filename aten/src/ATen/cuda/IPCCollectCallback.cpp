#include <ATen/DeviceIPC.h>
#include <c10/cuda/CUDACachingAllocator.h>

namespace c10 {
namespace {
class CudaIPCCollectCallback : public FreeMemoryCallback {
 public:
  bool Execute() override {
    return at::detail::IPCCollect();
  }
};

REGISTER_FREE_MEMORY_CALLBACK("cuda_ipc_collect", CudaIPCCollectCallback)
} // namespace
} // namespace c10
