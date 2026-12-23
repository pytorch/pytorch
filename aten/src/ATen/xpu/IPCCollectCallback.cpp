#include <ATen/DeviceIPC.h>
#include <c10/xpu/XPUCachingAllocator.h>

namespace c10::xpu {
namespace {
class XpuIPCCollectCallback : public FreeMemoryCallback {
 public:
  bool Execute() override {
    return at::detail::IPCCollect();
  }
};

REGISTER_XPU_FREE_MEMORY_CALLBACK("xpu_ipc_collect", XpuIPCCollectCallback)
} // namespace
} // namespace c10::xpu
