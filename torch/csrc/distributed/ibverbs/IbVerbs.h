#pragma once

#include <c10/util/intrusive_ptr.h>
#include <array>
#include <cstdint>
#include <mutex>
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

using Gid = std::array<uint8_t, 16>;

struct DeviceInfo {
  std::string name;
  uint64_t guid;
};

struct PortAttr {
  int state;
  int maxMtu;
  int activeMtu;
  int gidTblLen;
  uint32_t portCapFlags;
  uint32_t maxMsgSz;
  uint16_t lid;
  uint8_t activeWidth;
  uint8_t activeSpeed;
  uint8_t physState;
  uint8_t linkLayer;
};

struct DeviceAttr {
  std::string fwVer;
  uint64_t nodeGuid;
  uint32_t vendorId;
  uint32_t vendorPartId;
  uint32_t hwVer;
  int maxQp;
  int maxQpWr;
  int maxSge;
  int maxCq;
  int maxCqe;
  int maxMr;
  uint64_t maxMrSize;
  int maxPd;
  int maxQpRdAtom;
  int maxQpInitRdAtom;
  int atomicCap;
  uint8_t physPortCnt;
};

TORCH_API std::vector<DeviceInfo> getDeviceList();

class TORCH_API Context : public c10::intrusive_ptr_target {
 public:
  static c10::intrusive_ptr<Context> open(const std::string& name);
  ~Context() override;
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  const std::string& name() const {
    return name_;
  }
  bool closed();
  void close();

  PortAttr queryPort(uint8_t port);
  Gid queryGid(uint8_t port, int index);
  DeviceAttr queryDevice();

  abi::ibv_context* handle();

 private:
  Context(std::string name, abi::ibv_context* ctx);

  const std::string name_;
  std::mutex mutex_;
  abi::ibv_context* ctx_;
};

} // namespace torch::distributed::ibverbs
