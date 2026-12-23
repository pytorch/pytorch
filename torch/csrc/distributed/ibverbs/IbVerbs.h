#pragma once

#include <c10/util/intrusive_ptr.h>
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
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

struct TORCH_API QPInfo {
  uint32_t qpNum;
  uint32_t psn;
  uint16_t lid;
  Gid gid;
  uint8_t port;
  uint8_t mtu;

  static constexpr size_t kWireSize = 28;
  static void validate(uint32_t qpNum, uint32_t psn, uint8_t port, uint8_t mtu);
  std::string toBytes() const;
  static QPInfo fromBytes(const std::string& data);
};

struct TORCH_API WorkCompletion {
  uint64_t wrId;
  int status;
  int opcode;
  uint32_t vendorErr;
  uint32_t byteLen;
  uint32_t immData;
  uint32_t qpNum;
  unsigned int wcFlags;

  std::string statusStr() const;
};

TORCH_API std::vector<DeviceInfo> getDeviceList();

class ProtectionDomain;
class CompletionQueue;
class MemoryRegion;
class QueuePair;

// Each object keeps its parent alive. close() frees the verbs object now and
// fails while children that depend on it are still open.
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
  c10::intrusive_ptr<ProtectionDomain> allocPd();
  c10::intrusive_ptr<CompletionQueue> createCq(int cqe);

  abi::ibv_context* acquireChild();
  void removeChild();

 private:
  Context(std::string name, abi::ibv_context* ctx);

  const std::string name_;
  std::mutex mutex_;
  abi::ibv_context* ctx_;
  std::atomic<int> children_{0};
};

class TORCH_API ProtectionDomain : public c10::intrusive_ptr_target {
 public:
  ProtectionDomain(c10::intrusive_ptr<Context> context, abi::ibv_pd* pd);
  ~ProtectionDomain() override;
  ProtectionDomain(const ProtectionDomain&) = delete;
  ProtectionDomain& operator=(const ProtectionDomain&) = delete;

  const c10::intrusive_ptr<Context>& context() const {
    return context_;
  }
  bool closed();
  void close();

  c10::intrusive_ptr<MemoryRegion> regMr(
      uint64_t addr,
      size_t length,
      unsigned int access);
  c10::intrusive_ptr<MemoryRegion> regDmabufMr(
      uint64_t offset,
      size_t length,
      uint64_t iova,
      int fd,
      unsigned int access);
  c10::intrusive_ptr<QueuePair> createQp(
      const c10::intrusive_ptr<CompletionQueue>& sendCq,
      const c10::intrusive_ptr<CompletionQueue>& recvCq,
      uint32_t maxSendWr,
      uint32_t maxRecvWr,
      uint32_t maxSendSge,
      uint32_t maxRecvSge,
      uint32_t maxInlineData);

  abi::ibv_pd* acquireChild();
  void removeChild();

 private:
  const c10::intrusive_ptr<Context> context_;
  std::mutex mutex_;
  abi::ibv_pd* pd_;
  std::atomic<int> children_{0};
};

class TORCH_API MemoryRegion : public c10::intrusive_ptr_target {
 public:
  MemoryRegion(
      c10::intrusive_ptr<ProtectionDomain> pd,
      abi::ibv_mr* mr,
      uint64_t iova);
  ~MemoryRegion() override;
  MemoryRegion(const MemoryRegion&) = delete;
  MemoryRegion& operator=(const MemoryRegion&) = delete;

  bool closed();
  void close();
  // The address of the region in work requests, local and remote. For a
  // DMA-BUF region, libibverbs sets addr() to the DMA-BUF offset instead.
  uint64_t iova() const {
    return iova_;
  }
  uint64_t addr();
  size_t length();
  uint32_t lkey();
  uint32_t rkey();

 private:
  abi::ibv_mr* checked();

  const c10::intrusive_ptr<ProtectionDomain> pd_;
  const uint64_t iova_;
  std::mutex mutex_;
  abi::ibv_mr* mr_;
};

class TORCH_API CompletionQueue : public c10::intrusive_ptr_target {
 public:
  ~CompletionQueue() override;
  CompletionQueue(const CompletionQueue&) = delete;
  CompletionQueue& operator=(const CompletionQueue&) = delete;

  const c10::intrusive_ptr<Context>& context() const {
    return context_;
  }
  bool closed();
  void close();
  int cqe();
  std::vector<WorkCompletion> poll(int maxEntries);

  abi::ibv_cq* acquireChild();
  void removeChild();

 private:
  friend class Context;
  friend class QueuePair;
  CompletionQueue(c10::intrusive_ptr<Context> context, abi::ibv_cq* cq);

  const c10::intrusive_ptr<Context> context_;
  std::mutex mutex_;
  abi::ibv_cq* cq_;
  std::atomic<int> children_{0};
  // See QueuePair::takeDataPath.
  bool external_{false};
  std::atomic<bool> hostUsed_{false};
};

class TORCH_API QueuePair : public c10::intrusive_ptr_target {
 public:
  ~QueuePair() override;
  QueuePair(const QueuePair&) = delete;
  QueuePair& operator=(const QueuePair&) = delete;

  bool closed();
  void close();
  uint32_t qpNum();
  int state();
  QPInfo localInfo(uint8_t port, int gidIndex, uint32_t psn);

  void toInit(uint8_t port, unsigned int access, uint16_t pkeyIndex);
  // A max*RdAtomic of nullopt uses the device limit.
  void toRtr(
      const QPInfo& remote,
      uint8_t sgidIndex,
      std::optional<int> mtu,
      uint8_t hopLimit,
      uint8_t trafficClass,
      std::optional<uint8_t> maxDestRdAtomic,
      uint8_t minRnrTimer,
      uint8_t sl);
  void toRts(
      uint32_t psn,
      uint8_t timeout,
      uint8_t retryCnt,
      uint8_t rnrRetry,
      std::optional<uint8_t> maxRdAtomic);

  void postWrite(
      uint64_t wrId,
      uint64_t localAddr,
      uint32_t length,
      uint32_t lkey,
      uint64_t remoteAddr,
      uint32_t rkey,
      std::optional<uint32_t> imm,
      bool signaled);
  void postRead(
      uint64_t wrId,
      uint64_t localAddr,
      uint32_t length,
      uint32_t lkey,
      uint64_t remoteAddr,
      uint32_t rkey,
      bool signaled);
  void postFetchAdd(
      uint64_t wrId,
      uint64_t localAddr,
      uint32_t lkey,
      uint64_t remoteAddr,
      uint32_t rkey,
      uint64_t add,
      bool signaled);
  void postRecv(uint64_t wrId, uint64_t addr, uint32_t length, uint32_t lkey);

  // The data path of a queue pair is its send and receive queues and its
  // completion queues. takeDataPath gives it to code outside this library
  // that writes work requests and polls completions itself (for example a
  // provider module such as mlx5 for a GPU kernel). It calls init with the
  // queue pair and its completion queues locked. After init returns, host
  // post and poll calls on them fail and no other queue pair can use the
  // completion queues (permanently, even after release); close() fails until
  // the returned DataPathGuard is released or destroyed. The data path can be
  // taken once. It cannot be taken if the host posted work requests that
  // complete on the completion queues, or if another queue pair uses them.
  class TORCH_API DataPathGuard {
   public:
    DataPathGuard() = default;
    ~DataPathGuard();
    DataPathGuard(const DataPathGuard&) = delete;
    DataPathGuard& operator=(const DataPathGuard&) = delete;
    DataPathGuard(DataPathGuard&& other) noexcept;
    DataPathGuard& operator=(DataPathGuard&& other) noexcept;

    void release();
    explicit operator bool() const noexcept {
      return qp_ != nullptr;
    }

   private:
    friend class QueuePair;
    explicit DataPathGuard(c10::intrusive_ptr<QueuePair> qp) noexcept
        : qp_(std::move(qp)) {}

    c10::intrusive_ptr<QueuePair> qp_;
  };

  using DataPathInit = std::function<
      void(abi::ibv_qp* qp, abi::ibv_cq* sendCq, abi::ibv_cq* recvCq)>;
  [[nodiscard]] DataPathGuard takeDataPath(const DataPathInit& init);
  const std::string& deviceName() const;

 private:
  friend class ProtectionDomain;
  QueuePair(
      c10::intrusive_ptr<ProtectionDomain> pd,
      c10::intrusive_ptr<CompletionQueue> sendCq,
      c10::intrusive_ptr<CompletionQueue> recvCq,
      abi::ibv_qp* qp);
  abi::ibv_qp* checked();
  void modifyLocked(abi::ibv_qp_attr& attr, int mask, const char* step);
  void postSend(abi::ibv_send_wr& wr);
  void releaseDataPath();

  const c10::intrusive_ptr<ProtectionDomain> pd_;
  const c10::intrusive_ptr<CompletionQueue> sendCq_;
  const c10::intrusive_ptr<CompletionQueue> recvCq_;
  std::mutex mutex_;
  abi::ibv_qp* qp_;
  uint8_t port_{1};
  bool external_{false};
  bool held_{false};
};

} // namespace torch::distributed::ibverbs
