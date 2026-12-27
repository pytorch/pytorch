#pragma once

#include <c10/util/intrusive_ptr.h>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>

#include <c10/macros/Export.h>
#include <torch/csrc/distributed/ibverbs/IbVerbs.h>

// mlx5 direct verbs (libmlx5). exportQueue gives the queues of a queue pair
// to code that writes WQEs, rings the doorbell and polls CQEs itself, for
// example a GPU kernel.
namespace torch::distributed::ibverbs::mlx5 {

// libibverbs and libmlx5 load, with mlx5dv_init_obj and mlx5dv_is_supported.
TORCH_API bool isAvailable();
TORCH_API std::string unavailableReason();
// The device of the context uses the mlx5 provider.
TORCH_API bool isSupported(Context& ctx);

// The addresses are host addresses in memory that libmlx5 allocated. Each
// doorbell record (dbrec) is a 32-bit big-endian counter.
struct CqInfo {
  uint64_t buf;
  uint64_t dbrec;
  uint32_t cqeCnt;
  uint32_t cqeSize;
  uint32_t cqn;
};

struct QueueInfo {
  uint32_t qpn;
  uint64_t sqBuf;
  uint32_t sqWqeCnt;
  uint32_t sqStride;
  uint64_t rqBuf;
  uint32_t rqWqeCnt;
  uint32_t rqStride;
  uint64_t sqDbrec;
  uint64_t rqDbrec;
  // The doorbell register, in a UAR page that other queue pairs of the
  // context can share. A bfSize of 0 means a plain doorbell. Otherwise the
  // register is a BlueFlame buffer of bfSize bytes, and libmlx5 alternates
  // between two such buffers. An 8-byte doorbell write works for both; if host
  // queue pairs on the same context may share this register, set
  // MLX5_SHUT_UP_BF=1 so host 64-byte BlueFlame writes do not collide with
  // external 8-byte doorbell writes.
  uint64_t bfReg;
  uint32_t bfSize;
  CqInfo sendCq;
  CqInfo recvCq;
};

// Holds the data path of a queue pair (QueuePair::takeDataPath) and the
// addresses of its queues. The queue pair cannot close until close() or
// destruction; callers must keep the ExportedQueue alive until every external
// user (e.g. GPU kernel) has finished referencing its exported addresses.
class TORCH_API ExportedQueue : public c10::intrusive_ptr_target {
 public:
  ~ExportedQueue() override;
  ExportedQueue(const ExportedQueue&) = delete;
  ExportedQueue& operator=(const ExportedQueue&) = delete;

  bool closed();
  // Call it after the last use of the queues, for example after the kernels
  // that use them have finished.
  void close();
  // Initialize CQE owner bits to invalid (owner=1), reset CQ doorbell records
  // to 0, and optionally pre-post empty receive WQEs with MLX5_INVALID_LKEY
  // and release-store rq_wqe_cnt to the receive doorbell record.
  void initRings(bool postEmptyReceives = true);
  const QueueInfo& info();
  std::optional<QueueInfo> tryInfo();

 private:
  friend c10::intrusive_ptr<ExportedQueue> exportQueue(
      const c10::intrusive_ptr<QueuePair>& qp);
  ExportedQueue(
      QueuePair::DataPathGuard guard,
      std::string deviceName,
      const QueueInfo& info);

  const std::string deviceName_;
  const QueueInfo info_;
  std::mutex mutex_;
  QueuePair::DataPathGuard guard_;
};

// The device of the queue pair must use the mlx5 provider. The state changes
// of the queue pair (INIT, RTR, RTS) do not touch the queues, so they can come
// before or after this call.
TORCH_API c10::intrusive_ptr<ExportedQueue> exportQueue(
    const c10::intrusive_ptr<QueuePair>& qp);

} // namespace torch::distributed::ibverbs::mlx5
