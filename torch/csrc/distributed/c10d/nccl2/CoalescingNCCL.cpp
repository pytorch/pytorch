// Copyright (c) Meta Platforms, Inc. and affiliates.

#ifdef USE_C10D_NCCL

#include <torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp>

#include <unordered_map>
#include <utility>

namespace c10d::nccl2 {

namespace {
// The data call `name`, whose parameter list `params` names the
// communicator `comm`: a window on it holds the call, made with `args`.
#define HELD_NCCL_CALL(name, params, args)                       \
  ncclResult_t name params override {                            \
    return issue(comm, [=, this] { return inner_->name args; }); \
  }
// Everything that is not a data call goes straight to the wrapped api. A new
// pure virtual on NcclApi does not compile until it is added to one of these
// two tables, which is the point: somebody has to decide whether a window
// holds it.
#define FORWARDED_NCCL_CALL(name, params, args) \
  ncclResult_t name params override {           \
    return inner_->name args;                   \
  }

// Holds the NCCL calls of the operations issued in a coalescing window. The
// window makes them in one group when it closes, and none if it is cancelled,
// so nothing of a window is in NCCL while its body runs. It wraps whichever
// NcclApi the backend was given, so an injected api is held exactly like the
// default one instead of launching operations a cancelled window then
// reports as failed. A process group shares this with the groups split from
// it, hence the communicator key.
class CoalescingNcclApi final : public NcclApi {
 public:
  explicit CoalescingNcclApi(std::shared_ptr<NcclApi> inner)
      : inner_(std::move(inner)) {}

  // The communicator's calls go to `held` from now on.
  void hold(
      ncclComm_t comm,
      std::vector<NcclCall>* held,
      std::vector<NcclCall>* cleanups) {
    std::lock_guard<std::mutex> lock(mutex_);
    windows_[comm] = {held, cleanups};
    holding_.store(true, std::memory_order_release);
  }
  // The calls that went to `held` are made again.
  void release(const std::vector<NcclCall>* held) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::erase_if(
        windows_, [&](const auto& w) { return w.second.calls == held; });
    holding_.store(!windows_.empty(), std::memory_order_release);
  }

  std::string_view getErrorString(ncclResult_t result) override {
    return inner_->getErrorString(result);
  }
  std::string getLastError(ncclComm_t comm) override {
    return inner_->getLastError(comm);
  }

  // clang-format off
  FORWARDED_NCCL_CALL(getUniqueId, (ncclUniqueId* id), (id))
  FORWARDED_NCCL_CALL(commInitRankConfig,
      (ncclComm_t* comm, int nranks, ncclUniqueId id, int rank,
       ncclConfig_t* config),
      (comm, nranks, id, rank, config))
  FORWARDED_NCCL_CALL(commInitRankScalable,
      (ncclComm_t* comm, int nranks, int rank, int nId, ncclUniqueId* ids,
       ncclConfig_t* config),
      (comm, nranks, rank, nId, ids, config))
  FORWARDED_NCCL_CALL(commDestroy, (ncclComm_t comm), (comm))
  FORWARDED_NCCL_CALL(commAbort, (ncclComm_t comm), (comm))
  FORWARDED_NCCL_CALL(commRevoke, (ncclComm_t comm), (comm))
  FORWARDED_NCCL_CALL(commGetAsyncError,
      (ncclComm_t comm, ncclResult_t* error), (comm, error))
  FORWARDED_NCCL_CALL(commSplit,
      (ncclComm_t comm, int color, int key, ncclComm_t* out,
       ncclConfig_t* config),
      (comm, color, key, out, config))
  FORWARDED_NCCL_CALL(commShrink,
      (ncclComm_t comm, int* ranks, int count, ncclComm_t* out,
       ncclConfig_t* config, int flags),
      (comm, ranks, count, out, config, flags))
  FORWARDED_NCCL_CALL(commGetUniqueId,
      (ncclComm_t comm, ncclUniqueId* id), (comm, id))
  FORWARDED_NCCL_CALL(commGrow,
      (ncclComm_t comm, int nRanks, const ncclUniqueId* id, int rank,
       ncclComm_t* out, ncclConfig_t* config),
      (comm, nRanks, id, rank, out, config))
  FORWARDED_NCCL_CALL(commRegister,
      (ncclComm_t comm, void* buffer, size_t size, void** handle),
      (comm, buffer, size, handle))
  FORWARDED_NCCL_CALL(commDeregister, (ncclComm_t comm, void* handle),
      (comm, handle))
  FORWARDED_NCCL_CALL(groupStart, (), ())
  FORWARDED_NCCL_CALL(groupEnd, (), ())
#ifdef NCCL_SIM_INFO_INITIALIZER
  FORWARDED_NCCL_CALL(groupSimulateEnd, (ncclSimInfo_t* info), (info))
#endif
  FORWARDED_NCCL_CALL(commUserRank, (ncclComm_t comm, int* rank), (comm, rank))
  FORWARDED_NCCL_CALL(commCount, (ncclComm_t comm, int* count), (comm, count))
  FORWARDED_NCCL_CALL(redOpCreatePreMulSum,
      (ncclRedOp_t* op, void* scalar, ncclDataType_t type,
       ncclScalarResidence_t residence, ncclComm_t comm),
      (op, scalar, type, residence, comm))
  FORWARDED_NCCL_CALL(memAlloc, (void** buff, size_t size), (buff, size))
  FORWARDED_NCCL_CALL(memFree, (void* buff), (buff))
  FORWARDED_NCCL_CALL(setEncryptionPsk, (const char* psk), (psk))
  FORWARDED_NCCL_CALL(commSuspend, (ncclComm_t comm, int flags), (comm, flags))
  FORWARDED_NCCL_CALL(commResume, (ncclComm_t comm), (comm))
  FORWARDED_NCCL_CALL(commMemStats,
      (ncclComm_t comm, int stat, uint64_t* value), (comm, stat, value))
  FORWARDED_NCCL_CALL(commWindowRegister,
      (ncclComm_t comm, void* buffer, size_t size, ncclWindow_t* win,
       int flags),
      (comm, buffer, size, win, flags))
  FORWARDED_NCCL_CALL(commWindowDeregister, (ncclComm_t comm, ncclWindow_t win),
      (comm, win))
  FORWARDED_NCCL_CALL(winGetUserPtr,
      (ncclComm_t comm, ncclWindow_t win, void** out), (comm, win, out))
  // clang-format on

  // clang-format off
  HELD_NCCL_CALL(send,
      (const void* buff, size_t count, ncclDataType_t type, int peer,
       ncclComm_t comm, cudaStream_t stream),
      (buff, count, type, peer, comm, stream))
  HELD_NCCL_CALL(recv,
      (void* buff, size_t count, ncclDataType_t type, int peer,
       ncclComm_t comm, cudaStream_t stream),
      (buff, count, type, peer, comm, stream))
  HELD_NCCL_CALL(broadcast,
      (const void* send, void* recv, size_t count, ncclDataType_t type,
       int root, ncclComm_t comm, cudaStream_t stream,
       const MaterializedCollectiveConfig& config),
      (send, recv, count, type, root, comm, stream, config))
  HELD_NCCL_CALL(bcast,
      (void* buff, size_t count, ncclDataType_t type, int root, ncclComm_t comm,
       cudaStream_t stream, const MaterializedCollectiveConfig& config),
      (buff, count, type, root, comm, stream, config))
  HELD_NCCL_CALL(allReduce,
      (const void* send, void* recv, size_t count, ncclDataType_t type,
       ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream,
       const MaterializedCollectiveConfig& config),
      (send, recv, count, type, op, comm, stream, config))
  HELD_NCCL_CALL(reduce,
      (const void* send, void* recv, size_t count, ncclDataType_t type,
       ncclRedOp_t op, int root, ncclComm_t comm, cudaStream_t stream,
       const MaterializedCollectiveConfig& config),
      (send, recv, count, type, op, root, comm, stream, config))
  HELD_NCCL_CALL(allGather,
      (const void* send, void* recv, size_t count, ncclDataType_t type,
       ncclComm_t comm, cudaStream_t stream,
       const MaterializedCollectiveConfig& config),
      (send, recv, count, type, comm, stream, config))
  HELD_NCCL_CALL(reduceScatter,
      (const void* send, void* recv, size_t count, ncclDataType_t type,
       ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream,
       const MaterializedCollectiveConfig& config),
      (send, recv, count, type, op, comm, stream, config))
  HELD_NCCL_CALL(allToAll,
      (const void* send, void* recv, size_t count, ncclDataType_t type,
       ncclComm_t comm, cudaStream_t stream,
       const MaterializedCollectiveConfig& config),
      (send, recv, count, type, comm, stream, config))
  HELD_NCCL_CALL(gather,
      (const void* send, void* recv, size_t count, ncclDataType_t type,
       int root, ncclComm_t comm, cudaStream_t stream,
       const MaterializedCollectiveConfig& config),
      (send, recv, count, type, root, comm, stream, config))
  HELD_NCCL_CALL(putSignal,
      (const void* buff, size_t count, ncclDataType_t type, int peer,
       ncclWindow_t win, size_t offset, int sig, int ctx, unsigned int flags,
       ncclComm_t comm, cudaStream_t stream),
      (buff, count, type, peer, win, offset, sig, ctx, flags, comm, stream))
  HELD_NCCL_CALL(signal,
      (int peer, int sig, int ctx, unsigned int flags, ncclComm_t comm,
       cudaStream_t stream),
      (peer, sig, ctx, flags, comm, stream))
  HELD_NCCL_CALL(waitSignal,
      (int peer, int sig, int ctx, int count, ncclComm_t comm,
       cudaStream_t stream),
      (peer, sig, ctx, count, comm, stream))
  // clang-format on

  // Cleanup doesn't ride in the data calls, which a cancelled window
  // discards: NCCL made the reduction op at issue, so somebody has to
  // destroy it whether or not the window launches.
  ncclResult_t redOpDestroy(ncclRedOp_t op, ncclComm_t comm) override {
    if (holding_.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (auto it = windows_.find(comm); it != windows_.end()) {
        it->second.cleanups->emplace_back(
            [=, this] { return inner_->redOpDestroy(op, comm); });
        return ncclSuccess;
      }
    }
    return inner_->redOpDestroy(op, comm);
  }

 private:
  template <typename Call>
  ncclResult_t issue(ncclComm_t comm, Call call) {
    // Every data call comes through here, so the common case of no window
    // being open anywhere must not take a lock or hash a communicator.
    if (holding_.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (auto it = windows_.find(comm); it != windows_.end()) {
        it->second.calls->emplace_back(std::move(call));
        return ncclSuccess;
      }
    }
    return call();
  }

  std::shared_ptr<NcclApi> inner_;
  std::atomic<bool> holding_{false};
  std::mutex mutex_;
  struct Window {
    std::vector<NcclCall>* calls;
    std::vector<NcclCall>* cleanups;
  };
  std::unordered_map<ncclComm_t, Window> windows_;
};
#undef HELD_NCCL_CALL
#undef FORWARDED_NCCL_CALL
} // namespace

std::shared_ptr<NcclApi> ProcessGroupNCCL::wrapNcclApi(
    std::shared_ptr<NcclApi> api) {
  if (!api || dynamic_cast<CoalescingNcclApi*>(api.get())) {
    return api;
  }
  return std::make_shared<CoalescingNcclApi>(std::move(api));
}

std::shared_ptr<NcclApi> ProcessGroupNCCL::makeNcclApi() {
  return wrapNcclApi(std::make_shared<DefaultNcclApi>());
}

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
