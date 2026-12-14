// Copyright (c) Meta Platforms, Inc. and affiliates.

#ifdef USE_C10D_NCCL

#include <torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp>

#include <ATen/core/ivalue.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/ScopeExit.h>
#include <torch/csrc/distributed/c10d/nccl2/Logging.hpp>

#include <algorithm>
#include <iterator>
#include <thread>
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

CoalescingNcclApi& callHolder(const std::shared_ptr<NcclApi>& api) {
  auto* holder = dynamic_cast<CoalescingNcclApi*>(api.get());
  TORCH_INTERNAL_ASSERT(holder, "NcclApi was not wrapped for coalescing");
  return *holder;
}
} // namespace

class CoalescedOpWork;

// One coalescing window. The batch holds every NCCL call the window's
// operations issued, the inputs those calls read, and the events and
// watchdog entry that say when the window finished, and it's the work the
// window hands back. There's one batch however many operations the window
// holds, so batch_isend_irecv doesn't pay a full WorkNCCL per send. It runs on
// the stream of the window's first operation; the other streams the window
// launched on are joined into that one when the window closes.
class CoalescingBatchWork final : public WorkNCCL {
 public:
  using WorkNCCL::WorkNCCL;

  // The kernels are queued, so the deferred copies can run and the batch can
  // record where it ends. Returns the first error from a failed output copy,
  // which does not keep the batch from completing.
  std::exception_ptr launch();
  // Completes the handles' futures. The caller enqueues the batch first, so
  // a callback that issues a collective can't put newer work ahead of it.
  void publish();
  // The window was cancelled: none of the calls was made.
  void fail();

  std::vector<NcclCall> calls;
  // Destroying what the calls needed, which happens either way.
  std::vector<NcclCall> cleanups;
  std::vector<cudaStream_t> streams;
  // The operations in the window, in order. Dropped once the window closes,
  // because each handle points back here.
  std::vector<c10::intrusive_ptr<CoalescedOpWork>> handles;
  std::atomic<bool> queued{true};
  bool started = false;
  // The thread that has to close the window before anything in it can run.
  std::thread::id owner = std::this_thread::get_id();

  // Fails a future wait that could never return. Only the owning thread is
  // stuck that way; another thread may well see the window close. Weak,
  // because the batch's own result future carries this guard.
  static std::function<void()> waitGuard(
      const c10::intrusive_ptr<CoalescingBatchWork>& batch) {
    c10::weak_intrusive_ptr<CoalescingBatchWork> weak(batch);
    return [weak] {
      auto batch = weak.lock();
      TORCH_CHECK(
          !batch || !batch->queued ||
              batch->owner != std::this_thread::get_id(),
          "Cannot wait on a future from a coalescing window this thread "
          "still has open: nothing in the window launches until it closes. "
          "Close the window first, or wait on the work it returns.");
    };
  }

  void retain(at::ArrayRef<at::Tensor> inputs) {
    std::lock_guard<std::mutex> lock(inputTensors_->mutex);
    inputTensors_->tensors.insert(
        inputTensors_->tensors.end(), inputs.begin(), inputs.end());
  }
};

// An operation issued in a coalescing window. The operation won't launch
// until the window closes, so the handle has no completion of its own: it
// shares the batch's state and keeps only what belongs to this operation,
// which is its stream, its timeout, its sequence number, its outputs and
// future, and any output copies it deferred. A start event is the one other
// thing it may own, and only when collectives timing is on, because a
// duration measured from the start of the window would charge a late
// operation for the wait before it was issued.
class CoalescedOpWork final : public WorkNCCL {
 public:
  CoalescedOpWork(
      c10::intrusive_ptr<CoalescingBatchWork> batch,
      cudaStream_t stream,
      std::chrono::milliseconds timeout)
      : WorkNCCL(batch->state_),
        batch_(std::move(batch)),
        stream_(at::cuda::getStreamFromExternal(
            stream,
            state_->comm->getDevice().index())),
        timeout_(timeout) {
    // A future for this operation completes on the stream that wrote its
    // outputs, which isn't necessarily the batch's stream.
    outputsStream_ = stream_;
    // Waiting on any handle releases the window's inputs, as waiting on the
    // window does. The kernels have launched by then, so the allocator won't
    // reclaim the memory until they run.
    inputTensors_ = batch_->inputTensors_;
  }

  bool isCompleted() override {
    return !batch_->queued && WorkNCCL::isCompleted();
  }
  bool wait(std::chrono::milliseconds timeout) override {
    checkLaunched("wait on");
    return WorkNCCL::wait(timeout);
  }
  void synchronize() override {
    checkLaunched("synchronize on");
    WorkNCCL::synchronize();
  }
  c10::intrusive_ptr<c10::ivalue::Future> getFutureResult() override {
    return batch_->queued ? state_->futureWorkResult
                          : WorkNCCL::getFutureResult();
  }
  float getDuration() const override {
    TORCH_CHECK(
        !batch_->queued, "getDuration only works after the work has completed");
    return startEvents_ ? state_->getDuration(*startEvents_)
                        : WorkNCCL::getDuration();
  }
  uint64_t getSequencenumber() const override {
    return seq_;
  }
  std::chrono::milliseconds getTimeout() const override {
    return timeout_;
  }
  void setSequenceNumber(uint64_t seq) override {
    seq_ = seq;
    // The batch carries the last operation's number, as a window's work did
    // before.
    batch_->state_->seq = seq;
  }

  const at::cuda::CUDAStream& stream() const {
    return stream_;
  }
  // Runs the copies this operation deferred, on its own stream, and
  // remembers a failure so this operation's future reports it while its
  // siblings complete.
  std::exception_ptr runCopies() {
    if (copies_.empty()) {
      return nullptr;
    }
    c10::cuda::CUDAStreamGuard guard(stream_);
    for (auto& [dst, src] : std::exchange(copies_, {})) {
      try {
        // A staging source may be freed before this stream runs the copy.
        if (src.device() == stream_.device()) {
          c10::cuda::CUDACachingAllocator::recordStream(
              src.storage().data_ptr(), stream_);
        }
        dst.copy_(src, /*non_blocking=*/true);
      } catch (...) {
        copyError_ = copyError_ ? copyError_ : std::current_exception();
      }
    }
    return copyError_;
  }
  // Completes the future if the caller asked for one. One asked for later
  // goes through completeFuture() and gets the same answer.
  void publishFuture() {
    {
      std::lock_guard<std::recursive_mutex> lock(futureMutex_);
      if (!future_ || futureClaimed_) {
        return;
      }
      futureClaimed_ = true;
    }
    // Outside the lock: callbacks run inline and may need the GIL, which a
    // thread in get_future() may be holding while it waits for this mutex.
    completeFuture();
  }

 protected:
  void recordStart(std::string_view coll_name, at::ArrayRef<at::Tensor> inputs)
      override {
    recordFunctionStart(coll_name, inputs);
    if (!std::exchange(started_, true)) {
      if (!std::exchange(batch_->started, true)) {
        state_->events->start->record(stream_);
      } else if (state_->timingEnabled) {
        // A later tensor of a *_coalesced call shares this handle, so this
        // runs once for the call.
        startEvents_ = std::make_shared<Events>(
            state_->comm->getEventPool(), state_->timingEnabled);
        startEvents_->start->record(stream_);
      }
    }
    // The launch reads the inputs after a synchronous operation has
    // returned, and the batch is what stays alive until then.
    batch_->retain(inputs);
  }
  void recordEnd() override {
    // Only the profiler event ends here: the batch records where it ends.
    if (recordFunction_ && recordFunction_->isActive()) {
      recordFunction_->end();
    }
  }
  void copyOutput(const at::Tensor& dst, const at::Tensor& src) override {
    copies_.emplace_back(dst, src);
  }
  void completeFuture() override {
    // Left to the batch.
    if (batch_->queued) {
      future_->setWaitGuard(CoalescingBatchWork::waitGuard(batch_));
      return;
    }
    if (copyError_) {
      future_->setError(copyError_);
      return;
    }
    if (status() == WorkStatus::ERROR || status() == WorkStatus::TIMEDOUT) {
      future_->setError(exception());
      return;
    }
    WorkNCCL::completeFuture();
  }

 private:
  void checkLaunched(std::string_view what) const {
    TORCH_CHECK(
        !batch_->queued,
        "Cannot ",
        what,
        " an operation in a coalescing window that hasn't closed: nothing "
        "in the window has launched yet. Close the window first, or wait "
        "on the work it returns.");
  }
  c10::intrusive_ptr<CoalescingBatchWork> batch_;
  at::cuda::CUDAStream stream_;
  std::chrono::milliseconds timeout_;
  uint64_t seq_ = 0;
  bool started_ = false;
  std::shared_ptr<Events> startEvents_;
  // (destination, source) pairs to copy once the collective is launched.
  std::vector<std::pair<at::Tensor, at::Tensor>> copies_;
  std::exception_ptr copyError_;
};

void CoalescingBatchWork::publish() {
  for (const auto& handle : std::exchange(handles, {})) {
    handle->publishFuture();
  }
}

std::exception_ptr CoalescingBatchWork::launch() {
  calls.clear();
  state_->workStartTime = std::chrono::steady_clock::now();
  std::exception_ptr copyError;
  for (const auto& handle : handles) {
    auto error = handle->runCopies();
    copyError = copyError ? copyError : error;
    if (std::ranges::find(streams, handle->stream().stream()) ==
        streams.end()) {
      streams.push_back(handle->stream().stream());
    }
  }
  // Join the other streams the window launched on, so one end event covers
  // the whole window. A window usually launches on one stream and this does
  // nothing.
  for (auto stream : streams) {
    if (stream == state_->stream.stream()) {
      continue;
    }
    auto events = std::make_shared<Events>(
        state_->comm->getEventPool(), state_->timingEnabled);
    events->end->record(
        at::cuda::getStreamFromExternal(stream, state_->stream.device_index()));
    events->end->block(state_->stream);
    state_->joinEvents.push_back(std::move(events));
  }
  WorkNCCL::recordEnd();
  queued = false;
  return copyError;
}

void CoalescingBatchWork::fail() {
  calls.clear();
  // As after a reconfigure, a wait must not take the communicator for failed.
  state_->cancelledByReconfigure = true;
  const bool timedOut = state_->comm->getError() == ErrorType::TIMEOUT;
  state_->setTerminalStatus(
      timedOut ? WorkStatus::TIMEDOUT : WorkStatus::ERROR,
      "NCCL coalescing window closed without launching");
  queued = false;
  state_->releaseEphemeralTimeout();
  state_->publishResult();
  for (const auto& handle : std::exchange(handles, {})) {
    handle->publishFuture();
  }
}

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

namespace {
// The window the backend is holding, if it has one.
CoalescingBatchWork* batchOf(const c10::intrusive_ptr<WorkNCCL>& batch) {
  return static_cast<CoalescingBatchWork*>(batch.get());
}
} // namespace

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::createCoalescedOpWork(
    cudaStream_t stream,
    std::chrono::milliseconds timeout,
    const std::vector<at::Tensor>& inputs) {
  // What an operation that failed while issuing had left.
  held_nccl_calls_.clear();
  held_factors_.clear();
  for (const auto& cleanup : std::exchange(held_cleanups_, {})) {
    cleanup();
  }
  if (!coalescing_batch_) {
    callHolder(nccl_api_).hold(nccl_comm_, &held_nccl_calls_, &held_cleanups_);
  }
  if (!coalescing_batch_ || batchOf(coalescing_batch_)->handles.empty()) {
    // The window's first operation, or the first one after an operation
    // failed before it queued anything, whose batch has nothing worth
    // keeping.
    if (coalescing_batch_) {
      coalescing_batch_->state_->releaseEphemeralTimeout();
    }
    coalescing_batch_ = c10::make_intrusive<CoalescingBatchWork>(
        this, stream, timeout, std::vector<at::Tensor>{});
    coalescing_batch_->state_->futureWorkResult->setWaitGuard(
        CoalescingBatchWork::waitGuard(
            c10::static_intrusive_pointer_cast<CoalescingBatchWork>(
                coalescing_batch_)));
  }
  auto& batch = *batchOf(coalescing_batch_);
  batch.retain(inputs);
  if (coalesced_call_work_ && *coalesced_call_work_) {
    // A later tensor of a *_coalesced call. One handle stands for all of
    // them, because the call returns one work.
    return *coalesced_call_work_;
  }
  auto work = c10::make_intrusive<CoalescedOpWork>(
      c10::static_intrusive_pointer_cast<CoalescingBatchWork>(
          coalescing_batch_),
      stream,
      timeout);
  if (coalesced_call_work_) {
    coalesced_call_work_ = work;
  }
  return work;
}

bool ProcessGroupNCCL::queueCoalescedOpWork(
    const c10::intrusive_ptr<WorkNCCL>& work) {
  if (!coalescing_active_) {
    return false;
  }
  auto& batch = *batchOf(coalescing_batch_);
  std::ranges::move(
      std::exchange(held_nccl_calls_, {}), std::back_inserter(batch.calls));
  std::ranges::move(
      std::exchange(held_cleanups_, {}), std::back_inserter(batch.cleanups));
  batch.retain(std::exchange(held_factors_, {}));
  // The watchdog only polls the head of each per-stream queue, so a batch
  // whose timeout was the longest in the window would hide a shorter one.
  // The earliest deadline governs the window.
  batch.state_->timeout = std::min(batch.state_->timeout, work->getTimeout());
  auto handle = c10::static_intrusive_pointer_cast<CoalescedOpWork>(work);
  if (batch.handles.empty() || batch.handles.back() != handle) {
    batch.handles.push_back(std::move(handle));
  }
  return true;
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::runCoalesced(
    c10::function_ref<c10::intrusive_ptr<::c10d::Work>()> issue) {
  coalesced_call_work_.emplace();
  auto leave = c10::make_scope_exit([&] { coalesced_call_work_.reset(); });
  if (coalescing_active_) {
    // The window ends the group. A time estimate doesn't stop this: the
    // group the window opens nests inside the estimate's, so the estimate
    // covers the coalesced launches instead of separate ones.
    return issue();
  }
  coalescing_active_ = true;
  // As without a group, operations issued before a failure are launched.
  auto launchIssued = c10::make_scope_exit([&] {
    try {
      endCoalescedGroup();
    } catch (const std::exception& e) {
      TC_LOG(ERROR, this) << "Failed to end NCCL group: " << e.what();
    }
  });
  auto work = issue();
  launchIssued.release();
  endCoalescedGroup();
  return work;
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::endCoalescedGroup() {
  // Leave the window on every path, failing a batch that didn't launch.
  auto close = c10::make_scope_exit([&] { closeCoalescing(); });
  // From here on calls are made, not held.
  coalescing_active_ = false;
  coalescing_explicit_ = false;
  if (nccl_api_) {
    callHolder(nccl_api_).release(&held_nccl_calls_);
  }
  if (!coalescing_batch_ || batchOf(coalescing_batch_)->handles.empty()) {
    return nullptr;
  }
  TORCH_CHECK(
      !estimatingGroup() || estimatingGroup() == this,
      "Cannot close a coalescing window inside another group's time "
      "estimate");
  auto batch = coalescing_batch_;
  auto& held = *batchOf(batch);
  // After an abort or revoke the window must not launch.
  TORCH_CHECK_WITH(
      DistBackendError,
      getError() == ::c10d::ErrorType::SUCCESS,
      "NCCL coalescing window was not launched: the communicator failed");
  {
    c10::cuda::CUDAGuard guard(device_);
    // Peers and arguments are validated at issue, so an error here is a
    // fatal NCCL error rather than a rejected call. The guard still closes
    // the group, and the scope exit fails the batch.
    auto group = ncclGroup(batch->state_->timeout);
    // The launch itself, so Kineto can attribute the fused kernels. The
    // per-operation events only cover host time in the window body.
    held.recordFunctionStart("coalesced", {});
    for (const auto& call : held.calls) {
      NCCL_CHECK_NONBLOCKING(
          nccl_api_,
          nccl_comm_,
          call(),
          "NCCL call failed in a coalescing window");
    }
    group.end();
  }
  for (const auto& cleanup : std::exchange(held.cleanups, {})) {
    cleanup();
  }
  // The batch is launched from here, so the scope exit must not fail it.
  coalescing_batch_.reset();
  // A window holding one operation hands back that operation's own work,
  // which carries its outputs.
  c10::intrusive_ptr<WorkNCCL> work = held.handles.size() == 1
      ? c10::intrusive_ptr<WorkNCCL>(held.handles[0])
      : batch;
  auto copyError = held.launch();
  // Every stream the window launched on, so a later operation on one of
  // them can't become that queue's head and time out before it starts.
  for (auto stream : held.streams) {
    enqueueWork(batch, stream);
  }
  close.release();
  held.publish();
  if (copyError) {
    std::rethrow_exception(copyError);
  }
  return work;
}

void ProcessGroupNCCL::closeCoalescing() noexcept {
  coalescing_active_ = false;
  coalescing_explicit_ = false;
  if (nccl_api_) {
    callHolder(nccl_api_).release(&held_nccl_calls_);
  }
  held_nccl_calls_.clear();
  held_factors_.clear();
  auto heldCleanups = std::exchange(held_cleanups_, {});
  auto batch = std::exchange(coalescing_batch_, nullptr);
  // An aborted communicator already freed what these would destroy.
  if (getError() == ::c10d::ErrorType::SUCCESS) {
    try {
      for (const auto& cleanup : heldCleanups) {
        cleanup();
      }
      if (batch) {
        for (const auto& cleanup :
             std::exchange(batchOf(batch)->cleanups, {})) {
          cleanup();
        }
      }
    } catch (const std::exception& e) {
      TC_LOG(ERROR, this) << "Coalescing cleanup failed: " << e.what();
    }
  }
  if (!batch) {
    return;
  }
  if (batchOf(batch)->handles.empty()) {
    batch->state_->releaseEphemeralTimeout();
    return;
  }
  // Nothing of the window has reached NCCL, so no communicator is touched.
  try {
    batchOf(batch)->fail();
  } catch (const std::exception& e) {
    TC_LOG(ERROR, this) << "Failed to fail a cancelled batch: " << e.what();
  }
}

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
