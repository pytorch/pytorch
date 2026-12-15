// Copyright (c) Meta Platforms, Inc. and affiliates.

#ifdef USE_C10D_NCCL

#include <torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp>

#include <ATen/core/ivalue.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/ScopeExit.h>
#include <c10/util/irange.h>
#include <torch/csrc/distributed/c10d/nccl2/Logging.hpp>

#include <algorithm>
#include <functional>
#include <iterator>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace c10d::nccl2 {

namespace {
// NCCL's group is thread-local, so the estimate guarding it is too: a second
// process group on this thread is simulating as well, and another thread
// isn't.
thread_local int estimating_depth = 0;

// One held NCCL call. Cleanup calls (destroying a PREMUL_SUM reduce op,
// which NCCL created immediately) still have to run when a window is
// discarded, or every cancelled window leaks the handle.
struct NcclCall {
  std::function<ncclResult_t()> call;
  bool cleanup = false;
};
// Overrides the DefaultNcclApi data call `name`, whose parameter list `params`
// names the communicator `comm`: a window on it holds the call, made with
// `args`.
#define HELD_NCCL_CALL(name, params, args)                               \
  ncclResult_t name params override {                                    \
    return issue(comm, [=, this] { return DefaultNcclApi::name args; }); \
  }
#define HELD_P2P_CALL(name, params, args)                                \
  ncclResult_t name params override {                                    \
    TORCH_CHECK(                                                         \
        estimating_depth == 0,                                           \
        "NCCL cannot estimate point-to-point operations");               \
    return issue(comm, [=, this] { return DefaultNcclApi::name args; }); \
  }

// Holds the NCCL calls of the operations issued in a coalescing window. The
// window makes them in one group when it closes, and none if it is cancelled,
// so none of its data calls reach NCCL while its body runs. A process group
// shares this with the groups split from it, hence the communicator key.
class CoalescingNcclApi final : public DefaultNcclApi {
 public:
  // The communicator's calls go to `held` from now on.
  void hold(ncclComm_t comm, std::vector<NcclCall>* held) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (windows_.try_emplace(comm, held).second) {
      ++open_;
    }
  }
  void release(const std::vector<NcclCall>* held) {
    std::lock_guard<std::mutex> lock(mutex_);
    open_ -= static_cast<int>(std::erase_if(
        windows_, [&](const auto& w) { return w.second == held; }));
  }
  // Teardown frees the communicator while a window may still be open, and
  // split children share this object: a new communicator reusing the address
  // must not have its calls held in the dead batch.
  void releaseComm(ncclComm_t comm) {
    std::lock_guard<std::mutex> lock(mutex_);
    open_ -= static_cast<int>(windows_.erase(comm));
  }

  // clang-format off
  HELD_P2P_CALL(send,
      (const void* buff, size_t count, ncclDataType_t type, int peer,
       ncclComm_t comm, cudaStream_t stream),
      (buff, count, type, peer, comm, stream))
  HELD_P2P_CALL(recv,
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
  // A reduce operation made for a held call is destroyed after that call,
  // and still destroyed if the window never launches.
  ncclResult_t redOpDestroy(ncclRedOp_t op, ncclComm_t comm) override {
    return issue(
        comm,
        [=, this] { return DefaultNcclApi::redOpDestroy(op, comm); },
        /*cleanup=*/true);
  }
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

 private:
  template <typename Call>
  ncclResult_t issue(ncclComm_t comm, Call call, bool cleanup = false) {
    // Every NCCL data call comes through here, window or not, and split
    // groups share this object: the common path must not take the lock.
    if (open_.load(std::memory_order_acquire) == 0) {
      return call();
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (auto it = windows_.find(comm); it != windows_.end()) {
        it->second->push_back({std::move(call), cleanup});
        return ncclSuccess;
      }
    }
    return call();
  }

  std::atomic<int> open_{0};
  std::mutex mutex_;
  std::unordered_map<ncclComm_t, std::vector<NcclCall>*> windows_;
};
#undef HELD_NCCL_CALL
#undef HELD_P2P_CALL

// Null for an injected NcclApi, which can't hold calls.
CoalescingNcclApi* callHolder(const std::shared_ptr<NcclApi>& api) {
  return dynamic_cast<CoalescingNcclApi*>(api.get());
}
} // namespace

// Everything one coalescing window holds. The batch owns the window's NCCL
// calls in issue order and replays them in a single native group when the
// window closes, so completion is a property of the batch rather than of
// each operation: one WorkNCCL per distinct stream (usually one) carries the
// events, the watchdog entry and the retained inputs, however many
// operations the window held. An operation keeps only what is genuinely its
// own, in CoalescedOpWork below.
struct BatchWork {
  // Completion for the operations issued on one stream. A window can mix
  // asynchronous, synchronous and side-stream operations, and no single end
  // event orders all of them.
  struct Stream {
    c10::intrusive_ptr<WorkNCCL> work;
    bool start_recorded = false;
    // An operation that failed while issuing leaves its stream uncommitted.
    bool committed = false;
  };

  std::vector<NcclCall> calls;
  // The operation being issued stages its calls and PREMUL_SUM factors here.
  // They join the batch only when the operation commits, so an operation that
  // throws partway launches nothing.
  std::vector<NcclCall> staged_calls;
  std::vector<at::Tensor> staged_factors;
  std::vector<Stream> streams;
  // The committed operations, in order. Cleared when the window closes: the
  // operations hold the batch, so keeping them would be a cycle.
  std::vector<c10::intrusive_ptr<WorkNCCL>> ops;
  std::atomic<bool> pending{true};
  bool holding = false;
  // The strictest operation bounds the group launch; the loosest bounds the
  // joined work of a multi-stream window.
  std::chrono::milliseconds min_timeout{0};
  std::chrono::milliseconds max_timeout{0};

  // Fails a batch that didn't launch. Defined once CoalescedOpWork is.
  void fail() noexcept;
};

// One operation of a batch: a view on the batch stream's completion, not a
// completion of its own. Outputs, future, sequence number, timeout and the
// profiler event are the operation's; the events and status are the batch's,
// because nothing of the operation reaches NCCL until the window closes and
// everything of it finishes with the group.
class CoalescedOpWork final : public WorkNCCL {
 public:
  CoalescedOpWork(
      std::shared_ptr<BatchWork> batch,
      size_t stream,
      std::chrono::milliseconds timeout,
      const std::vector<at::Tensor>& inputs)
      : WorkNCCL(batch->streams[stream].work),
        batch_(std::move(batch)),
        stream_(stream),
        timeout_(timeout),
        pending_(inputs) {}

  bool isCompleted() override {
    return !batch_->pending && WorkNCCL::isCompleted();
  }
  bool wait(std::chrono::milliseconds timeout) override {
    // Wait on the work the window returns.
    return batch_->pending || WorkNCCL::wait(timeout);
  }
  void synchronize() override {
    if (!batch_->pending) {
      WorkNCCL::synchronize();
    }
  }
  c10::intrusive_ptr<c10::ivalue::Future> getFutureResult() override {
    return batch_->pending ? state_->futureWorkResult
                           : WorkNCCL::getFutureResult();
  }
  float getDuration() const override {
    TORCH_CHECK(
        !batch_->pending,
        "getDuration only works after the work has completed");
    // The batch stream's end event, from this operation's start if it had one
    // of its own. Operations in a group don't finish separately.
    return getDurationFrom(timing_start_);
  }
  std::chrono::milliseconds getTimeout() const override {
    return timeout_;
  }

  // Copies the results the collective couldn't write directly, once the
  // group is queued on the stream. Returns a copy's error instead of raising
  // it, so the other copies, end events and watchdog entries still happen.
  std::exception_ptr runCopies() {
    if (copies_.empty()) {
      return nullptr;
    }
    try {
      c10::cuda::CUDAStreamGuard guard(state_->stream);
      for (auto& [dst, src] : std::exchange(copies_, {})) {
        // A staging source may be freed before this stream runs the copy.
        if (src.device() == state_->stream.device()) {
          c10::cuda::CUDACachingAllocator::recordStream(
              src.storage().data_ptr(), state_->stream);
        }
        dst.copy_(src, /*non_blocking=*/true);
      }
    } catch (...) {
      copy_error_ = std::current_exception();
    }
    return copy_error_;
  }

  // The batch is launched or discarded, so a future asked for inside the
  // window can settle now.
  void settleFuture() {
    if (!future_) {
      return;
    }
    if (copy_error_) {
      future_->setError(copy_error_);
    } else if (auto error = exception()) {
      future_->setError(error);
    } else {
      completeFuture();
    }
  }

  size_t streamIndex() const {
    return stream_;
  }
  std::vector<at::Tensor>& pending() {
    return pending_;
  }
  void takeCopiesFrom(CoalescedOpWork& other) {
    std::ranges::move(other.copies_, std::back_inserter(copies_));
    other.copies_.clear();
  }

 protected:
  void recordStart(std::string_view coll_name, at::ArrayRef<at::Tensor> inputs)
      override {
    // The shared shelf holds the whole window, so an operation with no inputs
    // of its own must not fall back to it for its profiler shapes.
    recordFunctionStart(
        coll_name,
        inputs.empty() ? at::ArrayRef<at::Tensor>(pending_) : inputs);
    auto& stream = batch_->streams[stream_];
    if (std::exchange(stream.start_recorded, true)) {
      timing_start_ = recordTimingStart();
    } else {
      recordStartEvent();
    }
    // The launch reads these after a synchronous operation has returned. The
    // common async case already retained them in createWork().
    for (const auto& input : inputs) {
      if (std::none_of(pending_.begin(), pending_.end(), [&](const auto& t) {
            return t.is_same(input);
          })) {
        pending_.push_back(input);
      }
    }
  }
  void recordEnd() override {
    // Only the profiler event ends here. The batch records the end event.
    if (recordFunction_ && recordFunction_->isActive()) {
      recordFunction_->end();
    }
  }
  void copyOutput(const at::Tensor& dst, const at::Tensor& src) override {
    copies_.emplace_back(dst, src);
  }
  void completeFuture() override {
    // Left to the batch: a wait on the future inside the window doesn't return.
    if (batch_->pending) {
      return;
    }
    if (auto error = copy_error_ ? copy_error_ : exception()) {
      future_->setError(error);
      return;
    }
    if (future_->devices().empty()) {
      // synchronize() would clear the shelf this operation shares with the
      // whole window, while its kernels may not have run yet.
      orderCurrentStreamAfterEnd();
      future_->markCompleted(c10::IValue(outputs_));
      return;
    }
    WorkNCCL::completeFuture();
  }

 private:
  std::shared_ptr<BatchWork> batch_;
  size_t stream_;
  std::chrono::milliseconds timeout_;
  // Inputs retained until the operation commits, then the batch stream's.
  std::vector<at::Tensor> pending_;
  std::vector<std::pair<at::Tensor, at::Tensor>> copies_;
  std::exception_ptr copy_error_;
  std::shared_ptr<Events> timing_start_;
};

namespace {
CoalescedOpWork& asOp(const c10::intrusive_ptr<WorkNCCL>& work) {
  return static_cast<CoalescedOpWork&>(*work);
}

// Destroys what NCCL created for calls that won't replay.
void runCleanups(const std::vector<NcclCall>& calls) {
  for (const auto& call : calls) {
    if (call.cleanup) {
      call.call();
    }
  }
}
} // namespace

std::shared_ptr<NcclApi> ProcessGroupNCCL::makeNcclApi() {
  return std::make_shared<CoalescingNcclApi>();
}

void ProcessGroupNCCL::beginCoalescingBatch() {
  coalescing_batch_ = std::make_shared<BatchWork>();
}

void ProcessGroupNCCL::releaseCoalescingHolder() {
  if (auto* holder = callHolder(nccl_api_)) {
    holder->releaseComm(nccl_comm_);
  }
}

void ProcessGroupNCCL::setEstimating(bool estimating) {
  estimating_depth += estimating ? 1 : -1;
}

bool ProcessGroupNCCL::hasCallHolder() {
  return callHolder(nccl_api_) != nullptr;
}

bool ProcessGroupNCCL::coalescingHasOps() {
  return coalescing_batch_ && !coalescing_batch_->ops.empty();
}

void ProcessGroupNCCL::holdPreMulFactor(at::Tensor factor) {
  coalescing_batch_->staged_factors.push_back(std::move(factor));
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::createCoalescedOpWork(
    cudaStream_t stream,
    std::chrono::milliseconds timeout,
    const std::vector<at::Tensor>& inputs) {
  auto& batch = *coalescing_batch_;
  // What an operation that failed while issuing had left, apart from cleanup
  // for anything NCCL already created for it.
  runCleanups(batch.staged_calls);
  batch.staged_calls.clear();
  batch.staged_factors.clear();
  if (!batch.holding) {
    auto* holder = callHolder(nccl_api_);
    TORCH_CHECK(
        holder,
        "nccl2 coalescing needs the default NcclApi: an injected one can't "
        "hold calls, so a window couldn't group or cancel them");
    holder->hold(nccl_comm_, &batch.staged_calls);
    batch.holding = true;
  }
  for (const auto i : c10::irange(batch.streams.size())) {
    if (batch.streams[i].work->state_->stream.stream() == stream) {
      return c10::make_intrusive<CoalescedOpWork>(
          coalescing_batch_, i, timeout, inputs);
    }
  }
  batch.streams.push_back(
      {c10::make_intrusive<WorkNCCL>(
           this, stream, timeout, std::vector<at::Tensor>{}),
       false,
       false});
  return c10::make_intrusive<CoalescedOpWork>(
      coalescing_batch_, batch.streams.size() - 1, timeout, inputs);
}

bool ProcessGroupNCCL::queueCoalescedOpWork(
    const c10::intrusive_ptr<WorkNCCL>& work) {
  if (!coalescing_batch_) {
    return false;
  }
  // A plain work can reach here if a future callback opened a window.
  auto* op_ptr = dynamic_cast<CoalescedOpWork*>(work.get());
  if (!op_ptr) {
    return false;
  }
  auto& batch = *coalescing_batch_;
  auto& op = *op_ptr;
  std::ranges::move(batch.staged_calls, std::back_inserter(batch.calls));
  batch.staged_calls.clear();

  auto& stream = batch.streams[op.streamIndex()];
  {
    std::lock_guard<std::mutex> lock(work->inputTensors_->mutex);
    auto& tensors = work->inputTensors_->tensors;
    std::ranges::move(op.pending(), std::back_inserter(tensors));
    std::ranges::move(batch.staged_factors, std::back_inserter(tensors));
  }
  op.pending().clear();
  batch.staged_factors.clear();

  // The stream's watchdog deadline is its strictest operation's, since they
  // launch and finish together.
  auto& state = *stream.work->state_;
  state.timeout = stream.committed ? std::min(state.timeout, op.getTimeout())
                                   : op.getTimeout();
  stream.committed = true;
  stream.work->setSequenceNumber(op.getSequencenumber());
  batch.min_timeout = batch.ops.empty()
      ? op.getTimeout()
      : std::min(batch.min_timeout, op.getTimeout());
  batch.max_timeout = std::max(batch.max_timeout, op.getTimeout());
  batch.ops.push_back(work);
  return true;
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::coalesceWorks(
    std::vector<c10::intrusive_ptr<WorkNCCL>> works,
    std::vector<at::Tensor> outputs) {
  TORCH_INTERNAL_ASSERT(!works.empty() && coalescing_batch_);
  // A *_coalesced call is one operation of the batch, not one per tensor: the
  // first tensor's op takes the copies and stands for the call. The calls and
  // inputs are already the batch's.
  auto work = works.front();
  for (const auto& other : std::span(works).subspan(1)) {
    asOp(work).takeCopiesFrom(asOp(other));
  }
  // By identity in one pass: a result callback can commit its own operation
  // in the middle of this call's per-tensor loop, so they aren't always the
  // batch's tail.
  std::unordered_set<const WorkNCCL*> folded;
  for (const auto& other : std::span(works).subspan(1)) {
    folded.insert(other.get());
  }
  std::erase_if(coalescing_batch_->ops, [&](const auto& op) {
    return folded.contains(op.get());
  });
  work->setOutputs(std::move(outputs));
  return work;
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::runCoalesced(
    c10::function_ref<c10::intrusive_ptr<::c10d::Work>()> issue) {
  TORCH_INTERNAL_ASSERT(!coalescing_batch_);
  beginCoalescingBatch();
  // As without a group, operations issued before a failure are launched.
  auto launch_issued = c10::make_scope_exit([&] {
    try {
      endCoalescedGroup();
    } catch (const std::exception& e) {
      TC_LOG(ERROR, this) << "Failed to end NCCL group: " << e.what();
    }
  });
  auto work = issue();
  launch_issued.release();
  endCoalescedGroup();
  return work;
}

// The batch didn't launch cleanly: it was cancelled, NCCL rejected the group
// whole, or a timed-out groupEnd left the kernel's fate unknown.
void BatchWork::fail() noexcept {
  auto& batch = *this;
  if (batch.ops.empty()) {
    return;
  }
  for (auto& stream : batch.streams) {
    if (!stream.committed) {
      continue;
    }
    auto& state = *stream.work->state_;
    // As after a reconfigure, a wait must not take the communicator for failed.
    state.cancelledByReconfigure = true;
    const bool timed_out = state.comm->getError() == ErrorType::TIMEOUT;
    state.setTerminalStatus(
        timed_out ? WorkNCCL::WorkStatus::TIMEDOUT
                  : WorkNCCL::WorkStatus::ERROR,
        "NCCL coalescing window closed without launching");
    state.releaseEphemeralTimeout();
  }
  batch.pending = false;
  // Results last: their callbacks run inline and may issue collectives.
  for (auto& stream : batch.streams) {
    if (stream.committed) {
      stream.work->state_->publishResult();
    }
  }
  for (const auto& op : batch.ops) {
    asOp(op).settleFuture();
  }
}

void ProcessGroupNCCL::closeCoalescing() noexcept {
  auto batch = std::exchange(coalescing_batch_, nullptr);
  if (!batch) {
    return;
  }
  if (auto* holder = callHolder(nccl_api_)) {
    holder->release(&batch->staged_calls);
  }
  if (nccl_comm_ && getError() == ::c10d::ErrorType::SUCCESS) {
    runCleanups(batch->calls);
    runCleanups(batch->staged_calls);
  }
  batch->fail();
  batch->ops.clear();
}

// A window whose operations ran on several streams has no single end event,
// so this work waits for each stream's. It runs on internal_stream_ if any
// stream is off the current one, so closing the window doesn't make the
// current stream wait.
c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::joinBatchStreams(
    BatchWork& batch,
    const std::vector<c10::intrusive_ptr<WorkNCCL>>& streams) {
  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t current = at::cuda::getCurrentCUDAStream(device_.index());
  bool off_current =
      std::any_of(streams.begin(), streams.end(), [&](const auto& w) {
        return internal_stream_ && w->state_->stream.stream() != current;
      });
  cudaStream_t stream = getOperationStream(off_current);
  auto work = c10::make_intrusive<WorkNCCL>(
      this, stream, batch.max_timeout, std::vector<at::Tensor>{});
  work->setSequenceNumber(batch.ops.back()->getSequencenumber());
  work->setDurationStart(*batch.ops.front());
  // Under graph capture nothing else may hold the inputs once the caller
  // drops the operations' works.
  work->retainInputs(streams);
  // A synchronous barrier's wait host-blocks, and in a window only this wait
  // has anything to block on.
  work->setHostBlocking(
      std::any_of(streams.begin(), streams.end(), [](const auto& w) {
        return w->state_->hostBlocking;
      }));
  work->recordStart("coalesced");
  work->waitFor(streams);
  work->recordEnd();
  enqueueWork(work, stream);
  return work;
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::endCoalescedGroup() {
  auto batch = std::exchange(coalescing_batch_, nullptr);
  // From here on calls are made, not held.
  if (auto* holder = callHolder(nccl_api_)) {
    holder->release(&batch->staged_calls);
  }
  if (nccl_comm_ && getError() == ::c10d::ErrorType::SUCCESS) {
    runCleanups(batch->staged_calls);
  }
  batch->staged_calls.clear();
  if (batch->ops.empty()) {
    return nullptr;
  }
  auto clear_ops = c10::make_scope_exit([&] { batch->ops.clear(); });
  std::exception_ptr launch_error;
  try {
    // After an abort or revoke the window must not launch.
    TORCH_CHECK_WITH(
        DistBackendError,
        getError() == ::c10d::ErrorType::SUCCESS,
        "NCCL coalescing window was not launched: the communicator failed");
    c10::cuda::CUDAGuard guard(device_);
    // Nested inside a time estimate's group, this adds the window's calls to
    // the simulation instead of launching them.
    NCCL_CHECK(
        nccl_api_,
        nccl_comm_,
        nccl_api_->groupStart(),
        "NCCL GroupStart failed");
    try {
      for (const auto& call : batch->calls) {
        NCCL_CHECK_NONBLOCKING(
            nccl_api_,
            nccl_comm_,
            call.call(),
            "NCCL call failed in a coalescing window");
      }
    } catch (...) {
      // groupEnd rejects a group holding an invalid call whole, earlier
      // valid calls included; I checked that with a bad broadcast root,
      // where the preceding all-reduce didn't run.
      NCCL_CHECK_IGNORE(
          nccl_api_, nccl_api_->groupEnd(), "NCCL GroupEnd failed");
      throw;
    }
    try {
      waitForNcclOperation(
          nccl_api_->groupEnd(), batch->min_timeout, "NCCL GroupEnd failed");
    } catch (...) {
      // A nonblocking groupEnd that timed out may still enqueue its kernel,
      // so the streams go to the watchdog below instead of being dropped.
      launch_error = std::current_exception();
    }
  } catch (...) {
    batch->fail();
    throw;
  }
  batch->calls.clear();

  // The kernels are queued, so copies can follow them on their streams and
  // each stream can record the one end event its operations share.
  std::exception_ptr copy_error;
  if (!launch_error) {
    for (const auto& op : batch->ops) {
      auto error = asOp(op).runCopies();
      copy_error = copy_error ? copy_error : error;
    }
  }
  std::vector<c10::intrusive_ptr<WorkNCCL>> streams;
  for (auto& stream : batch->streams) {
    if (!stream.committed) {
      continue;
    }
    stream.work->state_->workStartTime = std::chrono::steady_clock::now();
    stream.work->recordEnd();
    streams.push_back(stream.work);
  }
  if (launch_error) {
    // Terminal before the watchdog sees them: the end events may already be
    // complete precisely because the kernel hasn't been enqueued, and a tick
    // in between would publish success. An ERROR entry stays in the queue,
    // so the watchdog still holds the inputs.
    batch->fail();
    for (const auto& stream : streams) {
      enqueueWork(stream, stream->state_->stream);
    }
    std::rethrow_exception(launch_error);
  }
  for (const auto& stream : streams) {
    enqueueWork(stream, stream->state_->stream);
  }
  auto work = batch->ops.size() == 1 ? batch->ops.front()
      : streams.size() == 1          ? streams.front()
                                     : joinBatchStreams(*batch, streams);
  // After the join copied the shelves, so a result callback that waits on an
  // operation can't clear one first.
  batch->pending = false;
  // Futures last. Their callbacks run inline and may issue collectives or
  // open a window, neither of which should reach the queue before this batch.
  for (const auto& op : batch->ops) {
    asOp(op).settleFuture();
  }
  if (copy_error) {
    std::rethrow_exception(copy_error);
  }
  return work;
}

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
