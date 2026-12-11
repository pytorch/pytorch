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
#include <unordered_map>
#include <utility>

namespace c10d::nccl2 {

namespace {
// Holds the NCCL calls of the operations issued in a coalescing window. The
// window makes them in one group when it closes, and none if it is cancelled,
// so nothing of a window is in NCCL while its body runs. A process group
// shares this with the groups split from it, hence the communicator key.
class CoalescingNcclApi final : public DefaultNcclApi {
 public:
  // The communicator's calls go to `held` from now on.
  void hold(ncclComm_t comm, std::vector<NcclCall>* held) {
    std::lock_guard<std::mutex> lock(mutex_);
    windows_[comm] = held;
  }
  // The calls that went to `held` are made again.
  void release(const std::vector<NcclCall>* held) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::erase_if(windows_, [&](const auto& w) { return w.second == held; });
  }

  ncclResult_t send(
      const void* buff,
      size_t count,
      ncclDataType_t type,
      int peer,
      ncclComm_t comm,
      cudaStream_t stream) override {
    return issue(comm, [=, this] {
      return DefaultNcclApi::send(buff, count, type, peer, comm, stream);
    });
  }
  ncclResult_t recv(
      void* buff,
      size_t count,
      ncclDataType_t type,
      int peer,
      ncclComm_t comm,
      cudaStream_t stream) override {
    return issue(comm, [=, this] {
      return DefaultNcclApi::recv(buff, count, type, peer, comm, stream);
    });
  }
  ncclResult_t broadcast(
      const void* send,
      void* recv,
      size_t count,
      ncclDataType_t type,
      int root,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config) override {
    return issue(comm, [=, this] {
      return DefaultNcclApi::broadcast(
          send, recv, count, type, root, comm, stream, config);
    });
  }
  ncclResult_t bcast(
      void* buff,
      size_t count,
      ncclDataType_t type,
      int root,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config) override {
    return issue(comm, [=, this] {
      return DefaultNcclApi::bcast(
          buff, count, type, root, comm, stream, config);
    });
  }
  ncclResult_t allReduce(
      const void* send,
      void* recv,
      size_t count,
      ncclDataType_t type,
      ncclRedOp_t op,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config) override {
    return issue(comm, [=, this] {
      return DefaultNcclApi::allReduce(
          send, recv, count, type, op, comm, stream, config);
    });
  }
  ncclResult_t reduce(
      const void* send,
      void* recv,
      size_t count,
      ncclDataType_t type,
      ncclRedOp_t op,
      int root,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config) override {
    return issue(comm, [=, this] {
      return DefaultNcclApi::reduce(
          send, recv, count, type, op, root, comm, stream, config);
    });
  }
  ncclResult_t allGather(
      const void* send,
      void* recv,
      size_t count,
      ncclDataType_t type,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config) override {
    return issue(comm, [=, this] {
      return DefaultNcclApi::allGather(
          send, recv, count, type, comm, stream, config);
    });
  }
  ncclResult_t reduceScatter(
      const void* send,
      void* recv,
      size_t count,
      ncclDataType_t type,
      ncclRedOp_t op,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config) override {
    return issue(comm, [=, this] {
      return DefaultNcclApi::reduceScatter(
          send, recv, count, type, op, comm, stream, config);
    });
  }
  ncclResult_t allToAll(
      const void* send,
      void* recv,
      size_t count,
      ncclDataType_t type,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config) override {
    return issue(comm, [=, this] {
      return DefaultNcclApi::allToAll(
          send, recv, count, type, comm, stream, config);
    });
  }
  ncclResult_t gather(
      const void* send,
      void* recv,
      size_t count,
      ncclDataType_t type,
      int root,
      ncclComm_t comm,
      cudaStream_t stream,
      const MaterializedCollectiveConfig& config) override {
    return issue(comm, [=, this] {
      return DefaultNcclApi::gather(
          send, recv, count, type, root, comm, stream, config);
    });
  }
  // A reduce operation made for a held call is destroyed after that call.
  ncclResult_t redOpDestroy(ncclRedOp_t op, ncclComm_t comm) override {
    return issue(
        comm, [=, this] { return DefaultNcclApi::redOpDestroy(op, comm); });
  }
  ncclResult_t putSignal(
      const void* buff,
      size_t count,
      ncclDataType_t type,
      int peer,
      ncclWindow_t win,
      size_t offset,
      int sig,
      int ctx,
      unsigned int flags,
      ncclComm_t comm,
      cudaStream_t stream) override {
    return issue(comm, [=, this] {
      return DefaultNcclApi::putSignal(
          buff, count, type, peer, win, offset, sig, ctx, flags, comm, stream);
    });
  }
  ncclResult_t signal(
      int peer,
      int sig,
      int ctx,
      unsigned int flags,
      ncclComm_t comm,
      cudaStream_t stream) override {
    return issue(comm, [=, this] {
      return DefaultNcclApi::signal(peer, sig, ctx, flags, comm, stream);
    });
  }
  ncclResult_t waitSignal(
      int peer,
      int sig,
      int ctx,
      int count,
      ncclComm_t comm,
      cudaStream_t stream) override {
    return issue(comm, [=, this] {
      return DefaultNcclApi::waitSignal(peer, sig, ctx, count, comm, stream);
    });
  }

 private:
  template <typename Call>
  ncclResult_t issue(ncclComm_t comm, Call call) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (auto it = windows_.find(comm); it != windows_.end()) {
        it->second->emplace_back(std::move(call));
        return ncclSuccess;
      }
    }
    return call();
  }

  std::mutex mutex_;
  std::unordered_map<ncclComm_t, std::vector<NcclCall>*> windows_;
};

// Null for an injected NcclApi, whose calls are made as they are issued.
CoalescingNcclApi* callHolder(const std::shared_ptr<NcclApi>& api) {
  return dynamic_cast<CoalescingNcclApi*>(api.get());
}
} // namespace

// An operation issued in a coalescing window. Its NCCL calls are held until
// the window closes, so until then the work holds what the launch needs and
// has no completion to wait for.
class CoalescedOpWork final : public WorkNCCL {
 public:
  using WorkNCCL::WorkNCCL;

  bool isCompleted() override {
    return !queued_ && WorkNCCL::isCompleted();
  }
  bool wait(std::chrono::milliseconds timeout) override {
    // Wait on the work the window returns.
    return queued_ || WorkNCCL::wait(timeout);
  }
  void synchronize() override {
    if (!queued_) {
      WorkNCCL::synchronize();
    }
  }
  c10::intrusive_ptr<c10::ivalue::Future> getFuture() override {
    if (!queued_ || future_) {
      return WorkNCCL::getFuture();
    }
    // Completed by launch() or failed by fail(), so only once the window has
    // closed: a wait on it inside the window does not return.
    std::vector<c10::Device> devices;
    for (const auto& tensor : outputs_) {
      if (tensor.device().type() != c10::DeviceType::CPU) {
        devices.push_back(tensor.device());
        break;
      }
    }
    future_ = c10::make_intrusive<c10::ivalue::Future>(
        c10::ListType::create(c10::TensorType::get()), devices);
    return future_;
  }
  c10::intrusive_ptr<c10::ivalue::Future> getFutureResult() override {
    return queued_ ? state_->futureWorkResult : WorkNCCL::getFutureResult();
  }
  float getDuration() const override {
    TORCH_CHECK(
        !queued_, "getDuration only works after the work has completed");
    return WorkNCCL::getDuration();
  }

  // The window made the calls, so the kernels are queued. Returns the error
  // of a failed output copy, which does not keep the work from completing.
  std::exception_ptr launch() {
    calls.clear();
    state_->workStartTime = std::chrono::steady_clock::now();
    std::exception_ptr error;
    if (!copies_.empty()) {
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
        error = std::current_exception();
      }
    }
    WorkNCCL::recordEnd();
    queued_ = false;
    if (future_ && error) {
      future_->setError(error);
    } else if (future_) {
      // On the stream of the kernels and copies, as WorkNCCL::getFuture() does.
      c10::cuda::CUDAStreamGuard guard(state_->stream);
      future_->markCompleted(c10::IValue(outputs_));
    }
    return error;
  }

  // The window was cancelled: none of the calls was made.
  void fail() {
    calls.clear();
    const bool timed_out = state_->comm->getError() == ErrorType::TIMEOUT;
    state_->setTerminalStatus(
        timed_out ? WorkStatus::TIMEDOUT : WorkStatus::ERROR,
        "NCCL coalescing window closed without launching");
    queued_ = false;
    state_->releaseEphemeralTimeout();
    state_->publishResult();
    if (future_) {
      future_->setError(state_->exception());
    }
  }

  // The NCCL calls of the operation, in the order it issued them.
  std::vector<NcclCall> calls;

 protected:
  void recordStart(std::string_view coll_name, at::ArrayRef<at::Tensor> inputs)
      override {
    if (std::exchange(started_, true)) {
      // A later tensor of a *_coalesced call: the start event is recorded.
      recordFunctionStart(coll_name, inputs);
    } else {
      WorkNCCL::recordStart(coll_name, inputs);
    }
    // The launch reads the inputs after a synchronous operation has returned.
    std::lock_guard<std::mutex> lock(inputTensors_->mutex);
    inputTensors_->tensors.insert(
        inputTensors_->tensors.end(), inputs.begin(), inputs.end());
  }
  void recordEnd() override {
    // Only the profiler event ends here: launch() records the end event.
    if (recordFunction_ && recordFunction_->isActive()) {
      recordFunction_->end();
    }
  }
  void copyOutput(const at::Tensor& dst, const at::Tensor& src) override {
    copies_.emplace_back(dst, src);
  }

 private:
  std::atomic<bool> queued_{true};
  bool started_ = false;
  // (destination, source) pairs to copy once the collective is launched.
  std::vector<std::pair<at::Tensor, at::Tensor>> copies_;
};

std::shared_ptr<NcclApi> ProcessGroupNCCL::makeNcclApi() {
  return std::make_shared<CoalescingNcclApi>();
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::createCoalescedOpWork(
    cudaStream_t stream,
    std::chrono::milliseconds timeout,
    const std::vector<at::Tensor>& inputs) {
  // What an operation that failed while issuing had left.
  held_nccl_calls_.clear();
  if (auto* holder = callHolder(nccl_api_)) {
    holder->hold(nccl_comm_, &held_nccl_calls_);
  }
  if (coalesced_call_work_ && *coalesced_call_work_) {
    // A later tensor of a *_coalesced call. One work stands for all of them,
    // with one start event, one end event and one watchdog entry.
    auto& shelf = *(*coalesced_call_work_)->inputTensors_;
    std::lock_guard<std::mutex> lock(shelf.mutex);
    shelf.tensors.insert(shelf.tensors.end(), inputs.begin(), inputs.end());
    return *coalesced_call_work_;
  }
  auto work =
      c10::make_intrusive<CoalescedOpWork>(this, stream, timeout, inputs);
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
  std::ranges::move(
      std::exchange(held_nccl_calls_, {}),
      std::back_inserter(static_cast<CoalescedOpWork&>(*work).calls));
  // Once for a work that the tensors of a *_coalesced call share.
  if (group_pending_works_.empty() || group_pending_works_.back() != work) {
    group_pending_works_.push_back(work);
  }
  return true;
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::runCoalesced(
    c10::function_ref<c10::intrusive_ptr<::c10d::Work>()> issue) {
  coalesced_call_work_.emplace();
  auto leave = c10::make_scope_exit([&] { coalesced_call_work_.reset(); });
  if (coalescing_active_ || time_estimate_active_) {
    // The window, or the estimate, ends the group.
    return issue();
  }
  coalescing_active_ = true;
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

std::vector<c10::intrusive_ptr<WorkNCCL>> ProcessGroupNCCL::
    endCoalescedGroup() {
  // Leave the window on every path, failing the works that are still queued.
  auto close = c10::make_scope_exit([&] { closeCoalescing(); });
  // From here on calls are made, not held.
  coalescing_active_ = false;
  if (auto* holder = callHolder(nccl_api_)) {
    holder->release(&held_nccl_calls_);
  }
  if (group_pending_works_.empty()) {
    return {};
  }
  // After an abort or revoke the window must not launch.
  TORCH_CHECK_WITH(
      DistBackendError,
      getError() == ::c10d::ErrorType::SUCCESS,
      "NCCL coalescing window was not launched: the communicator failed");
  {
    c10::cuda::CUDAGuard guard(device_);
    auto timeout = options_c10d_->timeout;
    NCCL_CHECK(
        nccl_api_,
        nccl_comm_,
        nccl_api_->groupStart(),
        "NCCL GroupStart failed");
    try {
      for (const auto& work : group_pending_works_) {
        timeout = std::min(timeout, work->getTimeout());
        for (const auto& call : static_cast<CoalescedOpWork&>(*work).calls) {
          NCCL_CHECK_NONBLOCKING(
              nccl_api_,
              nccl_comm_,
              call(),
              "NCCL call failed in a coalescing window");
        }
      }
    } catch (...) {
      // NCCL launches nothing from a group in which it rejected a call.
      NCCL_CHECK_IGNORE(
          nccl_api_, nccl_api_->groupEnd(), "NCCL GroupEnd failed");
      throw;
    }
    waitForNcclOperation(
        nccl_api_->groupEnd(), timeout, "NCCL GroupEnd failed");
  }
  // The kernels are queued, so each work can now record its end event and
  // reach its watchdog. A failed copy is raised once every work has.
  std::exception_ptr copy_error;
  auto launched = std::exchange(group_pending_works_, {});
  for (const auto& work : launched) {
    auto error = static_cast<CoalescedOpWork&>(*work).launch();
    copy_error = copy_error ? copy_error : error;
    enqueueWork(work, work->state_->stream);
  }
  if (copy_error) {
    std::rethrow_exception(copy_error);
  }
  return launched;
}

void ProcessGroupNCCL::closeCoalescing() noexcept {
  coalescing_active_ = false;
  if (auto* holder = callHolder(nccl_api_)) {
    holder->release(&held_nccl_calls_);
  }
  held_nccl_calls_.clear();
  // Nothing of the window has reached NCCL, so no communicator is touched.
  for (const auto& work : std::exchange(group_pending_works_, {})) {
    try {
      static_cast<CoalescedOpWork&>(*work).fail();
    } catch (const std::exception& e) {
      TC_LOG(ERROR, this) << "Failed to fail a cancelled work: " << e.what();
    }
  }
}

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
