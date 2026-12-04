// Copyright (c) Meta Platforms, Inc. and affiliates.

#ifdef USE_C10D_NCCL

#include <c10/cuda/CUDACachingAllocator.h>

#include <torch/csrc/distributed/c10d/nccl2/WorkNCCL.hpp>

#include <ATen/core/ivalue.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/StringUtil.h>

#include <iterator>
#include <thread>

#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/nccl2/Logging.hpp>
#include <torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp>
#include <torch/csrc/distributed/c10d/nccl2/TracingGuard.hpp>

namespace c10d::nccl2 {

NCCLEventPool::NCCLEventPool(
    bool cacheEnabled,
    bool timingEnabled,
    size_t maxSize)
    : event_cache_enabled_(cacheEnabled),
      max_event_pool_size_(maxSize),
      timing_enabled_(timingEnabled) {}

std::unique_ptr<at::cuda::CUDAEvent> NCCLEventPool::getEvent(
    bool timingEnabled) {
  std::lock_guard<std::mutex> lock(event_pool_mutex_);
  if (event_cache_enabled_ && timingEnabled == timing_enabled_.load() &&
      !event_pool_.empty()) {
    auto event = std::move(event_pool_.front());
    event_pool_.pop();
    return event;
  }
  return std::make_unique<at::cuda::CUDAEvent>(
      timingEnabled ? cudaEventDefault : cudaEventDisableTiming);
}

void NCCLEventPool::returnEvent(
    std::unique_ptr<at::cuda::CUDAEvent> event,
    bool timingEnabled) {
  std::lock_guard<std::mutex> lock(event_pool_mutex_);
  if (event_cache_enabled_ && timingEnabled == timing_enabled_.load() &&
      event_pool_.size() < max_event_pool_size_) {
    event_pool_.push(std::move(event));
  }
}

void NCCLEventPool::clear() {
  std::lock_guard<std::mutex> lock(event_pool_mutex_);
  std::queue<std::unique_ptr<at::cuda::CUDAEvent>>().swap(event_pool_);
}

void NCCLEventPool::enableTiming() {
  std::lock_guard<std::mutex> lock(event_pool_mutex_);
  if (timing_enabled_.exchange(true)) {
    return;
  }
  std::queue<std::unique_ptr<at::cuda::CUDAEvent>>().swap(event_pool_);
}

bool NCCLEventPool::timingEnabled() const {
  return timing_enabled_.load();
}

struct WorkNCCL::Events {
  Events(const std::shared_ptr<NCCLEventPool>& eventPool, bool timing_enabled)
      : eventPool(eventPool),
        timingEnabled(timing_enabled),
        start(eventPool->getEvent(timing_enabled)),
        end(eventPool->getEvent(timing_enabled)) {}

  Events(const Events&) = delete;
  Events(Events&&) = delete;
  Events& operator=(const Events&) = delete;
  Events& operator=(Events&&) = delete;

  ~Events() {
    if (auto pool = eventPool.lock()) {
      pool->returnEvent(std::move(start), timingEnabled);
      pool->returnEvent(std::move(end), timingEnabled);
    }
  }

  std::weak_ptr<NCCLEventPool> eventPool;
  bool timingEnabled;
  std::unique_ptr<at::cuda::CUDAEvent> start;
  std::unique_ptr<at::cuda::CUDAEvent> end;
};

WorkNCCL::InputTensorShelf::InputTensorShelf(std::vector<at::Tensor> tensors)
    : tensors(std::move(tensors)) {}

void WorkNCCL::InputTensorShelf::append(InputTensorShelf& other) {
  std::scoped_lock lock(mutex, other.mutex);
  tensors.insert(
      tensors.end(),
      std::make_move_iterator(other.tensors.begin()),
      std::make_move_iterator(other.tensors.end()));
  other.tensors.clear();
}

void WorkNCCL::InputTensorShelf::appendCopy(InputTensorShelf& other) {
  std::scoped_lock lock(mutex, other.mutex);
  tensors.insert(tensors.end(), other.tensors.begin(), other.tensors.end());
}

void WorkNCCL::InputTensorShelf::clear() {
  std::lock_guard<std::mutex> lock(mutex);
  tensors.clear();
}

WorkNCCL::State::State(
    ProcessGroupNCCL* comm,
    cudaStream_t stream,
    std::chrono::milliseconds timeout)
    : comm(comm),
      reconfigureUuid(comm->reconfigure_uuid_),
      blockingWait(comm->blocking_wait_),
      stream(
          at::cuda::getStreamFromExternal(stream, comm->getDevice().index())),
      workStartTime(std::chrono::steady_clock::now()),
      timeout(timeout),
      timingEnabled(comm->collectivesTimingEnabled()),
      events(std::make_shared<Events>(comm->getEventPool(), timingEnabled)),
      durationStartEvents(events),
      futureWorkResult(
          c10::make_intrusive<c10::ivalue::Future>(c10::AnyEnumType::get())) {}

WorkNCCL::WorkNCCL(
    ProcessGroupNCCL* comm,
    cudaStream_t stream,
    std::chrono::milliseconds timeout_ms,
    at::ArrayRef<at::Tensor> inputTensors)
    : state_(std::make_shared<State>(comm, stream, timeout_ms)),
      inputTensors_(std::make_shared<InputTensorShelf>(inputTensors.vec())) {}

WorkNCCL::~WorkNCCL() = default;

void WorkNCCL::recordFunctionStart(
    std::string_view coll_name,
    at::ArrayRef<at::Tensor> inputs) {
  recordFunction_.emplace(at::RecordScope::USER_SCOPE);
  if (!recordFunction_->isActive()) {
    return;
  }
  // Matches the legacy ProcessGroupNCCL / c10d::Work events: "nccl:<op>"
  // names, async flag and input shapes. The event spans enqueue only.
  recordFunction_->_setAsync();
  const std::string name = c10::str("nccl:", coll_name);

  std::vector<c10::IValue> ivalues;
  if (!inputs.empty()) {
    ivalues.assign(inputs.begin(), inputs.end());
  } else {
    std::lock_guard<std::mutex> lock(inputTensors_->mutex);
    ivalues.assign(
        inputTensors_->tensors.begin(), inputTensors_->tensors.end());
  }
  recordFunction_->before(
      name, c10::ArrayRef<const c10::IValue>(ivalues.data(), ivalues.size()));
}

void WorkNCCL::recordStart(
    std::string_view coll_name,
    at::ArrayRef<at::Tensor> inputs) {
  recordFunctionStart(coll_name, inputs);
  state_->events->start->record(state_->stream);
}

void WorkNCCL::runOutputCopies() {
  if (outputCopies_.empty()) {
    return;
  }
  at::cuda::CUDAStreamGuard guard(state_->stream);
  const auto retain = [&](const at::Tensor& tensor) {
    if (tensor.device() == state_->stream.device()) {
      c10::cuda::CUDACachingAllocator::recordStream(
          tensor.storage().data_ptr(), state_->stream);
    }
  };
  // A later copy can throw after the grouped NCCL kernels have launched.
  for (const auto& [dst, src] : outputCopies_) {
    retain(src);
    retain(dst);
  }
  try {
    for (auto& [dst, src] : outputCopies_) {
      dst.copy_(src, /*non_blocking=*/true);
    }
  } catch (const std::exception& e) {
    failOutputCopy(e.what());
    throw;
  }
  outputCopies_.clear();
}

void WorkNCCL::recordTensorStreams() {
  // A failed handle can be dropped before the communication stream retires.
  const auto retain = [&](const at::Tensor& t) {
    if (t.device() == state_->stream.device()) {
      c10::cuda::CUDACachingAllocator::recordStream(
          t.storage().data_ptr(), state_->stream);
    }
  };
  {
    std::lock_guard lock(inputTensors_->mutex);
    for (const auto& t : inputTensors_->tensors) {
      retain(t);
    }
  }
  for (const auto& t : outputs_) {
    retain(t);
  }
  for (const auto& [dst, src] : outputCopies_) {
    retain(dst);
    retain(src);
  }
}

void WorkNCCL::failOutputCopy(const std::string& error) {
  recordTensorStreams();
  outputCopyFailed_ = true;
  state_->setTerminalStatus(WorkStatus::ERROR, error);
  if (copyErrorParent_) {
    copyErrorParent_->failOutputCopy(error);
  }
}

void WorkNCCL::finishProfiling() {
  if (recordFunction_ && recordFunction_->isActive()) {
    recordFunction_->end();
  }
}

void WorkNCCL::recordEnd() {
  state_->events->end->record(state_->stream);
  state_->endEventRecorded.store(true, std::memory_order_release);
}

bool WorkNCCL::State::setTerminalStatus(
    WorkStatus terminal_status,
    const std::optional<std::string>& message) {
  TORCH_INTERNAL_ASSERT(
      terminal_status == WorkStatus::COMPLETED ||
      terminal_status == WorkStatus::TIMEDOUT ||
      terminal_status == WorkStatus::ERROR);

  std::lock_guard<std::mutex> lock(terminalStatusMutex);
  WorkStatus current = status();
  if (current == WorkStatus::COMPLETED || current == WorkStatus::TIMEDOUT ||
      current == WorkStatus::ERROR) {
    return false;
  }

  if (terminal_status == WorkStatus::TIMEDOUT) {
    workException = std::make_exception_ptr(C10_BUILD_ERROR(
        DistBackendError,
        "Watchdog caught collective operation timeout: NCCL operation "
        "timed out"));
  } else if (terminal_status == WorkStatus::ERROR) {
    workException = std::make_exception_ptr(C10_BUILD_ERROR(
        DistBackendError, message.value_or("NCCL operation failed")));
  }
  workStatus.store(terminal_status, std::memory_order_release);
  return true;
}

void WorkNCCL::State::releaseEphemeralTimeout() {
  if (ownedEphemeralTimeout.count() > 0 &&
      !ephemeralTimeoutReleased.exchange(true)) {
    comm->releaseEphemeralTimeout(ownedEphemeralTimeout);
  }
}

void WorkNCCL::State::publishResult() {
  // Exactly once, by whichever of the watchdog and a caller of the Work's own
  // status methods gets here first. The future's callbacks run inline and may
  // take locks of their own, including the GIL, so callers hold no lock --
  // except reconfigure, which holds reconfigure_mutex_ and revoke_mutex_.
  if (resultPublished.exchange(true, std::memory_order_acq_rel)) {
    return;
  }
  WorkResult result = WorkResult::SUCCESS;
  switch (status()) {
    case WorkStatus::COMPLETED:
      break;
    case WorkStatus::TIMEDOUT:
      result = WorkResult::TIMEOUT;
      break;
    case WorkStatus::ERROR:
      result = WorkResult::COMM_ERROR;
      break;
    default:
      TORCH_INTERNAL_ASSERT(false, "publishResult on a work still in flight");
  }
  futureWorkResult->markCompleted(c10::IValue(static_cast<uint8_t>(result)));
}

WorkNCCL::WorkStatus WorkNCCL::status() const {
  return state_->status();
}

std::exception_ptr WorkNCCL::exception() const {
  return state_->exception();
}

WorkNCCL::WorkStatus WorkNCCL::State::status() const {
  return workStatus.load(std::memory_order_acquire);
}

std::exception_ptr WorkNCCL::State::exception() const {
  std::lock_guard<std::mutex> lock(terminalStatusMutex);
  return workException;
}

std::chrono::milliseconds WorkNCCL::getTimeout() const {
  return state_->timeout;
}

void WorkNCCL::setDurationStart(const WorkNCCL& first) {
  std::scoped_lock lock(state_->durationMutex, first.state_->durationMutex);
  state_->durationStartEvents = first.state_->durationStartEvents;
}

void WorkNCCL::setChildren(std::vector<c10::intrusive_ptr<WorkNCCL>> children) {
  coalescedSize_ = children.size() + 1;
  if (!children.empty()) {
    setDurationStart(*children.front());
  }
  for (const auto& child : children) {
    inputTensors_->append(*child->inputTensors_);
    if (!child->outputCopies_.empty()) {
      child->copyErrorParent_ =
          c10::intrusive_ptr<WorkNCCL>::unsafe_reclaim_from_nonowning(this);
    }
  }
}

void WorkNCCL::retainInputs(
    const std::vector<c10::intrusive_ptr<WorkNCCL>>& works) {
  for (const auto& work : works) {
    inputTensors_->appendCopy(*work->inputTensors_);
  }
}

void WorkNCCL::waitFor(const std::vector<c10::intrusive_ptr<WorkNCCL>>& works) {
  for (const auto& work : works) {
    if (work->state_->stream == state_->stream) {
      continue;
    }
    work->state_->events->end->block(state_->stream);
  }
}

void WorkNCCL::setSequenceNumber(uint64_t seq) {
  state_->seq = seq;
}

void WorkNCCL::setOwnedEphemeralTimeout(std::chrono::milliseconds timeout) {
  state_->ownedEphemeralTimeout = timeout;
}

void WorkNCCL::setHostBlocking(bool host_blocking) {
  state_->hostBlocking = host_blocking;
}

WorkNCCL::WorkStatus WorkNCCL::checkStatus(
    std::optional<std::chrono::milliseconds> timeout) {
  WorkStatus current = state_->checkStatus(timeout);
  if (current == WorkStatus::COMPLETED || current == WorkStatus::ERROR ||
      current == WorkStatus::TIMEDOUT) {
    state_->publishResult();
  }
  return current;
}

WorkNCCL::WorkStatus WorkNCCL::State::checkStatus(
    std::optional<std::chrono::milliseconds> timeout) {
  WorkStatus current = status();
  if (current == WorkStatus::COMPLETED || current == WorkStatus::ERROR ||
      current == WorkStatus::TIMEDOUT) {
    return current;
  }

  auto comm_error = comm->getError();
  if (comm_error == ErrorType::TIMEOUT) {
    setTerminalStatus(WorkStatus::TIMEDOUT);
    return status();
  }
  if (comm_error != ErrorType::SUCCESS) {
    setTerminalStatus(WorkStatus::ERROR);
    return status();
  }

  if (!endEventRecorded.load(std::memory_order_acquire)) {
    return current;
  }

  if (current == WorkStatus::NOT_STARTED) {
    try {
      if (events->start->query()) {
        WorkStatus expected = WorkStatus::NOT_STARTED;
        workStatus.compare_exchange_strong(
            expected, WorkStatus::INPROGRESS, std::memory_order_relaxed);
      }
    } catch (const std::exception& e) {
      TC_LOG(ERROR, comm) << "CUDA error during start event query: "
                          << e.what();
      setTerminalStatus(WorkStatus::ERROR);
    }
  }
  if (status() == WorkStatus::ERROR) {
    return status();
  }

  if (status() == WorkStatus::INPROGRESS) {
    try {
      if (events->end->query()) {
        if (setTerminalStatus(WorkStatus::COMPLETED)) {
          releaseEphemeralTimeout();
        }
        return status();
      }
    } catch (const std::exception& e) {
      TC_LOG(ERROR, comm) << "CUDA error during end event query: " << e.what();
      setTerminalStatus(WorkStatus::ERROR);
      return status();
    }
  }

  auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - workStartTime);
  auto work_timeout = timeout.value_or(this->timeout);
  if (elapsed >= work_timeout) {
    TC_LOG(ERROR, comm) << "Operation timed out after " << elapsed.count()
                        << " ms";
    setTerminalStatus(WorkStatus::TIMEDOUT);
  }
  return status();
}

bool WorkNCCL::isCompleted() {
  WorkStatus current = checkStatus();
  return current == WorkStatus::COMPLETED || current == WorkStatus::ERROR ||
      current == WorkStatus::TIMEDOUT;
}

bool WorkNCCL::isPendingCoalesced() {
  return acceptedInGroup_ && !state_->endEventRecorded.load() && isSuccess() &&
      state_->comm->getError() == ErrorType::SUCCESS;
}

bool WorkNCCL::isSuccess() const {
  WorkStatus s = status();
  return s != WorkStatus::ERROR && s != WorkStatus::TIMEDOUT;
}

void WorkNCCL::synchronizeInternal() {
  WorkStatus local_state = status();
  if (local_state == WorkStatus::COMPLETED) {
    inputTensors_->clear();
    return;
  }
  if (local_state == WorkStatus::ERROR || local_state == WorkStatus::TIMEDOUT) {
    return;
  }

  TORCH_CHECK(
      state_->endEventRecorded.load(std::memory_order_acquire),
      "End the NCCL coalescing window before synchronizing this work");

  TracingGuard tracingGuard(
      std::string(state_->comm->getCommName()),
      state_->comm->getSize(),
      "wait",
      state_->comm->getRank(),
      state_->seq);

  // Make the current stream wait for the end event recorded on the work's
  // stream, ordering subsequent current-stream ops after this collective.
  auto current_stream =
      at::cuda::getCurrentCUDAStream(state_->comm->getDevice().index());
  state_->events->end->block(current_stream);

  // For a synchronous barrier, mirror stock ProcessGroupNCCL by host-blocking
  // the CPU thread until prior current-stream work has completed, not just
  // stream-ordering it. Callers rely on this to flush async device work before
  // proceeding (e.g. the flashinfer trtllm one-shot Lamport all_reduce clears
  // its IPC buffers on the stream, then issues a synchronous barrier before the
  // first all_reduce; a stream-order-only barrier lets the all_reduce race the
  // clear and both ranks spin forever). Skip while the stream is capturing a
  // CUDA graph: cudaStreamSynchronize is illegal during capture and the
  // captured work is replayed on-device where a host sync is meaningless.
  // current_stream may be the null stream, which the CUDA runtime resolves
  // against the current device; guard so we sync the comm's device.
  c10::cuda::CUDAGuard device_guard(state_->comm->getDevice());
  if (state_->hostBlocking && !state_->blockingWait &&
      !c10::cuda::isStreamCapturingMayInitCtx(current_stream)) {
    C10_CUDA_CHECK(cudaStreamSynchronize(current_stream));
  }

  // Release tensor references. The CUDA caching allocator manages stream
  // semantics and will not reclaim memory until the stream operations complete.
  inputTensors_->clear();
}

bool WorkNCCL::wait(std::chrono::milliseconds timeout) {
  // Synchronous Python collectives wait here inside device coalescing windows.
  // The window's work owns their synchronization after the group is issued.
  if (!state_->endEventRecorded.load(std::memory_order_acquire)) {
    const auto current = checkStatus();
    if (current == WorkStatus::ERROR || current == WorkStatus::TIMEDOUT) {
      std::rethrow_exception(exception());
    }
    TORCH_CHECK(
        deferSyncWait_ && timeout == kNoTimeout,
        "End the NCCL coalescing window before waiting on this work");
    return true;
  }
  synchronize();

  auto current_stream =
      at::cuda::getCurrentCUDAStream(state_->comm->getDevice().index());
  if (timeout == kNoTimeout &&
      c10::cuda::isStreamCapturingMayInitCtx(current_stream)) {
    WorkStatus current = status();
    if (current == WorkStatus::TIMEDOUT || current == WorkStatus::ERROR) {
      std::rethrow_exception(exception());
    }
    return true;
  }

  const auto wait_timeout =
      timeout == kNoTimeout ? std::nullopt : std::make_optional(timeout);
  if (state_->blockingWait || wait_timeout.has_value()) {
    while (true) {
      WorkStatus current = checkStatus(wait_timeout);
      if (current == WorkStatus::COMPLETED || current == WorkStatus::TIMEDOUT ||
          current == WorkStatus::ERROR) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  WorkStatus current = checkStatus(wait_timeout);
  // A cancelled work is not a failure of the current comm, and its result
  // callbacks run inside reconfigure(), which holds reconfigure_mutex_.
  if (state_->blockingWait &&
      (current == WorkStatus::TIMEDOUT || current == WorkStatus::ERROR) &&
      !state_->cancelledByReconfigure && !outputCopyFailed_) {
    state_->comm->handleBlockingWaitFailure(current, state_->reconfigureUuid);
  }
  if (state_->blockingWait) {
    // Blocking-wait mode has no watchdog to drain completed work.
    state_->comm->workq_.garbageCollect();
  }
  if (current == WorkStatus::TIMEDOUT || current == WorkStatus::ERROR) {
    std::rethrow_exception(exception());
  }
  return true;
}

void WorkNCCL::synchronize() {
  synchronizeInternal();
  if (c10d::allow_inflight_collective_as_graph_input()) {
    c10d::unregister_work(
        c10::intrusive_ptr<WorkNCCL>::unsafe_reclaim_from_nonowning(this));
  }
}

std::vector<at::Tensor> WorkNCCL::result() {
  return outputs_;
}

float WorkNCCL::getDuration() const {
  return state_->getDuration();
}

float WorkNCCL::State::getDuration() {
  TORCH_CHECK(
      timingEnabled,
      "getDuration only works if timing was enabled, see ProcessGroup::_enable_collectives_timing");
  TORCH_CHECK(events->start && events->end, "getDuration requires CUDA events");
  TORCH_CHECK(
      endEventRecorded.load(std::memory_order_acquire) &&
          events->end->isCreated() && events->end->query(),
      "getDuration only works after the work has completed");
  std::shared_ptr<Events> start_events;
  {
    std::lock_guard<std::mutex> lock(durationMutex);
    start_events = durationStartEvents;
  }
  return start_events->start->elapsed_time(*events->end);
}

uint64_t WorkNCCL::getSequencenumber() const {
  return state_->seq;
}

c10::intrusive_ptr<c10::ivalue::Future> WorkNCCL::getPendingCoalescedFuture(
    ::c10d::Work& work) {
  auto* nccl = dynamic_cast<WorkNCCL*>(&work);
  if (nccl && nccl->coalescedSize_ && !nccl->state_->endEventRecorded.load() &&
      !nccl->exception()) {
    return nccl->getOrCreateFuture();
  }
  return nullptr;
}

c10::intrusive_ptr<c10::ivalue::Future> WorkNCCL::getOrCreateFuture() {
  if (future_) {
    return future_;
  }
  std::vector<c10::Device> devices;
  for (const auto& tensor : outputs_) {
    if (tensor.device().type() != c10::DeviceType::CPU) {
      devices.push_back(tensor.device());
    }
  }
  future_ = c10::make_intrusive<c10::ivalue::Future>(
      c10::ListType::create(c10::TensorType::get()), devices);

  return future_;
}

c10::intrusive_ptr<c10::ivalue::Future> WorkNCCL::getFuture() {
  TORCH_CHECK(
      state_->endEventRecorded.load() || exception(),
      "End the NCCL coalescing window before requesting a work future");
  getOrCreateFuture();
  completeFuture();
  return future_;
}

void WorkNCCL::finishCoalescedWork() {
  if (!state_->endEventRecorded.load() && !exception()) {
    // An unissued work never reaches the watchdog queue.
    const auto error = state_->comm->getError();
    state_->setTerminalStatus(
        error == ::c10d::ErrorType::TIMEOUT ? WorkStatus::TIMEDOUT
                                            : WorkStatus::ERROR);
  }
  const auto current = status();
  if (current == WorkStatus::TIMEDOUT || current == WorkStatus::ERROR) {
    state_->releaseEphemeralTimeout();
    state_->publishResult();
  }
  completeFuture();
}

void WorkNCCL::completeFuture() {
  if (!future_ || future_->completed()) {
    return;
  }
  if (auto error = exception()) {
    future_->setError(error);
    return;
  }
  try {
    if (future_->devices().empty()) {
      synchronize();
    } else {
      // Record the future's events after the collective and its output copies.
      at::cuda::CUDAStreamGuard guard(state_->stream);
      for (const auto& dev : future_->devices()) {
        if (dev != state_->stream.device()) {
          state_->events->end->block(
              at::cuda::getCurrentCUDAStream(dev.index()));
        }
      }
      future_->markCompleted(c10::IValue(outputs_));
      return;
    }
    future_->markCompleted(c10::IValue(outputs_));
  } catch (...) {
    future_->setErrorIfNeeded(std::current_exception());
  }
}

c10::intrusive_ptr<c10::ivalue::Future> WorkNCCL::getFutureResult() {
  checkStatus();
  return state_->futureWorkResult;
}

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
