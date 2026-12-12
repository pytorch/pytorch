#ifdef USE_C10D_XCCL

#include <torch/csrc/distributed/c10d/xccl2/WorkXCCL.hpp>

#include <ATen/core/ivalue.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/StreamGuard.h>

#include <iterator>
#include <thread>

#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/xccl2/Logging.hpp>
#include <torch/csrc/distributed/c10d/xccl2/ProcessGroupXCCL.hpp>
#include <torch/csrc/distributed/c10d/xccl2/TracingGuard.hpp>

namespace c10d::xccl2 {

std::unique_ptr<at::xpu::XPUEvent> XcclEventPool::get(bool timing_enabled) {
  std::lock_guard<std::mutex> lock(mutex_);

  if (timing_enabled == timing_enabled_.load() && !pool_.empty()) {
    std::unique_ptr<at::xpu::XPUEvent> event = std::move(pool_.front());
    pool_.pop();
    return event;
  }

  // Create new event if pool is empty
  return std::make_unique<at::xpu::XPUEvent>(timing_enabled);
}

void XcclEventPool::put(
    std::unique_ptr<at::xpu::XPUEvent> event,
    bool timing_enabled) {
  if (!event) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);

  if (timing_enabled == timing_enabled_.load() && pool_.size() < max_size_) {
    pool_.push(std::move(event));
  }
  // Otherwise the event is destroyed with the unique_ptr.
}

void XcclEventPool::clear() {
  std::lock_guard<std::mutex> lock(mutex_);
  std::queue<std::unique_ptr<at::xpu::XPUEvent>>().swap(pool_);
}

void XcclEventPool::enableTiming() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (timing_enabled_.exchange(true)) {
    return;
  }
  // Pooled events were created without timing and can no longer be handed out.
  std::queue<std::unique_ptr<at::xpu::XPUEvent>>().swap(pool_);
}

bool XcclEventPool::timingEnabled() const {
  return timing_enabled_.load();
}

namespace {

XcclCommInfo makeCommInfo(ProcessGroupXCCL* comm) {
  return XcclCommInfo{
      std::string(comm->getCommName()),
      comm->getRank(),
      comm->getSize(),
      comm->getDevice()};
}

} // namespace

WorkXCCL::InputTensorShelf::InputTensorShelf(std::vector<at::Tensor> tensors)
    : tensors(std::move(tensors)) {}

void WorkXCCL::InputTensorShelf::append(InputTensorShelf& other) {
  std::scoped_lock lock(mutex, other.mutex);
  tensors.insert(
      tensors.end(),
      std::make_move_iterator(other.tensors.begin()),
      std::make_move_iterator(other.tensors.end()));
  other.tensors.clear();
}

void WorkXCCL::InputTensorShelf::clear() {
  std::lock_guard<std::mutex> lock(mutex);
  tensors.clear();
}

WorkXCCL::State::State(
    ProcessGroupXCCL* comm,
    c10::xpu::XPUStream stream,
    std::chrono::milliseconds timeout_ms)
    : comm_info(makeCommInfo(comm)),
      comm_state(comm->comm_state_),
      event_pool(comm->getEventPool()),
      stream(stream),
      timeout_ms(timeout_ms),
      create_time(std::chrono::steady_clock::now()),
      future_work_result(
          c10::make_intrusive<c10::ivalue::Future>(c10::AnyEnumType::get())) {
  const auto& pool = comm->getEventPool();
  timing_enabled = pool->timingEnabled();
  start_event = pool->get(timing_enabled);
  end_event = pool->get(timing_enabled);
  // Events are recorded around the actual XCCL operations by the backend.
}

WorkXCCL::State::~State() {
  // If the backend and its pool are gone, the events are simply destroyed.
  if (auto pool = event_pool.lock()) {
    pool->put(std::move(start_event), timing_enabled);
    pool->put(std::move(end_event), timing_enabled);
  }
}

WorkXCCL::WorkXCCL(
    ProcessGroupXCCL* comm,
    c10::xpu::XPUStream stream,
    std::chrono::milliseconds timeout_ms,
    const std::vector<at::Tensor>& inputTensors)
    : state_(std::make_shared<State>(comm, stream, timeout_ms)),
      inputTensors_(std::make_shared<InputTensorShelf>(inputTensors)) {}

WorkXCCL::WorkXCCL(
    ProcessGroupXCCL* comm,
    c10::xpu::XPUStream stream,
    std::chrono::milliseconds timeout_ms,
    at::Tensor inputTensor)
    : state_(std::make_shared<State>(comm, stream, timeout_ms)),
      inputTensors_(std::make_shared<InputTensorShelf>(
          inputTensor.defined()
              ? std::vector<at::Tensor>{std::move(inputTensor)}
              : std::vector<at::Tensor>{})) {}

WorkXCCL::~WorkXCCL() = default;

void WorkXCCL::setChildren(
    const std::vector<c10::intrusive_ptr<WorkXCCL>>& children) {
  if (!children.empty()) {
    setDurationStart(*children.front());
  }
  for (const auto& child : children) {
    inputTensors_->append(*child->inputTensors_);
  }
}

void WorkXCCL::setDurationStart(const WorkXCCL& first) {
  duration_start_state_ =
      first.duration_start_state_ ? first.duration_start_state_ : first.state_;
}

void WorkXCCL::waitFor(const std::vector<c10::intrusive_ptr<WorkXCCL>>& works) {
  for (const auto& work : works) {
    if (work->state_->stream == state_->stream) {
      continue;
    }
    work->state_->end_event->block(state_->stream);
  }
}

void WorkXCCL::recordFunctionStart(
    std::string_view coll_name,
    at::ArrayRef<at::Tensor> inputs) {
  recordFunction_.emplace(at::RecordScope::USER_SCOPE);
  if (!recordFunction_->isActive()) {
    return;
  }
  // As in nccl2: "xccl:<op>" names, async flag and input shapes. The event
  // spans enqueue only.
  recordFunction_->_setAsync();
  const std::string name = c10::str("xccl:", coll_name);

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

void WorkXCCL::recordStart(
    std::string_view coll_name,
    at::ArrayRef<at::Tensor> inputs) {
  recordFunctionStart(coll_name, inputs);
  state_->start_event->record(state_->stream);
}

void WorkXCCL::recordEnd() {
  state_->end_event->record(state_->stream);

  if (recordFunction_ && recordFunction_->isActive()) {
    recordFunction_->end();
  }
}

WorkXCCL::WorkStatus WorkXCCL::checkStatus(
    std::optional<std::chrono::milliseconds> timeout) {
  WorkStatus current = state_->checkStatus(timeout);
  if (current == WorkStatus::COMPLETED || current == WorkStatus::ERROR ||
      current == WorkStatus::TIMEDOUT) {
    state_->publishResult();
  }
  return current;
}

WorkXCCL::WorkStatus WorkXCCL::State::checkStatus(
    std::optional<std::chrono::milliseconds> timeout) {
  // The watchdog and a user calling isCompleted() can poll concurrently.
  // Serialize them so the first terminal status is never overwritten by a
  // racing caller.
  std::lock_guard<std::mutex> lock(check_status_mutex);
  if (status() == WorkStatus::COMPLETED || status() == WorkStatus::ERROR ||
      status() == WorkStatus::TIMEDOUT) {
    return status();
  }

  // As in nccl2, a failure of the group -- abort(), or one the watchdog found
  // on another work -- fails every work still in flight on it.
  switch (comm_state->load()) {
    case XcclCommState::TIMEOUT:
      setStatus(WorkStatus::TIMEDOUT);
      return status();
    case XcclCommState::ERROR:
      setStatus(WorkStatus::ERROR);
      return status();
    case XcclCommState::NORMAL:
      break;
  }

  // Step 1: if the start event has not been observed to complete yet, query it.
  if (status() == WorkStatus::NOT_STARTED) {
    try {
      if (start_event->query()) {
        setStatus(WorkStatus::INPROGRESS);
      }
    } catch (const std::exception& e) {
      TC_LOG(ERROR, &comm_info)
          << "XPU error during start event query: " << e.what();
      setStatus(WorkStatus::ERROR);
      return status();
    }
  }

  // Step 2: once the collective has started, poll the end event.
  if (status() == WorkStatus::INPROGRESS) {
    try {
      if (end_event->query()) {
        setStatus(WorkStatus::COMPLETED);
        return status();
      }
    } catch (const std::exception& e) {
      TC_LOG(ERROR, &comm_info)
          << "XPU error during end event query: " << e.what();
      setStatus(WorkStatus::ERROR);
      return status();
    }
  }

  // Measured from creation, as in nccl2, so the timeout also bounds a work
  // whose start event never fires (e.g. its stream is stuck behind a hung
  // kernel). oneCCL reports no async errors, so this is the only way such a
  // hang surfaces, and it is what lets WorkXCCLQueue::finalize() terminate.
  auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - create_time);
  if (elapsed >= timeout.value_or(timeout_ms)) {
    TC_LOG(ERROR, &comm_info)
        << "Operation timed out after " << elapsed.count() << " ms";
    setStatus(WorkStatus::TIMEDOUT);
  }
  return status();
}

void WorkXCCL::State::setStatusIfPending(WorkStatus status) {
  std::lock_guard<std::mutex> lock(check_status_mutex);
  const WorkStatus current = this->status();
  if (current != WorkStatus::COMPLETED && current != WorkStatus::ERROR &&
      current != WorkStatus::TIMEDOUT) {
    setStatus(status);
  }
}

void WorkXCCL::State::publishResult() {
  // Exactly once, by whichever of the watchdog and a caller of the Work's own
  // status methods gets here first. The future's callbacks run inline and may
  // take locks of their own, including the GIL, so callers hold no lock.
  if (result_published.exchange(true, std::memory_order_acq_rel)) {
    return;
  }
  ::c10d::WorkResult result = ::c10d::WorkResult::SUCCESS;
  switch (status()) {
    case WorkStatus::COMPLETED:
      break;
    case WorkStatus::TIMEDOUT:
      result = ::c10d::WorkResult::TIMEOUT;
      break;
    case WorkStatus::ERROR:
      result = ::c10d::WorkResult::COMM_ERROR;
      break;
    default:
      TORCH_INTERNAL_ASSERT(false, "publishResult on a work still in flight");
  }
  future_work_result->markCompleted(c10::IValue(static_cast<uint8_t>(result)));
}

void WorkXCCL::State::setStatus(WorkStatus status) {
  if (status == WorkStatus::TIMEDOUT || status == WorkStatus::ERROR) {
    std::lock_guard<std::mutex> lock(exception_mutex);
    exception_ptr = std::make_exception_ptr(
        status == WorkStatus::TIMEDOUT
            ? C10_BUILD_ERROR(
                  DistBackendError,
                  "Watchdog caught collective operation timeout: XCCL "
                  "operation timed out")
            : C10_BUILD_ERROR(DistBackendError, "XCCL operation failed"));
  }
  status_.store(status, std::memory_order_release);
}

std::exception_ptr WorkXCCL::State::exception() const {
  std::lock_guard<std::mutex> lock(exception_mutex);
  return exception_ptr;
}

std::exception_ptr WorkXCCL::exception() const {
  return state_->exception();
}

bool WorkXCCL::isCompleted() {
  // c10d semantics: a work that failed or timed out is also completed.
  WorkStatus current = checkStatus();
  return current == WorkStatus::COMPLETED || current == WorkStatus::ERROR ||
      current == WorkStatus::TIMEDOUT;
}

bool WorkXCCL::isSuccess() const {
  WorkStatus s = status();
  return s != WorkStatus::ERROR && s != WorkStatus::TIMEDOUT;
}

void WorkXCCL::synchronizeInternal() {
  WorkStatus local_state = status();
  if (local_state == WorkStatus::COMPLETED) {
    // checkStatus() no longer releases the inputs (it runs on the watchdog), so
    // a work the watchdog already retired must drop them here.
    inputTensors_->clear();
    return;
  }
  if (local_state == WorkStatus::ERROR || local_state == WorkStatus::TIMEDOUT) {
    return;
  }

  const auto& comm_info = state_->comm_info;
  TracingGuard tracingGuard(
      comm_info.name, comm_info.size, "wait", comm_info.rank, state_->seq);

  // Make the current stream wait for the end event recorded on the work's
  // stream, ordering subsequent current-stream ops after this collective.
  auto current_stream = c10::xpu::getCurrentXPUStream(comm_info.device.index());
  state_->end_event->block(current_stream);

  // Synchronous barrier: host-block until prior current-stream work completes.
  // Callers use barrier() to flush async device work, which a stream-ordered
  // wait alone would not do. As in nccl2, skip it while the stream is being
  // captured into a graph: there is nothing to wait for on the host then.
  if (hostBlocking_ && !current_stream.is_capturing()) {
    current_stream.synchronize();
  }

  // Release tensor references. The XPU caching allocator manages stream
  // semantics and will not reclaim memory until the stream operations complete.
  inputTensors_->clear();
}

bool WorkXCCL::wait(std::chrono::milliseconds timeout) {
  synchronize();

  // Without a timeout this only orders the current stream after the
  // collective; the final checkStatus() still reports a failure or timeout
  // the watchdog has not observed yet, and publishes the result.
  const auto wait_timeout =
      timeout == kNoTimeout ? std::nullopt : std::make_optional(timeout);
  if (wait_timeout.has_value()) {
    while (true) {
      WorkStatus current = checkStatus(wait_timeout);
      if (current == WorkStatus::COMPLETED || current == WorkStatus::TIMEDOUT ||
          current == WorkStatus::ERROR) {
        break;
      }
      // XPUEvent has no timed wait, so poll like nccl2 does.
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  WorkStatus current = checkStatus(wait_timeout);
  if (current == WorkStatus::TIMEDOUT || current == WorkStatus::ERROR) {
    std::rethrow_exception(exception());
  }
  return true;
}

void WorkXCCL::synchronize() {
  synchronizeInternal();
  if (c10d::allow_inflight_collective_as_graph_input()) {
    c10d::unregister_work(
        c10::intrusive_ptr<WorkXCCL>::unsafe_reclaim_from_nonowning(this));
  }
}

std::vector<at::Tensor> WorkXCCL::result() {
  return outputs_;
}

float WorkXCCL::getDuration() const {
  TORCH_CHECK(
      state_->timing_enabled,
      "getDuration only works if timing was enabled, see ProcessGroup::_enable_collectives_timing");
  // XPUEvent::elapsed_time() blocks until both events complete, so require
  // completion up front rather than stalling the caller.
  TORCH_CHECK(
      state_->end_event->isCreated() && state_->end_event->query(),
      "getDuration only works after the work has completed");
  const auto& start = duration_start_state_ ? *duration_start_state_ : *state_;
  return static_cast<float>(
      start.start_event->elapsed_time(*state_->end_event));
}

c10::intrusive_ptr<c10::ivalue::Future> WorkXCCL::getFuture() {
  if (future_) {
    return future_;
  }

  std::vector<c10::Device> devices;
  for (const auto& tensor : outputs_) {
    if (tensor.device().type() != c10::DeviceType::CPU) {
      devices.push_back(tensor.device());
      break;
    }
  }
  future_ = c10::make_intrusive<c10::ivalue::Future>(
      c10::ListType::create(c10::TensorType::get()), devices);

  // Without a device the future records no XPU event, so order the current
  // stream here instead (this includes barriers, which have no outputs).
  if (devices.empty()) {
    synchronize();
    future_->markCompleted(c10::IValue(outputs_));
    return future_;
  }

  // As in nccl2, complete on the stream that last wrote the outputs, so the
  // future's events come after those writes: consumers are ordered after them
  // when they wait on the future, and the caller's stream is not blocked here
  // (DDP calls getFuture() right after launching each bucket's allreduce).
  c10::StreamGuard guard(outputsStream_.value_or(state_->stream));
  future_->markCompleted(c10::IValue(outputs_));
  return future_;
}

c10::intrusive_ptr<c10::ivalue::Future> WorkXCCL::getFutureResult() {
  checkStatus();
  return state_->future_work_result;
}

} // namespace c10d::xccl2

#endif // USE_C10D_XCCL
