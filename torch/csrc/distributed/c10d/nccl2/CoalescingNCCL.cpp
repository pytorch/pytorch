// Copyright (c) Meta Platforms, Inc. and affiliates.

#ifdef USE_C10D_NCCL

#include <torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp>

#include <ATen/core/ivalue.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/ScopeExit.h>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/nccl2/Logging.hpp>

#include <algorithm>
#include <atomic>
#include <iterator>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace c10d::nccl2 {

namespace {

c10::intrusive_ptr<c10::ivalue::Future> makeResultFuture() {
  return c10::make_intrusive<c10::ivalue::Future>(c10::AnyEnumType::get());
}

c10::IValue resultValue(::c10d::WorkResult r) {
  return c10::IValue(static_cast<uint8_t>(r));
}

// c10d::Work returned for empty coalescing windows.
class CompletedWork final : public ::c10d::Work {
 public:
  explicit CompletedWork(std::vector<at::Tensor> outputs = {})
      : outputs_(std::move(outputs)) {}

  bool isCompleted() override {
    return true;
  }
  bool isSuccess() const override {
    return true;
  }
  bool wait(std::chrono::milliseconds /*timeout*/) override {
    return true;
  }
  void synchronize() override {}
  std::vector<at::Tensor> result() override {
    return outputs_;
  }
  c10::intrusive_ptr<c10::ivalue::Future> getFutureResult() override {
    auto result = makeResultFuture();
    result->markCompleted(resultValue(::c10d::WorkResult::SUCCESS));
    return result;
  }
  bool hasFutureResult() const override {
    return true;
  }

 private:
  std::vector<at::Tensor> outputs_;
};

} // namespace

// Single batch object owned by ProcessGroupNCCL during a coalescing window or
// standalone *_coalesced call. Accumulates all pending NCCL launches and
// issues them in one ncclGroupStart/End backed by a single WorkNCCL on close.
// Operations with a rank-symmetric deferred post-copy (e.g. scatter, gather)
// flush the NCCL group symmetrically on all ranks if followed by another op so
// the copy completes before subsequent ops execute.
class CoalescedBatch : public std::enable_shared_from_this<CoalescedBatch> {
 public:
  enum class State : uint8_t { OPEN, ISSUED, CANCELLED };

  struct PendingOp {
    ProcessGroupNCCL::NcclLaunchFn launch;
    ProcessGroupNCCL::PostCopyFn post_copy;
    bool flush_after{false};
  };

  struct PendingFuture {
    c10::intrusive_ptr<c10::ivalue::Future> future;
    std::vector<at::Tensor> outputs;
  };

  explicit CoalescedBatch(ProcessGroupNCCL* pg)
      : pg_(pg), device_(pg->device_), result_future_(makeResultFuture()) {}

  bool empty() const noexcept {
    return ops_.empty();
  }

  State state() const noexcept {
    return state_.load(std::memory_order_acquire);
  }

  const c10::intrusive_ptr<WorkNCCL>& work() const noexcept {
    return work_;
  }

  const c10::intrusive_ptr<c10::ivalue::Future>& resultFuture() const noexcept {
    return result_future_;
  }

  std::exception_ptr cancelException() const noexcept {
    return cancel_exception_;
  }

  std::exception_ptr copyError() const noexcept {
    return copy_error_;
  }

  bool isStreamCapturing() const {
    auto current_stream = at::cuda::getCurrentCUDAStream(device_.index());
    return c10::cuda::isStreamCapturingMayInitCtx(current_stream);
  }

  void setSingleOpOutputs(std::vector<at::Tensor> outputs) {
    if (logical_op_count_ == 1) {
      single_op_outputs_ = std::move(outputs);
    }
  }

  void setInCoalescedOp(bool active) noexcept {
    in_coalesced_op_ = active;
  }

  c10::intrusive_ptr<::c10d::Work> addOp(
      std::string_view coll_name,
      cudaStream_t stream,
      std::chrono::milliseconds timeout,
      std::vector<at::Tensor> retained_tensors,
      bool host_blocking,
      bool flush_after,
      ProcessGroupNCCL::NcclLaunchFn launch,
      ProcessGroupNCCL::PostCopyFn post_copy);

  c10::intrusive_ptr<::c10d::Work> finishLogicalCoalescedOp(
      std::string_view coll_name,
      std::vector<at::Tensor> outputs,
      uint64_t seq,
      std::chrono::milliseconds timeout);

  void addPostCopy(
      std::vector<at::Tensor> write_tensors,
      ProcessGroupNCCL::PostCopyFn post_copy) {
    TORCH_INTERNAL_ASSERT(!ops_.empty());
    if (!write_tensors.empty()) {
      inputs_.insert(
          inputs_.end(),
          std::make_move_iterator(write_tensors.begin()),
          std::make_move_iterator(write_tensors.end()));
    }
    if (!ops_.back().post_copy) {
      ops_.back().post_copy = std::move(post_copy);
      ops_.back().flush_after = true;
    } else {
      ops_.push_back(PendingOp{nullptr, std::move(post_copy), true});
    }
  }

  ncclRedOp_t retainRedOp(ProcessGroupNCCL::RedOpRAII&& op) {
    const ncclRedOp_t raw = op;
    if (op.factor_.defined()) {
      inputs_.push_back(op.factor_);
    }
    if (op.comm_ != nullptr) {
      red_ops_.push_back(std::move(op));
    }
    return raw;
  }

  // Atomically registers `future` if the batch is still OPEN; otherwise
  // returns the terminal state so the caller can complete it without holding
  // future_mutex_.
  State registerOpFutureIfOpen(
      const c10::intrusive_ptr<c10::ivalue::Future>& future,
      const std::vector<at::Tensor>& outputs) {
    std::lock_guard<std::mutex> lock(future_mutex_);
    const State current = state_.load(std::memory_order_acquire);
    if (current == State::OPEN) {
      pending_op_futures_.push_back(PendingFuture{future, outputs});
    }
    return current;
  }

  std::chrono::milliseconds maxTimeout() const noexcept {
    return ops_.empty() ? pg_->options_c10d_->timeout : max_timeout_;
  }

  c10::intrusive_ptr<::c10d::Work> issue(
      std::string_view coll_name_override = {},
      std::optional<std::vector<at::Tensor>> outputs_override = std::nullopt);

  void cancel(bool touch_comm = true, bool launch_failed = false) noexcept;

 private:
  cudaStream_t resolveWorkStream();
  void releaseRedOps(bool touch_comm) noexcept;

  ProcessGroupNCCL* pg_;
  at::Device device_;
  c10::intrusive_ptr<c10::ivalue::Future> result_future_;

  std::vector<PendingOp> ops_;
  std::vector<cudaStream_t> streams_;
  // Retains all input, output, and PREMUL_SUM factor tensors until moved into
  // the single batch WorkNCCL on issue() (and released on wait()).
  std::vector<at::Tensor> inputs_;
  std::vector<ProcessGroupNCCL::RedOpRAII> red_ops_;

  std::mutex future_mutex_;
  std::vector<PendingFuture> pending_op_futures_;

  std::vector<at::Tensor> single_op_outputs_;
  std::string single_op_name_;
  size_t logical_op_count_{0};
  bool in_coalesced_op_{false};

  std::chrono::milliseconds min_timeout_{0};
  std::chrono::milliseconds max_timeout_{0};
  uint64_t last_seq_{0};
  bool host_blocking_{false};

  std::atomic<State> state_{State::OPEN};
  c10::intrusive_ptr<WorkNCCL> work_;
  std::exception_ptr cancel_exception_;
  std::exception_ptr copy_error_;
};

// Lightweight per-op proxy returned while a coalescing window is open. Owns no
// CUDA events or watchdog queue entry; delegates completion to the batch's
// single WorkNCCL once issued.
class CoalescedOpWork final : public ::c10d::Work {
 public:
  CoalescedOpWork(
      std::shared_ptr<CoalescedBatch> batch,
      uint64_t seq,
      std::chrono::milliseconds timeout,
      std::vector<at::Tensor> outputs = {})
      : batch_(std::move(batch)),
        outputs_(std::move(outputs)),
        seq_(seq),
        timeout_(timeout) {}

  void setOutputs(std::vector<at::Tensor> outputs) {
    outputs_ = std::move(outputs);
  }

  bool isCompleted() override {
    switch (batch_->state()) {
      case CoalescedBatch::State::OPEN:
        return false;
      case CoalescedBatch::State::ISSUED:
        return batch_->work()->isCompleted();
      case CoalescedBatch::State::CANCELLED:
        return true;
    }
    return false;
  }

  bool isSuccess() const override {
    switch (batch_->state()) {
      case CoalescedBatch::State::OPEN:
        return true;
      case CoalescedBatch::State::ISSUED:
        return !batch_->copyError() && batch_->work()->isSuccess();
      case CoalescedBatch::State::CANCELLED:
        return false;
    }
    return false;
  }

  std::exception_ptr exception() const override {
    switch (batch_->state()) {
      case CoalescedBatch::State::OPEN:
        return nullptr;
      case CoalescedBatch::State::ISSUED:
        if (auto err = batch_->copyError()) {
          return err;
        }
        return batch_->work()->exception();
      case CoalescedBatch::State::CANCELLED:
        return batch_->cancelException();
    }
    return nullptr;
  }

  bool wait(std::chrono::milliseconds timeout) override {
    auto unregister =
        c10::make_scope_exit([this] { unregisterFromWorkRegistry(); });
    switch (batch_->state()) {
      case CoalescedBatch::State::OPEN:
        // Wait on the work the window returns after endCoalescing().
        return true;
      case CoalescedBatch::State::ISSUED: {
        bool ok = batch_->work()->wait(timeout);
        if (auto err = batch_->copyError()) {
          std::rethrow_exception(err);
        }
        return ok;
      }
      case CoalescedBatch::State::CANCELLED:
        // A cancelled window never touched the communicator, so waiting on its
        // work rethrows without triggering blocking-wait comm teardown.
        std::rethrow_exception(batch_->cancelException());
    }
    return true;
  }

  void synchronize() override {
    auto unregister =
        c10::make_scope_exit([this] { unregisterFromWorkRegistry(); });
    if (batch_->state() == CoalescedBatch::State::ISSUED) {
      batch_->work()->synchronize();
    }
  }

  void blockCurrentStream() override {
    synchronize();
  }

  std::vector<at::Tensor> result() override {
    return outputs_;
  }

  c10::intrusive_ptr<c10::ivalue::Future> getFuture() override {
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

    const auto state = batch_->registerOpFutureIfOpen(future_, outputs_);
    if (state == CoalescedBatch::State::OPEN) {
      return future_;
    }
    if (state == CoalescedBatch::State::CANCELLED) {
      future_->setError(batch_->cancelException());
      return future_;
    }
    if (auto err = batch_->copyError()) {
      future_->setError(err);
      return future_;
    }
    const auto& work = batch_->work();
    if (devices.empty()) {
      work->synchronize();
      future_->markCompleted(c10::IValue(outputs_));
    } else {
      at::cuda::CUDAStreamGuard guard(work->state_->stream);
      future_->markCompleted(c10::IValue(outputs_));
    }
    return future_;
  }

  c10::intrusive_ptr<c10::ivalue::Future> getFutureResult() override {
    // Polling CUDA events via WorkNCCL::getFutureResult() is illegal during
    // CUDA graph capture; batch_->resultFuture() already backs the issued work
    // (or holds COMM_ERROR if a deferred post-copy failed).
    if (batch_->state() == CoalescedBatch::State::ISSUED &&
        !batch_->copyError() && !batch_->isStreamCapturing()) {
      return batch_->work()->getFutureResult();
    }
    return batch_->resultFuture();
  }

  bool hasFutureResult() const override {
    return true;
  }

  float getDuration() const override {
    const auto state = batch_->state();
    TORCH_CHECK(
        state == CoalescedBatch::State::ISSUED,
        state == CoalescedBatch::State::OPEN
            ? "getDuration only works after the work has completed"
            : "Duration unavailable: the coalescing window was cancelled");
    return batch_->work()->getDuration();
  }

  uint64_t getSequencenumber() const override {
    return seq_;
  }

  std::chrono::milliseconds getTimeout() const override {
    if (batch_->state() == CoalescedBatch::State::ISSUED) {
      return batch_->work()->getTimeout();
    }
    return timeout_;
  }

 private:
  void unregisterFromWorkRegistry() noexcept {
    if (c10d::allow_inflight_collective_as_graph_input()) {
      c10d::unregister_work(
          c10::intrusive_ptr<CoalescedOpWork>::unsafe_reclaim_from_nonowning(
              this));
    }
  }

  std::shared_ptr<CoalescedBatch> batch_;
  std::vector<at::Tensor> outputs_;
  uint64_t seq_;
  std::chrono::milliseconds timeout_;
  c10::intrusive_ptr<c10::ivalue::Future> future_;
};

c10::intrusive_ptr<::c10d::Work> CoalescedBatch::addOp(
    std::string_view coll_name,
    cudaStream_t stream,
    std::chrono::milliseconds timeout,
    std::vector<at::Tensor> retained_tensors,
    bool host_blocking,
    bool flush_after,
    ProcessGroupNCCL::NcclLaunchFn launch,
    ProcessGroupNCCL::PostCopyFn post_copy) {
  if (ops_.empty()) {
    min_timeout_ = timeout;
    max_timeout_ = timeout;
  } else {
    min_timeout_ = std::min(min_timeout_, timeout);
    max_timeout_ = std::max(max_timeout_, timeout);
  }

  ops_.push_back(
      PendingOp{std::move(launch), std::move(post_copy), flush_after});

  if (!retained_tensors.empty()) {
    inputs_.insert(
        inputs_.end(),
        std::make_move_iterator(retained_tensors.begin()),
        std::make_move_iterator(retained_tensors.end()));
  }

  if (std::find(streams_.begin(), streams_.end(), stream) == streams_.end()) {
    streams_.push_back(stream);
  }
  host_blocking_ = host_blocking_ || host_blocking;
  last_seq_ = pg_->sequence_number_;

  if (!in_coalesced_op_) {
    ++logical_op_count_;
    if (logical_op_count_ == 1) {
      single_op_name_.assign(coll_name);
    } else {
      single_op_outputs_.clear();
    }
  }

  return c10::make_intrusive<CoalescedOpWork>(
      shared_from_this(), pg_->sequence_number_, timeout);
}

c10::intrusive_ptr<::c10d::Work> CoalescedBatch::finishLogicalCoalescedOp(
    std::string_view coll_name,
    std::vector<at::Tensor> outputs,
    uint64_t seq,
    std::chrono::milliseconds timeout) {
  ++logical_op_count_;
  if (logical_op_count_ == 1) {
    single_op_name_.assign(coll_name);
    single_op_outputs_ = outputs;
  } else {
    single_op_outputs_.clear();
  }
  return c10::make_intrusive<CoalescedOpWork>(
      shared_from_this(), seq, timeout, std::move(outputs));
}

cudaStream_t CoalescedBatch::resolveWorkStream() {
  if (streams_.size() == 1) {
    return streams_.front();
  }
  cudaStream_t current =
      at::cuda::getCurrentCUDAStream(device_.index()).stream();
  bool off_current =
      std::any_of(streams_.begin(), streams_.end(), [&](cudaStream_t s) {
        return pg_->internal_stream_.has_value() && s != current;
      });
  return pg_->getOperationStream(off_current);
}

void CoalescedBatch::releaseRedOps(bool touch_comm) noexcept {
  const bool can_destroy = touch_comm && pg_->nccl_comm_ != nullptr &&
      pg_->getError() == ::c10d::ErrorType::SUCCESS;
  for (auto& op : red_ops_) {
    if (!can_destroy) {
      op.release();
    }
  }
  red_ops_.clear();
}

c10::intrusive_ptr<::c10d::Work> CoalescedBatch::issue(
    std::string_view coll_name_override,
    std::optional<std::vector<at::Tensor>> outputs_override) {
  if (ops_.empty()) {
    {
      std::lock_guard<std::mutex> lock(future_mutex_);
      state_.store(State::ISSUED, std::memory_order_release);
    }
    if (!result_future_->completed()) {
      result_future_->markCompleted(resultValue(::c10d::WorkResult::SUCCESS));
    }
    return c10::make_intrusive<CompletedWork>();
  }

  c10::intrusive_ptr<WorkNCCL> work;
  auto fail_on_error = c10::make_scope_exit([&] {
    if (work) {
      work->state_->releaseEphemeralTimeout();
    }
    cancel(/*touch_comm=*/true, /*launch_failed=*/true);
  });

  // After an abort or revoke the window must not launch.
  TORCH_CHECK_WITH(
      DistBackendError,
      pg_->getError() == ::c10d::ErrorType::SUCCESS,
      "NCCL coalescing window was not launched: the communicator failed");

  // Refresh cached device after lazy_init may have resolved pg_->device_
  // during the window; post-issue isStreamCapturing() reads device_ without
  // dereferencing pg_.
  device_ = pg_->device_;
  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t work_stream = resolveWorkStream();

  auto ops = std::exchange(ops_, {});
  auto streams = std::exchange(streams_, {});
  auto inputs = std::exchange(inputs_, {});
  auto single_outputs = std::exchange(single_op_outputs_, {});

  work = pg_->createWork(work_stream, max_timeout_, inputs);
  work->setSequenceNumber(last_seq_);
  work->setHostBlocking(host_blocking_);
  if (outputs_override.has_value()) {
    work->setOutputs(std::move(*outputs_override));
  } else if (logical_op_count_ == 1 && !single_outputs.empty()) {
    work->setOutputs(std::move(single_outputs));
  }

  std::string_view prof_name = !coll_name_override.empty()
      ? coll_name_override
      : (logical_op_count_ == 1 && !single_op_name_.empty()
             ? std::string_view(single_op_name_)
             : std::string_view("coalesced"));

  // Launch all ops in the batch on one work_stream so one WorkNCCL / event
  // pair tracks the entire batch and mixed P2P + collective windows stay on a
  // single stream. Order work_stream after any other stream whose producers
  // fed ops in this window, and record work_stream on retained tensors so the
  // caching allocator cannot reuse their storage on the original stream before
  // work_stream finishes.
  auto work_cuda_stream =
      at::cuda::getStreamFromExternal(work_stream, device_.index());
  auto record_retained_on_work_stream = [&] {
    for (const auto& t : inputs) {
      if (t.defined() && t.device() == device_ &&
          t.storage().data_ptr().get() != nullptr) {
        c10::cuda::CUDACachingAllocator::recordStream(
            t.storage().data_ptr(), work_cuda_stream);
      }
    }
  };
  if (streams.size() > 1) {
    for (cudaStream_t s : streams) {
      if (s == work_stream) {
        continue;
      }
      at::cuda::CUDAEvent sync_event(cudaEventDisableTiming);
      sync_event.record(at::cuda::getStreamFromExternal(s, device_.index()));
      sync_event.block(work_cuda_stream);
    }
    record_retained_on_work_stream();
  }

  work->recordStart(prof_name);

  auto group_timeout = std::min(pg_->options_c10d_->timeout, min_timeout_);
  std::exception_ptr copy_error;
  std::vector<const ProcessGroupNCCL::PostCopyFn*> pending_copies;
  auto run_pending_copies = [&] {
    for (const auto* copy_fn : pending_copies) {
      try {
        (*copy_fn)(work_cuda_stream);
      } catch (...) {
        if (!copy_error) {
          copy_error = std::current_exception();
        }
      }
    }
    pending_copies.clear();
  };

  bool group_open = false;
  bool any_group_flushed = false;
  auto open_group = [&] {
    NCCL_CHECK(
        pg_->nccl_api_,
        pg_->nccl_comm_,
        pg_->nccl_api_->groupStart(),
        "NCCL GroupStart failed");
    group_open = true;
  };
  auto flush_group = [&] {
    group_open = false;
    pg_->waitForNcclOperation(
        pg_->nccl_api_->groupEnd(), group_timeout, "NCCL GroupEnd failed");
    any_group_flushed = true;
    run_pending_copies();
  };

  try {
    open_group();
    for (size_t i = 0; i < ops.size(); ++i) {
      const auto& op = ops[i];
      if (op.launch) {
        op.launch(*pg_->nccl_api_, pg_->nccl_comm_, work_stream);
      }
      if (op.post_copy) {
        pending_copies.push_back(&op.post_copy);
      }
      // Flush symmetrically on all ranks after collective ops with deferred
      // output copies (scatter, gather, aliased allgather) when more ops
      // follow, so subsequent ops observe the copied outputs.
      if (op.flush_after && !pg_->time_estimate_active_ && i + 1 < ops.size()) {
        flush_group();
        open_group();
      }
    }
    flush_group();
  } catch (...) {
    if (group_open) {
      // NCCL launches nothing from a group in which it rejected a call.
      NCCL_CHECK_IGNORE(
          pg_->nccl_api_, pg_->nccl_api_->groupEnd(), "NCCL GroupEnd failed");
    }
    if (any_group_flushed) {
      // An earlier sub-group already launched kernels on work_cuda_stream;
      // keep retained buffers alive in the caching allocator until it finishes.
      record_retained_on_work_stream();
    }
    throw;
  }

  // All kernels are queued; safe to destroy PREMUL_SUM reduce ops.
  releaseRedOps(/*touch_comm=*/true);
  ops.clear();

  work->recordEnd();
  if (!copy_error) {
    work->state_->futureWorkResult = result_future_;
  }
  pg_->enqueueWork(work, work_stream);

  std::vector<PendingFuture> pending_futures;
  {
    std::lock_guard<std::mutex> lock(future_mutex_);
    copy_error_ = copy_error;
    work_ = work;
    state_.store(State::ISSUED, std::memory_order_release);
    pending_futures = std::exchange(pending_op_futures_, {});
  }
  fail_on_error.release();

  if (copy_error && !result_future_->completed()) {
    result_future_->markCompleted(resultValue(::c10d::WorkResult::COMM_ERROR));
  }

  // Complete any per-op futures requested while the window was open.
  for (auto& pf : pending_futures) {
    if (copy_error) {
      pf.future->setError(copy_error);
    } else if (pf.future->devices().empty()) {
      work->synchronize();
      pf.future->markCompleted(c10::IValue(pf.outputs));
    } else {
      at::cuda::CUDAStreamGuard guard(work->state_->stream);
      pf.future->markCompleted(c10::IValue(pf.outputs));
    }
  }

  if (copy_error) {
    std::rethrow_exception(copy_error);
  }
  return work;
}

void CoalescedBatch::cancel(bool touch_comm, bool launch_failed) noexcept {
  std::vector<PendingFuture> pending_futures;
  bool timed_out = false;
  {
    std::lock_guard<std::mutex> lock(future_mutex_);
    if (state_.load(std::memory_order_acquire) != State::OPEN) {
      return;
    }
    ops_.clear();
    streams_.clear();
    inputs_.clear();
    single_op_outputs_.clear();
    releaseRedOps(touch_comm);

    timed_out = pg_->getError() == ::c10d::ErrorType::TIMEOUT;
    const char* msg = launch_failed
        ? "NCCL coalescing window failed to launch"
        : "NCCL coalescing window closed without launching";
    cancel_exception_ =
        std::make_exception_ptr(C10_BUILD_ERROR(DistBackendError, msg));
    state_.store(State::CANCELLED, std::memory_order_release);
    pending_futures = std::exchange(pending_op_futures_, {});
  }

  try {
    if (!result_future_->completed()) {
      result_future_->markCompleted(resultValue(
          timed_out ? ::c10d::WorkResult::TIMEOUT
                    : ::c10d::WorkResult::COMM_ERROR));
    }
    for (auto& pf : pending_futures) {
      pf.future->setError(cancel_exception_);
    }
  } catch (const std::exception& e) {
    TC_LOG(ERROR, pg_) << "Failed to publish cancelled coalescing batch: "
                       << e.what();
  }
}

void ProcessGroupNCCL::startCoalescing() {
  std::lock_guard<std::mutex> lock(coalescing_mutex_);
  TORCH_CHECK(
      !coalescing_batch_,
      "startCoalescing called while a coalescing window is already active");
  coalescing_batch_ = std::make_shared<CoalescedBatch>(this);
}

bool ProcessGroupNCCL::cancelCoalescing() noexcept {
  closeCoalescing(/*touch_comm=*/true);
  return true;
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::endCoalescing() {
  std::shared_ptr<CoalescedBatch> batch;
  {
    std::lock_guard<std::mutex> lock(coalescing_mutex_);
    TORCH_CHECK(
        coalescing_batch_,
        "endCoalescing called without a matching startCoalescing");
    batch = std::move(coalescing_batch_);
  }
  return batch->issue();
}

void ProcessGroupNCCL::closeCoalescing(bool touch_comm) noexcept {
  std::shared_ptr<CoalescedBatch> batch;
  {
    std::lock_guard<std::mutex> lock(coalescing_mutex_);
    batch = std::move(coalescing_batch_);
  }
  if (batch) {
    batch->cancel(touch_comm);
  }
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::queueCoalescedOp(
    std::string_view coll_name,
    cudaStream_t stream,
    std::chrono::milliseconds timeout,
    std::vector<at::Tensor> retained_tensors,
    bool host_blocking,
    bool flush_after,
    NcclLaunchFn launch,
    PostCopyFn post_copy) {
  TORCH_INTERNAL_ASSERT(coalescing_batch_ != nullptr);
  return coalescing_batch_->addOp(
      coll_name,
      stream,
      timeout,
      std::move(retained_tensors),
      host_blocking,
      flush_after,
      std::move(launch),
      std::move(post_copy));
}

void ProcessGroupNCCL::addCoalescedPostCopy(
    std::vector<at::Tensor> write_tensors,
    PostCopyFn post_copy) {
  TORCH_INTERNAL_ASSERT(coalescing_batch_ != nullptr);
  coalescing_batch_->addPostCopy(
      std::move(write_tensors), std::move(post_copy));
}

ncclRedOp_t ProcessGroupNCCL::retainCoalescedRedOp(RedOpRAII&& op) {
  TORCH_INTERNAL_ASSERT(coalescing_batch_ != nullptr);
  return coalescing_batch_->retainRedOp(std::move(op));
}

void ProcessGroupNCCL::setWorkOutputs(
    const c10::intrusive_ptr<::c10d::Work>& work,
    std::vector<at::Tensor> outputs) {
  if (coalescing_batch_) {
    coalescing_batch_->setSingleOpOutputs(outputs);
    static_cast<CoalescedOpWork&>(*work).setOutputs(std::move(outputs));
  } else {
    static_cast<WorkNCCL&>(*work).setOutputs(std::move(outputs));
  }
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::runCoalescedOp(
    std::string_view coll_name,
    std::vector<at::Tensor> outputs,
    c10::function_ref<void()> issue_ops) {
  if (coalescing_batch_) {
    auto& batch = *coalescing_batch_;
    batch.setInCoalescedOp(true);
    auto reset = c10::make_scope_exit([&] { batch.setInCoalescedOp(false); });
    issue_ops();
    reset.release();
    batch.setInCoalescedOp(false);
    return batch.finishLogicalCoalescedOp(
        coll_name, std::move(outputs), sequence_number_, batch.maxTimeout());
  }

  auto batch = std::make_shared<CoalescedBatch>(this);
  {
    std::lock_guard<std::mutex> lock(coalescing_mutex_);
    coalescing_batch_ = batch;
  }
  // Match pre-existing standalone *_coalesced failure behavior: tensors already
  // validated and queued before a failing tensor are still launched.
  auto launch_issued = c10::make_scope_exit([&] {
    {
      std::lock_guard<std::mutex> lock(coalescing_mutex_);
      coalescing_batch_.reset();
    }
    if (!batch->empty()) {
      try {
        batch->issue(coll_name);
      } catch (const std::exception& e) {
        TC_LOG(ERROR, this) << "Failed to end NCCL group: " << e.what();
      }
    }
  });
  issue_ops();
  launch_issued.release();
  {
    std::lock_guard<std::mutex> lock(coalescing_mutex_);
    coalescing_batch_.reset();
  }
  return batch->issue(coll_name, std::move(outputs));
}

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
