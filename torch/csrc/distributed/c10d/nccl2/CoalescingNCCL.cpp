// Copyright (c) Meta Platforms, Inc. and affiliates.

#ifdef USE_C10D_NCCL

#include <torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp>

#include <c10/cuda/CUDAGuard.h>
#include <c10/util/ScopeExit.h>
#include <torch/csrc/distributed/c10d/nccl2/Logging.hpp>

namespace c10d::nccl2 {
namespace {

class CompletedWork : public ::c10d::Work {
 public:
  bool isCompleted() override {
    return true;
  }
  bool isSuccess() const override {
    return true;
  }
  bool wait(std::chrono::milliseconds /*timeout*/ = kNoTimeout) override {
    return true;
  }
  void synchronize() override {}
  std::vector<at::Tensor> result() override {
    return {};
  }
  bool hasFutureResult() const override {
    return true;
  }
  c10::intrusive_ptr<c10::ivalue::Future> getFutureResult() override {
    auto result =
        c10::make_intrusive<c10::ivalue::Future>(c10::AnyEnumType::get());
    result->markCompleted(
        c10::IValue(static_cast<uint8_t>(::c10d::WorkResult::SUCCESS)));
    return result;
  }
};

} // namespace

void ProcessGroupNCCL::endCoalescedGroup() {
  TORCH_INTERNAL_ASSERT(coalescing_depth_ > 0);
  if (--coalescing_depth_) {
    return;
  }
  auto cleanup = c10::make_scope_exit([&] {
    pending_works_.clear();
    issued_works_ = 0;
    coalescing_configs_.clear();
  });
  flushCoalescedGroup();
  TORCH_CHECK_WITH(
      DistBackendError,
      pending_works_.empty() || getError() == ::c10d::ErrorType::SUCCESS,
      "NCCL coalescing window was cancelled");
}

void ProcessGroupNCCL::flushCoalescedGroup() {
  if (!nccl_group_active_ || time_estimate_active_) {
    return;
  }
  c10::cuda::CUDAGuard guard(device_);
  TORCH_CHECK_WITH(
      DistBackendError,
      getError() == ::c10d::ErrorType::SUCCESS,
      "NCCL coalescing window was cancelled");
  finishCoalescedGroup(nccl_api_->groupEnd());
}

std::optional<ncclResult_t> ProcessGroupNCCL::
    endCoalescedGroupForCancellation() {
  // Native group state is thread-local. A watchdog can still abort the
  // communicator, but cannot end the issuer's group on its behalf.
  if (native_group_thread_.load() != std::this_thread::get_id()) {
    return std::nullopt;
  }
#ifdef NCCL_SIM_INFO_INITIALIZER
  c10::cuda::CUDAGuard guard(device_);
  ncclSimInfo_t info = NCCL_SIM_INFO_INITIALIZER;
  auto result = nccl_api_->groupSimulateEnd(&info);
  nccl_group_active_ = false;
  native_group_thread_ = std::thread::id{};
  return result;
#else
  return std::nullopt;
#endif
}

void ProcessGroupNCCL::cancelCoalescing() {
  TORCH_INTERNAL_ASSERT(coalescing_depth_ > 0);
  if (--coalescing_depth_) {
    return;
  }
  auto cleanup = c10::make_scope_exit([&] {
    pending_works_.clear();
    issued_works_ = 0;
    coalescing_configs_.clear();
    time_estimate_active_ = false;
  });
  if (nccl_group_active_) {
    auto result = endCoalescedGroupForCancellation();
    TORCH_CHECK(result.has_value(), "NCCL cannot discard this open group");
    finishCoalescedGroup(*result, /*simulated=*/true, /*cancelled=*/true);
  }
}

void ProcessGroupNCCL::cancelCoalescedGroupNoThrow() noexcept {
  try {
    cancelCoalescing();
  } catch (const std::exception& e) {
    TC_LOG(ERROR, this) << "Failed to cancel NCCL coalescing: " << e.what();
  }
}

void ProcessGroupNCCL::finishCoalescedGroup(
    ncclResult_t result,
    bool simulated,
    bool cancelled) {
  const auto issued_at = std::chrono::steady_clock::now();
  nccl_group_active_ = false;
  native_group_thread_ = std::thread::id{};
  std::vector<c10::intrusive_ptr<WorkNCCL>> participants(
      pending_works_.begin() + static_cast<std::ptrdiff_t>(issued_works_),
      pending_works_.end());
  issued_works_ = pending_works_.size();
  auto collect_failures = c10::make_scope_exit([&] {
    for (const auto& work : participants) {
      const auto status = work->status();
      if (status == WorkNCCL::WorkStatus::ERROR ||
          status == WorkNCCL::WorkStatus::TIMEDOUT) {
        work->state_->releaseEphemeralTimeout();
        work->state_->publishResult();
      }
    }
  });
  auto configs = std::move(coalescing_configs_);
  coalescing_configs_.clear();
  auto timeout = participants.empty() ? options_c10d_->timeout
                                      : participants.front()->getTimeout();
  for (const auto& work : participants) {
    work->state_->workStartTime = issued_at;
    timeout = std::min(timeout, work->getTimeout());
  }
  const auto fail = [&](WorkNCCL::WorkStatus status) {
    for (const auto& work : participants) {
      work->state_->setTerminalStatus(status);
    }
  };
  if (getError() != ::c10d::ErrorType::SUCCESS) {
    fail(WorkNCCL::WorkStatus::ERROR);
    if (nccl_comm_) {
      waitForNcclCompletion(
          *nccl_api_,
          nccl_comm_,
          result,
          options_c10d_->timeout,
          "NCCL GroupEnd failed after revoke");
    } else {
      // Native abort already joined the nonblocking group job.
      if (result != ncclInProgress) {
        NCCL_CHECK_IGNORE(
            nccl_api_, result, "NCCL GroupEnd failed after abort");
      }
    }
    return;
  }
  const auto on_failure = [&](WorkNCCL::WorkStatus status) {
    if (result == ncclInProgress) {
      try {
        handleBlockingWaitFailure(status, reconfigure_uuid_);
      } catch (const std::exception& e) {
        TC_LOG(ERROR, this)
            << "Failed to cancel coalesced launch: " << e.what();
      }
    }
    fail(status);
  };
  try {
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - issued_at);
    waitForNcclCompletion(
        *nccl_api_,
        nccl_comm_,
        result,
        timeout - elapsed,
        "NCCL GroupEnd failed");
  } catch (const c10::DistBackendError&) {
    on_failure(WorkNCCL::WorkStatus::TIMEDOUT);
    throw;
  } catch (...) {
    on_failure(WorkNCCL::WorkStatus::ERROR);
    throw;
  }
  if (cancelled) {
    for (const auto& work : participants) {
      work->recordTensorStreams();
    }
    fail(WorkNCCL::WorkStatus::ERROR);
    return;
  }
  std::exception_ptr copy_error;
  for (const auto& work : participants) {
    if (!work->acceptedInGroup_) {
      work->state_->setTerminalStatus(WorkNCCL::WorkStatus::ERROR);
      continue;
    }
    if (!simulated) {
      try {
        work->runOutputCopies();
      } catch (...) {
        if (!copy_error) {
          copy_error = std::current_exception();
        }
        work->recordEnd();
        continue;
      }
    }
    work->recordEnd();
    if (!work->outputCopyFailed_) {
      enqueueWork(work, work->state_->stream);
    }
  }
  if (copy_error) {
    std::rethrow_exception(copy_error);
  }
}

void ProcessGroupNCCL::closeCoalescing() {
  if (coalescing_depth_) {
    coalescing_depth_ = 1;
    cancelCoalescedGroupNoThrow();
  }
}

void ProcessGroupNCCL::startCoalescing() {
  TORCH_CHECK(
      coalescing_depth_ == 0,
      "startCoalescing called while a batch is already active");
  ++coalescing_depth_;
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::endCoalescing() {
  TORCH_CHECK(
      coalescing_depth_ == 1,
      "endCoalescing called without a matching startCoalescing");
  auto works = pending_works_;
  endCoalescedGroup();
  if (works.empty()) {
    return c10::make_intrusive<CompletedWork>();
  }
  if (works.size() == 1 || works.back()->coalescedSize_ == works.size()) {
    return works.back();
  }

  // A fresh work rather than one of the ops' own, whose duration and
  // completion must stay per op. It runs on internal_stream_ if any op ran
  // off the current stream (async or on a side stream), so the current stream
  // is not made to wait, and waits for every op issued on another stream, so
  // it completes after every op in the window. It is enqueued so the watchdog
  // completes its result future.
  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t current = at::cuda::getCurrentCUDAStream(device_.index());
  bool off_current =
      std::any_of(works.begin(), works.end(), [&](const auto& w) {
        return internal_stream_ && w->state_->stream.stream() != current;
      });
  cudaStream_t stream = getOperationStream(off_current);
  auto timeout = works.front()->getTimeout();
  for (const auto& w : works) {
    timeout = std::max(timeout, w->getTimeout());
  }
  auto work = c10::make_intrusive<WorkNCCL>(
      this, stream, timeout, std::vector<at::Tensor>{});
  work->setSequenceNumber(works.back()->getSequencenumber());
  work->setDurationStart(*works.front());
  // Under graph capture nothing else may hold the inputs once the caller drops
  // the ops' works.
  work->retainInputs(works);
  work->recordStart("coalesced");
  work->waitFor(works);
  work->recordEnd();
  enqueueWork(work, stream);
  return work;
}

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
