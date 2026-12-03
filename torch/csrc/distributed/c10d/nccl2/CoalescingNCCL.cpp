// Copyright (c) Meta Platforms, Inc. and affiliates.

#ifdef USE_C10D_NCCL

#include <torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp>

#include <c10/cuda/CUDAGuard.h>
#include <c10/util/ScopeExit.h>
#include <torch/csrc/distributed/c10d/nccl2/Logging.hpp>

#include <utility>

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

ProcessGroupNCCL::CoalescingGuard::CoalescingGuard(ProcessGroupNCCL& pg) {
  if (!pg.coalescing_active_ && !pg.time_estimate_active_) {
    pg.coalescing_active_ = true;
    owner_ = &pg;
  }
}

ProcessGroupNCCL::CoalescingGuard::~CoalescingGuard() {
  if (owner_) {
    owner_->closeCoalescing();
  }
}

void ProcessGroupNCCL::CoalescingGuard::finish() {
  if (auto* pg = std::exchange(owner_, nullptr)) {
    pg->endCoalescedGroup();
  }
}

void ProcessGroupNCCL::endCoalescedGroup() {
  TORCH_INTERNAL_ASSERT(coalescing_active_);
  coalescing_active_ = false;
  if (!nccl_group_active_) {
    return;
  }
  nccl_group_active_ = false;
  auto participants = std::exchange(pending_works_, {});
  auto configs = std::exchange(coalescing_configs_, {});
  auto complete_futures = c10::make_scope_exit([&] {
    for (const auto& work : participants) {
      work->finishCoalescedWork();
    }
  });
  c10::cuda::CUDAGuard guard(device_);
  TORCH_CHECK_WITH(
      DistBackendError,
      getError() == ::c10d::ErrorType::SUCCESS,
      "NCCL coalescing window was cancelled");
  const auto result = nccl_api_->groupEnd();
  const auto issued_at = std::chrono::steady_clock::now();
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
  const auto comm_error = getError();
  if (comm_error != ::c10d::ErrorType::SUCCESS) {
    fail(
        comm_error == ::c10d::ErrorType::TIMEOUT
            ? WorkNCCL::WorkStatus::TIMEDOUT
            : WorkNCCL::WorkStatus::ERROR);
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
    C10_THROW_ERROR(DistBackendError, "NCCL coalescing window was cancelled");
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
  std::exception_ptr copy_error;
  for (const auto& work : participants) {
    if (!work->acceptedInGroup_) {
      work->state_->setTerminalStatus(WorkNCCL::WorkStatus::ERROR);
      continue;
    }
    try {
      work->runOutputCopies();
    } catch (...) {
      if (!copy_error) {
        copy_error = std::current_exception();
      }
      work->recordEnd();
      continue;
    }
    work->recordEnd();
    if (!work->outputCopyFailed_) {
      enqueueWork(work, work->state_->stream);
    }
  }
  if (copy_error) {
    std::rethrow_exception(copy_error);
  }
  TORCH_CHECK_WITH(
      DistBackendError,
      getError() == ::c10d::ErrorType::SUCCESS,
      "NCCL coalescing window was cancelled");
}

void ProcessGroupNCCL::closeCoalescing() noexcept {
  coalescing_active_ = false;
  if (!time_estimate_active_) {
    coalescing_configs_.clear();
  }
  if (!std::exchange(nccl_group_active_, false)) {
    return;
  }
  // A partially issued native group cannot be submitted during teardown.
  auto expected = CommState::NORMAL;
  comm_state_.compare_exchange_strong(expected, CommState::ERROR);
  try {
    for (const auto& work : std::exchange(pending_works_, {})) {
      work->finishCoalescedWork();
    }
  } catch (const std::exception& e) {
    TC_LOG(ERROR, this) << "Failed to release coalesced works: " << e.what();
  }
}

void ProcessGroupNCCL::startCoalescing() {
  TORCH_CHECK(
      !coalescing_active_,
      "startCoalescing called while a batch is already active");
  TORCH_CHECK(!time_estimate_active_, "Cannot coalesce during time estimation");
  coalescing_active_ = true;
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::endCoalescing() {
  TORCH_CHECK(
      coalescing_active_,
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
  work->finishProfiling();
  enqueueWork(work, stream);
  return work;
}

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
