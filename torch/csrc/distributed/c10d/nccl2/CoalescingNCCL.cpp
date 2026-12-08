// Copyright (c) Meta Platforms, Inc. and affiliates.

#ifdef USE_C10D_NCCL

#include <torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp>

#include <c10/cuda/CUDAGuard.h>
#include <c10/util/ScopeExit.h>
#include <torch/csrc/distributed/c10d/nccl2/Logging.hpp>

#include <tuple>
#include <utility>

namespace c10d::nccl2 {

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::runCoalesced(
    c10::function_ref<c10::intrusive_ptr<::c10d::Work>()> issue) {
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
  // Leave the window on every path. If the group is not submitted, this also
  // fails the works that are still queued.
  auto close = c10::make_scope_exit([&] { closeCoalescing(); });
  if (nccl_group_active_) {
    // After an abort or revoke the group must not launch.
    TORCH_CHECK_WITH(
        DistBackendError,
        getError() == ::c10d::ErrorType::SUCCESS,
        "NCCL coalescing window was not launched: the communicator failed");
    nccl_group_active_ = false;
    c10::cuda::CUDAGuard guard(device_);
    auto timeout = options_c10d_->timeout;
    for (const auto& work : pending_works_) {
      timeout = std::min(timeout, work->getTimeout());
    }
    waitForNcclOperation(
        nccl_api_->groupEnd(), timeout, "NCCL GroupEnd failed");
  }
  // The kernels are queued, so each work's end event is now meaningful. A
  // failed copy is raised once every work has reached the watchdog.
  auto works = std::exchange(pending_works_, {});
  std::exception_ptr copy_error;
  for (const auto& work : works) {
    work->state_->workStartTime = std::chrono::steady_clock::now();
    try {
      work->runOutputCopies();
    } catch (...) {
      copy_error = copy_error ? copy_error : std::current_exception();
    }
    work->recordEnd();
    work->state_->queuedInGroup = false;
    enqueueWork(work, work->state_->stream);
  }
  if (copy_error) {
    std::rethrow_exception(copy_error);
  }
  return works;
}

void ProcessGroupNCCL::closeCoalescing() noexcept {
  coalescing_active_ = false;
  // A group whose communicator was aborted or revoked cannot be ended.
  if (std::exchange(nccl_group_active_, false) &&
      getError() == ::c10d::ErrorType::SUCCESS) {
    // NCCL launches nothing from a group in which it rejected a call, and a
    // send without a communicator is rejected without touching one.
    std::ignore = nccl_api_->send(nullptr, 0, ncclInt8, 0, nullptr, nullptr);
    std::ignore = nccl_api_->groupEnd();
    // NCCL does not undo all it did for the operations it had accepted (a
    // nonblocking communicator is left in error, a first send or receive half
    // connected), so the communicator goes with them.
    ncclResult_t state = ncclSuccess;
    std::ignore = nccl_api_->commGetAsyncError(nccl_comm_, &state);
    if (state != ncclSuccess || !pending_works_.empty()) {
      try {
        abort();
      } catch (const std::exception& e) {
        TC_LOG(ERROR, this) << "Failed to abort a dropped window: " << e.what();
      }
    }
  }
  group_configs_.clear();
  for (const auto& work : std::exchange(pending_works_, {})) {
    try {
      work->failQueued();
    } catch (const std::exception& e) {
      TC_LOG(ERROR, this) << "Failed to fail a cancelled work: " << e.what();
    }
  }
}

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
