// Copyright (c) Meta Platforms, Inc. and affiliates.

#ifdef USE_C10D_NCCL

#include <torch/csrc/distributed/c10d/nccl2/WorkNCCL.hpp>

namespace c10d::nccl2 {

WorkNCCL::WorkStatus WorkNCCLQueue::garbageCollectLocked(
    std::vector<std::shared_ptr<WorkNCCL::State>>& finished) {
  WorkNCCL::WorkStatus last_status = WorkNCCL::WorkStatus::COMPLETED;

  // Keep popping completed elements until we hit an in-progress element
  // or the queue is empty
  // Use an iterator to safely remove empty queues while iterating
  auto it = stream_work_queues_.begin();
  while (it != stream_work_queues_.end()) {
    auto& work_queue = it->second;

    while (!work_queue.empty()) {
      auto& work = work_queue.front();

      // Use the checkStatus function to determine the work status
      WorkNCCL::WorkStatus status = work.state->checkStatus();

      if (status == WorkNCCL::WorkStatus::COMPLETED) {
        finished.push_back(work.state);
        completedInputTensors_.push(std::move(work.inputTensors));
        work_queue.pop();
        // Continue to the next element in the queue
      } else if (
          status == WorkNCCL::WorkStatus::TIMEDOUT ||
          status == WorkNCCL::WorkStatus::ERROR) {
        // Return the error status immediately
        finished.push_back(work.state);
        return status;
      } else {
        // NOT_STARTED or INPROGRESS - stop processing this queue
        last_status = status;
        break;
      }
    }

    // If the queue is now empty, remove it from the map
    if (work_queue.empty()) {
      it = stream_work_queues_.erase(it);
    } else {
      ++it;
    }
  }

  return last_status;
}

// Thread-safety: This method is called from the timeout watchdog thread while
// the main thread may be enqueuing work via enqueueWork(). The
// work_queues_mutex_ ensures proper synchronization - both garbageCollect() and
// enqueueWork() acquire the mutex before accessing stream_work_queues_.
WorkNCCL::WorkStatus WorkNCCLQueue::garbageCollect() {
  std::vector<std::shared_ptr<WorkNCCL::State>> finished;
  WorkNCCL::WorkStatus status = WorkNCCL::WorkStatus::COMPLETED;
  {
    std::lock_guard<std::mutex> lock(work_queues_mutex_);
    status = garbageCollectLocked(finished);
  }
  // Published with no queue lock held on purpose: a future callback may take a
  // lock of its own (the GIL, or c10d::FlightRecorderHook's), and holding
  // work_queues_mutex_ across it would put enqueueWork -- every collective on
  // this backend -- behind that wait.
  for (const auto& state : finished) {
    state->publishResult();
  }
  return status;
}

WorkNCCL::WorkStatus WorkNCCLQueue::finalize(
    std::vector<at::Tensor>* unfinishedInputs) {
  // Because this function is typically called after the timeout thread has
  // already joined, we might not need to lock here.  But doing the lock anyway,
  // as defensive programming, just in case someone moves the thread join order
  // later.  The cost of the lock itself should be small on modern linux systems
  // (uncontended locks are typically just an atomic operation).
  std::unique_lock<std::mutex> lock(work_queues_mutex_);

  // Initialize the status to COMPLETED to cover the case where the queue is
  // empty
  std::vector<std::shared_ptr<WorkNCCL::State>> finished;
  WorkNCCL::WorkStatus status = WorkNCCL::WorkStatus::COMPLETED;
  while (!stream_work_queues_.empty()) {
    status = garbageCollectLocked(finished);
    if (status == WorkNCCL::WorkStatus::ERROR ||
        status == WorkNCCL::WorkStatus::TIMEDOUT ||
        status == WorkNCCL::WorkStatus::COMPLETED) {
      break;
    }
  }

  // Works still queued on any stream will never finish once the communicator
  // is torn down; fail those not already terminal so their result futures
  // complete, as TIMEDOUT if the drain stopped on a timed-out work.
  const auto forced = status == WorkNCCL::WorkStatus::TIMEDOUT
      ? WorkNCCL::WorkStatus::TIMEDOUT
      : WorkNCCL::WorkStatus::ERROR;
  for (auto& [_, work_queue] : stream_work_queues_) {
    for (; !work_queue.empty(); work_queue.pop()) {
      auto& work = work_queue.front();
      auto& state = work.state;
      state->checkStatus();
      if (unfinishedInputs &&
          state->status() != WorkNCCL::WorkStatus::COMPLETED) {
        std::lock_guard<std::mutex> shelfLock(work.inputTensors->mutex);
        const auto& tensors = work.inputTensors->tensors;
        unfinishedInputs->insert(
            unfinishedInputs->end(), tensors.begin(), tensors.end());
      }
      state->setTerminalStatus(forced);
      // If it did not just complete, nothing else returns its timeout.
      state->releaseEphemeralTimeout();
      finished.push_back(state);
    }
  }

  // Clear all work queues and input tensors.
  //
  // NOTE: finalize MUST return without holding references to any work object,
  // otherwise it may leak object and cause side effects.
  stream_work_queues_.clear();
  std::queue<std::shared_ptr<WorkNCCL::InputTensorShelf>> completedInputTensors;
  completedInputTensors.swap(completedInputTensors_);
  lock.unlock();

  for (const auto& state : finished) {
    state->publishResult();
  }
  while (!completedInputTensors.empty()) {
    completedInputTensors.front()->clear();
    completedInputTensors.pop();
  }
  return status;
}

void WorkNCCLQueue::pinInputs(std::vector<at::Tensor> inputs) {
  if (inputs.empty()) {
    return;
  }
  static std::mutex pinnedMutex;
  static auto* pinned = new std::vector<at::Tensor>;
  std::lock_guard<std::mutex> lock(pinnedMutex);
  for (auto& tensor : inputs) {
    pinned->push_back(std::move(tensor));
  }
}

void WorkNCCLQueue::pinPendingInputs() {
  std::vector<at::Tensor> inputs;
  std::lock_guard<std::mutex> lock(work_queues_mutex_);
  // An abandoned communicator may still access these tensors after cancellation
  // or PG destruction. Copy references because a Work can clear its shelf.
  for (const auto& [_, queued_works] : stream_work_queues_) {
    for (auto queue = queued_works; !queue.empty(); queue.pop()) {
      const auto& work = queue.front();
      if (work.state->status() != WorkNCCL::WorkStatus::COMPLETED) {
        std::lock_guard<std::mutex> shelfLock(work.inputTensors->mutex);
        const auto& tensors = work.inputTensors->tensors;
        inputs.insert(inputs.end(), tensors.begin(), tensors.end());
      }
    }
  }
  pinInputs(std::move(inputs));
}

void WorkNCCLQueue::cancelPending() {
  std::lock_guard<std::mutex> lock(work_queues_mutex_);
  for (const auto& [_, queued_works] : stream_work_queues_) {
    // A copy: std::queue cannot be iterated.
    for (auto work_queue = queued_works; !work_queue.empty();
         work_queue.pop()) {
      const auto& state = work_queue.front().state;
      state->cancelledByReconfigure = true;
      // Work whose kernel has already finished still completes successfully.
      state->checkStatus();
      state->setTerminalStatus(
          WorkNCCL::WorkStatus::ERROR,
          "NCCL operation was cancelled by reconfigure()");
    }
  }
}

void WorkNCCLQueue::enqueueWork(
    const c10::intrusive_ptr<WorkNCCL>& work,
    cudaStream_t stream) {
  std::queue<std::shared_ptr<WorkNCCL::InputTensorShelf>> completedInputTensors;
  {
    std::lock_guard<std::mutex> lock(work_queues_mutex_);
    completedInputTensors.swap(completedInputTensors_);
    stream_work_queues_[stream].push({work->state_, work->inputTensors_});
  }
  while (!completedInputTensors.empty()) {
    completedInputTensors.front()->clear();
    completedInputTensors.pop();
  }
}

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
