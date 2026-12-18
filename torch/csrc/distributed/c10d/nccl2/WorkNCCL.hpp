// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#ifdef USE_C10D_NCCL

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/record_function.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <torch/csrc/distributed/c10d/Work.hpp>

namespace c10d::nccl2 {

class ProcessGroupNCCL;

// Kept separate from ProcessGroupNCCL so a Work can safely drop its events
// after the process group is destroyed without extending the group's lifetime.
class NCCLEventPool {
 public:
  NCCLEventPool(bool cacheEnabled, bool timingEnabled, size_t maxSize);

  std::unique_ptr<at::cuda::CUDAEvent> getEvent(bool timingEnabled);
  void returnEvent(
      std::unique_ptr<at::cuda::CUDAEvent> event,
      bool timingEnabled);
  void clear();
  void enableTiming();
  bool timingEnabled() const;

 private:
  std::mutex event_pool_mutex_;
  std::queue<std::unique_ptr<at::cuda::CUDAEvent>> event_pool_;
  const bool event_cache_enabled_;
  const size_t max_event_pool_size_;
  std::atomic<bool> timing_enabled_;
};

// Work object for the NCCL TorchComms backend. Ported from torchcomms'
// WorkNCCL, but rebased onto c10d::Work (upstream subclassed
// torchcomms::TorchWork). Completion is tracked with a pair of CUDA events;
// the Future/result handling that BackendWrapper::WorkWrapper used to provide
// is folded in here (see setOutputs/getFuture). The back-pointer to the owning
// backend is non-owning: finalize() completes pending work before destroying
// the backend, while the event pool is independently lifetime-safe for a
// completed caller-owned Work that outlives the backend.
class WorkNCCL : public c10d::Work {
 public:
  enum class WorkStatus {
    NOT_STARTED,
    INPROGRESS,
    COMPLETED,
    TIMEDOUT,
    ERROR,
  };

  WorkNCCL(
      ProcessGroupNCCL* comm,
      cudaStream_t stream,
      std::chrono::milliseconds timeout_ms,
      const std::vector<at::Tensor>& inputTensors);
  WorkNCCL(
      ProcessGroupNCCL* comm,
      cudaStream_t stream,
      std::chrono::milliseconds timeout_ms,
      at::Tensor inputTensor);
  ~WorkNCCL() override;

  WorkNCCL(const WorkNCCL&) = delete;
  WorkNCCL(WorkNCCL&&) = delete;
  WorkNCCL& operator=(const WorkNCCL&) = delete;
  WorkNCCL& operator=(WorkNCCL&&) = delete;

  // c10d::Work overrides.
  bool isCompleted() override;
  bool isSuccess() const override;
  std::exception_ptr exception() const override;
  bool wait(std::chrono::milliseconds timeout = kNoTimeout) override;
  void synchronize() override;
  // Work::blockCurrentStream() releases the stream from a future callback, and
  // getFuture() completes the future before the collective ends.
  void blockCurrentStream() override {
    synchronize();
  }
  std::vector<at::Tensor> result() override;
  c10::intrusive_ptr<c10::ivalue::Future> getFuture() override;
  c10::intrusive_ptr<c10::ivalue::Future> getFutureResult() override;
  bool hasFutureResult() const override {
    return true;
  }
  float getDuration() const override;
  uint64_t getSequencenumber() const override;

  std::chrono::milliseconds getTimeout() const override;
  WorkStatus status() const;

  // Output tensors for result()/getFuture(). Set by the backend after issuing.
  void setOutputs(std::vector<at::Tensor> outputs) {
    outputs_ = std::move(outputs);
  }
  // Stream that wrote outputs_ after the collective, when not the work's own
  // stream. getFuture() completes on it, so set it before the first call.
  void setOutputsStream(at::cuda::CUDAStream stream) {
    TORCH_INTERNAL_ASSERT(!future_, "setOutputsStream() after getFuture()");
    outputsStream_ = stream;
  }
  void setChildren(std::vector<c10::intrusive_ptr<WorkNCCL>> children);
  // Makes getDuration() measure from where first's duration starts.
  void setDurationStart(const WorkNCCL& first);
  // Per-process-group collective counter of the op this work tracks; set by
  // the backend's createWork().
  virtual void setSequenceNumber(uint64_t seq);
  void setOwnedEphemeralTimeout(std::chrono::milliseconds timeout);
  void setHostBlocking(bool host_blocking);

 protected:
  // Records the start event and opens a "nccl:<coll_name>" profiler event.
  // `inputs` supply its shapes; empty falls back to the retained inputs.
  virtual void recordStart(
      std::string_view coll_name,
      at::ArrayRef<at::Tensor> inputs = {});
  virtual void recordEnd();
  // Copies a result into the caller's tensor after the collective.
  virtual void copyOutput(const at::Tensor& dst, const at::Tensor& src);
  // Completes the future that getFuture() has created.
  virtual void completeFuture();

  friend class ProcessGroupNCCL;
  friend class WorkNCCLQueue;
  friend class WindowNCCL;
  friend class CoalescedOpWork;
  friend class CoalescingBatchWork;

 private:
  struct Events {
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
  struct InputTensorShelf {
    explicit InputTensorShelf(std::vector<at::Tensor> tensors);
    void append(InputTensorShelf& other);
    void clear();

    std::mutex mutex;
    std::vector<at::Tensor> tensors;
  };
  struct State {
    State(
        ProcessGroupNCCL* comm,
        cudaStream_t stream,
        std::chrono::milliseconds timeout);

    WorkStatus status() const;
    std::exception_ptr exception() const;
    bool setTerminalStatus(
        WorkStatus status,
        const std::optional<std::string>& message = std::nullopt);
    // Returns ownedEphemeralTimeout to the comm, at most once.
    void releaseEphemeralTimeout();
    WorkStatus checkStatus(
        std::optional<std::chrono::milliseconds> timeout = std::nullopt);
    // Completes futureWorkResult once status() is terminal. checkStatus()
    // only advances the status, so the queue can poll under its lock and
    // publish after releasing it.
    void publishResult();
    float getDuration();
    float getDuration(const Events& startEvents);

    ProcessGroupNCCL* comm;
    int64_t reconfigureUuid;
    bool blockingWait;
    at::cuda::CUDAStream stream;
    std::chrono::steady_clock::time_point workStartTime;
    std::chrono::milliseconds timeout;
    std::chrono::milliseconds ownedEphemeralTimeout{0};
    std::atomic<bool> ephemeralTimeoutReleased{false};
    bool timingEnabled;
    uint64_t seq{0};
    std::shared_ptr<Events> events;
    std::mutex durationMutex;
    std::shared_ptr<Events> durationStartEvents;
    // End events for the other streams a coalescing batch launched on,
    // which this work's stream waits on. They live here, not on the batch,
    // so graph capture retains them with the rest of the state.
    std::vector<std::shared_ptr<Events>> joinEvents;
    mutable std::mutex terminalStatusMutex;
    std::atomic<WorkStatus> workStatus{WorkStatus::NOT_STARTED};
    std::exception_ptr workException;
    c10::intrusive_ptr<c10::ivalue::Future> futureWorkResult;
    std::atomic<bool> resultPublished{false};
    bool hostBlocking{false};
    std::atomic<bool> cancelledByReconfigure{false};
  };
  struct TrackedWork {
    std::shared_ptr<State> state;
    std::shared_ptr<InputTensorShelf> inputTensors;
  };

  // Poll the CUDA events, advance status and publish the result once terminal.
  WorkStatus checkStatus(
      std::optional<std::chrono::milliseconds> timeout = std::nullopt);
  void recordFunctionStart(
      std::string_view coll_name,
      at::ArrayRef<at::Tensor> inputs);
  // Make the current stream wait on the work's end event (the c10d "wait"
  // semantics for CUDA work: order subsequent current-stream ops after this).
  void synchronizeInternal();

 protected:
  // Shares another work's completion state: a coalescing window's
  // per-operation handles all complete with their batch.
  explicit WorkNCCL(std::shared_ptr<State> state);

 private:
  std::shared_ptr<State> state_;
  std::shared_ptr<InputTensorShelf> inputTensors_;
  std::vector<at::Tensor> outputs_;
  std::optional<at::RecordFunction> recordFunction_;
  c10::intrusive_ptr<c10::ivalue::Future> future_;
  // Issuance is serialized but work access isn't, and a coalescing window
  // can close on one thread while another asks for the future. Recursive,
  // because a future callback may ask for it again.
  std::recursive_mutex futureMutex_;
  bool futureClaimed_ = false;
  std::optional<at::cuda::CUDAStream> outputsStream_;
};

class WorkNCCLQueue {
 public:
  WorkNCCLQueue() = default;
  ~WorkNCCLQueue() = default;

  WorkNCCL::WorkStatus garbageCollect();
  // Finalize function can only be called from the main thread
  WorkNCCL::WorkStatus finalize();
  // Cancels the queued work that has not completed; finalize() dequeues it.
  void cancelPending();
  void enqueueWork(
      const c10::intrusive_ptr<WorkNCCL>& work,
      cudaStream_t stream);

 private:
  // finished collects the states found terminal, so the caller can publish
  // their results after dropping work_queues_mutex_.
  WorkNCCL::WorkStatus garbageCollectLocked(
      std::vector<std::shared_ptr<WorkNCCL::State>>& finished);
  std::unordered_map<cudaStream_t, std::queue<WorkNCCL::TrackedWork>>
      stream_work_queues_;
  std::queue<std::shared_ptr<WorkNCCL::InputTensorShelf>>
      completedInputTensors_;
  std::mutex work_queues_mutex_;
};

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
