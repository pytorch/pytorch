#pragma once

#ifdef USE_C10D_XCCL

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
#include <ATen/record_function.h>
#include <ATen/xpu/XPUEvent.h>
#include <c10/xpu/XPUStream.h>

#include <torch/csrc/distributed/c10d/Work.hpp>

namespace c10d::xccl2 {

class ProcessGroupXCCL;

// Pool of XPU events owned by a ProcessGroupXCCL. Kept separate from the
// backend so a work can drop its events after the backend is destroyed (user
// code may still hold an async handle when destroy_process_group() runs)
// without extending the backend's lifetime. Works hold it weakly.
class XcclEventPool {
 public:
  explicit XcclEventPool(size_t max_size, bool timing_enabled = false)
      : max_size_(max_size), timing_enabled_(timing_enabled) {}

  [[nodiscard]] std::unique_ptr<at::xpu::XPUEvent> get(bool timing_enabled);
  void put(std::unique_ptr<at::xpu::XPUEvent> event, bool timing_enabled);
  // Release pooled events at finalize() without waiting for works that are
  // still holding theirs.
  void clear();
  // Switches the pool to timing events, for Backend::enableCollectivesTiming().
  void enableTiming();
  bool timingEnabled() const;

 private:
  std::queue<std::unique_ptr<at::xpu::XPUEvent>> pool_;
  std::mutex mutex_;
  const size_t max_size_;
  std::atomic<bool> timing_enabled_;
};

// Health of a process group. The group and every WorkXCCL::State issued on it
// share one instance, so a work sees the group fail (as nccl2's work reads
// comm->getError()) without a pointer back to a group it may outlive.
enum class XcclCommState {
  NORMAL,
  ERROR,
  TIMEOUT,
};

// The backend identity a work still needs once it has been issued: the logging
// prefixes and the device whose current stream wait() orders against. Copied at
// construction, for the same lifetime reason as XcclEventPool. The accessors
// exist to satisfy the TC_LOG prefix helpers, which are templated on the comm.
struct XcclCommInfo {
  std::string name;
  int rank{};
  int size{};
  at::Device device{at::kXPU, 0};

  std::string_view getCommName() const {
    return name;
  }
  int getRank() const {
    return rank;
  }
};

// Work object for the XCCL TorchComms backend. Ported from torchcomms'
// TorchWorkXCCL, but rebased onto c10d::Work (upstream subclassed
// torchcomms::TorchWork). Completion is tracked with a pair of XPU events; the
// Future/result handling that the torchcomms BackendWrapper used to provide is
// folded in here (see setOutputs/getFuture). A work keeps no pointer to its
// backend: it can outlive it, so it snapshots the identity it needs and holds
// the event pool weakly.
//
// As in nccl2, the work queue tracks only the State and the input tensors, not
// the WorkXCCL itself, so it never keeps the output tensors alive: once the
// caller drops its handle, an output (e.g. an FSDP sharded gradient) is freed
// even if no further collective is issued on this process group.
class WorkXCCL : public c10d::Work {
 public:
  enum class WorkStatus {
    NOT_STARTED,
    INPROGRESS,
    COMPLETED,
    TIMEDOUT,
    ERROR,
  };

  WorkXCCL(
      ProcessGroupXCCL* comm,
      c10::xpu::XPUStream stream,
      std::chrono::milliseconds timeout_ms,
      const std::vector<at::Tensor>& inputTensors);
  WorkXCCL(
      ProcessGroupXCCL* comm,
      c10::xpu::XPUStream stream,
      std::chrono::milliseconds timeout_ms,
      at::Tensor inputTensor);
  ~WorkXCCL() override;

  WorkXCCL(const WorkXCCL&) = delete;
  WorkXCCL(WorkXCCL&&) = delete;
  WorkXCCL& operator=(const WorkXCCL&) = delete;
  WorkXCCL& operator=(WorkXCCL&&) = delete;

  // c10d::Work overrides.
  bool isCompleted() override;
  bool isSuccess() const override;
  std::exception_ptr exception() const override;
  bool wait(std::chrono::milliseconds timeout = kNoTimeout) override;
  void synchronize() override;
  // The base implementation uses the CUDA-only StreamBlock registry.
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
  uint64_t getSequencenumber() const override {
    return state_->seq;
  }

  std::chrono::milliseconds getTimeout() const override {
    return state_->timeout_ms;
  }

  WorkStatus status() const {
    return state_->status();
  }

  // Output tensors for result()/getFuture(). Set by the backend after issuing.
  void setOutputs(std::vector<at::Tensor> outputs) {
    outputs_ = std::move(outputs);
  }
  // The stream that last wrote the outputs, when the backend copied them on a
  // stream other than the collective's; getFuture() completes on it.
  void setOutputsStream(c10::xpu::XPUStream stream) {
    TORCH_INTERNAL_ASSERT(!future_, "setOutputsStream() after getFuture()");
    outputsStream_ = stream;
  }
  // Per-process-group collective counter of the op this work tracks; set by
  // the backend's createWork().
  void setSequenceNumber(uint64_t seq) {
    state_->seq = seq;
  }

  // A coalesced c10d op issues one work per tensor but returns a single handle.
  // The children are already tracked by the queue; the last work only takes
  // over their inputs so that waiting on it releases them.
  void setChildren(const std::vector<c10::intrusive_ptr<WorkXCCL>>& children);
  // getDuration() then measures from `first`'s start event.
  void setDurationStart(const WorkXCCL& first);
  // Orders this work's stream after each of `works` issued on another stream.
  void waitFor(const std::vector<c10::intrusive_ptr<WorkXCCL>>& works);

 protected:
  void recordStart(
      std::string_view coll_name,
      at::ArrayRef<at::Tensor> inputs = {});
  void recordEnd();

  friend class ProcessGroupXCCL;
  friend class WorkXCCLQueue;

 private:
  struct InputTensorShelf {
    explicit InputTensorShelf(std::vector<at::Tensor> tensors);
    void append(InputTensorShelf& other);
    void clear();

    std::mutex mutex;
    std::vector<at::Tensor> tensors;
  };

  // Everything the watchdog needs to track a work. Holds no tensors, so it is
  // safe to release on the watchdog thread.
  struct State {
    State(
        ProcessGroupXCCL* comm,
        c10::xpu::XPUStream stream,
        std::chrono::milliseconds timeout_ms);
    ~State();

    State(const State&) = delete;
    State(State&&) = delete;
    State& operator=(const State&) = delete;
    State& operator=(State&&) = delete;

    WorkStatus status() const {
      return status_.load(std::memory_order_acquire);
    }
    std::exception_ptr exception() const;
    // Also records the DistBackendError reported by exception() and wait().
    void setStatus(WorkStatus status);
    // Poll the XPU events and advance status; used by the GC queue + watchdog.
    // timeout, if set, overrides the work's own timeout.
    WorkStatus checkStatus(
        std::optional<std::chrono::milliseconds> timeout = std::nullopt);
    // Moves a work that is not terminal yet to `status`; used by
    // WorkXCCLQueue::finalize() for work that can no longer finish.
    void setStatusIfPending(WorkStatus status);
    // Completes future_work_result once status() is terminal. checkStatus()
    // only advances the status, so the queue can poll under its lock and
    // publish after releasing it.
    void publishResult();

    XcclCommInfo comm_info;
    std::shared_ptr<const std::atomic<XcclCommState>> comm_state;
    std::weak_ptr<XcclEventPool> event_pool;
    // Fixed at construction so the events go back to the pool only if it is
    // still in the same timing mode.
    bool timing_enabled{false};
    std::unique_ptr<at::xpu::XPUEvent> start_event;
    std::unique_ptr<at::xpu::XPUEvent> end_event;
    c10::xpu::XPUStream stream; // not owned by this class
    std::chrono::milliseconds timeout_ms;
    uint64_t seq{0};
    const std::chrono::steady_clock::time_point create_time;

    std::atomic<WorkStatus> status_{WorkStatus::NOT_STARTED};
    // Guards checkStatus() and setStatusIfPending(), the only writers of
    // status_.
    std::mutex check_status_mutex;
    mutable std::mutex exception_mutex;
    std::exception_ptr exception_ptr;
    c10::intrusive_ptr<c10::ivalue::Future> future_work_result;
    std::atomic<bool> result_published{false};
  };

  struct TrackedWork {
    std::shared_ptr<State> state;
    std::shared_ptr<InputTensorShelf> inputTensors;
  };

  // Poll the XPU events, advance status and publish the result once terminal.
  WorkStatus checkStatus(
      std::optional<std::chrono::milliseconds> timeout = std::nullopt);
  void recordFunctionStart(
      std::string_view coll_name,
      at::ArrayRef<at::Tensor> inputs);
  // Make the current stream wait on the work's end event (the c10d "wait"
  // semantics for accelerator work: order subsequent current-stream ops after
  // this collective).
  void synchronizeInternal();

  std::shared_ptr<State> state_;
  // For a coalesced handle, the first child's state: getDuration() measures
  // from its start event, as nccl2 does. Holding it keeps that event alive.
  std::shared_ptr<const State> duration_start_state_;
  std::shared_ptr<InputTensorShelf> inputTensors_;
  std::vector<at::Tensor> outputs_;
  std::optional<at::RecordFunction> recordFunction_;
  c10::intrusive_ptr<c10::ivalue::Future> future_;
  std::optional<c10::xpu::XPUStream> outputsStream_;

  // Set by barrierImpl() for a synchronous barrier: synchronizeInternal() then
  // also host-blocks on the current stream. The stock XPU backend blocks inside
  // barrier() itself; here it happens on wait().
  bool hostBlocking_{false};
};

class WorkXCCLQueue {
 public:
  WorkXCCLQueue() = default;
  ~WorkXCCLQueue() = default;

  WorkXCCL::WorkStatus garbageCollect();
  // Finalize function can only be called from the main thread
  WorkXCCL::WorkStatus finalize();
  void enqueueWork(
      const c10::intrusive_ptr<WorkXCCL>& work,
      c10::xpu::XPUStream stream);
  bool empty();

 private:
  // States that reached a terminal status are appended to `finished`, so the
  // caller can publish their results after releasing work_queues_mutex_.
  WorkXCCL::WorkStatus garbageCollectLocked(
      std::vector<std::shared_ptr<WorkXCCL::State>>& finished);
  void clearCompletedInputTensors();
  std::unordered_map<c10::xpu::XPUStream, std::queue<WorkXCCL::TrackedWork>>
      stream_work_queues_;
  // Inputs of completed work are parked here so that the tensor references
  // are released by a caller thread rather than by the watchdog that runs
  // garbageCollect(); see WorkXCCLQueue.cpp.
  std::queue<std::shared_ptr<WorkXCCL::InputTensorShelf>>
      completedInputTensors_;
  std::mutex work_queues_mutex_;
};

} // namespace c10d::xccl2

#endif // USE_C10D_XCCL
