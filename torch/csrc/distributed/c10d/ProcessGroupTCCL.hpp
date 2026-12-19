#pragma once

#ifdef USE_C10D_TCCL

#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/core/ivalue.h>
#include <c10/macros/Macros.h>

#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <torch/csrc/distributed/c10d/Types.hpp>
#include <torch/csrc/distributed/c10d/Work.hpp>

namespace c10d {

constexpr const char* TCCL_BACKEND_NAME = "tccl";

// Forward declaration - definition in TCCLUtils.hpp (transport layer).
class TCCLConnection;
class TCCLSharedBuffer;
class TCCLEngine;

class TORCH_API ProcessGroupTCCL : public Backend {
 public:
  // Thin Work subclass. Completion state (mutex_, cv_, completed_,
  // exception_) is owned by the Work base class. Use finishWork(eptr) to
  // signal completion.
  class TORCH_API TCCLWork : public Work {
   public:
    TCCLWork(OpType opType, uint64_t seq, std::vector<at::Tensor> outputs = {});

    uint64_t getSequencenumber() const override {
      return seq_;
    }

    c10::intrusive_ptr<c10::ivalue::Future> getFuture() override {
      return future_;
    }

    // Public completion entry point (the worker lambda calls this).
    void finishWork(std::exception_ptr exception = nullptr) {
      if (exception) {
        future_->setError(exception);
      } else {
        future_->markCompleted(c10::IValue(outputs_));
      }
      finish(std::move(exception));
    }

   private:
    const uint64_t seq_;
    std::vector<at::Tensor> outputs_;
    c10::intrusive_ptr<c10::ivalue::Future> future_;
  };

  enum class Topology { Mesh, Ring };

  struct TORCH_API Options : Backend::Options {
    explicit Options(
        std::chrono::milliseconds timeout = kBackendDefaultTimeout);

    static c10::intrusive_ptr<Options> create(
        std::chrono::milliseconds timeout = kBackendDefaultTimeout) {
      return c10::make_intrusive<Options>(timeout);
    }

    // Name of the RDMA device as exposed by librdma (e.g. "rdma_en2").
    std::string device_name;

    // (multi-wire is not yet supported).
    int num_wires{1};
    Topology topology{Topology::Mesh};
  };

  explicit ProcessGroupTCCL(
      const c10::intrusive_ptr<Store>& store,
      int rank,
      int size,
      c10::intrusive_ptr<Options> options = Options::create());

  ~ProcessGroupTCCL() override;

  const std::string getBackendName() const override {
    return std::string(TCCL_BACKEND_NAME);
  }

  c10::intrusive_ptr<Options> getOptions() {
    return options_;
  }

  c10::intrusive_ptr<Backend::Options> getBackendOptions() override {
    return c10::static_intrusive_pointer_cast<Backend::Options>(options_);
  }

  void setTimeout(std::chrono::milliseconds timeout) override {
    options_->timeout = timeout;
  }

  c10::intrusive_ptr<Work> barrier(
      const BarrierOptions& opts = BarrierOptions()) override;

 protected:
  c10::intrusive_ptr<Store> store_;
  c10::intrusive_ptr<Options> options_;
  // Resolved in ctor from options_ + TCCL_TOPOLOGY
  Topology topology_{Topology::Mesh};
  uint64_t barrierSeq_{0};

  // One TCCLConnection per (peer_rank, wire) - one UC queue pair each. Index
  // = peer_rank * num_wires + wire. Slots at peer_rank == rank_ stay null.
  // Total size = size_ * options_->num_wires.
  std::vector<std::unique_ptr<TCCLConnection>> connections_;

  // One send buffer + one recv buffer per peer. Both vectors are sized to
  // `size_`; self-slot stays empty (TCCLSharedBuffer with data_=nullptr).
  std::vector<TCCLSharedBuffer> sendBuffers_;
  std::vector<TCCLSharedBuffer> recvBuffers_;

  // Depth-indexed staging pools for the pipelined bidirectional ring, flat
  // [peer * kPipelineDepth + slot]. Sized size_ * kPipelineDepth; non-neighbor
  // and self slots stay empty under ring topology.
  std::vector<TCCLSharedBuffer> pipeSendBuffers_;
  std::vector<TCCLSharedBuffer> pipeRecvBuffers_;
};

} // namespace c10d

#endif // USE_C10D_TCCL
