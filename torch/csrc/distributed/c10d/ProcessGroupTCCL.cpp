#ifdef USE_C10D_TCCL

#include <torch/csrc/distributed/c10d/ProcessGroupTCCL.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroupTCCLDetail.hpp>
#include <torch/csrc/distributed/c10d/TCCLUtils.hpp>
#include <torch/csrc/distributed/c10d/Utils.hpp>

#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/util/Exception.h>
#include <c10/util/ScopeExit.h>
#include <c10/util/thread_name.h>

#include <ATen/Context.h>
#include <ATen/Dispatch_v2.h>
#include <ATen/core/jit_type.h>
#include <ATen/detail/MPSHooksInterface.h>
#include <ATen/mps/MPSAllocatorInterface.h>

#include <fmt/format.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace c10d {

// Options

ProcessGroupTCCL::Options::Options(std::chrono::milliseconds timeout)
    : Backend::Options(TCCL_BACKEND_NAME, timeout) {}

// TCCLWork

ProcessGroupTCCL::TCCLWork::TCCLWork(
    OpType opType,
    uint64_t seq,
    std::vector<at::Tensor> outputs)
    : Work(/*rank=*/-1, opType), seq_(seq), outputs_(std::move(outputs)) {
  // No device list: nothing to order (MPS single-queue, collective completes on
  // the CPU worker before the Future fires). DDP chaining unaffected. A device
  // list cost ~140 us/op for zero synchronization.
  future_ = c10::make_intrusive<c10::ivalue::Future>(
      c10::ListType::create(c10::TensorType::get()));
}

// ProcessGroupTCCL

ProcessGroupTCCL::ProcessGroupTCCL(
    const c10::intrusive_ptr<Store>& store,
    int rank,
    int size,
    c10::intrusive_ptr<Options> options)
    : Backend(rank, size), store_(store), options_(std::move(options)) {
  TORCH_CHECK_WITH(
      DistBackendError,
      store_ != nullptr,
      "ProcessGroupTCCL: store must not be null.");
  TORCH_CHECK_WITH(
      DistBackendError,
      size > 0 && rank >= 0 && rank < size,
      "ProcessGroupTCCL: invalid (rank=",
      rank,
      ", size=",
      size,
      ").");

  // 0. Resolve topology: Options field, overridden by env
  // TCCL_TOPOLOGY=ring|mesh.
  topology_ = options_->topology;
  if (const char* t = std::getenv("TCCL_TOPOLOGY")) {
    const std::string ts(t);
    if (ts == "ring") {
      topology_ = Topology::Ring;
    } else if (ts == "mesh") {
      topology_ = Topology::Mesh;
    } else {
      TORCH_CHECK_WITH(
          DistBackendError,
          false,
          "ProcessGroupTCCL: TCCL_TOPOLOGY must be 'ring' or 'mesh', got '",
          ts,
          "'.");
    }
  }
  const bool ringTopology = (topology_ == Topology::Ring);
  TORCH_CHECK_WITH(
      DistBackendError,
      !ringTopology || size > 2,
      "ProcessGroupTCCL: ring topology requires world size > 2 (got ",
      size,
      "); use mesh for <=2 ranks.");
  TORCH_CHECK_WITH(
      DistBackendError,
      !ringTopology,
      "ProcessGroupTCCL: ring topology is not supported yet; use mesh.");

  // 1. Resolve the per-peer RDMA device list.
  const std::vector<std::string> peerDevices =
      resolveTcclPeerDevices(rank, size, options_->device_name, ringTopology);

  // 2. num_wires sanity
  const int num_wires = options_->num_wires;
  TORCH_CHECK_WITH(
      DistBackendError,
      num_wires >= 1,
      "ProcessGroupTCCL: num_wires must be >= 1, got ",
      num_wires);

  // 3. Per-device validation.
  std::unordered_map<std::string, int> peersPerDevice;
  for (int peer = 0; peer < size; peer++) {
    if (peer != rank && !peerDevices[peer].empty()) {
      peersPerDevice[peerDevices[peer]]++;
    }
  }
  for (const auto& [dev, peers] : peersPerDevice) {
    checkLinkLayer(dev);
    const int qps = num_wires * peers;
    TORCH_CHECK_WITH(
        DistBackendError,
        qps <= 10,
        fmt::format(
            "ProcessGroupTCCL: device '{}' would host num_wires={} * {} "
            "peer(s) = {} QPs, exceeding the 10-UC-QP-per-device Thunderbolt "
            "limit (TN3205 sec. 12.1). Spread peers across more devices (full "
            "mesh) or reduce num_wires.",
            dev,
            num_wires,
            peers,
            qps));
  }

  // 4. Reserve a unique init-sequence number from the Store. The keys we
  //    use for destination exchange are prefixed with this number. Rank 0
  //    clears the broadcast when the constructor ends, after the RTS barrier
  //    or on an exception, so a re-created PG never reads this one.
  const int64_t initSeq = tcclInitSequence(*store_, rank, options_->timeout);
  auto releaseInitSeq = c10::make_scope_exit(
      [this, rank] { tcclReleaseInitSequence(*store_, rank); });
  const std::string keyPrefix = "tccl_dest_s" + std::to_string(initSeq) + "_";

  // 5. Construct one TCCLConnection per (peer, wire). Each constructor opens
  // its
  //    own device context, allocates PD/CQ/QP, transitions the QP to INIT,
  //    and populates its localDestination.
  connections_.resize(static_cast<size_t>(size) * num_wires);
  std::vector<TCCLDestination> localDests(connections_.size());
  for (int peer = 0; peer < size; peer++) {
    if (peer == rank || peerDevices[peer].empty()) {
      // Self, or a non-neighbor in ring topology - no connection
      continue;
    }
    for (int wire = 0; wire < num_wires; wire++) {
      const size_t idx = static_cast<size_t>(peer) * num_wires + wire;
      connections_[idx] = std::make_unique<TCCLConnection>(peerDevices[peer]);
      localDests[idx] = connections_[idx]->localDestination();
    }
  }

  // 6. Allocate + register per-peer send/recv buffers
  TORCH_CHECK_WITH(
      DistBackendError,
      num_wires == 1,
      "ProcessGroupTCCL: num_wires must be 1 (multi-wire is not yet "
      "supported). Got num_wires=",
      num_wires);

  sendBuffers_.resize(static_cast<size_t>(size));
  recvBuffers_.resize(static_cast<size_t>(size));
  pipeSendBuffers_.resize(
      static_cast<size_t>(size) * TCCLEngine::kPipelineDepth);
  pipeRecvBuffers_.resize(
      static_cast<size_t>(size) * TCCLEngine::kPipelineDepth);
  for (int peer = 0; peer < size; peer++) {
    if (peer == rank || peerDevices[peer].empty()) {
      // Self, or a non-neighbor in ring topology
      continue;
    }
    sendBuffers_[peer] = TCCLSharedBuffer(TCCLEngine::kChunkSize);
    recvBuffers_[peer] = TCCLSharedBuffer(TCCLEngine::kChunkSize);
    auto* pd = connections_[peer]->protectionDomain();
    sendBuffers_[peer].registerToPD(pd);
    recvBuffers_[peer].registerToPD(pd);
    // Depth-indexed staging pool for the pipelined bidirectional ring.
    for (int slot = 0; slot < TCCLEngine::kPipelineDepth; slot++) {
      const size_t idx =
          static_cast<size_t>(peer) * TCCLEngine::kPipelineDepth + slot;
      pipeSendBuffers_[idx] = TCCLSharedBuffer(TCCLEngine::kChunkSize);
      pipeRecvBuffers_[idx] = TCCLSharedBuffer(TCCLEngine::kChunkSize);
      pipeSendBuffers_[idx].registerToPD(pd);
      pipeRecvBuffers_[idx].registerToPD(pd);
    }
  }

  // 7. All-to-all destination exchange via Store. Each rank publishes its
  //    full (size * num_wires) destination list.
  std::vector<std::vector<TCCLDestination>> remoteDests;
  allgatherDestinationsViaStore(
      *store_,
      rank,
      size,
      localDests,
      remoteDests,
      keyPrefix,
      options_->timeout);

  // 8. Transition each connection INIT -> RTR -> RTS. To find peer p's
  //    destination FOR ME on wire w, we read p's published list at the
  //    slot p.
  for (int peer = 0; peer < size; peer++) {
    if (peer == rank || peerDevices[peer].empty()) {
      // Self, or a non-neighbor in ring topology
      continue;
    }
    for (int wire = 0; wire < num_wires; wire++) {
      const size_t myConn = static_cast<size_t>(peer) * num_wires + wire;
      const size_t peerSlotForMe = static_cast<size_t>(rank) * num_wires + wire;
      const TCCLDestination& remote = remoteDests[peer][peerSlotForMe];
      connections_[myConn]->transitionToRTR(remote);
      connections_[myConn]->transitionToRTS();
    }
  }

  // 9. Final sync - every rank reaches RTS before any rank may post a send.
  tcclRtsBarrier(*store_, size, keyPrefix + "rts_ready", options_->timeout);
}

ProcessGroupTCCL::~ProcessGroupTCCL() = default;

// barrier

c10::intrusive_ptr<Work> ProcessGroupTCCL::barrier(
    const BarrierOptions& /*opts*/) {
  // No data path - Store::barrier is the optimized server-side primitive.
  // Fresh sequence number per call so rapid-fire barriers don't collide.
  const uint64_t mySeq = ++barrierSeq_;
  const std::string key = "tccl_barrier_" + std::to_string(mySeq);

  // Run the barrier synchronously on the calling thread, then return a
  // pre-completed Work.
  tcclRtsBarrier(*store_, size_, key, options_->timeout);

  auto work = c10::make_intrusive<TCCLWork>(OpType::BARRIER, mySeq);
  work->finishWork();
  return work;
}

} // namespace c10d

#endif // USE_C10D_TCCL
