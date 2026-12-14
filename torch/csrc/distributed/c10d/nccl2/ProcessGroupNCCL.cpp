// Copyright (c) Meta Platforms, Inc. and affiliates.

#ifdef USE_C10D_NCCL

#include <torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_set>

#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/env.h>
#include <fmt/core.h>
#include <nccl.h>
#include <torch/csrc/cuda/CUDAPluggableAllocator.h>
#include <torch/csrc/distributed/c10d/NCCLCommRegistrationHook.hpp>
#include <torch/csrc/distributed/c10d/nccl2/Logging.hpp>
#include <torch/csrc/distributed/c10d/nccl2/NCCLBootstrap.hpp>
#include <torch/csrc/distributed/c10d/nccl2/TracingGuard.hpp>
#include <torch/csrc/distributed/c10d/reducer.hpp>

namespace c10d::nccl2 {

namespace {

void checkSameDtype(const at::Tensor& reference, const at::Tensor& tensor) {
  if (reference.scalar_type() != tensor.scalar_type()) {
    C10_THROW_ERROR(TypeError, "Tensors must have identical type");
  }
}

void checkSameDtype(
    const at::Tensor& reference,
    const std::vector<at::Tensor>& tensors) {
  for (const auto& tensor : tensors) {
    checkSameDtype(reference, tensor);
  }
}

// Stock ProcessGroupNCCL's "<pg_desc>:<pg_uid>"; NCCLX telemetry joins on it.
[[maybe_unused]] std::string defaultCommName(
    const std::string& desc,
    const std::string& name) {
  return desc.empty() ? name : c10::str(desc, ':', name);
}

// Size-aware packing for coalesced all-gather / reduce-scatter
// (TORCH_NCCL_COALESCED_PACKING). NCCL splits a group's channels between its
// collectives roughly by size, so with very uneven sizes (per-parameter FSDP)
// the small collectives share channels and each pays a full ring latency. We
// copy the collectives smaller than half the largest into staging buffers of
// about the largest size and issue each buffer as one collective.

// A staging buffer holding several small collectives.
struct PackedBucket {
  std::vector<size_t> members; // indices into the caller's tensor lists
  at::Tensor output;
};

// Replaces the small collectives in (inputs, outputs) with packed buckets.
// Run on the NCCL stream.
std::vector<PackedBucket> packSmallCollectives(
    bool reduce_scatter,
    int64_t world_size,
    std::vector<at::Tensor>& inputs,
    std::vector<at::Tensor>& outputs) {
  const auto orig_inputs = std::move(inputs);
  const auto orig_outputs = std::move(outputs);
  inputs.clear();
  outputs.clear();
  // Per-rank shards: all-gather inputs / reduce-scatter outputs.
  const auto& shards = reduce_scatter ? orig_outputs : orig_inputs;
  size_t largest = 0;
  for (const auto& shard : shards) {
    largest = std::max(largest, shard.nbytes());
  }
  std::vector<at::Tensor> small;
  std::vector<size_t> small_index;
  for (const auto i : c10::irange(shards.size())) {
    if (2 * shards[i].nbytes() >= largest) {
      inputs.push_back(orig_inputs[i]);
      outputs.push_back(orig_outputs[i]);
    } else {
      small.push_back(shards[i]);
      small_index.push_back(i);
    }
  }
  // Same-dtype buckets, each closed once it reaches the largest size (DDP's
  // gradient bucketing).
  const auto bucket_indices =
      std::get<0>(compute_bucket_assignment_by_size(small, {largest}));

  std::vector<PackedBucket> packed;
  for (const auto& bucket : bucket_indices) {
    PackedBucket b;
    std::vector<at::Tensor> srcs;
    int64_t total = 0;
    for (const auto j : bucket) {
      b.members.push_back(small_index[j]);
      srcs.push_back(orig_inputs[small_index[j]].view(-1));
      total += small[j].numel();
    }
    if (bucket.size() == 1) {
      inputs.push_back(orig_inputs[b.members[0]]);
      outputs.push_back(orig_outputs[b.members[0]]);
      continue;
    }
    // Pad each rank's chunk to 16 bytes: misaligned chunks make NCCL
    // all-gather markedly slower.
    const auto opts = srcs[0].options();
    const int64_t align = std::max<int64_t>(1, 16 / srcs[0].element_size());
    const int64_t pad = (align - total % align) % align;
    if (reduce_scatter) {
      // Rank-major: rank r's chunk is every member's r-th shard.
      if (pad > 0) {
        srcs.push_back(at::zeros({world_size * pad}, opts));
      }
      inputs.push_back(at::_chunk_cat(srcs, 0, world_size).view(-1));
      b.output = at::empty({total + pad}, opts);
    } else {
      if (pad > 0) {
        srcs.push_back(at::empty({pad}, opts));
      }
      inputs.push_back(at::cat(srcs));
      b.output = at::empty({world_size * (total + pad)}, opts);
    }
    outputs.push_back(b.output);
    packed.push_back(std::move(b));
  }
  return packed;
}

// Copies packed results into the caller's outputs. Run on the NCCL stream.
void unpackSmallCollectives(
    bool reduce_scatter,
    int64_t world_size,
    const std::vector<PackedBucket>& packed,
    std::vector<at::Tensor>& outputs) {
  // As [rows, per-rank numel]: all-gather outputs have one row per rank.
  const int64_t rows = reduce_scatter ? 1 : world_size;
  for (const auto& b : packed) {
    std::vector<at::Tensor> dsts;
    std::vector<int64_t> sizes;
    int64_t total = 0;
    for (const auto i : b.members) {
      dsts.push_back(outputs[i].view({rows, -1}));
      sizes.push_back(dsts.back().size(1));
      total += sizes.back();
    }
    at::split_with_sizes_copy_out(
        dsts, b.output.view({rows, -1}).narrow(1, 0, total), sizes, 1);
  }
}

} // namespace

ncclConfig_t cloneNcclConfig(const ncclConfig_t& config) {
  ncclConfig_t clone = config;
  if (clone.netName != nullptr) {
    clone.netName = strdup(clone.netName);
  }
  return clone;
}

void waitForNcclCompletion(
    NcclApi& nccl_api,
    ncclComm_t comm,
    ncclResult_t status,
    std::chrono::milliseconds timeout,
    std::string_view operation) {
  const auto start = std::chrono::steady_clock::now();
  while (status == ncclInProgress) {
    TORCH_CHECK_WITH(
        DistBackendError,
        std::chrono::steady_clock::now() - start < timeout,
        operation,
        " timed out after ",
        timeout.count(),
        " ms");
    std::this_thread::yield();
    const auto query_status = nccl_api.commGetAsyncError(comm, &status);
    if (query_status != ncclSuccess) {
      throw NCCLException(
          nccl_api,
          fmt::format("{} async error query failed", operation),
          query_status,
          comm);
    }
  }
  if (status != ncclSuccess) {
    throw NCCLException(nccl_api, std::string(operation), status, comm);
  }
}

void abortCommIgnoringErrors(
    NcclApi& api,
    ncclComm_t comm,
    std::chrono::milliseconds timeout,
    std::string_view operation) {
  try {
    waitForNcclCompletion(api, comm, api.commAbort(comm), timeout, operation);
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
  }
}

void waitForNcclChildComm(
    NcclApi& nccl_api,
    ncclComm_t parent_comm,
    ncclComm_t* child_comm,
    ncclResult_t status,
    bool expect_child,
    std::chrono::milliseconds timeout,
    std::string_view operation) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  const auto remaining = [&] {
    const auto now = std::chrono::steady_clock::now();
    TORCH_CHECK_WITH(
        DistBackendError,
        now < deadline,
        operation,
        " timed out after ",
        timeout.count(),
        " ms");
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        deadline - now);
  };
  try {
    // A nonblocking split/shrink returns ncclSuccess while the child is still
    // initializing; its failure is only reported via the parent's async error.
    waitForNcclCompletion(
        nccl_api,
        parent_comm,
        status == ncclSuccess ? ncclInProgress : status,
        remaining(),
        operation);
    if (!expect_child) {
      return;
    }

    while (*child_comm == nullptr) {
      remaining();
      std::this_thread::yield();
    }

    ncclResult_t child_status{};
    auto query_status = nccl_api.commGetAsyncError(*child_comm, &child_status);
    if (query_status != ncclSuccess) {
      throw NCCLException(
          nccl_api,
          fmt::format("{} child async error query failed", operation),
          query_status,
          *child_comm);
    }
    waitForNcclCompletion(
        nccl_api, *child_comm, child_status, remaining(), operation);
  } catch (...) {
    const auto abortComm = [&](ncclComm_t comm, std::string_view description) {
      try {
        waitForNcclCompletion(
            nccl_api, comm, nccl_api.commAbort(comm), timeout, description);
      } catch (const std::exception& error) {
        LOG(ERROR) << error.what();
      }
    };
    if (status == ncclSuccess || status == ncclInProgress) {
      abortComm(parent_comm, "Failed to abort parent NCCL communicator");
    }
    if (*child_comm != nullptr) {
      abortComm(
          std::exchange(*child_comm, nullptr),
          "Failed to abort child NCCL communicator");
    }
    throw;
  }
}

void ProcessGroupNCCL::waitForNcclOperation(
    ncclResult_t status,
    std::chrono::milliseconds timeout,
    std::string_view operation) {
  // A launch that returned ncclInProgress and then failed or timed out has no
  // Work for the watchdog to track, and may still enqueue its kernel later.
  // Revoke so that kernel cannot block the stream forever and getError()
  // reports the failure. Immediate errors (e.g. invalid arguments) leave the
  // comm usable. Without reconfigure or blocking wait the watchdog owns
  // teardown, so leave the comm to it.
  const bool revokeOnFailure = status == ncclInProgress &&
      (options_c10d_->enable_reconfigure || blocking_wait_);
  const int64_t uuid = reconfigure_uuid_;
  auto onFailure = [&](WorkNCCL::WorkStatus workStatus) {
    if (!revokeOnFailure) {
      return;
    }
    try {
      handleBlockingWaitFailure(workStatus, uuid);
    } catch (const std::exception& e) {
      TC_LOG(ERROR, this) << "Failed to tear down after " << operation
                          << " launch failure: " << e.what();
    }
  };
  try {
    waitForNcclCompletion(*nccl_api_, nccl_comm_, status, timeout, operation);
  } catch (const NCCLException&) {
    onFailure(WorkNCCL::WorkStatus::ERROR);
    throw;
  } catch (const c10::DistBackendError&) {
    onFailure(WorkNCCL::WorkStatus::TIMEDOUT);
    throw;
  }
}

ncclResult_t NCCLException::getResult() const noexcept {
  return result_;
}

ProcessGroupNCCL::~ProcessGroupNCCL() {
  if (init_state_ == InitializationState::INITIALIZED) {
    TC_LOG(WARNING, this)
        << "ProcessGroupNCCL " << name_
        << " was not finalized before destruction. "
        << "This may indicate a resource leak. Please call finalize() explicitly.";

    // Stop the watchdog so it cannot access this object after destruction. It
    // may be the caller (garbageCollect can pop a work item whose destruction
    // releases the last reference to this comm), which stopWatchdog handles.
    stopWatchdog();

    // Abort the NCCL communicator since we can't do a clean finalization.
    // Open-coded rather than abortNcclComm() so a failure cannot throw out of
    // the destructor (abortNcclComm() throws on a failed or timed-out abort).
    if (nccl_comm_) {
      // Drop our symmetric-memory registration while nccl_comm_ is still valid
      // (it is nulled below, before detachMemoryHook runs).
      retireComm();
      // Best effort to abort the communicator - ignore errors since we're
      // in the destructor
      if (nccl_api_) {
        try {
          waitForNcclCompletion(
              *nccl_api_,
              nccl_comm_,
              nccl_api_->commAbort(nccl_comm_),
              options_c10d_->timeout,
              "NCCL Abort failed during destruction");
        } catch (const std::exception& e) {
          LOG(ERROR) << e.what();
        }
      }
      nccl_comm_ = nullptr;
    }
  }

  // We need to detach the memory hook in case finalize is not called,
  // so that we don't encounter a memory corruption.
  detachMemoryHook();
}

void ProcessGroupNCCL::init(at::Device device) {
  TC_LOG(INFO, this) << "Initializing ProcessGroupNCCL for device: " << device;
  device_ = device;

  TORCH_CHECK(
      init_state_ != InitializationState::INITIALIZED,
      "ProcessGroupNCCL already initialized");
  TORCH_CHECK(
      init_state_ != InitializationState::FINALIZED,
      "ProcessGroupNCCL already finalized");

  if (!nccl_api_) {
    nccl_api_ = std::make_unique<DefaultNcclApi>();
  }

  // If deterministic mode is enabled, disable the NVLS algorithm in NCCL
  // (which can lead to non-deterministic reductions). Mirrors the stock
  // ProcessGroupNCCL. NCCL reads NCCL_ALGO when the communicator is created,
  // so this must run before createNcclComm below. If the user already set
  // NCCL_ALGO, leave it untouched.
  // TODO: remove this once NVLS supports deterministic mode.
  if (at::globalContext().deterministicAlgorithms()) {
    if (!c10::utils::get_env("NCCL_ALGO").has_value()) {
      LOG(INFO)
          << "torch deterministic mode is enabled, "
          << "disabling NVLS algorithm in NCCL which can lead to non-deterministic reduction.";
      c10::utils::set_env("NCCL_ALGO", "^NVLS");
    }
  }

  if (device_.index() == -1 || nccl_comm_ == nullptr) {
    auto bootstrap = std::make_unique<NCCLBootstrap>(
        store_,
        device_,
        getRank(),
        getSize(),
        bootstrap_generation_++,
        nccl_api_,
        options_c10d_->timeout);
    device_ = bootstrap->getDevice();

    if (nccl_comm_ == nullptr) {
      nccl_comm_ = bootstrap->createNcclComm(name_, commConfig());
    }
  }

  initNcclResources();

  init_state_ = InitializationState::INITIALIZED;
  TracingGuard tracingGuard(name_, comm_size_, "init", rank_, sequence_number_);

  TC_LOG(INFO, this) << "ProcessGroupNCCL initialized for rank: " << rank_;
}

ncclConfig_t ProcessGroupNCCL::commConfig() {
  ncclConfig_t config = options_c10d_->config;
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 27, 0)
  if (config.commName != nullptr) {
    return config;
  }
  if (comm_name_.empty()) {
    comm_name_ = defaultCommName(getGroupDesc(), name_);
  }
  config.commName = comm_name_.c_str();
#endif
  return config;
}

void ProcessGroupNCCL::initNcclResources() {
  c10::cuda::CUDAGuard gpuGuard(device_);

  is_high_priority_stream_ = options_c10d_->is_high_priority_stream ||
      getCvarBool(::c10d::TORCH_NCCL_HIGH_PRIORITY, false);
  coalesced_packing_ = getCvarBool(::c10d::TORCH_NCCL_COALESCED_PACKING, false);

  if (!internal_stream_) {
    internal_stream_.emplace(
        at::cuda::getStreamFromPool(is_high_priority_stream_, device_.index()));
  }

  if (!dependency_event_) {
    dependency_event_.emplace(cudaEventDisableTiming);
  }

  NCCL_CHECK(
      nccl_api_,
      nccl_comm_,
      nccl_api_->commUserRank(nccl_comm_, &rank_),
      "NCCL User Rank failed");

  NCCL_CHECK(
      nccl_api_,
      nccl_comm_,
      nccl_api_->commCount(nccl_comm_, &comm_size_),
      "NCCL Count failed");

  if (!blocking_wait_ && !shutdown_) {
    timeout_thread_ = std::thread(&ProcessGroupNCCL::timeoutWatchdog, this);
  }

  attachMemoryHook();
  publishComm();
}

void ProcessGroupNCCL::initFromComm(
    ncclComm_t comm,
    at::Device device,
    std::shared_ptr<NcclApi> nccl_api) {
  device_ = device;
  nccl_api_ = std::move(nccl_api);
  nccl_comm_ = comm;
  initNcclResources();
  init_state_ = InitializationState::INITIALIZED;
  TracingGuard tracingGuard(name_, comm_size_, "init", rank_, sequence_number_);
  TC_LOG(INFO, this) << "ProcessGroupNCCL initialized from split for rank: "
                     << rank_;
}

bool ProcessGroupNCCL::isInitialized() {
  return init_state_ == InitializationState::INITIALIZED;
}

void ProcessGroupNCCL::performNocolorSplit(at::Device device) {
  checkInitialized();
  TORCH_CHECK(
      device == device_,
      "ProcessGroupNCCL is bound to device ",
      device_,
      " but split was requested on ",
      device);
  auto opts = Options::create(options_c10d_->is_high_priority_stream);
  opts->timeout = options_c10d_->timeout;
  opts->config = cloneNcclConfig(options_c10d_->config);
  split(store_, {}, opts);
}

c10::intrusive_ptr<::c10d::Backend> ProcessGroupNCCL::split(
    const c10::intrusive_ptr<::c10d::Store>& store,
    const std::vector<int>& ranks,
    const c10::intrusive_ptr<::c10d::Backend::Options>& opts) {
  // Validate the requested ranks (in range, no duplicates). Port of the
  // validation in TorchCommNCCL::split.
  std::unordered_set<int> seen;
  for (int r : ranks) {
    TORCH_CHECK(
        r >= 0 && r < getSize(),
        "ProcessGroupNCCL::split: invalid rank ",
        r,
        "; valid ranks are 0 to ",
        getSize() - 1);
    TORCH_CHECK(
        seen.insert(r).second,
        "ProcessGroupNCCL::split: rank ",
        r,
        " appears multiple times in ranks");
  }

  auto ncclOpts = c10::dynamic_intrusive_pointer_cast<Options>(opts);
  TORCH_CHECK(
      ncclOpts != nullptr,
      "ProcessGroupNCCL::split: opts is not a nccl2 ProcessGroupNCCL::Options");

  checkInitialized();
  checkAndAbortIfTimedOutOrError();

  // Determine this rank's color and its rank within the child communicator.
  // color = lowest rank in the group (each rank joins exactly one group);
  // key = index within `ranks`, giving deterministic child rank ordering.
  // A rank not in `ranks` uses NCCL_SPLIT_NOCOLOR and produces no child comm.
  int color = NCCL_SPLIT_NOCOLOR;
  int newRank = -1;
  auto it = std::find(ranks.begin(), ranks.end(), getRank());
  if (it != ranks.end()) {
    color = *std::min_element(ranks.begin(), ranks.end());
    newRank = static_cast<int>(std::distance(ranks.begin(), it));
  }

  ncclConfig_t config =
      newRank == -1 ? ncclOpts->config : cloneNcclConfig(ncclOpts->config);
  [[maybe_unused]] bool defaultName = false;
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 27, 0)
  if (newRank != -1 && config.commName == nullptr) {
    // NCCL keeps the pointer for the child comm's lifetime, so leak it as the
    // NCCLConfig pybind setter does.
    config.commName = strdup(
        defaultCommName(ncclOpts->group_desc, ncclOpts->group_name).c_str());
    defaultName = true;
  }
#endif

  // Collective on the parent comm: every parent rank calls commSplit exactly
  // once, members with their color and non-members with NCCL_SPLIT_NOCOLOR.
  c10::cuda::CUDAGuard gpuGuard(device_);
  ncclComm_t new_comm = nullptr;
  const int key = newRank >= 0 ? newRank : getRank();
  auto splitStatus =
      nccl_api_->commSplit(nccl_comm_, color, key, &new_comm, &config);
  try {
    waitForNcclChildComm(
        *nccl_api_,
        nccl_comm_,
        &new_comm,
        splitStatus,
        newRank != -1,
        ncclOpts->timeout,
        "NCCL split failed");
  } catch (...) {
    comm_state_ = CommState::ERROR;
    // The failed call may have aborted the parent; drop its symmetric-memory
    // registration while nccl_comm_ still names it.
    retireComm();
    nccl_comm_ = nullptr;
    throw;
  }

  if (newRank == -1) {
    // Non-member: no child communicator.
    return nullptr;
  }

  auto childOpts = Options::create(ncclOpts->is_high_priority_stream);
  childOpts->timeout = ncclOpts->timeout;
  childOpts->config = config;
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 27, 0)
  if (defaultName) {
    // Keep the default out of the child's Options: splitGroup and shrink clone
    // them, and a grandchild must compute its own name, not inherit this one.
    childOpts->config.commName = nullptr;
  }
#endif
  // Do not inherit enable_reconfigure: reconfigure() performs blocking
  // rendezvous on this shared Store connection.
  childOpts->group_name = ncclOpts->group_name;
  childOpts->group_desc = ncclOpts->group_desc;
  // Validated by the child constructor against the process-global key.
  childOpts->encryption_psk = ncclOpts->encryption_psk;

  // The child's membership in world-rank terms, as stock's split() records it.
  // nccl2 never reads this itself; its one consumer is FlightRecorderHook,
  // which otherwise falls back to identity ranks. Map through this group's own
  // map, not the passed-in Options': an empty map means "spans the world in
  // rank order", and a merged group inherits its parent's shorter map, so
  // treat anything too short the same way instead of indexing out of bounds.
  const auto& parentRanks = options_c10d_->global_ranks_in_group;
  const bool parentSpansWorld =
      parentRanks.size() < static_cast<size_t>(getSize());
  std::vector<uint64_t> childRanks;
  childRanks.reserve(ranks.size());
  for (int r : ranks) {
    childRanks.push_back(
        parentSpansWorld ? static_cast<uint64_t>(r) : parentRanks[r]);
  }
  childOpts->global_ranks_in_group = std::move(childRanks);

  c10::intrusive_ptr<ProcessGroupNCCL> child;
  try {
    child = c10::make_intrusive<ProcessGroupNCCL>(
        store, newRank, static_cast<int>(ranks.size()), childOpts);
  } catch (...) {
    abortCommIgnoringErrors(
        *nccl_api_,
        new_comm,
        ncclOpts->timeout,
        "NCCL abort of split child failed");
    throw;
  }
  child->initFromComm(new_comm, device_, nccl_api_);
  return c10::static_intrusive_pointer_cast<::c10d::Backend>(child);
}

void ProcessGroupNCCL::abort() {
  // User-initiated (backend.abort() / _abort_process_group()): tear the
  // communicator down and return. Never terminates the process, whatever
  // TORCH_NCCL_ASYNC_ERROR_HANDLING says -- that gate only covers failures the
  // watchdog detects on its own.
  TC_LOG(INFO, this) << "abort() requested on rank " << rank_
                     << "; aborting the NCCL communicator";
  if (options_c10d_->enable_reconfigure) {
    comm_state_ = CommState::ERROR;
    revokeNcclComm();
  } else {
    // Stop the watchdog before publishing the error: this failure is one the
    // caller asked for, so it must not trigger a process abort, and there is no
    // communicator left to watch either. Not done in reconfigurable mode, where
    // the comm is revoked rather than destroyed and the watchdog is needed
    // again after reconfigure(). The error is still published before the
    // teardown, so work in flight reports it instead of completing.
    stopWatchdog();
    comm_state_ = CommState::ERROR;
    abortNcclComm();
  }
}

void ProcessGroupNCCL::suspend() {
  checkInitialized();
  c10::cuda::CUDAGuard gpuGuard(device_);
  NCCL_CHECK(
      nccl_api_,
      nccl_comm_,
      nccl_api_->commSuspend(nccl_comm_, NCCL_SUSPEND_MEM),
      "NCCL Suspend failed (requires NCCL 2.29.7+)");
}

void ProcessGroupNCCL::resume() {
  checkInitialized();
  c10::cuda::CUDAGuard gpuGuard(device_);
  NCCL_CHECK(
      nccl_api_,
      nccl_comm_,
      nccl_api_->commResume(nccl_comm_),
      "NCCL Resume failed (requires NCCL 2.29.7+)");
}

std::unordered_map<std::string, uint64_t> ProcessGroupNCCL::getMemoryStats() {
  checkInitialized();
  c10::cuda::CUDAGuard gpuGuard(device_);
  // Stat indices follow ncclCommMemStat_t: suspend=0, suspended=1, persist=2,
  // total=3. Keys match ProcessGroupNCCL (the original backend).
  static constexpr std::array<std::pair<const char*, int>, 4> kStats = {
      {{"suspend", 0}, {"suspended", 1}, {"persist", 2}, {"total", 3}}};
  std::unordered_map<std::string, uint64_t> stats;
  for (const auto& [name, stat] : kStats) {
    uint64_t value = 0;
    NCCL_CHECK(
        nccl_api_,
        nccl_comm_,
        nccl_api_->commMemStats(nccl_comm_, stat, &value),
        "NCCL MemStats failed (requires NCCL 2.29.7+)");
    stats.emplace(name, value);
  }
  return stats;
}

::c10d::ErrorType ProcessGroupNCCL::getError() {
  switch (comm_state_.load()) {
    case CommState::TIMEOUT:
      return ::c10d::ErrorType::TIMEOUT;
    case CommState::ERROR:
      return ::c10d::ErrorType::COMM_ERROR;
    default:
      return ::c10d::ErrorType::SUCCESS;
  }
}

void ProcessGroupNCCL::finalize() {
  TORCH_CHECK(
      init_state_ != InitializationState::UNINITIALIZED,
      "ProcessGroupNCCL not initialized");
  TORCH_CHECK(
      init_state_ != InitializationState::FINALIZED,
      "ProcessGroupNCCL already finalized");
  init_state_ = InitializationState::FINALIZED;

  // Stop the watchdog first: draining the work queue below may surface a
  // timeout, which is a teardown result to report to the caller, not a reason
  // to terminate the process.
  stopWatchdog();
  drainRetiredGraphWork();

  // Wait for all pending work objects to complete and get final status
  auto work_status = workq_.finalize();

  TORCH_CHECK(
      work_status != WorkNCCL::WorkStatus::NOT_STARTED &&
          work_status != WorkNCCL::WorkStatus::INPROGRESS,
      "WorkQ finalize returned in progress or not started state");

  // Update comm_state_ based on the work status
  if (work_status == WorkNCCL::WorkStatus::TIMEDOUT) {
    comm_state_ = CommState::TIMEOUT;
    abortNcclComm();
    TORCH_CHECK(false, "Work timed out during finalize");
  } else if (work_status == WorkNCCL::WorkStatus::ERROR) {
    comm_state_ = CommState::ERROR;
    TORCH_CHECK(
        nccl_comm_, "NCCL communicator was aborted after a previous error");
    ncclResult_t asyncErr{};
    NCCL_CHECK(
        nccl_api_,
        nccl_comm_,
        nccl_api_->commGetAsyncError(nccl_comm_, &asyncErr),
        "failed to get async error");
    NCCLException ncclException(
        *nccl_api_, "NCCL Async Error", asyncErr, nccl_comm_);
    abortNcclComm();
    // The constructor reads the communicator for getLastError(), and
    // abortNcclComm() has just set nccl_comm_ to nullptr, so the exception has
    // to be built first. A check macro would raise before the cleanup ran.
    // @allow-raw-throw: abortNcclComm() nulls the comm it reads
    throw std::move(ncclException);
  }

  if (memPool_) {
    try {
      deregisterMemPool(memPool_.get());
    } catch (const std::exception& error) {
      TC_LOG(ERROR, this) << "Failed to deregister tensor allocation pool: "
                          << error.what();
    }
  }

  event_pool_->clear();

  barrier_buffer_.clear();

  dependency_event_.reset();
  internal_stream_.reset();

  // Destroy NCCL communicator
  // Note: If abortNcclComm() was called, nccl_comm_ is already nullptr and this
  // is skipped. We must not call commDestroy after commAbort per NCCL docs.
  if (nccl_comm_) {
    detachMemoryHook();
    retireComm();
    // Deregister comm from the CachingAllocator
    waitForNcclCompletion(
        *nccl_api_,
        nccl_comm_,
        nccl_api_->commDestroy(nccl_comm_),
        options_c10d_->timeout,
        "NCCL Destroy failed");
    nccl_comm_ = nullptr;
  }
}

void ProcessGroupNCCL::abortNcclComm() {
  detachMemoryHook();
  retireComm();
  if (nccl_comm_) {
    waitForNcclCompletion(
        *nccl_api_,
        nccl_comm_,
        nccl_api_->commAbort(nccl_comm_),
        options_c10d_->timeout,
        "NCCL Abort failed");
    nccl_comm_ = nullptr;
  }
}

void ProcessGroupNCCL::stopWatchdog() {
  shutdown_ = true;
  {
    std::lock_guard<std::mutex> lock(timeout_mutex_);
    timeout_cv_.notify_all();
  }
  if (timeout_thread_.joinable()) {
    // Joining from within the watchdog thread (the async-error path calls
    // abort()) would deadlock.
    if (std::this_thread::get_id() != timeout_thread_.get_id()) {
      timeout_thread_.join();
    } else {
      timeout_thread_.detach(); // NOLINT(facebook-hte-BadCall-detach)
    }
  }
}

void ProcessGroupNCCL::abortProcess(const std::string& reason) {
  // Never terminate the process in reconfigurable mode: callers fall back to
  // revoke + throw so the failure can be handled by reconfiguring.
  if (!SHOULD_TEAR_DOWN(async_error_handling_) ||
      options_c10d_->enable_reconfigure) {
    return;
  }
  TC_LOG(ERROR, this) << "Aborting process on rank " << rank_ << " due to "
                      << reason;
  runAbortHooks();
  const auto waitMs =
      getCvarInt(::c10d::TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC, 15 * 1000);
  TC_LOG(ERROR, this)
      << "Waiting " << waitMs
      << "ms for health check and flight recorder dump before aborting";
  // NOLINTNEXTLINE(facebook-hte-BadCall-sleep_for)
  std::this_thread::sleep_for(std::chrono::milliseconds(waitMs));
  ::abort();
}

void ProcessGroupNCCL::handleWatchdogFailure(const std::string& reason) {
  if (options_c10d_->enable_reconfigure) {
    revokeNcclComm();
    return;
  }

  if (SHOULD_CLEAN_UP(async_error_handling_)) {
    if (timeout_thread_.joinable() &&
        std::this_thread::get_id() == timeout_thread_.get_id()) {
      shutdown_ = true;
      timeout_cv_.notify_all();
    } else {
      stopWatchdog();
    }
    try {
      abortNcclComm();
    } catch (const std::exception& e) {
      TC_LOG(ERROR, this) << "Failed to clean up NCCL communicator after "
                          << reason << ": " << e.what();
      abortProcess(reason);
      return;
    }
  }
  abortProcess(reason);
}

void ProcessGroupNCCL::handleBlockingWaitFailure(
    WorkNCCL::WorkStatus status,
    int64_t reconfigure_uuid) {
  std::lock_guard reconfigureLock(reconfigure_mutex_);
  if (reconfigure_uuid_ != reconfigure_uuid) {
    return;
  }
  comm_state_ = status == WorkNCCL::WorkStatus::TIMEDOUT ? CommState::TIMEOUT
                                                         : CommState::ERROR;
  if (options_c10d_->enable_reconfigure) {
    revokeNcclComm();
  } else {
    runAbortHooks();
    abortNcclComm();
  }
}

void ProcessGroupNCCL::revokeNcclComm() {
  // Idempotent: the timeout watchdog and a synchronous collective may both
  // observe the same timeout and attempt a revoke. Run the teardown (abort
  // hooks, memory hook detach, commRevoke) at most once per communicator
  // generation. revoked_ is reset on reconfigure.
  std::lock_guard revokeLock(revoke_mutex_);
  if (revoked_.exchange(true)) {
    return;
  }
  TC_LOG(INFO, this) << "Calling abort hooks before commRevoke.";
  runAbortHooks();
  detachMemoryHook();
  retireComm();
  if (nccl_comm_) {
    try {
      waitForNcclCompletion(
          *nccl_api_,
          nccl_comm_,
          nccl_api_->commRevoke(nccl_comm_),
          options_c10d_->timeout,
          "NCCL Revoke failed");
    } catch (const std::exception& e) {
      TC_LOG(ERROR, this) << "commRevoke failed or did not complete within "
                          << options_c10d_->timeout.count() << "ms on rank "
                          << rank_ << "; continuing teardown (best-effort): "
                          << e.what();
    }
  }
}

int64_t ProcessGroupNCCL::getCommPtr() const {
  return reinterpret_cast<int64_t>(nccl_comm_);
}

void ProcessGroupNCCL::publishComm() {
  ::c10d::publishNCCLComm(
      getGroupUid(), reinterpret_cast<void*>(nccl_comm_), device_);
}

void ProcessGroupNCCL::retireComm() {
  ::c10d::retireNCCLComm(
      getGroupUid(), reinterpret_cast<void*>(nccl_comm_), device_);
}

// Point-to-Point Operations
c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::sendImpl(
    const at::Tensor& tensor,
    int dst,
    bool async_op,
    std::chrono::milliseconds timeout) {
  checkInitialized();
  checkAndAbortIfTimedOutOrError();
  ensureTensorContiguous(tensor);
  checkTensorDevice(tensor);

  TracingGuard tracingGuard(
      name_, comm_size_, "send", dst, sequence_number_, tensor, tensor);

  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t stream = getOperationStream(async_op);
  auto work = async_op ? createWork(stream, timeout, tensor)
                       : createWork(stream, timeout);

  // Record start event before NCCL operation
  work->recordStart("send", tensor);

  // Wrap in ncclGroupStart/End so the kernel is enqueued on the stream before
  // we record the end event. Without the group wrapper, a non-blocking NCCL
  // comm may defer the kernel launch past the end-event record, so the event
  // can fire before the transfer completes and work.wait() returns with
  // stale/partial data. Matches batch_op_issue and stock
  // ProcessGroupNCCL::pointToPoint. (TorchComms fix D109625550.)
  NCCL_CHECK(
      nccl_api_, nccl_comm_, nccl_api_->groupStart(), "NCCL GroupStart failed");
  try {
    NCCL_CHECK_NONBLOCKING(
        nccl_api_,
        nccl_comm_,
        nccl_api_->send(
            tensor.data_ptr(),
            tensor.numel(),
            getNcclDataType(tensor),
            dst,
            nccl_comm_,
            stream),
        "NCCL Send failed");
  } catch (...) {
    // Close the group even on failure so the comm is not left mid-group for
    // subsequent operations on this thread. groupEnd's own error is only logged
    // since we are already propagating the original error.
    NCCL_CHECK_IGNORE(nccl_api_, nccl_api_->groupEnd(), "NCCL GroupEnd failed");
    throw;
  }
  waitForNcclOperation(nccl_api_->groupEnd(), timeout, "NCCL GroupEnd failed");

  // Record end event after NCCL operation
  work->recordEnd();

  // Enqueue the work after events have been recorded
  enqueueWork(work, stream);

  return work;
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::recvImpl(
    at::Tensor& tensor,
    int src,
    bool async_op,
    std::chrono::milliseconds timeout) {
  checkInitialized();
  checkAndAbortIfTimedOutOrError();
  ensureTensorContiguous(tensor);
  checkTensorDevice(tensor);

  TracingGuard tracingGuard(
      name_, comm_size_, "recv", src, sequence_number_, tensor, tensor);

  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t stream = getOperationStream(async_op);
  auto work = createWork(stream, timeout);

  // Record start event before NCCL operation
  work->recordStart("recv", tensor);

  // Wrap in ncclGroupStart/End -- see sendImpl comment for rationale.
  // (TorchComms fix D109625550.)
  NCCL_CHECK(
      nccl_api_, nccl_comm_, nccl_api_->groupStart(), "NCCL GroupStart failed");
  try {
    NCCL_CHECK_NONBLOCKING(
        nccl_api_,
        nccl_comm_,
        nccl_api_->recv(
            tensor.data_ptr(),
            tensor.numel(),
            getNcclDataType(tensor),
            src,
            nccl_comm_,
            stream),
        "NCCL Recv failed");
  } catch (...) {
    // Close the group even on failure so the comm is not left mid-group for
    // subsequent operations on this thread. groupEnd's own error is only logged
    // since we are already propagating the original error.
    NCCL_CHECK_IGNORE(nccl_api_, nccl_api_->groupEnd(), "NCCL GroupEnd failed");
    throw;
  }
  waitForNcclOperation(nccl_api_->groupEnd(), timeout, "NCCL GroupEnd failed");

  // Record end event after NCCL operation
  work->recordEnd();

  // Enqueue the work after events have been recorded
  enqueueWork(work, stream);

  return work;
}

// Batch P2P Operations
c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::batch_op_issue(
    const std::vector<BatchSendRecv::P2POp>& ops,
    bool async_op,
    std::chrono::milliseconds timeout) {
  checkInitialized();
  checkAndAbortIfTimedOutOrError();
  TORCH_CHECK(!ops.empty(), "Cannot issue empty batch operation");

  // Collect input and output tensors for work tracking
  std::vector<at::Tensor> input_tensors;
  std::vector<at::Tensor> output_tensors;

  for (const auto& op : ops) {
    checkTensorDevice(op.tensor);
    if (op.type == BatchSendRecv::P2POp::OpType::SEND) {
      at::Tensor tensor = op.tensor;
      ensureTensorContiguous(tensor);
      input_tensors.push_back(tensor);
    } else if (op.type == BatchSendRecv::P2POp::OpType::RECV) {
      at::Tensor tensor = op.tensor;
      ensureTensorContiguous(tensor);
      output_tensors.push_back(tensor);
    } else {
      TORCH_CHECK(false, "Unknown op type");
    }
  }

  TracingGuard tracingGuard(
      name_,
      comm_size_,
      "batch_op_issue",
      rank_,
      sequence_number_,
      input_tensors,
      output_tensors);

  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t stream = getOperationStream(async_op);
  auto work = createWork(stream, timeout, input_tensors);

  // Record start event before NCCL operations
  work->recordStart("batch_op_issue");

  // Start NCCL group for batched operations
  NCCL_CHECK(
      nccl_api_, nccl_comm_, nccl_api_->groupStart(), "NCCL GroupStart failed");

  try {
    // Issue each operation individually
    for (const auto& op : ops) {
      if (op.type == BatchSendRecv::P2POp::OpType::SEND) {
        NCCL_CHECK_NONBLOCKING(
            nccl_api_,
            nccl_comm_,
            nccl_api_->send(
                op.tensor.data_ptr(),
                op.tensor.numel(),
                getNcclDataType(op.tensor),
                op.peer,
                nccl_comm_,
                stream),
            "NCCL Send failed in batch operation");
      } else if (op.type == BatchSendRecv::P2POp::OpType::RECV) {
        NCCL_CHECK_NONBLOCKING(
            nccl_api_,
            nccl_comm_,
            nccl_api_->recv(
                op.tensor.data_ptr(),
                op.tensor.numel(),
                getNcclDataType(op.tensor),
                op.peer,
                nccl_comm_,
                stream),
            "NCCL Recv failed in batch operation");
      }
    }
  } catch (...) {
    NCCL_CHECK_IGNORE(nccl_api_, nccl_api_->groupEnd(), "NCCL GroupEnd failed");
    throw;
  }

  // End NCCL group
  waitForNcclOperation(nccl_api_->groupEnd(), timeout, "NCCL GroupEnd failed");

  // Record end event after NCCL operations
  work->recordEnd();

  // Enqueue the work after events have been recorded
  enqueueWork(work, stream);

  return work;
}

// Collective Operations
c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::broadcastImpl(
    at::Tensor& tensor,
    int root,
    bool async_op,
    std::chrono::milliseconds timeout,
    const MaterializedCollectiveConfig& native_config) {
  checkInitialized();
  checkAndAbortIfTimedOutOrError();
  ensureTensorContiguous(tensor);
  checkTensorDevice(tensor);

  TracingGuard tracingGuard(
      name_, comm_size_, "broadcast", root, sequence_number_, tensor, tensor);

  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t stream = getOperationStream(async_op);

  auto work = async_op ? createWork(stream, timeout, tensor)
                       : createWork(stream, timeout);

  // Record start event before NCCL operation
  work->recordStart("broadcast", tensor);

  waitForNcclOperation(
      nccl_api_->bcast(
          tensor.data_ptr(),
          tensor.numel(),
          getNcclDataType(tensor),
          root,
          nccl_comm_,
          stream,
          native_config),
      timeout,
      "NCCL Broadcast failed");

  // Record end event after NCCL operation
  work->recordEnd();

  // Enqueue the work after events have been recorded
  enqueueWork(work, stream);

  return work;
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::all_reduce(
    at::Tensor& tensor,
    const ::c10d::ReduceOp& op,
    bool async_op,
    std::chrono::milliseconds timeout,
    const MaterializedCollectiveConfig& native_config) {
  checkInitialized();
  checkAndAbortIfTimedOutOrError();
  ensureTensorContiguous(tensor);
  checkTensorDevice(tensor);

  TracingGuard tracingGuard(
      name_, comm_size_, "all_reduce", rank_, sequence_number_, tensor, tensor);

  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t stream = getOperationStream(async_op);
  auto work = async_op ? createWork(stream, timeout, tensor)
                       : createWork(stream, timeout);

  // Record start event before NCCL operation
  work->recordStart("all_reduce", tensor);

  const auto dataType = getNcclDataType(tensor);
  waitForNcclOperation(
      nccl_api_->allReduce(
          tensor.data_ptr(),
          tensor.data_ptr(), // In-place operation
          tensor.numel(),
          dataType,
          getNcclReduceOp(op, nccl_comm_, tensor),
          nccl_comm_,
          stream,
          native_config),
      timeout,
      "NCCL AllReduce failed");

  // Record end event after NCCL operation
  work->recordEnd();

  // Enqueue the work after events have been recorded
  enqueueWork(work, stream);

  return work;
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::reduceImpl(
    const at::Tensor& tensor,
    int root,
    const ::c10d::ReduceOp& op,
    bool async_op,
    std::chrono::milliseconds timeout,
    const MaterializedCollectiveConfig& native_config) {
  checkInitialized();
  checkAndAbortIfTimedOutOrError();
  ensureTensorContiguous(tensor);
  checkTensorDevice(tensor);

  TracingGuard tracingGuard(
      name_, comm_size_, "reduce", root, sequence_number_, tensor, tensor);

  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t stream = getOperationStream(async_op);
  auto work = async_op ? createWork(stream, timeout, tensor)
                       : createWork(stream, timeout);

  // Record start event before NCCL operation
  work->recordStart("reduce", tensor);

  const auto dataType = getNcclDataType(tensor);
  waitForNcclOperation(
      nccl_api_->reduce(
          tensor.data_ptr(),
          rank_ == root ? tensor.data_ptr() : nullptr,
          tensor.numel(),
          dataType,
          getNcclReduceOp(op, nccl_comm_, tensor),
          root,
          nccl_comm_,
          stream,
          native_config),
      timeout,
      "NCCL Reduce failed");

  // Record end event after NCCL operation
  work->recordEnd();

  // Enqueue the work after events have been recorded
  enqueueWork(work, stream);

  return work;
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::all_gather(
    const std::vector<at::Tensor>& tensor_list,
    const at::Tensor& tensor,
    bool async_op,
    std::chrono::milliseconds timeout,
    const MaterializedCollectiveConfig& native_config) {
  checkInitialized();
  checkAndAbortIfTimedOutOrError();
  TORCH_CHECK(
      tensor_list.size() == static_cast<size_t>(comm_size_),
      "tensor_list size must equal comm_size for all_gather");

  // Ensure input tensor is contiguous
  ensureTensorContiguous(tensor);

  // Mixed-device outputs are staged on the communicator's device.
  std::vector<at::Tensor> local_outputs;
  local_outputs.reserve(tensor_list.size());
  bool needs_staging = false;
  for (const auto& t : tensor_list) {
    ensureTensorContiguous(t);
    TORCH_CHECK(
        t.device().is_cuda(),
        "Expected all_gather output tensor on CUDA but found tensor on ",
        t.device());
  }
  TORCH_CHECK(
      tensor_list[rank_].numel() == tensor.numel(),
      "Input tensor must have the same size as the output tensor for its rank");

  checkTensorDevice(tensor);
  checkSameDtype(tensor, tensor_list);
  for (const auto& output : tensor_list) {
    if (output.device() == device_) {
      local_outputs.push_back(output);
    } else {
      local_outputs.push_back(at::empty(
          output.sizes(),
          tensor.options().memory_format(at::MemoryFormat::Contiguous)));
      needs_staging = true;
    }
  }

  TracingGuard tracingGuard(
      name_,
      comm_size_,
      "all_gather",
      rank_,
      sequence_number_,
      tensor_list,
      {tensor});

  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t stream = getOperationStream(async_op);
  auto operation_stream =
      at::cuda::getStreamFromExternal(stream, device_.index());
  for (size_t i = 0; i < local_outputs.size(); ++i) {
    if (local_outputs[i].device() != tensor_list[i].device()) {
      c10::cuda::CUDACachingAllocator::recordStream(
          local_outputs[i].storage().data_ptr(), operation_stream);
    }
  }
  auto work = async_op ? createWork(stream, timeout, tensor)
                       : createWork(stream, timeout);

  work->recordStart("all_gather", tensor);

  // Use multiple broadcast operations for all_gather
  NCCL_CHECK(
      nccl_api_, nccl_comm_, nccl_api_->groupStart(), "NCCL GroupStart failed");

  try {
    for (int i = 0; i < comm_size_; ++i) {
      const auto& input = i == rank_ ? tensor : local_outputs[i];
      NCCL_CHECK_NONBLOCKING(
          nccl_api_,
          nccl_comm_,
          nccl_api_->broadcast(
              input.data_ptr(),
              local_outputs[i].data_ptr(),
              local_outputs[i].numel(),
              getNcclDataType(local_outputs[i]),
              i,
              nccl_comm_,
              stream,
              native_config),
          "NCCL Broadcast failed in all_gather");
    }
  } catch (...) {
    NCCL_CHECK_IGNORE(nccl_api_, nccl_api_->groupEnd(), "NCCL GroupEnd failed");
    throw;
  }

  waitForNcclOperation(nccl_api_->groupEnd(), timeout, "NCCL GroupEnd failed");

  if (needs_staging) {
    at::cuda::CUDAStreamGuard stream_guard(operation_stream);
    for (size_t i = 0; i < tensor_list.size(); ++i) {
      if (local_outputs[i].device() != tensor_list[i].device()) {
        tensor_list[i].copy_(local_outputs[i], true);
      }
    }
  }

  work->recordEnd();

  // Enqueue the work after events have been recorded
  enqueueWork(work, stream);

  return work;
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::allGatherSingleImpl(
    at::Tensor& output,
    const at::Tensor& input,
    bool async_op,
    std::chrono::milliseconds timeout,
    const MaterializedCollectiveConfig& native_config) {
  checkInitialized();
  checkAndAbortIfTimedOutOrError();
  ensureTensorContiguous(output);
  ensureTensorContiguous(input);
  checkTensorDevice(output);
  checkTensorDevice(input);
  checkSameDtype(input, output);

  TORCH_CHECK(
      output.numel() == input.numel() * comm_size_,
      "Output tensor size must be input_size * comm_size for allGatherSingleImpl");

  TracingGuard tracingGuard(
      name_,
      comm_size_,
      "allGatherSingleImpl",
      rank_,
      sequence_number_,
      input,
      output);

  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t stream = getOperationStream(async_op);
  auto work = async_op ? createWork(stream, timeout, input)
                       : createWork(stream, timeout);

  work->recordStart("_all_gather_base", input);

  waitForNcclOperation(
      nccl_api_->allGather(
          input.data_ptr(),
          output.data_ptr(),
          input.numel(),
          getNcclDataType(input),
          nccl_comm_,
          stream,
          native_config),
      timeout,
      "NCCL AllGather failed");

  work->recordEnd();

  // Enqueue the work after events have been recorded
  enqueueWork(work, stream);

  return work;
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::reduce_scatter(
    at::Tensor& output,
    const std::vector<at::Tensor>& input_list,
    const ::c10d::ReduceOp& op,
    bool async_op,
    std::chrono::milliseconds timeout,
    const MaterializedCollectiveConfig& native_config) {
  checkInitialized();
  checkAndAbortIfTimedOutOrError();
  ensureTensorContiguous(output);

  TORCH_CHECK(
      input_list.size() == static_cast<size_t>(comm_size_),
      "input_list size must equal comm_size for reduce_scatter");

  // Check that all input tensors are contiguous.
  for (const auto& t : input_list) {
    ensureTensorContiguous(t);
  }
  TORCH_CHECK(
      input_list[rank_].numel() == output.numel(),
      "Output tensor must have the same size as the input tensor for its rank");

  checkTensorsDevice(input_list);
  checkTensorDevice(output);
  checkSameDtype(output, input_list);

  TracingGuard tracingGuard(
      name_,
      comm_size_,
      "reduce_scatter",
      rank_,
      sequence_number_,
      input_list,
      {output});

  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t stream = getOperationStream(async_op);
  auto work = async_op ? createWork(stream, timeout, input_list)
                       : createWork(stream, timeout);

  work->recordStart("reduce_scatter", input_list);

  // Use multiple reduce operations for reduce_scatter
  NCCL_CHECK(
      nccl_api_, nccl_comm_, nccl_api_->groupStart(), "NCCL GroupStart failed");

  try {
    for (int i = 0; i < comm_size_; ++i) {
      const auto dataType = getNcclDataType(input_list[i]);
      if (i == rank_) {
        // This rank receives the reduced result
        NCCL_CHECK_NONBLOCKING(
            nccl_api_,
            nccl_comm_,
            nccl_api_->reduce(
                input_list[i].data_ptr(),
                output.data_ptr(),
                output.numel(),
                dataType,
                getNcclReduceOp(op, nccl_comm_, input_list[i]),
                i,
                nccl_comm_,
                stream,
                native_config),
            "NCCL Reduce failed in reduce_scatter");
      } else {
        // Other ranks contribute to the reduction
        NCCL_CHECK_NONBLOCKING(
            nccl_api_,
            nccl_comm_,
            nccl_api_->reduce(
                input_list[i].data_ptr(),
                nullptr, // Non-root ranks don't receive
                input_list[i].numel(),
                dataType,
                getNcclReduceOp(op, nccl_comm_, input_list[i]),
                i,
                nccl_comm_,
                stream,
                native_config),
            "NCCL Reduce failed in reduce_scatter");
      }
    }
  } catch (...) {
    NCCL_CHECK_IGNORE(nccl_api_, nccl_api_->groupEnd(), "NCCL GroupEnd failed");
    throw;
  }

  waitForNcclOperation(nccl_api_->groupEnd(), timeout, "NCCL GroupEnd failed");

  work->recordEnd();

  // Enqueue the work after events have been recorded
  enqueueWork(work, stream);

  return work;
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::reduceScatterSingleImpl(
    at::Tensor& output,
    const at::Tensor& input,
    const ::c10d::ReduceOp& op,
    bool async_op,
    std::chrono::milliseconds timeout,
    const MaterializedCollectiveConfig& native_config) {
  checkInitialized();
  checkAndAbortIfTimedOutOrError();
  ensureTensorContiguous(output);
  ensureTensorContiguous(input);
  checkTensorDevice(output);
  checkTensorDevice(input);
  checkSameDtype(input, output);

  TORCH_CHECK(
      input.numel() == output.numel() * comm_size_,
      "Input tensor size must be output_size * comm_size for reduceScatterSingleImpl");

  TracingGuard tracingGuard(
      name_,
      comm_size_,
      "reduceScatterSingleImpl",
      rank_,
      sequence_number_,
      input,
      output);

  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t stream = getOperationStream(async_op);
  auto work = async_op ? createWork(stream, timeout, input)
                       : createWork(stream, timeout);

  // Record start event before NCCL operation
  work->recordStart("_reduce_scatter_base", input);

  const auto dataType = getNcclDataType(input);
  waitForNcclOperation(
      nccl_api_->reduceScatter(
          input.data_ptr(),
          output.data_ptr(),
          output.numel(),
          dataType,
          getNcclReduceOp(op, nccl_comm_, input),
          nccl_comm_,
          stream,
          native_config),
      timeout,
      "NCCL ReduceScatter failed");

  // Record end event after NCCL operation
  work->recordEnd();

  // Enqueue the work after events have been recorded
  enqueueWork(work, stream);

  return work;
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::allGatherCoalescedImpl(
    std::vector<at::Tensor>& outputs,
    const std::vector<at::Tensor>& inputs,
    bool async_op,
    std::chrono::milliseconds timeout,
    const MaterializedCollectiveConfig& native_config) {
  checkInitialized();
  checkAndAbortIfTimedOutOrError();
  TORCH_CHECK(
      !inputs.empty() && outputs.size() == inputs.size(),
      "Input and output tensor lists must have the same nonzero size");
  for (const auto i : c10::irange(inputs.size())) {
    ensureTensorContiguous(outputs[i]);
    ensureTensorContiguous(inputs[i]);
    checkTensorDevice(outputs[i]);
    checkTensorDevice(inputs[i]);
    checkSameDtype(inputs[i], outputs[i]);
    TORCH_CHECK(
        outputs[i].numel() == inputs[i].numel() * comm_size_,
        "Output tensor size must be input_size * comm_size for allGatherCoalescedImpl");
  }

  TracingGuard tracingGuard(
      name_,
      comm_size_,
      "allGatherCoalescedImpl",
      rank_,
      sequence_number_,
      inputs,
      outputs);

  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t stream = getOperationStream(async_op);
  auto work = async_op ? createWork(stream, timeout, inputs)
                       : createWork(stream, timeout);

  work->recordStart("allgather_into_tensor_coalesced", inputs);

  auto nccl_inputs = inputs;
  auto nccl_outputs = outputs;
  std::vector<PackedBucket> packed;
  // Staging copies run on the NCCL stream, ordered with the collectives.
  std::optional<at::cuda::CUDAStreamGuard> stream_guard;
  if (coalesced_packing_) {
    stream_guard.emplace(
        at::cuda::getStreamFromExternal(stream, device_.index()));
    packed = packSmallCollectives(false, comm_size_, nccl_inputs, nccl_outputs);
  }

  NCCL_CHECK(
      nccl_api_, nccl_comm_, nccl_api_->groupStart(), "NCCL GroupStart failed");
  try {
    for (const auto i : c10::irange(nccl_inputs.size())) {
      NCCL_CHECK_NONBLOCKING(
          nccl_api_,
          nccl_comm_,
          nccl_api_->allGather(
              nccl_inputs[i].data_ptr(),
              nccl_outputs[i].data_ptr(),
              nccl_inputs[i].numel(),
              getNcclDataType(nccl_inputs[i]),
              nccl_comm_,
              stream,
              native_config),
          "NCCL AllGather failed in coalesced group");
    }
  } catch (...) {
    NCCL_CHECK_IGNORE(nccl_api_, nccl_api_->groupEnd(), "NCCL GroupEnd failed");
    throw;
  }
  waitForNcclOperation(nccl_api_->groupEnd(), timeout, "NCCL GroupEnd failed");

  unpackSmallCollectives(false, comm_size_, packed, outputs);

  work->recordEnd();
  enqueueWork(work, stream);
  return work;
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::reduceScatterCoalescedImpl(
    std::vector<at::Tensor>& outputs,
    const std::vector<at::Tensor>& inputs,
    const ::c10d::ReduceOp& op,
    bool async_op,
    std::chrono::milliseconds timeout,
    const MaterializedCollectiveConfig& native_config) {
  checkInitialized();
  checkAndAbortIfTimedOutOrError();
  TORCH_CHECK(
      !inputs.empty() && outputs.size() == inputs.size(),
      "Input and output tensor lists must have the same nonzero size");
  for (const auto i : c10::irange(inputs.size())) {
    ensureTensorContiguous(outputs[i]);
    ensureTensorContiguous(inputs[i]);
    checkTensorDevice(outputs[i]);
    checkTensorDevice(inputs[i]);
    checkSameDtype(inputs[i], outputs[i]);
    TORCH_CHECK(
        inputs[i].numel() == outputs[i].numel() * comm_size_,
        "Input tensor size must be output_size * comm_size for reduceScatterCoalescedImpl");
  }

  TracingGuard tracingGuard(
      name_,
      comm_size_,
      "reduceScatterCoalescedImpl",
      rank_,
      sequence_number_,
      inputs,
      outputs);

  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t stream = getOperationStream(async_op);
  auto work = async_op ? createWork(stream, timeout, inputs)
                       : createWork(stream, timeout);

  work->recordStart("reduce_scatter_tensor_coalesced", inputs);

  auto nccl_inputs = inputs;
  auto nccl_outputs = outputs;
  std::vector<PackedBucket> packed;
  // Staging copies run on the NCCL stream, ordered with the collectives.
  std::optional<at::cuda::CUDAStreamGuard> stream_guard;
  if (coalesced_packing_) {
    stream_guard.emplace(
        at::cuda::getStreamFromExternal(stream, device_.index()));
    packed = packSmallCollectives(true, comm_size_, nccl_inputs, nccl_outputs);
  }

  // Premul-sum reduction ops are created per call and must outlive groupEnd,
  // which is when NCCL actually launches the grouped kernels.
  std::vector<RedOpRAII> red_ops;
  red_ops.reserve(nccl_inputs.size());
  for (const auto& input : nccl_inputs) {
    red_ops.push_back(getNcclReduceOp(op, nccl_comm_, input));
  }

  NCCL_CHECK(
      nccl_api_, nccl_comm_, nccl_api_->groupStart(), "NCCL GroupStart failed");
  try {
    for (const auto i : c10::irange(nccl_inputs.size())) {
      NCCL_CHECK_NONBLOCKING(
          nccl_api_,
          nccl_comm_,
          nccl_api_->reduceScatter(
              nccl_inputs[i].data_ptr(),
              nccl_outputs[i].data_ptr(),
              nccl_outputs[i].numel(),
              getNcclDataType(nccl_inputs[i]),
              red_ops[i],
              nccl_comm_,
              stream,
              native_config),
          "NCCL ReduceScatter failed in coalesced group");
    }
  } catch (...) {
    NCCL_CHECK_IGNORE(nccl_api_, nccl_api_->groupEnd(), "NCCL GroupEnd failed");
    throw;
  }
  waitForNcclOperation(nccl_api_->groupEnd(), timeout, "NCCL GroupEnd failed");

  unpackSmallCollectives(true, comm_size_, packed, outputs);

  work->recordEnd();
  enqueueWork(work, stream);
  return work;
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::allToAllSingleImpl(
    at::Tensor& output,
    const at::Tensor& input,
    bool async_op,
    std::chrono::milliseconds timeout,
    const MaterializedCollectiveConfig& native_config) {
  checkInitialized();
  checkAndAbortIfTimedOutOrError();
  ensureTensorContiguous(output);
  ensureTensorContiguous(input);
  checkTensorDevice(output);
  checkTensorDevice(input);
  checkSameDtype(input, output);

  TORCH_CHECK(
      input.numel() == output.numel(),
      "Input and output tensors must have same size for allToAllSingleImpl");

  TORCH_CHECK(
      input.numel() % comm_size_ == 0,
      "Tensor size must be divisible by comm_size for allToAllSingleImpl");

  TracingGuard tracingGuard(
      name_,
      comm_size_,
      "allToAllSingleImpl",
      rank_,
      sequence_number_,
      input,
      output);

  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t stream = getOperationStream(async_op);
  auto work = async_op ? createWork(stream, timeout, input)
                       : createWork(stream, timeout);

  // Record start event before NCCL operation
  work->recordStart("all_to_all", input);

  size_t chunk_size = input.numel() / comm_size_;
  const auto data_type = getNcclDataType(input);

#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 28, 0)
  waitForNcclOperation(
      nccl_api_->allToAll(
          input.data_ptr(),
          output.data_ptr(),
          chunk_size,
          data_type,
          nccl_comm_,
          stream,
          native_config),
      timeout,
      "NCCL AllToAll failed");
#else
  size_t offset = chunk_size * wordSize(data_type);
  char* sptr = static_cast<char*>(input.data_ptr());
  char* rptr = static_cast<char*>(output.data_ptr());
  NCCL_CHECK(
      nccl_api_, nccl_comm_, nccl_api_->groupStart(), "NCCL GroupStart failed");

  try {
    for (int i = 0; i < comm_size_; ++i) {
      // Send to rank i
      NCCL_CHECK_NONBLOCKING(
          nccl_api_,
          nccl_comm_,
          nccl_api_->send(
              sptr + i * offset, chunk_size, data_type, i, nccl_comm_, stream),
          "NCCL Send failed in allToAllSingleImpl");

      // Receive from rank i
      NCCL_CHECK_NONBLOCKING(
          nccl_api_,
          nccl_comm_,
          nccl_api_->recv(
              rptr + i * offset, chunk_size, data_type, i, nccl_comm_, stream),
          "NCCL Recv failed in allToAllSingleImpl");
    }
  } catch (...) {
    NCCL_CHECK_IGNORE(nccl_api_, nccl_api_->groupEnd(), "NCCL GroupEnd failed");
    throw;
  }

  waitForNcclOperation(nccl_api_->groupEnd(), timeout, "NCCL GroupEnd failed");
#endif

  // Record end event after NCCL operation
  work->recordEnd();

  // Enqueue the work after events have been recorded
  enqueueWork(work, stream);

  return work;
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::all_to_all_v_single(
    at::Tensor& output,
    const at::Tensor& input,
    const std::vector<uint64_t>& output_split_sizes,
    const std::vector<uint64_t>& input_split_sizes,
    bool async_op,
    std::chrono::milliseconds timeout) {
  checkInitialized();
  checkAndAbortIfTimedOutOrError();
  ensureTensorContiguous(output);
  ensureTensorContiguous(input);
  checkTensorDevice(output);
  checkTensorDevice(input);
  checkSameDtype(input, output);

  // Validate split sizes vectors
  TORCH_CHECK(
      input_split_sizes.size() == static_cast<size_t>(comm_size_),
      "input_split_sizes length must equal comm_size for all_to_all_v_single");

  TORCH_CHECK(
      output_split_sizes.size() == static_cast<size_t>(comm_size_),
      "output_split_sizes length must equal comm_size for all_to_all_v_single");

  // Validate that split sizes sum does not exceed tensor dimensions
  uint64_t input_total = 0;
  uint64_t output_total = 0;
  for (int i = 0; i < comm_size_; ++i) {
    input_total += input_split_sizes[i];
    output_total += output_split_sizes[i];
  }

  TORCH_CHECK(
      input_total <= static_cast<uint64_t>(input.size(0)),
      "Sum of input_split_sizes exceeds input tensor size for all_to_all_v_single");

  TORCH_CHECK(
      output_total <= static_cast<uint64_t>(output.size(0)),
      "Sum of output_split_sizes exceeds output tensor size for all_to_all_v_single");

  TracingGuard tracingGuard(
      name_,
      comm_size_,
      "all_to_all_v_single",
      rank_,
      sequence_number_,
      input,
      output);

  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t stream = getOperationStream(async_op);
  auto work = async_op ? createWork(stream, timeout, input)
                       : createWork(stream, timeout);

  // Record start event before NCCL operation
  work->recordStart("all_to_all", input);

  // Convert split sizes to arrays and calculate displacements
  std::vector<size_t> sendcounts(comm_size_);
  std::vector<size_t> recvcounts(comm_size_);
  std::vector<size_t> senddispls(comm_size_);
  std::vector<size_t> recvdispls(comm_size_);

  // Calculate the number of elements per slice along the first dimension
  // For a tensor with shape [N, D1, D2, ..., Dk], each slice of size S along
  // dim 0 contains S * D1 * D2 * ... * Dk elements
  // Use input tensor for send counts and output tensor for recv counts
  size_t send_elements_per_slice =
      input.numel() ? input.numel() / input.size(0) : 0;
  size_t recv_elements_per_slice =
      output.numel() ? output.numel() / output.size(0) : 0;
  const auto data_type = getNcclDataType(input);
  const size_t type_size = wordSize(data_type);

  size_t sendoffset = 0;
  size_t recvoffset = 0;
  for (int i = 0; i < comm_size_; ++i) {
    sendcounts[i] = input_split_sizes[i] * send_elements_per_slice;
    recvcounts[i] = output_split_sizes[i] * recv_elements_per_slice;
    senddispls[i] = sendoffset;
    recvdispls[i] = recvoffset;
    sendoffset += sendcounts[i];
    recvoffset += recvcounts[i];
  }

  char* sptr = static_cast<char*>(input.data_ptr());
  char* rptr = static_cast<char*>(output.data_ptr());

  NCCL_CHECK(
      nccl_api_, nccl_comm_, nccl_api_->groupStart(), "NCCL GroupStart failed");

  try {
    for (int i = 0; i < comm_size_; ++i) {
      NCCL_CHECK_NONBLOCKING(
          nccl_api_,
          nccl_comm_,
          nccl_api_->send(
              sptr + senddispls[i] * type_size,
              sendcounts[i],
              data_type,
              i,
              nccl_comm_,
              stream),
          "NCCL Send failed in all_to_all_v_single");
      NCCL_CHECK_NONBLOCKING(
          nccl_api_,
          nccl_comm_,
          nccl_api_->recv(
              rptr + recvdispls[i] * type_size,
              recvcounts[i],
              data_type,
              i,
              nccl_comm_,
              stream),
          "NCCL Recv failed in all_to_all_v_single");
    }
  } catch (...) {
    NCCL_CHECK_IGNORE(nccl_api_, nccl_api_->groupEnd(), "NCCL GroupEnd failed");
    throw;
  }

  waitForNcclOperation(nccl_api_->groupEnd(), timeout, "NCCL GroupEnd failed");

  // Record end event after NCCL operation
  work->recordEnd();

  // Enqueue the work after events have been recorded
  enqueueWork(work, stream);

  return work;
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::all_to_all(
    const std::vector<at::Tensor>& output_tensor_list,
    const std::vector<at::Tensor>& input_tensor_list,
    bool async_op,
    std::chrono::milliseconds timeout) {
  checkInitialized();
  checkAndAbortIfTimedOutOrError();
  checkTensorsDevice(output_tensor_list);
  checkTensorsDevice(input_tensor_list);
  TORCH_CHECK(
      output_tensor_list.size() == static_cast<size_t>(comm_size_) &&
          input_tensor_list.size() == static_cast<size_t>(comm_size_),
      "Tensor list sizes must equal comm_size for all_to_all");

  // Validate all tensors
  for (int i = 0; i < comm_size_; ++i) {
    ensureTensorContiguous(input_tensor_list[i]);
    ensureTensorContiguous(output_tensor_list[i]);
    checkSameDtype(input_tensor_list[0], input_tensor_list[i]);
    checkSameDtype(input_tensor_list[0], output_tensor_list[i]);
  }

  TracingGuard tracingGuard(
      name_,
      comm_size_,
      "all_to_all",
      rank_,
      sequence_number_,
      input_tensor_list,
      output_tensor_list);

  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t stream = getOperationStream(async_op);
  auto work = async_op ? createWork(stream, timeout, input_tensor_list)
                       : createWork(stream, timeout);

  // Record start event before NCCL operations
  work->recordStart("all_to_all", input_tensor_list);

  NCCL_CHECK(
      nccl_api_, nccl_comm_, nccl_api_->groupStart(), "NCCL GroupStart failed");

  try {
    for (int i = 0; i < comm_size_; ++i) {
      // Send to rank i
      NCCL_CHECK_NONBLOCKING(
          nccl_api_,
          nccl_comm_,
          nccl_api_->send(
              input_tensor_list[i].data_ptr(),
              input_tensor_list[i].numel(),
              getNcclDataType(input_tensor_list[i]),
              i,
              nccl_comm_,
              stream),
          "NCCL Send failed in all_to_all");

      // Receive from rank i
      NCCL_CHECK_NONBLOCKING(
          nccl_api_,
          nccl_comm_,
          nccl_api_->recv(
              output_tensor_list[i].data_ptr(),
              output_tensor_list[i].numel(),
              getNcclDataType(output_tensor_list[i]),
              i,
              nccl_comm_,
              stream),
          "NCCL Recv failed in all_to_all");
    }
  } catch (...) {
    NCCL_CHECK_IGNORE(nccl_api_, nccl_api_->groupEnd(), "NCCL GroupEnd failed");
    throw;
  }

  waitForNcclOperation(nccl_api_->groupEnd(), timeout, "NCCL GroupEnd failed");

  // Record end event after NCCL operations
  work->recordEnd();

  // Enqueue the work after events have been recorded
  enqueueWork(work, stream);

  return work;
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::barrierImpl(
    bool async_op,
    std::chrono::milliseconds timeout) {
  checkInitialized();
  checkAndAbortIfTimedOutOrError();

  // Allocated here rather than in initNcclResources() so that merely creating a
  // process group never touches the CUDA caching allocator. Eager init runs
  // before anything has initialized CUDA (init_process_group(device_id=...) on
  // a process that has made no torch.cuda call), and the allocator is brought
  // up lazily, so allocating there tripped "Allocator not initialized for
  // device N". lazyInitDevice() is what ATen's own allocating paths call, and
  // is a no-op once CUDA is up.
  if (!barrier_buffer_) {
    at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
    c10::cuda::CUDAGuard gpuGuard(device_);
    barrier_buffer_ =
        c10::cuda::CUDACachingAllocator::get()->allocate(sizeof(float));
  }

  TracingGuard tracingGuard(
      name_, comm_size_, "barrier", rank_, sequence_number_);
  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t stream = getOperationStream(async_op);
  auto work = createWork(stream, timeout);

  // A synchronous barrier host-blocks the CPU thread in synchronizeInternal(),
  // matching stock ProcessGroupNCCL; async barriers stay stream-ordered.
  work->setHostBlocking(!async_op);

  // Record start event before NCCL operation
  work->recordStart("barrier");

  // Use pre-allocated CUDA buffer for barrier
  waitForNcclOperation(
      nccl_api_->allReduce(
          barrier_buffer_.get(),
          barrier_buffer_.get(),
          1,
          ncclFloat32,
          ncclSum,
          nccl_comm_,
          stream),
      timeout,
      "NCCL Barrier failed");

  // Record end event after NCCL operation
  work->recordEnd();

  // Enqueue the work after events have been recorded
  enqueueWork(work, stream);

  return work;
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::scatterImpl(
    at::Tensor& output_tensor,
    const std::vector<at::Tensor>& input_tensor_list,
    int root,
    bool async_op,
    std::chrono::milliseconds timeout) {
  checkInitialized();
  checkAndAbortIfTimedOutOrError();
  ensureTensorContiguous(output_tensor);
  checkTensorDevice(output_tensor);
  checkTensorsDevice(input_tensor_list);

  // Only the root rank needs valid input tensors
  if (rank_ == root) {
    TORCH_CHECK(
        input_tensor_list.size() == static_cast<size_t>(comm_size_),
        "input_tensor_list size must equal comm_size for scatter");

    for (const auto& t : input_tensor_list) {
      ensureTensorContiguous(t);
      checkSameDtype(output_tensor, t);
      TORCH_CHECK(
          t.numel() == output_tensor.numel(),
          "All input tensors must have same size as output tensor");
    }
  }

  TracingGuard tracingGuard(
      name_,
      comm_size_,
      "scatter",
      root,
      sequence_number_,
      input_tensor_list,
      {output_tensor});

  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t stream = getOperationStream(async_op);
  std::vector<at::Tensor> input_tensors;
  if (async_op && rank_ == root) {
    input_tensors = input_tensor_list;
  }
  auto work = createWork(stream, timeout, input_tensors);

  // Record start event before NCCL operations. Like legacy, record the output
  // shape: it is the same on every rank, inputs exist only on the root.
  work->recordStart("scatter", output_tensor);

  // Implement scatter using point-to-point operations
  if (rank_ == root) {
    // Root sends to all ranks (except itself)
    NCCL_CHECK(
        nccl_api_,
        nccl_comm_,
        nccl_api_->groupStart(),
        "NCCL GroupStart failed");
    try {
      for (int i = 0; i < comm_size_; ++i) {
        if (i != root) {
          NCCL_CHECK_NONBLOCKING(
              nccl_api_,
              nccl_comm_,
              nccl_api_->send(
                  input_tensor_list[i].data_ptr(),
                  input_tensor_list[i].numel(),
                  getNcclDataType(input_tensor_list[i]),
                  i,
                  nccl_comm_,
                  stream),
              "NCCL Send failed in scatter");
        }
      }
    } catch (...) {
      NCCL_CHECK_IGNORE(
          nccl_api_, nccl_api_->groupEnd(), "NCCL GroupEnd failed");
      throw;
    }
    waitForNcclOperation(
        nccl_api_->groupEnd(), timeout, "NCCL GroupEnd failed");

    at::cuda::CUDAStreamGuard stream_guard(
        at::cuda::getStreamFromExternal(stream, device_.index()));
    output_tensor.copy_(input_tensor_list[root], true);
  } else {
    // Non-root ranks receive from root
    NCCL_CHECK(
        nccl_api_,
        nccl_comm_,
        nccl_api_->groupStart(),
        "NCCL GroupStart failed");
    try {
      NCCL_CHECK_NONBLOCKING(
          nccl_api_,
          nccl_comm_,
          nccl_api_->recv(
              output_tensor.data_ptr(),
              output_tensor.numel(),
              getNcclDataType(output_tensor),
              root,
              nccl_comm_,
              stream),
          "NCCL Recv failed in scatter");
    } catch (...) {
      NCCL_CHECK_IGNORE(
          nccl_api_, nccl_api_->groupEnd(), "NCCL GroupEnd failed");
      throw;
    }
    waitForNcclOperation(
        nccl_api_->groupEnd(), timeout, "NCCL GroupEnd failed");
  }

  // Record end event after NCCL operations
  work->recordEnd();

  // Enqueue the work after events have been recorded
  enqueueWork(work, stream);

  return work;
}

c10::intrusive_ptr<WorkNCCL> ProcessGroupNCCL::gatherImpl(
    const std::vector<at::Tensor>& output_tensor_list,
    const at::Tensor& input_tensor,
    int root,
    bool async_op,
    std::chrono::milliseconds timeout,
    bool contiguous_output,
    const MaterializedCollectiveConfig& native_config) {
  checkInitialized();
  checkAndAbortIfTimedOutOrError();
  ensureTensorContiguous(input_tensor);
  checkTensorDevice(input_tensor);
  checkTensorsDevice(output_tensor_list);

  // Only the root rank needs valid output tensors
  if (rank_ == root) {
    TORCH_CHECK(
        output_tensor_list.size() == static_cast<size_t>(comm_size_),
        "output_tensor_list size must equal comm_size for gather");

    for (const auto& t : output_tensor_list) {
      ensureTensorContiguous(t);
      checkSameDtype(input_tensor, t);
      TORCH_CHECK(
          t.numel() == input_tensor.numel(),
          "All output tensors must have same size as input tensor");
    }
  }

  TracingGuard tracingGuard(
      name_,
      comm_size_,
      "gather",
      root,
      sequence_number_,
      {input_tensor},
      output_tensor_list);

  c10::cuda::CUDAGuard device_guard(device_);
  cudaStream_t stream = getOperationStream(async_op);
  std::vector<at::Tensor> output_tensors;
  if (rank_ == root) {
    output_tensors = output_tensor_list;
  }
  auto work = async_op ? createWork(stream, timeout, input_tensor)
                       : createWork(stream, timeout);

  // Record start event before NCCL operations
  work->recordStart("gather", input_tensor);

#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 28, 3)
  if (contiguous_output) {
    void* recvbuff =
        rank_ == root ? output_tensor_list.front().data_ptr() : nullptr;
    waitForNcclOperation(
        nccl_api_->gather(
            input_tensor.data_ptr(),
            recvbuff,
            input_tensor.numel(),
            getNcclDataType(input_tensor),
            root,
            nccl_comm_,
            stream,
            native_config),
        timeout,
        "NCCL Gather failed");
    work->recordEnd();
    enqueueWork(work, stream);
    return work;
  }
#else
  std::ignore = std::tie(contiguous_output, native_config);
#endif

  if (rank_ == root) {
    // Root receives from all ranks (except itself)
    NCCL_CHECK(
        nccl_api_,
        nccl_comm_,
        nccl_api_->groupStart(),
        "NCCL GroupStart failed");
    try {
      for (int i = 0; i < comm_size_; ++i) {
        if (i != root) {
          NCCL_CHECK_NONBLOCKING(
              nccl_api_,
              nccl_comm_,
              nccl_api_->recv(
                  output_tensor_list[i].data_ptr(),
                  output_tensor_list[i].numel(),
                  getNcclDataType(output_tensor_list[i]),
                  i,
                  nccl_comm_,
                  stream),
              "NCCL Recv failed in gather");
        }
      }
    } catch (...) {
      NCCL_CHECK_IGNORE(
          nccl_api_, nccl_api_->groupEnd(), "NCCL GroupEnd failed");
      throw;
    }
    waitForNcclOperation(
        nccl_api_->groupEnd(), timeout, "NCCL GroupEnd failed");

    at::cuda::CUDAStreamGuard stream_guard(
        at::cuda::getStreamFromExternal(stream, device_.index()));
    output_tensor_list[root].copy_(input_tensor, true);
  } else {
    // Non-root ranks send to root
    NCCL_CHECK(
        nccl_api_,
        nccl_comm_,
        nccl_api_->groupStart(),
        "NCCL GroupStart failed");
    try {
      NCCL_CHECK_NONBLOCKING(
          nccl_api_,
          nccl_comm_,
          nccl_api_->send(
              input_tensor.data_ptr(),
              input_tensor.numel(),
              getNcclDataType(input_tensor),
              root,
              nccl_comm_,
              stream),
          "NCCL Send failed in gather");
    } catch (...) {
      NCCL_CHECK_IGNORE(
          nccl_api_, nccl_api_->groupEnd(), "NCCL GroupEnd failed");
      throw;
    }
    waitForNcclOperation(
        nccl_api_->groupEnd(), timeout, "NCCL GroupEnd failed");
  }

  // Record end event after NCCL operations
  work->recordEnd();

  // Enqueue the work after events have been recorded
  enqueueWork(work, stream);

  return work;
}

NCCLException::NCCLException(
    NcclApi& nccl_api,
    const std::string& message,
    ncclResult_t result,
    ncclComm_t comm)
    : message_(fmt::format(
          "{}: {} \nNCCL Last Error: {}",
          message,
          nccl_api.getErrorString(result),
          nccl_api.getLastError(comm))),
      result_(result) {}

const char* NCCLException::what() const noexcept {
  return message_.c_str();
}

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
