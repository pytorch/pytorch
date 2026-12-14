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
  closeCoalescing();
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
    // Errors are logged, not thrown, since this is a destructor.
    abortCommAndDetachMemory(
        options_c10d_->timeout,
        "NCCL Abort failed during destruction",
        /*ignoreErrors=*/true);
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

  // Before the watchdog starts, because init() has not set init_state_ yet, so
  // after a failure the destructor would neither stop the watchdog nor abort
  // the communicator.
  try {
    attachMemoryHook();
  } catch (...) {
    abortCommAndDetachMemory(
        options_c10d_->timeout,
        "NCCL Abort failed after attaching the memory hook failed",
        /*ignoreErrors=*/true);
    throw;
  }
  publishComm();

  if (!blocking_wait_ && !shutdown_) {
    timeout_thread_ = std::thread(&ProcessGroupNCCL::timeoutWatchdog, this);
  }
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
  closeCoalescing();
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
  abortCommAndDetachMemory(
      options_c10d_->timeout, "NCCL Abort failed", /*ignoreErrors=*/false);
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
c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::sendImpl(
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
  // Wrap standalone send in ncclGroupStart/End so a non-blocking NCCL comm
  // flushes the kernel launch before the end event is recorded (D109625550).
  return issueOp(
      "send",
      "NCCL Send failed",
      stream,
      timeout,
      async_op,
      tensor,
      std::nullopt,
      tensor,
      /*needs_group=*/true,
      /*host_blocking=*/false,
      [ptr = tensor.data_ptr(),
       count = static_cast<size_t>(tensor.numel()),
       dtype = getNcclDataType(tensor),
       dst](NcclApi& api, ncclComm_t comm, cudaStream_t s) {
        return api.send(ptr, count, dtype, dst, comm, s);
      });
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::recvImpl(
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
  return issueOp(
      "recv",
      "NCCL Recv failed",
      stream,
      timeout,
      async_op,
      std::nullopt,
      tensor,
      tensor,
      /*needs_group=*/true,
      /*host_blocking=*/false,
      [ptr = tensor.data_ptr(),
       count = static_cast<size_t>(tensor.numel()),
       dtype = getNcclDataType(tensor),
       src](NcclApi& api, ncclComm_t comm, cudaStream_t s) {
        return api.recv(ptr, count, dtype, src, comm, s);
      });
}

// Collective Operations
c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::broadcastImpl(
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
  return issueOp(
      "broadcast",
      "NCCL Broadcast failed",
      stream,
      timeout,
      async_op,
      tensor,
      tensor,
      tensor,
      /*needs_group=*/false,
      /*host_blocking=*/false,
      [ptr = tensor.data_ptr(),
       count = static_cast<size_t>(tensor.numel()),
       dtype = getNcclDataType(tensor),
       root,
       native_config](NcclApi& api, ncclComm_t comm, cudaStream_t s) {
        return api.bcast(ptr, count, dtype, root, comm, s, native_config);
      });
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::all_reduce(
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
  const auto dataType = getNcclDataType(tensor);
  auto redOp = getNcclReduceOp(op, nccl_comm_, tensor);
  const ncclRedOp_t ncclRedOp = coalescing_batch_
      ? retainCoalescedRedOp(std::move(redOp))
      : static_cast<ncclRedOp_t>(redOp);

  auto launch = [ptr = tensor.data_ptr(),
                 count = static_cast<size_t>(tensor.numel()),
                 dataType,
                 ncclRedOp,
                 native_config](NcclApi& api, ncclComm_t comm, cudaStream_t s) {
    return api.allReduce(
        ptr, ptr, count, dataType, ncclRedOp, comm, s, native_config);
  };
  if (C10_UNLIKELY(!coalescing_batch_ && redOp.factor_.defined())) {
    return issueOp(
        "all_reduce",
        "NCCL AllReduce failed",
        stream,
        timeout,
        async_op,
        std::vector<at::Tensor>{tensor, redOp.factor_},
        tensor,
        tensor,
        /*needs_group=*/false,
        /*host_blocking=*/false,
        std::move(launch));
  }
  return issueOp(
      "all_reduce",
      "NCCL AllReduce failed",
      stream,
      timeout,
      async_op,
      tensor,
      tensor,
      tensor,
      /*needs_group=*/false,
      /*host_blocking=*/false,
      std::move(launch));
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::reduceImpl(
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
  const auto dataType = getNcclDataType(tensor);
  auto redOp = getNcclReduceOp(op, nccl_comm_, tensor);
  const ncclRedOp_t ncclRedOp = coalescing_batch_
      ? retainCoalescedRedOp(std::move(redOp))
      : static_cast<ncclRedOp_t>(redOp);

  auto launch = [sendptr = tensor.data_ptr(),
                 recvptr = rank_ == root ? tensor.data_ptr() : nullptr,
                 count = static_cast<size_t>(tensor.numel()),
                 dataType,
                 ncclRedOp,
                 root,
                 native_config](NcclApi& api, ncclComm_t comm, cudaStream_t s) {
    return api.reduce(
        sendptr,
        recvptr,
        count,
        dataType,
        ncclRedOp,
        root,
        comm,
        s,
        native_config);
  };
  const at::Tensor write_tensor = rank_ == root ? tensor : at::Tensor();
  if (C10_UNLIKELY(!coalescing_batch_ && redOp.factor_.defined())) {
    return issueOp(
        "reduce",
        "NCCL Reduce failed",
        stream,
        timeout,
        async_op,
        std::vector<at::Tensor>{tensor, redOp.factor_},
        write_tensor,
        tensor,
        /*needs_group=*/false,
        /*host_blocking=*/false,
        std::move(launch));
  }
  return issueOp(
      "reduce",
      "NCCL Reduce failed",
      stream,
      timeout,
      async_op,
      tensor,
      write_tensor,
      tensor,
      /*needs_group=*/false,
      /*host_blocking=*/false,
      std::move(launch));
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::all_gather(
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
      local_outputs.push_back(
          at::empty(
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

  if (C10_UNLIKELY(coalescing_batch_ != nullptr)) {
    struct BroadcastOp {
      const void* sendptr;
      void* recvptr;
      size_t count;
      ncclDataType_t dtype;
      int root;
    };
    std::vector<BroadcastOp> bcasts;
    bcasts.reserve(comm_size_);
    for (int i = 0; i < comm_size_; ++i) {
      const auto& input = i == rank_ ? tensor : local_outputs[i];
      bcasts.push_back(
          BroadcastOp{
              input.data_ptr(),
              local_outputs[i].data_ptr(),
              static_cast<size_t>(local_outputs[i].numel()),
              getNcclDataType(local_outputs[i]),
              i});
    }
    auto launch = [bcasts = std::move(bcasts), native_config](
                      NcclApi& api, ncclComm_t comm, cudaStream_t s) {
      for (const auto& b : bcasts) {
        NCCL_CHECK_NONBLOCKING(
            &api,
            comm,
            api.broadcast(
                b.sendptr,
                b.recvptr,
                b.count,
                b.dtype,
                b.root,
                comm,
                s,
                native_config),
            "NCCL Broadcast failed in all_gather");
      }
    };
    std::vector<at::Tensor> retained{tensor};
    PostCopyFn post_copy;
    if (needs_staging) {
      for (size_t i = 0; i < local_outputs.size(); ++i) {
        if (local_outputs[i].device() != tensor_list[i].device()) {
          retained.push_back(local_outputs[i]);
        }
      }
      post_copy = [dsts = tensor_list,
                   srcs = std::move(local_outputs)](at::cuda::CUDAStream s) {
        at::cuda::CUDAStreamGuard stream_guard(s);
        for (size_t i = 0; i < dsts.size(); ++i) {
          if (srcs[i].device() != dsts[i].device()) {
            if (srcs[i].device() == s.device()) {
              c10::cuda::CUDACachingAllocator::recordStream(
                  srcs[i].storage().data_ptr(), s);
            }
            dsts[i].copy_(srcs[i], /*non_blocking=*/true);
          }
        }
      };
    }
    // Always flush symmetrically across ranks after list all_gather: one rank
    // may stage mixed-device outputs while another does not, and aliased
    // allgather also flushes after its post-copy.
    return issueOp(
        "all_gather",
        "NCCL Broadcast failed in all_gather",
        stream,
        timeout,
        async_op,
        retained,
        tensor_list,
        tensor,
        /*needs_group=*/true,
        /*host_blocking=*/false,
        std::move(launch),
        std::move(post_copy),
        /*flush_after=*/true);
  }

  auto launch = [&](NcclApi& api, ncclComm_t comm, cudaStream_t s) {
    for (int i = 0; i < comm_size_; ++i) {
      const auto& input = i == rank_ ? tensor : local_outputs[i];
      NCCL_CHECK_NONBLOCKING(
          &api,
          comm,
          api.broadcast(
              input.data_ptr(),
              local_outputs[i].data_ptr(),
              local_outputs[i].numel(),
              getNcclDataType(local_outputs[i]),
              i,
              comm,
              s,
              native_config),
          "NCCL Broadcast failed in all_gather");
    }
  };
  if (C10_UNLIKELY(needs_staging)) {
    return issueOp(
        "all_gather",
        "NCCL Broadcast failed in all_gather",
        stream,
        timeout,
        async_op,
        tensor,
        tensor_list,
        tensor,
        /*needs_group=*/true,
        /*host_blocking=*/false,
        launch,
        [&](at::cuda::CUDAStream s) {
          at::cuda::CUDAStreamGuard stream_guard(s);
          for (size_t i = 0; i < tensor_list.size(); ++i) {
            if (local_outputs[i].device() != tensor_list[i].device()) {
              tensor_list[i].copy_(local_outputs[i], /*non_blocking=*/true);
            }
          }
        });
  }
  return issueOp(
      "all_gather",
      "NCCL Broadcast failed in all_gather",
      stream,
      timeout,
      async_op,
      tensor,
      tensor_list,
      tensor,
      /*needs_group=*/true,
      /*host_blocking=*/false,
      launch);
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::allGatherSingleImpl(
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
  return issueOp(
      "_all_gather_base",
      "NCCL AllGather failed",
      stream,
      timeout,
      async_op,
      input,
      output,
      input,
      /*needs_group=*/false,
      /*host_blocking=*/false,
      [sendptr = input.data_ptr(),
       recvptr = output.data_ptr(),
       count = static_cast<size_t>(input.numel()),
       dtype = getNcclDataType(input),
       native_config](NcclApi& api, ncclComm_t comm, cudaStream_t s) {
        return api.allGather(
            sendptr, recvptr, count, dtype, comm, s, native_config);
      });
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::reduce_scatter(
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
  const auto dataType = getNcclDataType(output);
  auto redOp = getNcclReduceOp(op, nccl_comm_, output);
  const ncclRedOp_t ncclRedOp = coalescing_batch_
      ? retainCoalescedRedOp(std::move(redOp))
      : static_cast<ncclRedOp_t>(redOp);

  if (C10_UNLIKELY(coalescing_batch_ != nullptr)) {
    struct ReduceItem {
      const void* sendptr;
      void* recvptr;
      size_t count;
      int root;
    };
    std::vector<ReduceItem> items;
    items.reserve(comm_size_);
    for (int i = 0; i < comm_size_; ++i) {
      items.push_back(
          ReduceItem{
              input_list[i].data_ptr(),
              i == rank_ ? output.data_ptr() : nullptr,
              static_cast<size_t>(
                  i == rank_ ? output.numel() : input_list[i].numel()),
              i});
    }
    return issueOp(
        "reduce_scatter",
        "NCCL Reduce failed in reduce_scatter",
        stream,
        timeout,
        async_op,
        input_list,
        output,
        input_list,
        /*needs_group=*/true,
        /*host_blocking=*/false,
        [items = std::move(items), dataType, ncclRedOp, native_config](
            NcclApi& api, ncclComm_t comm, cudaStream_t s) {
          for (const auto& item : items) {
            NCCL_CHECK_NONBLOCKING(
                &api,
                comm,
                api.reduce(
                    item.sendptr,
                    item.recvptr,
                    item.count,
                    dataType,
                    ncclRedOp,
                    item.root,
                    comm,
                    s,
                    native_config),
                "NCCL Reduce failed in reduce_scatter");
          }
        });
  }

  auto launch = [&](NcclApi& api, ncclComm_t comm, cudaStream_t s) {
    for (int i = 0; i < comm_size_; ++i) {
      NCCL_CHECK_NONBLOCKING(
          &api,
          comm,
          api.reduce(
              input_list[i].data_ptr(),
              i == rank_ ? output.data_ptr() : nullptr,
              i == rank_ ? output.numel() : input_list[i].numel(),
              dataType,
              ncclRedOp,
              i,
              comm,
              s,
              native_config),
          "NCCL Reduce failed in reduce_scatter");
    }
  };
  if (C10_UNLIKELY(redOp.factor_.defined())) {
    std::vector<at::Tensor> inputs = input_list;
    inputs.push_back(redOp.factor_);
    return issueOp(
        "reduce_scatter",
        "NCCL Reduce failed in reduce_scatter",
        stream,
        timeout,
        async_op,
        inputs,
        output,
        input_list,
        /*needs_group=*/true,
        /*host_blocking=*/false,
        launch);
  }
  return issueOp(
      "reduce_scatter",
      "NCCL Reduce failed in reduce_scatter",
      stream,
      timeout,
      async_op,
      input_list,
      output,
      input_list,
      /*needs_group=*/true,
      /*host_blocking=*/false,
      launch);
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::reduceScatterSingleImpl(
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
  const auto dataType = getNcclDataType(input);
  auto redOp = getNcclReduceOp(op, nccl_comm_, input);
  const ncclRedOp_t ncclRedOp = coalescing_batch_
      ? retainCoalescedRedOp(std::move(redOp))
      : static_cast<ncclRedOp_t>(redOp);

  auto launch = [sendptr = input.data_ptr(),
                 recvptr = output.data_ptr(),
                 count = static_cast<size_t>(output.numel()),
                 dataType,
                 ncclRedOp,
                 native_config](NcclApi& api, ncclComm_t comm, cudaStream_t s) {
    return api.reduceScatter(
        sendptr, recvptr, count, dataType, ncclRedOp, comm, s, native_config);
  };
  if (C10_UNLIKELY(!coalescing_batch_ && redOp.factor_.defined())) {
    return issueOp(
        "_reduce_scatter_base",
        "NCCL ReduceScatter failed",
        stream,
        timeout,
        async_op,
        std::vector<at::Tensor>{input, redOp.factor_},
        output,
        input,
        /*needs_group=*/false,
        /*host_blocking=*/false,
        std::move(launch));
  }
  return issueOp(
      "_reduce_scatter_base",
      "NCCL ReduceScatter failed",
      stream,
      timeout,
      async_op,
      input,
      output,
      input,
      /*needs_group=*/false,
      /*host_blocking=*/false,
      std::move(launch));
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::allToAllSingleImpl(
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
  size_t chunk_size = input.numel() / comm_size_;
  const auto data_type = getNcclDataType(input);

#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 28, 0)
  return issueOp(
      "all_to_all",
      "NCCL AllToAll failed",
      stream,
      timeout,
      async_op,
      input,
      output,
      input,
      /*needs_group=*/false,
      /*host_blocking=*/false,
      [sendptr = input.data_ptr(),
       recvptr = output.data_ptr(),
       chunk_size,
       data_type,
       native_config](NcclApi& api, ncclComm_t comm, cudaStream_t s) {
        return api.allToAll(
            sendptr, recvptr, chunk_size, data_type, comm, s, native_config);
      });
#else
  std::ignore = native_config;
  size_t offset = chunk_size * wordSize(data_type);
  char* sptr = static_cast<char*>(input.data_ptr());
  char* rptr = static_cast<char*>(output.data_ptr());
  int comm_size = comm_size_;
  return issueOp(
      "all_to_all",
      "NCCL AllToAll failed",
      stream,
      timeout,
      async_op,
      input,
      output,
      input,
      /*needs_group=*/true,
      /*host_blocking=*/false,
      [sptr, rptr, offset, chunk_size, data_type, comm_size](
          NcclApi& api, ncclComm_t comm, cudaStream_t s) {
        for (int i = 0; i < comm_size; ++i) {
          NCCL_CHECK_NONBLOCKING(
              &api,
              comm,
              api.send(sptr + i * offset, chunk_size, data_type, i, comm, s),
              "NCCL Send failed in allToAllSingleImpl");
          NCCL_CHECK_NONBLOCKING(
              &api,
              comm,
              api.recv(rptr + i * offset, chunk_size, data_type, i, comm, s),
              "NCCL Recv failed in allToAllSingleImpl");
        }
      });
#endif
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::all_to_all_v_single(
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

  // Convert split sizes to arrays and calculate displacements
  std::vector<size_t> sendcounts(comm_size_);
  std::vector<size_t> recvcounts(comm_size_);
  std::vector<size_t> senddispls(comm_size_);
  std::vector<size_t> recvdispls(comm_size_);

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
  int comm_size = comm_size_;

  return issueOp(
      "all_to_all",
      "NCCL AllToAllv failed",
      stream,
      timeout,
      async_op,
      input,
      output,
      input,
      /*needs_group=*/true,
      /*host_blocking=*/false,
      [sptr,
       rptr,
       sendcounts = std::move(sendcounts),
       recvcounts = std::move(recvcounts),
       senddispls = std::move(senddispls),
       recvdispls = std::move(recvdispls),
       type_size,
       data_type,
       comm_size](NcclApi& api, ncclComm_t comm, cudaStream_t s) {
        for (int i = 0; i < comm_size; ++i) {
          NCCL_CHECK_NONBLOCKING(
              &api,
              comm,
              api.send(
                  sptr + senddispls[i] * type_size,
                  sendcounts[i],
                  data_type,
                  i,
                  comm,
                  s),
              "NCCL Send failed in all_to_all_v_single");
          NCCL_CHECK_NONBLOCKING(
              &api,
              comm,
              api.recv(
                  rptr + recvdispls[i] * type_size,
                  recvcounts[i],
                  data_type,
                  i,
                  comm,
                  s),
              "NCCL Recv failed in all_to_all_v_single");
        }
      });
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::all_to_all(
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

  if (C10_UNLIKELY(coalescing_batch_ != nullptr)) {
    struct P2PPair {
      const void* sendptr;
      size_t sendcount;
      ncclDataType_t sendtype;
      void* recvptr;
      size_t recvcount;
      ncclDataType_t recvtype;
      int peer;
    };
    std::vector<P2PPair> pairs;
    pairs.reserve(comm_size_);
    for (int i = 0; i < comm_size_; ++i) {
      pairs.push_back(
          P2PPair{
              input_tensor_list[i].data_ptr(),
              static_cast<size_t>(input_tensor_list[i].numel()),
              getNcclDataType(input_tensor_list[i]),
              output_tensor_list[i].data_ptr(),
              static_cast<size_t>(output_tensor_list[i].numel()),
              getNcclDataType(output_tensor_list[i]),
              i});
    }
    return issueOp(
        "all_to_all",
        "NCCL AllToAll failed",
        stream,
        timeout,
        async_op,
        input_tensor_list,
        output_tensor_list,
        input_tensor_list,
        /*needs_group=*/true,
        /*host_blocking=*/false,
        [pairs = std::move(pairs)](
            NcclApi& api, ncclComm_t comm, cudaStream_t s) {
          for (const auto& p : pairs) {
            NCCL_CHECK_NONBLOCKING(
                &api,
                comm,
                api.send(p.sendptr, p.sendcount, p.sendtype, p.peer, comm, s),
                "NCCL Send failed in all_to_all");
            NCCL_CHECK_NONBLOCKING(
                &api,
                comm,
                api.recv(p.recvptr, p.recvcount, p.recvtype, p.peer, comm, s),
                "NCCL Recv failed in all_to_all");
          }
        });
  }

  return issueOp(
      "all_to_all",
      "NCCL AllToAll failed",
      stream,
      timeout,
      async_op,
      input_tensor_list,
      output_tensor_list,
      input_tensor_list,
      /*needs_group=*/true,
      /*host_blocking=*/false,
      [&](NcclApi& api, ncclComm_t comm, cudaStream_t s) {
        for (int i = 0; i < comm_size_; ++i) {
          NCCL_CHECK_NONBLOCKING(
              &api,
              comm,
              api.send(
                  input_tensor_list[i].data_ptr(),
                  input_tensor_list[i].numel(),
                  getNcclDataType(input_tensor_list[i]),
                  i,
                  comm,
                  s),
              "NCCL Send failed in all_to_all");
          NCCL_CHECK_NONBLOCKING(
              &api,
              comm,
              api.recv(
                  output_tensor_list[i].data_ptr(),
                  output_tensor_list[i].numel(),
                  getNcclDataType(output_tensor_list[i]),
                  i,
                  comm,
                  s),
              "NCCL Recv failed in all_to_all");
        }
      });
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::barrierImpl(
    bool async_op,
    std::chrono::milliseconds timeout) {
  checkInitialized();
  checkAndAbortIfTimedOutOrError();

  // Allocated here rather than in initNcclResources() so that merely creating a
  // process group never touches the CUDA caching allocator.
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

  // A synchronous barrier host-blocks the CPU thread in synchronizeInternal(),
  // matching stock ProcessGroupNCCL; async barriers stay stream-ordered.
  return issueOp(
      "barrier",
      "NCCL Barrier failed",
      stream,
      timeout,
      async_op,
      std::nullopt,
      std::nullopt,
      {},
      /*needs_group=*/false,
      /*host_blocking=*/!async_op,
      [ptr = barrier_buffer_.get()](
          NcclApi& api, ncclComm_t comm, cudaStream_t s) {
        return api.allReduce(ptr, ptr, 1, ncclFloat32, ncclSum, comm, s);
      });
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::scatterImpl(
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

  if (rank_ == root) {
    if (C10_UNLIKELY(coalescing_batch_ != nullptr)) {
      struct SendItem {
        const void* ptr;
        size_t count;
        ncclDataType_t dtype;
        int peer;
      };
      std::vector<SendItem> sends;
      sends.reserve(comm_size_ > 0 ? comm_size_ - 1 : 0);
      for (int i = 0; i < comm_size_; ++i) {
        if (i != root) {
          sends.push_back(
              SendItem{
                  input_tensor_list[i].data_ptr(),
                  static_cast<size_t>(input_tensor_list[i].numel()),
                  getNcclDataType(input_tensor_list[i]),
                  i});
        }
      }
      return issueOp(
          "scatter",
          "NCCL Send failed in scatter",
          stream,
          timeout,
          async_op,
          input_tensor_list,
          output_tensor,
          output_tensor,
          /*needs_group=*/true,
          /*host_blocking=*/false,
          [sends = std::move(sends)](
              NcclApi& api, ncclComm_t comm, cudaStream_t s) {
            for (const auto& item : sends) {
              NCCL_CHECK_NONBLOCKING(
                  &api,
                  comm,
                  api.send(
                      item.ptr, item.count, item.dtype, item.peer, comm, s),
                  "NCCL Send failed in scatter");
            }
          },
          [dst = output_tensor,
           src = input_tensor_list[root]](at::cuda::CUDAStream s) mutable {
            at::cuda::CUDAStreamGuard stream_guard(s);
            dst.copy_(src, /*non_blocking=*/true);
          },
          /*flush_after=*/true);
    }
    return issueOp(
        "scatter",
        "NCCL Send failed in scatter",
        stream,
        timeout,
        async_op,
        input_tensor_list,
        output_tensor,
        output_tensor,
        /*needs_group=*/true,
        /*host_blocking=*/false,
        [&](NcclApi& api, ncclComm_t comm, cudaStream_t s) {
          for (int i = 0; i < comm_size_; ++i) {
            if (i != root) {
              NCCL_CHECK_NONBLOCKING(
                  &api,
                  comm,
                  api.send(
                      input_tensor_list[i].data_ptr(),
                      input_tensor_list[i].numel(),
                      getNcclDataType(input_tensor_list[i]),
                      i,
                      comm,
                      s),
                  "NCCL Send failed in scatter");
            }
          }
        },
        [&](at::cuda::CUDAStream s) {
          at::cuda::CUDAStreamGuard stream_guard(s);
          output_tensor.copy_(input_tensor_list[root], /*non_blocking=*/true);
        });
  }

  return issueOp(
      "scatter",
      "NCCL Recv failed in scatter",
      stream,
      timeout,
      async_op,
      std::nullopt,
      output_tensor,
      output_tensor,
      /*needs_group=*/true,
      /*host_blocking=*/false,
      [ptr = output_tensor.data_ptr(),
       count = static_cast<size_t>(output_tensor.numel()),
       dtype = getNcclDataType(output_tensor),
       root](NcclApi& api, ncclComm_t comm, cudaStream_t s) {
        return api.recv(ptr, count, dtype, root, comm, s);
      },
      nullptr,
      /*flush_after=*/true);
}

c10::intrusive_ptr<::c10d::Work> ProcessGroupNCCL::gatherImpl(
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

#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 28, 3)
  if (contiguous_output) {
    void* recvbuff =
        rank_ == root ? output_tensor_list.front().data_ptr() : nullptr;
    return issueOp(
        "gather",
        "NCCL Gather failed",
        stream,
        timeout,
        async_op,
        input_tensor,
        output_tensor_list,
        input_tensor,
        /*needs_group=*/false,
        /*host_blocking=*/false,
        [sendptr = input_tensor.data_ptr(),
         recvbuff,
         count = static_cast<size_t>(input_tensor.numel()),
         dtype = getNcclDataType(input_tensor),
         root,
         native_config](NcclApi& api, ncclComm_t comm, cudaStream_t s) {
          return api.gather(
              sendptr, recvbuff, count, dtype, root, comm, s, native_config);
        });
  }
#else
  std::ignore = std::tie(contiguous_output, native_config);
#endif

  if (rank_ == root) {
    if (C10_UNLIKELY(coalescing_batch_ != nullptr)) {
      struct RecvItem {
        void* ptr;
        size_t count;
        ncclDataType_t dtype;
        int peer;
      };
      std::vector<RecvItem> recvs;
      recvs.reserve(comm_size_ > 0 ? comm_size_ - 1 : 0);
      for (int i = 0; i < comm_size_; ++i) {
        if (i != root) {
          recvs.push_back(
              RecvItem{
                  output_tensor_list[i].data_ptr(),
                  static_cast<size_t>(output_tensor_list[i].numel()),
                  getNcclDataType(output_tensor_list[i]),
                  i});
        }
      }
      return issueOp(
          "gather",
          "NCCL Recv failed in gather",
          stream,
          timeout,
          async_op,
          input_tensor,
          output_tensor_list,
          input_tensor,
          /*needs_group=*/true,
          /*host_blocking=*/false,
          [recvs = std::move(recvs)](
              NcclApi& api, ncclComm_t comm, cudaStream_t s) {
            for (const auto& r : recvs) {
              NCCL_CHECK_NONBLOCKING(
                  &api,
                  comm,
                  api.recv(r.ptr, r.count, r.dtype, r.peer, comm, s),
                  "NCCL Recv failed in gather");
            }
          },
          [dst = output_tensor_list[root],
           src = input_tensor](at::cuda::CUDAStream s) mutable {
            at::cuda::CUDAStreamGuard stream_guard(s);
            dst.copy_(src, /*non_blocking=*/true);
          },
          /*flush_after=*/true);
    }
    return issueOp(
        "gather",
        "NCCL Recv failed in gather",
        stream,
        timeout,
        async_op,
        input_tensor,
        output_tensor_list,
        input_tensor,
        /*needs_group=*/true,
        /*host_blocking=*/false,
        [&](NcclApi& api, ncclComm_t comm, cudaStream_t s) {
          for (int i = 0; i < comm_size_; ++i) {
            if (i != root) {
              NCCL_CHECK_NONBLOCKING(
                  &api,
                  comm,
                  api.recv(
                      output_tensor_list[i].data_ptr(),
                      output_tensor_list[i].numel(),
                      getNcclDataType(output_tensor_list[i]),
                      i,
                      comm,
                      s),
                  "NCCL Recv failed in gather");
            }
          }
        },
        [&](at::cuda::CUDAStream s) {
          at::cuda::CUDAStreamGuard stream_guard(s);
          output_tensor_list[root].copy_(input_tensor, /*non_blocking=*/true);
        });
  }

  return issueOp(
      "gather",
      "NCCL Send failed in gather",
      stream,
      timeout,
      async_op,
      input_tensor,
      std::nullopt,
      input_tensor,
      /*needs_group=*/true,
      /*host_blocking=*/false,
      [ptr = input_tensor.data_ptr(),
       count = static_cast<size_t>(input_tensor.numel()),
       dtype = getNcclDataType(input_tensor),
       root](NcclApi& api, ncclComm_t comm, cudaStream_t s) {
        return api.send(ptr, count, dtype, root, comm, s);
      },
      nullptr,
      /*flush_after=*/true);
}

NCCLException::NCCLException(
    NcclApi& nccl_api,
    const std::string& message,
    ncclResult_t result,
    ncclComm_t comm)
    : message_(
          fmt::format(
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
