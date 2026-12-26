/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "CuptiActivityApi.h"

#include <chrono>
#include <mutex>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

#include "DeviceUtil.h"
#include "Logger.h"

using namespace std::chrono;

namespace KINETO_NAMESPACE {

// Set to 4MB to avoid constantly creating buffers (especially for networks
// that have many small memcpy such as sparseNN). CUPTI recommends between
// 1MB to 10MB.
// Given the kDefaultActivitiesMaxGpuBufferSize is around 128MB, in the worst
// case, there will be 32 buffers contending for the mutex.
constexpr size_t kBufSize(size_t{4} * 1024 * 1024);
constexpr uint32_t kCuptiBufferRejectionMinVersion = 27;

static inline bool cuptiTearDown_() {
  return isEnvVarSetToOne("TEARDOWN_CUPTI");
}

static inline bool cuptiLazyInit_() {
  return cuptiTearDown_() && !isEnvVarSetToOne("DISABLE_CUPTI_LAZY_REINIT");
}

static inline void reenableCuptiCallbacks_(CuptiCallbackApi& cbapi) {
  // Re-enable callbacks from the past if they exist.
  LOG(INFO) << "Re-enable previous CUPTI callbacks - Starting";
  VLOG(1) << "  CUPTI subscriber before reinit:" << cbapi.getCuptiSubscriber();
  cbapi.initCallbackApi();
  if (cbapi.initSuccess()) {
    VLOG(1) << "  CUPTI subscriber after reinit:" << cbapi.getCuptiSubscriber();
    bool status = cbapi.reenableCallbacks();
    if (!status) {
      LOG(WARNING)
          << "Re-enable previous CUPTI callbacks - Failed to reenableCallbacks";
    } else {
      LOG(INFO) << "Re-enable previous CUPTI callbacks - Successful";
    }
  } else {
    LOG(WARNING)
        << "Re-enable previous CUPTI callbacks - Failed to initCallbackApi";
  }
}

// release() enables this domain only so that an exit callback can finalize.
static inline void disableFinalizeCallbackDomain_(
    CuptiCallbackApi& callbackApi) {
  callbackApi.disableCallbackDomain(CUPTI_CB_DOMAIN_RUNTIME_API);
}

static bool isFatalCuptiEnableError_(CUptiResult status) {
  return status == CUPTI_ERROR_INVALID_DEVICE ||
      status == CUPTI_ERROR_INSUFFICIENT_PRIVILEGES;
}

static void logCuptiEnableError_(
    const char* apiCall,
    CUptiResult status,
    uint32_t cuptiVersion) {
  const char* errstr = nullptr;
  cuptiGetResultString(status, &errstr);
  const char* errName = errstr != nullptr ? errstr : "unknown CUPTI error";

  const char* hint = "";
  if (status == CUPTI_ERROR_INVALID_DEVICE) {
    hint =
        " The loaded libcupti does not support this GPU architecture; "
        "upgrade to a newer PyTorch CUDA build or nvidia-cuda-cupti.";
  } else if (status == CUPTI_ERROR_INSUFFICIENT_PRIVILEGES) {
    hint =
        " Insufficient privileges to use CUPTI; see "
        "https://developer.nvidia.com/ERR_NVGPUCTRPERM.";
  }

  LOG(ERROR) << "CUPTI " << apiCall << " failed with " << errName
             << " (code=" << static_cast<int>(status)
             << ", cuptiVersion=" << cuptiVersion
             << "); disabling GPU activity tracing." << hint;
}

CuptiActivityApi::~CuptiActivityApi() {
  // The singleton is never destroyed, so this runs only for the objects that
  // tests create.
  if (!resubscribeThread_.joinable()) {
    return;
  }
  if (inForkedChild()) {
    // The thread exists only in the parent.
    resubscribeThread_.detach();
    return;
  }
  // Otherwise the thread may wait forever for a finalize.
  cancelPendingTeardown();
  resubscribeThread_.join();
}

CuptiActivityApi& CuptiActivityApi::singleton() {
  static auto* instance = new CuptiActivityApi();
  return *instance;
}

bool CuptiActivityApi::isAvailable(uint32_t& version) const {
  return isGpuAvailable() &&
      CUPTI_CALL_NOWARN(cuptiGetVersion(&version)) == CUPTI_SUCCESS;
}

void CuptiActivityApi::pushCorrelationID(int id, CorrelationFlowType type) {
  if (!singleton().externalCorrelationEnabled_.load(
          std::memory_order_relaxed)) {
    return;
  }
  VLOG(2) << "pushCorrelationID(" << id << ")";
  switch (type) {
    case Default:
      CUPTI_CALL(cuptiActivityPushExternalCorrelationId(
          CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, id));
      break;
    case User:
      CUPTI_CALL(cuptiActivityPushExternalCorrelationId(
          CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM1, id));
  }
}

void CuptiActivityApi::popCorrelationID(CorrelationFlowType type) {
  if (!singleton().externalCorrelationEnabled_.load(
          std::memory_order_relaxed)) {
    return;
  }
  switch (type) {
    case Default:
      CUPTI_CALL(cuptiActivityPopExternalCorrelationId(
          CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, nullptr));
      break;
    case User:
      CUPTI_CALL(cuptiActivityPopExternalCorrelationId(
          CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM1, nullptr));
  }
}

static bool nextActivityRecord(
    uint8_t* buffer,
    size_t valid_size,
    CUpti_Activity*& record) {
  CUptiResult status = CUPTI_CALL_NOWARN(
      cuptiActivityGetNextRecord(buffer, valid_size, &record));
  if (status != CUPTI_SUCCESS) {
    if (status != CUPTI_ERROR_MAX_LIMIT_REACHED) {
      CUPTI_CALL(status);
    }
    record = nullptr;
  }
  return record != nullptr;
}

void CuptiActivityApi::setMaxBufferSize(int64_t size) {
  maxGpuBufferCount_ = static_cast<int64_t>(1 + size / kBufSize);
}

void CuptiActivityApi::setDeviceBufferSize(size_t size) {
  size_t valueSize = sizeof(size_t);
  CUPTI_CALL(cuptiActivitySetAttribute(
      CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_SIZE, &valueSize, &size));
}

void CuptiActivityApi::setDeviceBufferPoolLimit(size_t limit) {
  size_t valueSize = sizeof(size_t);
  CUPTI_CALL(cuptiActivitySetAttribute(
      CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_POOL_LIMIT, &valueSize, &limit));
}

void CuptiActivityApi::forceLoadCupti() {
  CUPTI_CALL(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
}

void CuptiActivityApi::preConfigureCUPTI() {
  if (!isGpuAvailable()) {
    return;
  }
}

void CUPTIAPI CuptiActivityApi::bufferRequestedTrampoline(
    uint8_t** buffer,
    size_t* size,
    size_t* maxNumRecords) {
  singleton().bufferRequested(buffer, size, maxNumRecords);
}

void CuptiActivityApi::bufferRequested(
    uint8_t** buffer,
    size_t* size,
    size_t* maxNumRecords) {
  std::lock_guard<std::mutex> guard(mutex_);
  LOG(VERBOSE) << "CUPTI buffer requested";

  if (!stopCollection &&
      static_cast<int64_t>(allocatedGpuTraceBuffers_.size()) >=
          maxGpuBufferCount_) {
    stopCollection = true;
    LOG(WARNING) << "Exceeded max GPU buffer count ("
                 << allocatedGpuTraceBuffers_.size()
                 << " >= " << maxGpuBufferCount_ << ") - terminating tracing";
  }
  // Rejecting buffers can crash CUPTI before API v27 (CUDA 12.9), so older or
  // unknown versions must receive valid buffers until tracing terminates.
  if (stopCollection && canRejectBuffer_) {
    *buffer = nullptr;
    *size = 0;
    *maxNumRecords = 0;
    return;
  }

  auto buf = std::make_unique<CuptiActivityBuffer>(kBufSize);
  *buffer = buf->data();
  *size = kBufSize;

  allocatedGpuTraceBuffers_[*buffer] = std::move(buf);

  *maxNumRecords = 0;
}

std::unique_ptr<CuptiActivityBufferMap> CuptiActivityApi::activityBuffers() {
  {
    std::lock_guard<std::mutex> guard(mutex_);
    if (allocatedGpuTraceBuffers_.empty()) {
      if (readyGpuTraceBuffers_) {
        return std::move(readyGpuTraceBuffers_);
      }
      return nullptr;
    }
  }

  VLOG(1) << "Flushing GPU activity buffers";
  time_point<system_clock> t1;
  if (VLOG_IS_ON(1)) {
    t1 = system_clock::now();
  }
  // Can't hold mutex_ during this call, since bufferCompleted
  // will be called by libcupti and mutex_ is acquired there.
  flushCupti(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
  if (VLOG_IS_ON(1)) {
    flushOverhead =
        duration_cast<microseconds>(system_clock::now() - t1).count();
  }

#if (CUDART_VERSION >= 12030)
  // Clear out per-thread buffer flag in case it was set
  uint8_t value = 0;
  size_t sizeof_value = sizeof(value);

  CUPTI_CALL(cuptiActivitySetAttribute(
      CUPTI_ACTIVITY_ATTR_PER_THREAD_ACTIVITY_BUFFER, &sizeof_value, &value));
#endif // (CUDART_VERSION >= 12030)
  std::lock_guard<std::mutex> guard(mutex_);
  // Transfer ownership of buffers to caller. A new map is created on-demand.
  return std::move(readyGpuTraceBuffers_);
}

int CuptiActivityApi::processActivitiesForBuffer(
    uint8_t* buf,
    size_t validSize,
    const std::function<void(const CUpti_Activity*)>& handler) {
  int count = 0;
  if (buf && validSize) {
    CUpti_Activity* record{nullptr};
    while ((nextActivityRecord(buf, validSize, record))) {
      handler(record);
      ++count;
    }
  }
  return count;
}

const std::pair<int, size_t> CuptiActivityApi::processActivities(
    CuptiActivityBufferMap& buffers,
    const std::function<void(const CUpti_Activity*)>& handler) {
  std::pair<int, size_t> res{0, 0};
  for (auto& pair : buffers) {
    // No lock needed - only accessed from this thread
    auto& buf = pair.second;
    res.first += processActivitiesForBuffer(buf->data(), buf->size(), handler);
    res.second += buf->size();
  }
  return res;
}

void CuptiActivityApi::flushActivities() {
  flushCupti(0);
}

void CuptiActivityApi::clearActivities() {
  {
    std::lock_guard<std::mutex> guard(mutex_);
    if (allocatedGpuTraceBuffers_.empty()) {
      // Nothing is in flight, so there is nothing to flush - but CUPTI may have
      // already handed back completed buffers, and callers ask us to clear so
      // that those records do not reach the trace.
      readyGpuTraceBuffers_.reset();
      return;
    }
  }
  // Can't hold mutex_ during this call, since bufferCompleted
  // will be called by libcupti and mutex_ is acquired there.
  flushCupti(0);
  // FIXME: We might want to make sure we reuse
  // the same memory during warmup and tracing.
  // Also, try to use the amount of memory required
  // for active tracing during warmup.
  std::lock_guard<std::mutex> guard(mutex_);
  // Throw away ready buffers as a result of above flush
  readyGpuTraceBuffers_.reset();
}

void CUPTIAPI CuptiActivityApi::bufferCompletedTrampoline(
    CUcontext ctx,
    uint32_t streamId,
    uint8_t* buffer,
    size_t /* unused */,
    size_t validSize) {
  singleton().bufferCompleted(ctx, streamId, buffer, 0, validSize);
}

void CuptiActivityApi::bufferCompleted(
    CUcontext ctx,
    uint32_t streamId,
    uint8_t* buffer,
    size_t /* unused */,
    size_t validSize) {
  {
    std::lock_guard<std::mutex> guard(mutex_);
    auto it = allocatedGpuTraceBuffers_.find(buffer);
    if (it == allocatedGpuTraceBuffers_.end()) {
      LOG(ERROR) << "bufferCompleted called with unknown buffer: "
                 << static_cast<void*>(buffer);
      return;
    }

    if (stopCollection && !canRejectBuffer_) {
      // Prevent buffers from accumulating when CUPTI cannot reject them.
      allocatedGpuTraceBuffers_.erase(it);
      return;
    }

    if (!readyGpuTraceBuffers_) {
      readyGpuTraceBuffers_ = std::make_unique<CuptiActivityBufferMap>();
    }
    // Set valid size of buffer before moving to ready map
    it->second->setSize(validSize);
    (*readyGpuTraceBuffers_)[it->first] = std::move(it->second);
    allocatedGpuTraceBuffers_.erase(it);
  }

  // report any records dropped from the queue; to avoid unnecessary cupti
  // API calls, we make it report only in verbose mode (it doesn't happen
  // often in our testing anyways)
  // Can't hold mutex_ during this call, since cuptiActivityGetNumDroppedRecords
  // re-enters CUPTI and can acquire CUPTI's internal lock, while CUPTI
  // callbacks (e.g. bufferRequested) acquire mutex_ under that same lock -
  // causing an ABBA deadlock in multi-threaded environments (e.g. free-threaded
  // Python).
  if (VLOG_IS_ON(1)) {
    size_t dropped = 0;
    CUPTI_CALL(cuptiActivityGetNumDroppedRecords(ctx, streamId, &dropped));
    if (dropped != 0) {
      LOG(WARNING) << "Dropped " << dropped << " activity records";
    }
  }
}

bool CuptiActivityApi::enableCuptiActivities(
    const std::set<ActivityType>& selected_activities,
    bool enablePerThreadBuffers) {
  // A forked child may have inherited lifecycleMutex_ locked.
  std::unique_lock<std::mutex> guard(lifecycleMutex_, std::defer_lock);

  if (!inForkedChild()) {
    guard.lock();
    if (state_.load() != LifecycleState::InUse) {
      // toggleCollectionDynamic() lost a race with the end of the trace.
      LOG(INFO) << "No trace holds CUPTI; not enabling activities";
      return true;
    }
  }

  uint32_t cuptiVersion = 0;
  CUPTI_CALL(cuptiGetVersion(&cuptiVersion));
  {
    std::lock_guard<std::mutex> guard(mutex_);
    canRejectBuffer_ = cuptiVersion >= kCuptiBufferRejectionMinVersion;
    // Reset before callbacks can run for the new trace.
    stopCollection = false;
  }

  if (enablePerThreadBuffers) {
#if (CUDART_VERSION >= 12030)
    uint8_t value = 1;
    size_t sizeof_value = sizeof(value);
    LOG(INFO) << ("Enabling per-thread activity buffer");
    CUPTI_CALL(cuptiActivitySetAttribute(
        CUPTI_ACTIVITY_ATTR_PER_THREAD_ACTIVITY_BUFFER, &sizeof_value, &value));
#else
    LOG(WARNING) << "Per-thread activity buffer is not supported on CUDA";
#endif // (CUDART_VERSION >= 12030)
  } else {
    LOG(VERBOSE) << ("Not enabling per-thread activity buffer");
  }

  const CUptiResult regStatus = CUPTI_CALL_NOWARN(
      cuptiActivityRegisterCallbacks(
          bufferRequestedTrampoline, bufferCompletedTrampoline));
  if (regStatus != CUPTI_SUCCESS) {
    logCuptiEnableError_(
        "cuptiActivityRegisterCallbacks", regStatus, cuptiVersion);
    return false;
  }

  externalCorrelationEnabled_.store(false, std::memory_order_relaxed);
  cudaEventActivityEnabled_.store(false, std::memory_order_relaxed);

  size_t attempted = 0;
  std::vector<CUpti_ActivityKind> enabledKinds;
  CUptiResult firstError = CUPTI_SUCCESS;
  CUptiResult fatalError = CUPTI_SUCCESS;

  auto tryEnable = [&](CUpti_ActivityKind kind, const char* kindName) -> bool {
    ++attempted;
    const CUptiResult status = CUPTI_CALL_NOWARN(cuptiActivityEnable(kind));
    if (status == CUPTI_SUCCESS) {
      enabledKinds.push_back(kind);
      return true;
    }
    if (firstError == CUPTI_SUCCESS) {
      firstError = status;
    }
    if (isFatalCuptiEnableError_(status)) {
      fatalError = status;
    } else {
      const char* errstr = nullptr;
      cuptiGetResultString(status, &errstr);
      LOG(WARNING) << fmt::format(
          "function cuptiActivityEnable({}) failed with error {} ({})",
          kindName,
          errstr != nullptr ? errstr : "unknown CUPTI error",
          static_cast<int>(status));
    }
    return false;
  };

  using enum ActivityType;
  for (const auto& activity : selected_activities) {
    if (activity == GPU_MEMCPY) {
      tryEnable(CUPTI_ACTIVITY_KIND_MEMCPY, "CUPTI_ACTIVITY_KIND_MEMCPY");
    }
    if (activity == GPU_MEMSET) {
      tryEnable(CUPTI_ACTIVITY_KIND_MEMSET, "CUPTI_ACTIVITY_KIND_MEMSET");
    }
    if (activity == CONCURRENT_KERNEL) {
      tryEnable(
          CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
          "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL");
    }
    if (activity == EXTERNAL_CORRELATION) {
      if (tryEnable(
              CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION,
              "CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION")) {
        externalCorrelationEnabled_.store(true, std::memory_order_relaxed);
      }
    }
    if (activity == CUDA_SYNC) {
      // Cases (build-time CUDA; runtime CUPTI and driver versions)
      //
      // CUDA build < 13.0, runtime CUPTI < 12.9 ->
      // CUPTI_ACTIVITY_KIND_SYNCHRONIZATION includes both sync and events
      //
      // CUDA build < 13.0, runtime CUPTI >= 12.9 -> no explicit CUDA_EVENT
      // capture, so stream-wait correlation is lost. CUPTI 12.9 event capture
      // can hang.
      //
      // CUDA build >= 13.0, either runtime CUPTI or driver CUDA support < 13.4
      // -> enable CUDA_EVENT and explicitly disable device timestamps
      //
      // CUDA build >= 13.0, runtime CUPTI >= 13.4 and driver CUDA support >=
      // 13.4 -> device timestamps can be enabled

#if CUDA_VERSION >= 13000
      // Get the driver version so we can check for 13.4+
      int driverVersion = 0;
      CUDA_CALL(cudaDriverGetVersion(&driverVersion));
      // The timestamp-control API requires a CUDA 13.0+ build; CUPTI 12.9 event
      // capture can hang.
      const bool success = tryEnable(
          CUPTI_ACTIVITY_KIND_CUDA_EVENT, "CUPTI_ACTIVITY_KIND_CUDA_EVENT");
      cudaEventActivityEnabled_.store(success, std::memory_order_relaxed);
      if (fatalError != CUPTI_SUCCESS) {
        break;
      }
      // At least CUPTI 13.4 and CUDA 13.4 driver support are required for
      // timestamps; NVIDIA is not backporting fix
      CUPTI_CALL(cuptiActivityEnableCudaEventDeviceTimestamps(
          cudaEventDeviceTimestampsSupported(cuptiVersion, driverVersion)));
#endif
      tryEnable(
          CUPTI_ACTIVITY_KIND_SYNCHRONIZATION,
          "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION");
    }
    if (activity == CUDA_RUNTIME) {
      if (tryEnable(
              CUPTI_ACTIVITY_KIND_RUNTIME, "CUPTI_ACTIVITY_KIND_RUNTIME")) {
#if (CUDART_VERSION >= 12050)
        // Disabling an API's records also drops its external correlation, which
        // links GPU work to CPU ops. Only disable frequent runtime and driver
        // APIs that don't launch GPU work.
        CUPTI_CALL(cuptiActivityEnableRuntimeApi(
            CUPTI_RUNTIME_TRACE_CBID_cudaGetDevice_v3020, 0));
        CUPTI_CALL(cuptiActivityEnableRuntimeApi(
            CUPTI_RUNTIME_TRACE_CBID_cudaSetDevice_v3020, 0));
        CUPTI_CALL(cuptiActivityEnableRuntimeApi(
            CUPTI_RUNTIME_TRACE_CBID_cudaGetLastError_v3020, 0));
        CUPTI_CALL(cuptiActivityEnableRuntimeApi(
            CUPTI_RUNTIME_TRACE_CBID_cudaEventCreate_v3020, 0));
        CUPTI_CALL(cuptiActivityEnableRuntimeApi(
            CUPTI_RUNTIME_TRACE_CBID_cudaEventCreateWithFlags_v3020, 0));
        CUPTI_CALL(cuptiActivityEnableRuntimeApi(
            CUPTI_RUNTIME_TRACE_CBID_cudaEventDestroy_v3020, 0));
#endif
      }
    }
    if (activity == CUDA_DRIVER) {
      if (tryEnable(CUPTI_ACTIVITY_KIND_DRIVER, "CUPTI_ACTIVITY_KIND_DRIVER")) {
#if (CUDART_VERSION >= 12050)
        CUPTI_CALL(cuptiActivityEnableDriverApi(
            CUPTI_DRIVER_TRACE_CBID_cuKernelGetAttribute, 0));
        CUPTI_CALL(cuptiActivityEnableDriverApi(
            CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxGetState, 0));
        CUPTI_CALL(cuptiActivityEnableDriverApi(
            CUPTI_DRIVER_TRACE_CBID_cuCtxGetCurrent, 0));
        CUPTI_CALL(cuptiActivityEnableDriverApi(
            CUPTI_DRIVER_TRACE_CBID_cuKernelGetFunction, 0));
        CUPTI_CALL(cuptiActivityEnableDriverApi(
            CUPTI_DRIVER_TRACE_CBID_cuKernelGetName, 0));
        CUPTI_CALL(cuptiActivityEnableDriverApi(
            CUPTI_DRIVER_TRACE_CBID_cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags,
            0));
#endif
      }
    }
    if (activity == OVERHEAD) {
      tryEnable(CUPTI_ACTIVITY_KIND_OVERHEAD, "CUPTI_ACTIVITY_KIND_OVERHEAD");
    }
    if (fatalError != CUPTI_SUCCESS) {
      break;
    }
  }

  if (fatalError != CUPTI_SUCCESS || (attempted > 0 && enabledKinds.empty())) {
    const CUptiResult err =
        fatalError != CUPTI_SUCCESS ? fatalError : firstError;
    for (const auto kind : enabledKinds) {
      CUPTI_CALL_NOWARN(cuptiActivityDisable(kind));
    }
    externalCorrelationEnabled_.store(false, std::memory_order_relaxed);
    cudaEventActivityEnabled_.store(false, std::memory_order_relaxed);
    logCuptiEnableError_("cuptiActivityEnable", err, cuptiVersion);
    return false;
  }

  return true;
}

void CuptiActivityApi::disableCuptiActivities(
    const std::set<ActivityType>& selected_activities) {
  using enum ActivityType;
  for (const auto& activity : selected_activities) {
    if (activity == GPU_MEMCPY) {
      CUPTI_CALL(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY));
    }
    if (activity == GPU_MEMSET) {
      CUPTI_CALL(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMSET));
    }
    if (activity == CONCURRENT_KERNEL) {
      CUPTI_CALL(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    }
    if (activity == EXTERNAL_CORRELATION) {
      CUPTI_CALL(
          cuptiActivityDisable(CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION));
    }
    if (activity == CUDA_SYNC) {
      if (cudaEventActivityEnabled_) {
        CUPTI_CALL(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CUDA_EVENT));
        cudaEventActivityEnabled_.store(false, std::memory_order_relaxed);
      }
      CUPTI_CALL(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_SYNCHRONIZATION));
    }
    if (activity == CUDA_RUNTIME) {
      CUPTI_CALL(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_RUNTIME));
    }
    if (activity == CUDA_DRIVER) {
      CUPTI_CALL(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_DRIVER));
    }
    if (activity == OVERHEAD) {
      CUPTI_CALL(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_OVERHEAD));
    }
  }
  externalCorrelationEnabled_.store(false, std::memory_order_relaxed);
}

bool CuptiActivityApi::acquire(milliseconds waitLimit) {
#ifndef _WIN32
  int32_t noOwner = 0;
  cuptiPid_.compare_exchange_strong(noOwner, static_cast<int32_t>(getpid()));
#endif

  if (inForkedChild()) {
    // The inherited state describes the parent's CUPTI. Drop it without
    // locking or waiting: nothing in this process will ever finish it.
    state_.store(LifecycleState::InUse);
    return true;
  }
  std::lock_guard<std::mutex> guard(lifecycleMutex_);
  auto& callbackApi = CuptiCallbackApi::singleton();
  const auto deadline = steady_clock::now() + waitLimit;

  while (true) {
    const auto state = state_.load();

    switch (state) {
      case LifecycleState::Idle:
        // Fails if resubscribeThread_ got there first.
        if (tryTransition(LifecycleState::Idle, LifecycleState::InUse)) {
          // A teardown that finalized CUPTI left Kineto unsubscribed.
          if (!callbackApi.initSuccess() && cuptiTearDown_()) {
            // Otherwise the resubscribe turns the finalize domain back on.
            disableFinalizeCallbackDomain_(callbackApi);
            reenableCuptiCallbacks_(callbackApi);
          }
          return true;
        }
        break;
      case LifecycleState::InUse:
        // Held by a trace that was never reset.
        return true;
      case LifecycleState::TeardownPending:
        if (cancelPendingTeardown()) {
          return true;
        }
        break;
      case LifecycleState::Finalizing:
      case LifecycleState::Resubscribing:
        // Better a trace without GPU activities than a hung application.
        if (!waitWhileState(state, deadline)) {
          LOG(WARNING) << "CUPTI is still "
                       << (state == LifecycleState::Finalizing
                               ? "finalizing"
                               : "resubscribing")
                       << " after " << waitLimit.count()
                       << " ms; this trace will have no GPU activities. Set "
                          "CUPTI_ACQUIRE_WAIT_MSECS in the Kineto config to "
                          "wait longer.";
          return false;
        }
        break;
    }
  }
}

void CuptiActivityApi::release() {
  if (inForkedChild()) {
    // No flush, no finalize, and never join the parent's resubscribeThread_.
    state_.store(LifecycleState::Idle);
    return;
  }
  std::lock_guard<std::mutex> guard(lifecycleMutex_);
  if (state_.load() != LifecycleState::InUse) {
    return;
  }
  // The state is InUse, so a previous resubscribeThread_ has finished or is
  // about to see that its teardown was cancelled.
  if (resubscribeThread_.joinable()) {
    resubscribeThread_.join();
  }

  // Arm while still InUse so that no callback can finalize before the flush.
  auto& callbackApi = CuptiCallbackApi::singleton();
  bool armed = cuptiTearDown_();

  if (armed && !callbackApi.initSuccess()) {
    callbackApi.initCallbackApi();
    armed = callbackApi.initSuccess();
  }
  // cuptiFinalize() runs in the exit callback of a runtime API.
  armed =
      armed && callbackApi.enableCallbackDomain(CUPTI_CB_DOMAIN_RUNTIME_API);

  if (!armed) {
    if (cuptiTearDown_()) {
      LOG(WARNING) << "CUPTI callbacks unavailable, skipping teardown";
    }
    expectTransition(LifecycleState::InUse, LifecycleState::Idle);
    return;
  }
  flushCupti(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
  LOG(INFO) << "teardownCupti armed, CUPTI subscriber before finalize:"
            << callbackApi.getCuptiSubscriber();

  if (!expectTransition(
          LifecycleState::InUse, LifecycleState::TeardownPending)) {
    return;
  }

  if (!cuptiLazyInit_()) {
    // Must not take lifecycleMutex_: acquire() holds it while it waits for
    // this thread to leave Resubscribing.
    resubscribeThread_ = std::thread([this] {
      auto state = state_.load();

      while (state == LifecycleState::TeardownPending ||
             state == LifecycleState::Finalizing) {
        waitWhileState(state);
        state = state_.load();
      }
      // Failing means a new trace took over CUPTI first.
      if (!tryTransition(LifecycleState::Idle, LifecycleState::Resubscribing)) {
        return;
      }
      auto& callbackApi = CuptiCallbackApi::singleton();
      disableFinalizeCallbackDomain_(callbackApi);
      reenableCuptiCallbacks_(callbackApi);

      expectTransition(LifecycleState::Resubscribing, LifecycleState::Idle);
      notifyStateChanged();
    });
  }
}

bool CuptiActivityApi::cancelPendingTeardown() {
  // Winning this swap cancels the teardown: the callback can no longer move
  // the state to Finalizing.
  if (!tryTransition(LifecycleState::TeardownPending, LifecycleState::InUse)) {
    return false;
  }
  notifyStateChanged();
  auto& callbackApi = CuptiCallbackApi::singleton();
  disableFinalizeCallbackDomain_(callbackApi);
  // Disabling a domain also disables its individual callbacks.
  callbackApi.reenableCallbacks();
  return true;
}

bool CuptiActivityApi::tryBeginFinalize() {
  return state_.load() == LifecycleState::TeardownPending && !inForkedChild() &&
      tryTransition(
             LifecycleState::TeardownPending, LifecycleState::Finalizing);
}

void CuptiActivityApi::finishFinalize() {
  if (expectTransition(LifecycleState::Finalizing, LifecycleState::Idle)) {
    LOG(INFO) << "teardownCupti complete";
  }
  notifyStateChanged();
}

bool CuptiActivityApi::tryTransition(LifecycleState from, LifecycleState to) {
  return state_.compare_exchange_strong(from, to);
}

bool CuptiActivityApi::expectTransition(
    LifecycleState from,
    LifecycleState to) {
  auto found = from;
  if (state_.compare_exchange_strong(found, to)) {
    return true;
  }
  LOG(ERROR) << "CUPTI lifecycle state is " << static_cast<int>(found)
             << ", expected " << static_cast<int>(from)
             << " for the transition to " << static_cast<int>(to);
  return false;
}

void CuptiActivityApi::notifyStateChanged() {
  // Notify under the lock: a waiter rechecks state_ with waitMutex_ held, so
  // it cannot miss this, and it cannot return before the notify is done.
  std::lock_guard<std::mutex> lock(waitMutex_);
  waitCond_.notify_all();
}

bool CuptiActivityApi::waitWhileState(
    LifecycleState state,
    std::optional<steady_clock::time_point> deadline) {
  std::unique_lock<std::mutex> lock(waitMutex_);
  ++stateWaitCount_;
  stateWaitCountCond_.notify_all();

  const auto changed = [&] { return state_.load() != state; };

  if (!deadline) {
    waitCond_.wait(lock, changed);
    return true;
  }

  return waitCond_.wait_until(lock, *deadline, changed);
}

bool CuptiActivityApi::waitForStateWaitCountForTesting(
    uint64_t target,
    std::chrono::milliseconds timeout) {
  std::unique_lock<std::mutex> lock(waitMutex_);

  return stateWaitCountCond_.wait_for(
      lock, timeout, [&] { return stateWaitCount_ >= target; });
}

bool CuptiActivityApi::inForkedChild() const {
#ifdef _WIN32
  return false;
#else
  const int32_t owner = cuptiPid_.load();
  return owner != 0 && owner != static_cast<int32_t>(getpid());
#endif
}

void CuptiActivityApi::flushCupti(uint32_t flag) {
  if (inForkedChild()) {
    VLOG(1) << "Forked process: skipping the CUPTI flush";
    return;
  }
  CUPTI_CALL(cuptiActivityFlushAll(flag));
}

} // namespace KINETO_NAMESPACE
