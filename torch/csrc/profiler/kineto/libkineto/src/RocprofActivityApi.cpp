/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "RocprofActivityApi.h"

#include <time.h>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <unordered_map>
#include <vector>

#include <rocprofiler-sdk/rocprofiler.h>

#include "ApproximateClock.h"
#include "Demangle.h"
#include "DeviceUtil.h"
#include "Logger.h"
#include "RocmStreamQueue.h"
#include "ThreadUtil.h"
#include "output_base.h"

using namespace std::chrono;

namespace KINETO_NAMESPACE {

namespace {
bool isAsyncCopy(const rocprofAsyncRow& async) {
  return async.domain == ROCPROFILER_BUFFER_TRACING_MEMORY_COPY;
}

bool isAsyncKernel(const rocprofAsyncRow& async) {
  return async.domain == ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH;
}
} // namespace

RocprofActivityApi& RocprofActivityApi::singleton() {
  // Intentionally leaky singleton
  static auto* instance = new RocprofActivityApi{};
  return *instance;
}

RocprofActivityApi::RocprofActivityApi() : d(&RocprofLogger::singleton()) {}

RocprofActivityApi::~RocprofActivityApi() {
  disableActivities(std::set<ActivityType>());
}

bool RocprofActivityApi::isAvailable() const {
  return isAMDGpuAvailable();
}

void RocprofActivityApi::pushCorrelationID(int id, CorrelationFlowType type) {
#ifdef HAS_ROCTRACER
  if (!singleton().d->externalCorrelationEnabled_) {
    return;
  }
  singleton().d->pushCorrelationID(
      id, static_cast<RocLogger::CorrelationDomain>(type));
#endif
}

void RocprofActivityApi::popCorrelationID(CorrelationFlowType type) {
#ifdef HAS_ROCTRACER
  if (!singleton().d->externalCorrelationEnabled_) {
    return;
  }
  singleton().d->popCorrelationID(
      static_cast<RocLogger::CorrelationDomain>(type));
#endif
}

void RocprofActivityApi::setMaxEvents(uint32_t maxEvents) {
  d->setMaxEvents(maxEvents);
}

void RocprofActivityApi::setPerThreadBuffers(bool enabled) {
  d->setPerThreadBuffers(enabled);
}

void RocprofActivityApi::setDispatchRecordWait(std::chrono::milliseconds wait) {
  d->setDispatchRecordWait(wait);
}

void RocprofActivityApi::setMaxBufferSize([[maybe_unused]] int64_t size) {
  // FIXME: implement?
  // maxGpuBufferCount_ = 1 + size / kBufSize;
}

inline bool inRange(int64_t start, int64_t end, int64_t stamp) {
  return ((stamp > start) && (stamp < end));
}

inline bool RocprofActivityApi::isLogged(libkineto::ActivityType atype) const {
  return activityMaskSnapshot_ & (1 << static_cast<uint32_t>(atype));
}

timestamp_t getTimeOffset() {
  int64_t t0, t00;
  rocprofiler_timestamp_t ts = 0;
  t0 = libkineto::getApproximateTime();
  if (rocprofiler_get_timestamp(&ts) != ROCPROFILER_STATUS_SUCCESS) {
    // Fall back to the SDK's default clock (CLOCK_BOOTTIME).
    timespec t1{};
    clock_gettime(CLOCK_BOOTTIME, &t1);
    ts = timespec_to_ns(t1);
  }
  t00 = libkineto::getApproximateTime();

  // Convert to ns (if necessary)
  t0 = libkineto::get_time_converter()(t0);
  t00 = libkineto::get_time_converter()(t00);

  // GPU records are in the SDK's CLOCK_BOOTTIME domain (in ns).
  return (t0 >> 1) + (t00 >> 1) - ts;
}

int RocprofActivityApi::processActivities(
    std::function<void(const rocprofBase*)> handler,
    std::function<void(uint64_t, uint64_t, RocLogger::CorrelationDomain)>
        correlationHandler) {
  // Find offset to map from the SDK clock to system clock.
  // This will break time-ordering of events but is status quo.

  int count = 0;

  d->mergeThreadBuffers();

  std::vector<rocprofBase*> rows;
  std::vector<std::pair<uint64_t, uint64_t>>
      externalCorrelations[RocLogger::CorrelationDomain::size];
  {
    // Match mergeThreadBuffers' lock order. Detach the batch before invoking
    // handlers so callbacks can safely append records that remain pending.
    std::lock_guard<std::mutex> rowsLock(d->rowsMutex_);
    std::lock_guard<std::mutex> correlationsLock(d->externalCorrelationsMutex_);
    rows.swap(d->rows_);
    d->processedRows_ += rows.size();
    for (int it = RocLogger::CorrelationDomain::begin;
         it < RocLogger::CorrelationDomain::end;
         ++it) {
      externalCorrelations[it].swap(d->externalCorrelations_[it]);
    }
  }

  // Process all external correlations pairs
  for (int it = RocLogger::CorrelationDomain::begin;
       it < RocLogger::CorrelationDomain::end;
       ++it) {
    for (auto& item : externalCorrelations[it]) {
      correlationHandler(
          item.first,
          item.second,
          static_cast<RocLogger::CorrelationDomain>(it));
    }
  }

  // Classify runtime-internal fill/copy kernels (dispatched to implement
  // hipMemset/hipMemcpy calls) as GPU memsets/memcpies using runtime rows in
  // this batch. Classification and stream backfilling below build their maps
  // per call; records in separate batches are not associated across calls.
  detail::classifyRuntimeInternalDispatches(rows);

  // Async ops are in the SDK clock rather than junk clock.
  // Convert these timestamps, poorly.
  // These accurate timestamps will skew when converted to approximate time
  // The time_converter is not available at collection time.  Or we could do a
  // much better job.
  auto toffset = getTimeOffset();

  if (isLogged(ActivityType::GPU_MEMCPY) ||
      isLogged(ActivityType::GPU_MEMSET) ||
      isLogged(ActivityType::CONCURRENT_KERNEL)) {
    detail::backfillAsyncStreams(rows, [this](const rocprofAsyncRow& async) {
      return (isAsyncCopy(async) || isAsyncKernel(async)) &&
          detail::isAsyncRowLogged(async, activityMaskSnapshot_);
    });
  }

  // All Runtime API Calls
  for (auto& item : rows) {
    bool filtered = false;
    if (item->type != ROCTRACER_ACTIVITY_ASYNC &&
        !isLogged(ActivityType::CUDA_RUNTIME)) {
      filtered = true;
    } else {
      switch (reinterpret_cast<rocprofAsyncRow*>(item)->domain) {
        case ROCPROFILER_BUFFER_TRACING_MEMORY_COPY:
          if (!isLogged(ActivityType::GPU_MEMCPY))
            filtered = true;
          break;
        case ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH:
        default:
          if (item->type == ROCTRACER_ACTIVITY_ASYNC) {
            filtered = !detail::isAsyncRowLogged(
                *reinterpret_cast<rocprofAsyncRow*>(item),
                activityMaskSnapshot_);
          } else if (!isLogged(ActivityType::CONCURRENT_KERNEL)) {
            filtered = true;
          }
          break;
      }
    }
    if (!filtered) {
      // Convert the begin and end timestamps from SDK clock to system
      // clock.
      if (item->type == ROCTRACER_ACTIVITY_ASYNC) {
        // Async ops are in the SDK clock, apply offset to converted
        // approximate
        item->begin += toffset;
        item->end += toffset;
      } else {
        // Runtime ranges are in approximate clock, just apply conversion
        item->begin = libkineto::get_time_converter()(item->begin);
        item->end = libkineto::get_time_converter()(item->end);
      }
      handler(item);
      ++count;
    }
  }
  return count;
}

// TODO: implement the actual flush with roctracer_flush_activity
void RocprofActivityApi::flushActivities() {}

void RocprofActivityApi::clearActivities() {
  d->clearLogs();
}

void RocprofActivityApi::enableActivities(
    const std::set<ActivityType>& selected_activities) {
#ifdef HAS_ROCTRACER
  d->startLogging();

  for (const auto& activity : selected_activities) {
    activityMask_ |= (1 << static_cast<uint32_t>(activity));
    if (activity == ActivityType::EXTERNAL_CORRELATION) {
      d->externalCorrelationEnabled_ = true;
    }
  }
#endif
}

void RocprofActivityApi::disableActivities(
    const std::set<ActivityType>& selected_activities) {
#ifdef HAS_ROCTRACER
  d->stopLogging();

  activityMaskSnapshot_ = activityMask_;

  for (const auto& activity : selected_activities) {
    activityMask_ &= ~(1 << static_cast<uint32_t>(activity));
    if (activity == ActivityType::EXTERNAL_CORRELATION) {
      d->externalCorrelationEnabled_ = false;
    }
  }
#endif
}

} // namespace KINETO_NAMESPACE
