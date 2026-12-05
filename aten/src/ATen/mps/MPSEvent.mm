//  Copyright © 2023 Apple Inc.

#include <ATen/mps/MPSEvent.h>

namespace at::mps {

MPSEvent::MPSEvent(id_t ID, MPSStream* stream, bool enable_timing)
    : m_id(ID), m_enable_timing(enable_timing), m_stream(stream), m_event([stream->device() newSharedEvent]) {}

MPSEvent::~MPSEvent() {
  if (m_event) {
    [m_event release];
    m_event = nil;
  }
}

void MPSEvent::recordLocked(bool syncEvent, MPSStream* stream) {
  TORCH_INTERNAL_ASSERT(!m_enable_timing || syncEvent, "Timing-enabled MPS events must commit when recorded");
  if (m_enable_timing) {
    // A timing event's command buffer must end at the commit below, so raise before recording anything if it cannot
    TORCH_CHECK((stream ? stream : m_stream)->reserveCommit(),
                "Cannot record a timing event: too many command buffers are pending behind a host signal wait on "
                "this stream. Call torch.mps.Event.signal for the pending torch.mps.Event.wait(value=...) first.");
  }
  if (stream) {
    m_stream = stream;
  }
  // If the stream has been changed since the last `record` and there are still
  // pending signals on the previous stream, create a new Metal event so that
  // pending waits stay bound to the old Metal event.
  if (m_signal_stream && m_signal_stream != m_stream && m_event.signaledValue < m_signalCounter.load()) {
    [m_event release];
    m_event = [m_stream->device() newSharedEvent];
  }
  m_signal_stream = m_stream;
  // active encoders must end before encoding or waiting
  m_stream->endKernelCoalescing();
  const uint64_t signalCounter = ++m_signalCounter;
  if (syncEvent) {
    // If there's pending work, encode a query signal before this event's
    // signal, so that once this event's signal is observed, the query event is
    // guaranteed to have signaled too. This is only done when committing
    // (`syncEvent == true`), because an uncommitted query signal would make
    // `query` report pending work that it never commits.
    m_stream->encodeQuerySignalIfNeeded();
  }
  id<MTLCommandBuffer> commandBuffer = m_stream->commandBuffer();
  if (m_enable_timing) {
    uint64_t timingGeneration;
    {
      std::lock_guard<std::mutex> lock(m_cpu_sync_mutex);
      timingGeneration = ++m_timing_generation;
    }
    // Public timing events commit immediately after the signal, making the
    // command buffer's GPU end time the timestamp for this event boundary.
    [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer> cb) {
      notifyCpuSync(timingGeneration, cb.GPUEndTime);
    }];
  }
  [commandBuffer encodeSignalEvent:m_event value:signalCounter];
  m_recorded.store(true);
  if (syncEvent) {
    m_stream->synchronize(SyncType::COMMIT);
  }
}

static bool encodeEventWait(MTLSharedEvent_t event, uint64_t value, MPSStream* stream, bool syncEvent) {
  if (event.signaledValue >= value) {
    return false;
  }
  // active encoders must end before encoding or waiting
  stream->endKernelCoalescing();
  id<MTLCommandBuffer> commandBuffer = stream->commandBuffer();
  [commandBuffer encodeWaitForEvent:event value:value];
  // The stream is not idle until the awaited event signals
  stream->markWorkEncoded();
  if (syncEvent) {
    stream->synchronize(SyncType::COMMIT);
  }
  return true;
}

bool MPSEvent::waitLocked(bool syncEvent, MPSStream* stream) {
  const uint64_t signalCounter = m_signalCounter.load();
  return m_recorded.load() && encodeEventWait(m_event, signalCounter, stream ? stream : m_stream, syncEvent);
}

void MPSEvent::record(bool needsLock, bool syncEvent, MPSStream* stream) {
  if (!needsLock) {
    recordLocked(syncEvent, stream);
    return;
  }
  MPSStream* dispatch_stream = stream ? stream : m_stream;
  dispatch_sync_with_rethrow(dispatch_stream->queue(), ^() {
    @autoreleasepool {
      recordLocked(syncEvent, stream);
    }
  });
}

bool MPSEvent::wait(bool needsLock, bool syncEvent, MPSStream* stream) {
  __block bool waited = false;
  if (!needsLock) {
    return waitLocked(syncEvent, stream);
  }
  MPSStream* dispatch_stream = stream ? stream : m_stream;
  dispatch_sync(dispatch_stream->queue(), ^() {
    @autoreleasepool {
      waited = waitLocked(syncEvent, stream);
    }
  });
  return waited;
}

void MPSEvent::notifyCpuSync(uint64_t timingGeneration, double completionTime) {
  std::lock_guard<std::mutex> lock(m_cpu_sync_mutex);
  if (timingGeneration > m_completed_timing_generation) {
    m_completion_time = completionTime;
    m_completed_timing_generation = timingGeneration;
  }
  m_cpu_sync_cv.notify_all();
}

double MPSEvent::waitForTiming() {
  std::unique_lock<std::mutex> lock(m_cpu_sync_mutex);
  m_cpu_sync_cv.wait(lock, [&] { return m_completed_timing_generation >= m_timing_generation; });
  return m_completion_time;
}

bool MPSEvent::synchronize() {
  const uint64_t signalCounter = m_signalCounter.load();
  if (!m_recorded.load() || m_event.signaledValue >= signalCounter) {
    return false;
  }
  // Metal has no documented infinite-timeout value. Retry finite waits to
  // preserve synchronize()'s unbounded semantics without risking timeout
  // conversion overflow; a never-signaled event remains blocked as before.
  constexpr uint64_t wait_interval_ms = 60'000;
  while (![m_event waitUntilSignaledValue:signalCounter timeoutMS:wait_interval_ms]) {
  }
  return true;
}

bool MPSEvent::query() const {
  const uint64_t signalCounter = m_signalCounter.load();
  // return false if not recorded or signaled yet
  return m_recorded.load() && (m_event.signaledValue >= signalCounter);
}

void MPSEvent::reset(MPSStream* stream, bool enable_timing) {
  // Deliberately do not reset `m_signalCounter` or `m_event.signaledValue`.
  // Their absolute values don't matter, only the difference between them does.
  // Resetting them could cause a subsequent `waitLocked` call to incorrectly
  // determine that an event was satisfied without waiting for it.
  m_stream = stream;
  {
    std::lock_guard<std::mutex> lock(m_cpu_sync_mutex);
    m_completion_time = 0.0;
  }
  m_enable_timing = enable_timing;
  m_recorded.store(false);
};

//-----------------------------------------------------------------
//  MPSEventPtrTarget
//-----------------------------------------------------------------

MPSEventPtrTarget::~MPSEventPtrTarget() {
  [m_hostEvent release];
  m_pool->returnEventToPool(m_event);
}

//-----------------------------------------------------------------
//  MPSEventPool
//-----------------------------------------------------------------

MPSEventPool::MPSEventPool(MPSStream* default_stream) : m_default_stream(default_stream) {}

void MPSEventPool::returnEventToPool(MPSEvent* event) {
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  m_pool.push(std::unique_ptr<MPSEvent>(event));
}

MPSEventPool::~MPSEventPool() {
  emptyCache();
}

MPSEventPtr MPSEventPool::acquireEvent(bool enable_timing, MPSStream* stream) {
  if (!stream) {
    stream = m_default_stream;
  }
  {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if (!m_pool.empty()) {
      auto event = m_pool.top().release();
      m_pool.pop();
      event->reset(stream, enable_timing);
      return c10::make_intrusive<MPSEventPtrTarget>(event, this);
    }
  }
  auto new_event = std::make_unique<MPSEvent>(++m_event_counter, stream, enable_timing);
  return c10::make_intrusive<MPSEventPtrTarget>(new_event.release(), this);
}

void MPSEventPool::emptyCache() {
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  while (!m_pool.empty()) {
    m_pool.pop();
  }
}

id_t MPSEventPool::acquireEvent(bool enable_timing) {
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  MPSEventPtr event = acquireEvent(enable_timing, nullptr);
  TORCH_INTERNAL_ASSERT(event);
  id_t event_id = event->getID();
  m_in_use_events.emplace(event_id, std::move(event));
  return event_id;
}

void MPSEventPool::releaseEvent(id_t event_id) {
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  TORCH_CHECK(m_in_use_events.count(event_id) > 0, "Invalid Event ID: ", event_id);
  // returns the event back to the MPSEventPool
  m_in_use_events.erase(event_id);
}

void MPSEventPool::resetEvent(id_t event_id, MPSStream* stream, bool enable_timing) {
  getInUseEvent(event_id)->get()->reset(stream, enable_timing);
}

void MPSEventPool::recordEvent(id_t event_id, bool syncEvent, MPSStream* stream) {
  getInUseEvent(event_id)->record(/*needsLock*/ true, syncEvent, stream);
}

void MPSEventPool::waitForEvent(id_t event_id, bool syncEvent, MPSStream* stream) {
  getInUseEvent(event_id)->get()->wait(/*needsLock*/ true, syncEvent, stream);
}

void MPSEventPool::waitForHostSignal(id_t event_id, MPSStream* stream, uint64_t value) {
  if (value == 0) {
    getInUseEvent(event_id);
    return;
  }
  const auto event = getEventForHostSignal(event_id);
  const auto host_event = event->m_hostEvent;
  dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      if (encodeEventWait(host_event, value, stream, /*syncEvent=*/false)) {
        stream->markHostWaitEncoded();
        stream->synchronize(SyncType::COMMIT);
      }
    }
  });
}

void MPSEventPool::signalEvent(id_t event_id, uint64_t value) {
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  const auto host_event = getEventForHostSignal(event_id)->m_hostEvent;
  host_event.signaledValue = std::max(host_event.signaledValue, value);
}

void MPSEventPool::synchronizeEvent(id_t event_id) {
  getInUseEvent(event_id)->synchronize();
}

bool MPSEventPool::queryEvent(id_t event_id) {
  return getInUseEvent(event_id)->get()->query();
}

double MPSEventPool::elapsedTime(id_t start_event_id, id_t end_event_id) {
  // First make sure the command buffers containing both events have completed.
  dispatch_sync_with_rethrow(m_default_stream->queue(), ^() {
    m_default_stream->synchronize(SyncType::COMMIT_AND_WAIT);
  });
  // Keep the events alive while allowing the host to signal through the pool.
  const auto start = getInUseEvent(start_event_id);
  const auto end = getInUseEvent(end_event_id);
  MPSEvent* start_event = start->get();
  MPSEvent* end_event = end->get();
  TORCH_CHECK(start_event->isTimingEnabled() && end_event->isTimingEnabled(),
              "Events were not created with argument 'enable_timing=True'");
  TORCH_CHECK(start_event->isRecorded() && end_event->isRecorded(),
              "Both events must be recorded before calculating elapsed time");
  const double start_time = start_event->waitForTiming();
  const double end_time = end_event->waitForTiming();

  TORCH_CHECK(start_time > 0.0 && end_time > 0.0,
              "MPS event timing failed because the GPU work for an event did not complete");
  TORCH_CHECK(
      end_time >= start_time, "End event ", end_event_id, " was not recorded after start event ", start_event_id);
  return (end_time - start_time) * 1e3;
}

MPSEventPtr MPSEventPool::getInUseEvent(id_t event_id) {
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  return getInUseEventLocked(event_id);
}

MPSEventPtr MPSEventPool::getInUseEventLocked(id_t event_id) {
  const auto it = m_in_use_events.find(event_id);
  TORCH_CHECK(it != m_in_use_events.end(), "Invalid Event ID: ", event_id);
  return it->second;
}

MPSEventPtr MPSEventPool::getEventForHostSignal(id_t event_id) {
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  auto event = getInUseEventLocked(event_id);
  if (!event->m_hostEvent) {
    event->m_hostEvent = [m_default_stream->device() newSharedEvent];
    TORCH_CHECK(event->m_hostEvent, "MPS failed to allocate a host signal event");
  }
  return event;
}

std::shared_ptr<MPSEventPool> getMPSEventPool() {
  static std::shared_ptr<MPSEventPool> event_pool = std::make_shared<MPSEventPool>(getDefaultMPSStream());
  return event_pool;
}

} // namespace at::mps
