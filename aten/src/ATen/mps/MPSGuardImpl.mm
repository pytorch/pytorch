//  Copyright © 2022 Apple Inc.

#include <ATen/mps/MPSAllocatorInterface.h>
#include <ATen/mps/MPSDevice.h>
#include <ATen/mps/MPSGuardImpl.h>
#include <c10/util/ScopeExit.h>

namespace at::mps {

void MPSGuardImpl::createEvent(mpsEvent_t* event, const EventFlag flag) const {}

void MPSGuardImpl::destroyEvent(void* event, const DeviceIndex device_index) const noexcept {
  if (!event)
    return;

  auto mps_event_id = (__bridge id_t)(intptr_t)(event);
  at::mps::getMPSEventPool()->releaseEvent(mps_event_id);
}

void MPSGuardImpl::record(void** event,
                          const Stream& stream,
                          const DeviceIndex device_index,
                          const EventFlag flag) const {
  TORCH_CHECK(device_index == -1 || device_index == stream.device_index(),
              "Event device index ",
              device_index,
              " does not match recording stream's device index ",
              stream.device_index(),
              ".");

  // Pass the stream to recordEvent rather than resetting a live event: a
  // failed timing marker allocation must not invalidate the previous record.
  auto pool = getMPSEventPool();
  auto* record_stream = getStreamByID(stream.id());
  if (*event) {
    pool->recordEvent((__bridge id_t)(intptr_t)(*event), /*syncEvent=*/true, record_stream);
    return;
  }
  auto mps_event_id = pool->acquireEvent(flag & EventFlag::TIMING);
  auto rollback = c10::make_scope_exit([&] { pool->releaseEvent(mps_event_id); });
  pool->recordEvent(mps_event_id, /*syncEvent=*/true, record_stream);
  rollback.release();
  *event = (__bridge void*)(intptr_t)(mps_event_id);
}

void MPSGuardImpl::block(void* event, const Stream& stream) const {
  auto mps_event_id = (__bridge id_t)(intptr_t)(event);
  at::mps::getMPSEventPool()->waitForEvent(mps_event_id, /*syncEvent=*/true, getStreamByID(stream.id()));
}

bool MPSGuardImpl::queryEvent(void* event) const {
  auto mps_event_id = (__bridge id_t)(intptr_t)(event);
  return at::mps::getMPSEventPool()->queryEvent(mps_event_id);
}

void MPSGuardImpl::synchronizeEvent(void* event) const {
  auto mps_event_id = (__bridge id_t)(intptr_t)(event);
  return at::mps::getMPSEventPool()->synchronizeEvent(mps_event_id);
}

double MPSGuardImpl::elapsedTime(void* event1, void* event2, const DeviceIndex device_index) const {
  TORCH_CHECK(event1 && event2, "Both events must be recorded before calculating elapsed time.");
  auto start_event_id = (__bridge id_t)(intptr_t)(event1);
  auto end_event_id = (__bridge id_t)(intptr_t)(event2);
  return at::mps::getMPSEventPool()->elapsedTime(start_event_id, end_event_id);
}

void MPSGuardImpl::synchronizeDevice(const DeviceIndex device_index) const {
  at::mps::synchronizeAllMPSStreams(SyncType::COMMIT_AND_WAIT);
}

void MPSGuardImpl::recordDataPtrOnStream(const c10::DataPtr& data_ptr, const Stream& stream) const {
  at::mps::getIMPSAllocator()->recordStream(data_ptr, stream);
}

} // namespace at::mps
