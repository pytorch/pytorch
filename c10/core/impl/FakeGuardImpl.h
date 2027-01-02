#pragma once

#include <c10/core/impl/DeviceGuardImplInterface.h>

#include <array>

namespace c10::impl {

// FakeGuardImpl reports eight devices and tracks per-device streams for
// indices in [0, kFakeGuardImplMaxDevices).  current_device itself accepts any
// non-negative DeviceIndex so fake tensors on higher indices (e.g. xpu:8) do
// not hit an internal assert in device guards.
constexpr DeviceIndex kFakeGuardImplMaxDevices = 8;

namespace detail {

struct FakeGuardState {
  DeviceIndex current_device = 0;
  std::array<StreamId, kFakeGuardImplMaxDevices> current_streams{};
};

// One lazily-allocated table shared by all FakeGuardImpl<T> keeps static TLS
// to a pointer; static TLS is scarce on aarch64 (see
// https://github.com/pytorch/pytorch/issues/207185).
inline FakeGuardState& getFakeGuardState(DeviceType type) {
  using FakeGuardStates = std::array<
      FakeGuardState,
      static_cast<size_t>(DeviceType::COMPILE_TIME_MAX_DEVICE_TYPES)>;
  thread_local std::unique_ptr<FakeGuardStates> states;
  if (!states) {
    states = std::make_unique<FakeGuardStates>();
  }
  return (*states)[static_cast<size_t>(type)];
}

} // namespace detail

/**
 * A fake implementation of DeviceGuardImplInterface suitable for testing.
 * The current device is modeled as a mutable field in the guard implementation
 * class.  See DeviceGuard_test.cpp for an example use.
 */
template <DeviceType T>
struct FakeGuardImpl final : public DeviceGuardImplInterface {
  static constexpr DeviceType static_type = T;
  // Runtime device type is not used
  FakeGuardImpl(DeviceType /*unused*/) {}
  FakeGuardImpl() = default;
  DeviceType type() const override {
    return T;
  }
  Device exchangeDevice(Device d) const override {
    AT_ASSERT(d.type() == type());
    TORCH_CHECK_INDEX(
        d.index() >= 0,
        "Invalid device index ",
        static_cast<int>(d.index()),
        " for ",
        type());
    Device old_device = getDevice();
    if (old_device.index() != d.index()) {
      state().current_device = d.index();
    }
    return old_device;
  }
  Device getDevice() const override {
    return Device(type(), state().current_device);
  }
  void setDevice(Device d) const override {
    AT_ASSERT(d.type() == type());
    TORCH_CHECK_INDEX(
        d.index() >= 0,
        "Invalid device index ",
        static_cast<int>(d.index()),
        " for ",
        type());
    state().current_device = d.index();
  }
  void uncheckedSetDevice(Device d) const noexcept override {
    if (d.index() >= 0) {
      state().current_device = d.index();
    }
  }
  Stream getStream(Device d) const noexcept override {
    const StreamId* stream_id = streamSlot(d.index());
    return Stream(Stream::UNSAFE, d, stream_id ? *stream_id : 0);
  }
  Stream exchangeStream(Stream s) const noexcept override {
    StreamId* stream_id = streamSlot(s.device_index());
    if (!stream_id) {
      return Stream(Stream::UNSAFE, s.device(), 0);
    }
    auto old_id = *stream_id;
    *stream_id = s.id();
    return Stream(Stream::UNSAFE, s.device(), old_id);
  }
  DeviceIndex deviceCount() const noexcept override {
    return kFakeGuardImplMaxDevices;
  }

  // Event-related functions
  void record(
      void** /*event*/,
      const Stream& /*stream*/,
      const DeviceIndex /*device_index*/,
      const EventFlag /*flag*/) const override {}
  void block(void* /*event*/, const Stream& /*stream*/) const override {}
  bool queryEvent(void* /*event*/) const override {
    return true;
  }
  void destroyEvent(void* /*event*/, const DeviceIndex /*device_index*/)
      const noexcept override {}

  // Convenience methods for testing
  static DeviceIndex getDeviceIndex() {
    return state().current_device;
  }
  static void setDeviceIndex(DeviceIndex i) {
    AT_ASSERT(i >= 0);
    state().current_device = i;
  }
  static StreamId getCurrentStreamIdFor(DeviceIndex i) {
    return state().current_streams.at(i);
  }
  static void resetStreams() {
    state().current_streams.fill(0);
  }

 private:
  static detail::FakeGuardState& state() {
    return detail::getFakeGuardState(T);
  }

  // The stream accessors are noexcept and must not index current_streams out
  // of bounds: a fake tensor on an unpinned device type keeps index -1, which
  // means the current device like getCurrentCUDAStream, and nothing rejects a
  // fake device index >= kFakeGuardImplMaxDevices before the stream is read.
  // Such indices have no slot and always see the default stream (id 0).
  static StreamId* streamSlot(DeviceIndex index) noexcept {
    if (index < 0) {
      index = state().current_device;
    }
    if (index < 0 || index >= kFakeGuardImplMaxDevices) {
      return nullptr;
    }
    return &state().current_streams[index];
  }
};

} // namespace c10::impl
