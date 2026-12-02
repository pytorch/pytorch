#pragma once

#include <c10/core/impl/DeviceGuardImplInterface.h>

#include <array>

namespace c10::impl {

// FakeGuardImpl is hardcoded to have eight devices.  Not for
// any good reason, just to simplify code.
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
    AT_ASSERT(d.index() < kFakeGuardImplMaxDevices);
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
    AT_ASSERT(d.index() >= 0);
    AT_ASSERT(d.index() < kFakeGuardImplMaxDevices);
    state().current_device = d.index();
  }
  void uncheckedSetDevice(Device d) const noexcept override {
    state().current_device = d.index();
  }
  Stream getStream(Device d) const noexcept override {
    return Stream(Stream::UNSAFE, d, streamFor(d.index()));
  }
  Stream exchangeStream(Stream s) const noexcept override {
    auto& stream_id = streamFor(s.device_index());
    auto old_id = stream_id;
    stream_id = s.id();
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
    AT_ASSERT(i < kFakeGuardImplMaxDevices);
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

  // current_streams has kFakeGuardImplMaxDevices slots and its accessors are
  // noexcept, so they must not index it with an unpinned device index: a fake
  // tensor on a device type that FakeTensorMode does not pin keeps index -1.
  // Treat -1 as device 0, the fake current device, like getCurrentCUDAStream.
  static StreamId& streamFor(DeviceIndex index) {
    AT_ASSERT(index < kFakeGuardImplMaxDevices);
    return state().current_streams[index < 0 ? 0 : index];
  }
};

} // namespace c10::impl
