#pragma once

#include <c10/core/Device.h>
#include <c10/core/DeviceCapability.h>
#include <c10/core/DeviceType.h>
#include <c10/core/Stream.h>
#include <c10/util/Exception.h>

// Just for C10_ANONYMOUS_VARIABLE
#include <c10/core/impl/TorchDispatchModeTLS.h>
#include <c10/util/Registry.h>

#include <array>
#include <atomic>

namespace c10 {

// Forward declaration
class DataPtr;

/**
 * Note [Flags defining the behavior of events]
 *
 * EventFlag is a bitmask where each bit controls one feature:
 *   bit 0 (0x1): enable timing
 *   bit 1 (0x2): CPU-blocking synchronize
 *   bit 2 (0x4): IPC-shareable (interprocess)
 *   bits 3-7:    reserved (used internally by legacy sentinel values)
 *   PYTORCH_DEFAULT (0x0): no timing, no blocking, no interprocess
 *
 * BACKEND_DEFAULT (0x1), and INVALID (0xFF) are legacy sentinels preserved for
 * backward compatibility. New code should compose bit flags directly, e.g.:
 *
 *   EventFlag::TIMING
 *   EventFlag::TIMING | EventFlag::BLOCKING
 *   EventFlag::BLOCKING | EventFlag::INTERPROCESS
 *
 * Backends that do not support a flag should ignore the corresponding bit.
 */
enum class EventFlag : uint8_t {
  // Bit flags -- combine with operator|.
  PYTORCH_DEFAULT = 0x0, // no timing, no blocking, no interprocess
  TIMING = 0x1, // enable timing
  BLOCKING = 0x2, // CPU blocks in synchronize()
  INTERPROCESS = 0x4, // event is IPC-shareable

  // Legacy sentinels -- BC preserved
  BACKEND_DEFAULT [[deprecated("Use EventFlag::TIMING instead")]] =
      TIMING, // legacy CUDA default; alias to TIMING
  INVALID [[deprecated("Not a valid EventFlag value")]] =
      0xFF, // sentinel for testing; not a valid flag
};

constexpr EventFlag operator|(EventFlag a, EventFlag b) {
  return static_cast<EventFlag>(
      static_cast<uint8_t>(a) | static_cast<uint8_t>(b));
}
constexpr bool operator&(EventFlag a, EventFlag b) {
  return static_cast<uint8_t>(a) & static_cast<uint8_t>(b);
}

namespace impl {

/**
 * DeviceGuardImplInterface represents the virtual interface which provides
 * functionality to provide an RAII class for device and stream switching,
 * via DeviceGuard.  Every distinct device type, e.g., CUDA and HIP, is
 * expected to implement and register an implementation of this interface.
 * All classes which inherit from DeviceGuardImplInterface should be declared
 * 'final'.
 *
 * This class exists because we provide a unified interface for performing
 * device guards via DeviceGuard, but we cannot assume that we have actually
 * compiled against the, e.g., CUDA library, which actually implements
 * this guard functionality.  In this case, a dynamic dispatch is required
 * to cross the library boundary.
 *
 * If possible, you should directly use implementations of this interface;
 * those uses will be devirtualized.
 */
struct C10_API DeviceGuardImplInterface {
  DeviceGuardImplInterface() = default;
  DeviceGuardImplInterface(const DeviceGuardImplInterface&) = default;
  DeviceGuardImplInterface& operator=(const DeviceGuardImplInterface&) =
      default;
  DeviceGuardImplInterface(DeviceGuardImplInterface&&) noexcept = default;
  DeviceGuardImplInterface& operator=(DeviceGuardImplInterface&&) noexcept =
      default;

  /**
   * Return the type of device managed by this guard implementation.
   */
  virtual DeviceType type() const = 0;

  /**
   * Set the current device to Device, and return the previous Device.
   */
  virtual Device exchangeDevice(Device) const = 0;
  // NB: Implementations of exchangeDevice can be a bit boilerplatey.  You might
  // consider replacing exchangeDevice with a non-virtual function with a baked
  // in implementation; however, note that this will triple the number of
  // virtual calls (when you implement exchangeDevice in a final subclass,
  // the compiler gets to devirtualize everything; it won't do that if you don't
  // define it in the subclass!)  A common way to solve this problem is to use
  // some sort of CRTP; however, we can template DeviceGuardImplInterface since
  // we really *do* need it to be virtual.  A little boilerplate seems easiest
  // to explain.  (Another way around this problem is to provide inline
  // functions that provide the default implementations, but this seems a little
  // hard to explain.  In any case, we're only going to have on order of ten
  // implementations of this anyway.)

  /**
   * Get the current device.
   */
  virtual Device getDevice() const = 0;

  /**
   * Set the current device to Device.
   */
  virtual void setDevice(Device) const = 0;

  /**
   * Set the current device to Device, without checking for errors
   * (so, e.g., this can be called from a destructor).
   */
  virtual void uncheckedSetDevice(Device) const noexcept = 0;

  /**
   * Get the current stream for a given device.
   */
  virtual Stream getStream(Device) const = 0;

  /**
   * Get the default stream for a given device.
   */
  virtual Stream getDefaultStream(Device /*unused*/) const {
    TORCH_CHECK(false, "Backend doesn't support acquiring a default stream.")
  }

  /**
   * Get a stream from the global pool for a given device.
   */
  virtual Stream getStreamFromGlobalPool(
      Device /*unused*/,
      bool isHighPriority = false) const {
    (void)isHighPriority; // Suppress unused variable warning
    TORCH_CHECK(false, "Backend doesn't support acquiring a stream from pool.")
  }

  /**
   * Return a new stream for a given device and priority. The stream will be
   * copied and shared around, device backend should be able to correctly handle
   * the lifetime of the stream.
   */
  virtual Stream getNewStream(Device /*unused*/, int priority = 0) const {
    (void)priority;
    TORCH_CHECK(false, "Backend doesn't support create a new Stream.")
  }

  /**
   * Set a stream to be the thread local current stream for its device.
   * Return the previous stream for that device. You are NOT required
   * to set the current device to match the device of this stream.
   */
  virtual Stream exchangeStream(Stream) const = 0;

  /**
   * Returns a backend-specific, opaque native handle associated with the given
   * stream.
   *
   * The returned pointer is owned and managed by PyTorch. Callers must not
   * modify or free it.
   */
  virtual void* getStreamNativeHandle(const Stream) const {
    TORCH_CHECK(false, "Backend doesn't support getting stream native handle.")
  }

  /**
   * Destroys the given event.
   */
  virtual void destroyEvent(void* /*event*/, const DeviceIndex /*device_index*/)
      const noexcept {}

  /**
   * Increments the event's version and enqueues a job with this version
   * in the stream's work queue. When the stream process that job
   * it notifies all streams waiting on / blocked by that version of the
   * event to continue and marks that version as recorded.
   * */
  virtual void record(
      void** /*event*/,
      const Stream& /*stream*/,
      const DeviceIndex /*device_index*/,
      const c10::EventFlag /*flag*/) const {
    TORCH_CHECK(false, "Backend doesn't support events.");
  }

  /**
   * Does nothing if the event has not been scheduled to be recorded.
   * If the event was previously enqueued to be recorded, a command
   * to wait for the version of the event that exists at the time of this call
   * is inserted in the stream's work queue.
   * When the stream reaches this command it will stop processing
   * additional commands until that version of the event is marked as recorded.
   */
  virtual void block(void* /*event*/, const Stream& /*stream*/) const {
    TORCH_CHECK(false, "Backend doesn't support events.");
  }

  /**
   * Returns true if (and only if)
   *  (1) the event has never been scheduled to be recorded
   *  (2) the current version is marked as recorded.
   * Returns false otherwise.
   */
  virtual bool queryEvent(void* /*event*/) const {
    TORCH_CHECK(false, "Backend doesn't support events.");
  }

  /**
   * Get the number of devices.  WARNING: This is REQUIRED to not raise
   * an exception.  If there is some sort of problem, e.g., driver error,
   * you should report that there are zero available devices.
   */
  virtual DeviceIndex deviceCount() const noexcept = 0;

  /**
   * Get the following capabilities of the current device:
   * (1) Data type support
   * Returns DeviceCapability object.
   */
  virtual DeviceCapability getDeviceCapability(Device /*unused*/) const {
    TORCH_CHECK(false, "Backend doesn't support getting device capabilities.");
  }

  /**
   * Return true if all the work previously enqueued on the stream for
   * asynchronous execution has completed running on the device.
   */
  virtual bool queryStream(const Stream& /*stream*/) const {
    TORCH_CHECK(false, "Backend doesn't support querying streams.");
  }

  /**
   * Wait (by blocking the calling thread) until all the work previously
   * enqueued on the stream has completed running on the device.
   */
  virtual void synchronizeStream(const Stream& /*stream*/) const {
    TORCH_CHECK(false, "Backend doesn't support synchronizing streams.");
  }

  /**
   * Return true if this stream is currently recording work for graph capture.
   */
  virtual bool isStreamCapturing(const Stream& /*stream*/) const {
    return false;
  }

  virtual uint64_t getStreamCaptureId(const Stream& /*stream*/) const {
    return 0;
  }

  // Establish a device dependency on work already submitted to source.
  // During capture the dependency must be represented in the same graph.
  virtual void waitStream(const Stream& /*waiter*/, const Stream& /*source*/)
      const {
    TORCH_CHECK(false, "Backend doesn't support stream dependencies.");
  }

  /**
   * Wait (by blocking the calling thread) until all the work previously
   * recorded on the event has completed running on the device.
   */
  virtual void synchronizeEvent(void* /*event*/) const {
    TORCH_CHECK(false, "Backend doesn't support synchronizing events.");
  }

  /**
   * Wait (by blocking the calling thread) until all the work previously
   * enqueued on the device has been completed.
   */
  virtual void synchronizeDevice(const DeviceIndex /*device_index*/) const {
    TORCH_CHECK(
        false, "Backend doesn't support synchronizing all streams on device.");
  }

  /**
   * Ensure the caching allocator (if any) is aware that the given DataPtr is
   * being used on the given stream, and that it should thus avoid recycling the
   * DataPtr until all work on that stream is done.
   */
  virtual void recordDataPtrOnStream(
      const c10::DataPtr& /*unused*/,
      const Stream& /*unused*/) const {}

  /**
   * Fetch the elapsed time between two recorded events.
   */
  virtual double elapsedTime(
      void* /*event1*/,
      void* /*event2*/,
      const DeviceIndex /*device_index*/) const {
    TORCH_CHECK(false, "Backend doesn't support elapsedTime.");
  }

  /**
   * Return an IPC handle for the given event, lazily initializing the backend
   * event if needed. The handle can be passed to
   * reconstructEventFromIPCHandle() in another process to reconstruct the event
   * there.
   */
  virtual std::string getEventIPCHandle(
      void** /*event*/,
      const DeviceIndex /*device_index*/,
      const EventFlag /*flag*/) const {
    TORCH_CHECK(false, "Backend doesn't support IPC events.");
  }

  /**
   * Reconstruct a backend event from an IPC handle string on the given device.
   * *event is set to a newly allocated backend event; it will be released via
   * destroyEvent() when the owning Event is destroyed.
   */
  virtual void reconstructEventFromIPCHandle(
      void** /*event*/,
      const DeviceIndex /*device_index*/,
      const std::string& /*handle_string*/) const {
    TORCH_CHECK(
        false, "Backend doesn't support reconstructing event from IPC handle.");
  }

  /**
   * Intended use of this class is to leak the DeviceGuardImpl at program end.
   * So you better not call the destructor, buster!
   */
  virtual ~DeviceGuardImplInterface() = default;
};

// A no-op device guard impl that doesn't do anything interesting.  Useful
// for devices that don't actually have a concept of device index.  Prominent
// examples are CPU and Meta.
template <DeviceType D>
struct NoOpDeviceGuardImpl : public DeviceGuardImplInterface {
  NoOpDeviceGuardImpl() = default;
  DeviceType type() const override {
    return D;
  }
  Device exchangeDevice(Device /*unused*/) const override {
    return Device(D, -1); // no-op
  }
  Device getDevice() const override {
    return Device(D, -1);
  }
  void setDevice(Device /*unused*/) const override {
    // no-op
  }
  void uncheckedSetDevice(Device /*unused*/) const noexcept override {
    // no-op
  }
  Stream getStream(Device /*unused*/) const noexcept override {
    // no-op
    return Stream(Stream::DEFAULT, Device(D, -1));
  }

  Stream getNewStream(Device /*unused*/, int priority = 0) const override {
    // no-op
    (void)priority;
    return Stream(Stream::DEFAULT, Device(D, -1));
  }

  // NB: These do NOT set the current device
  Stream exchangeStream(Stream /*unused*/) const noexcept override {
    // no-op
    return Stream(Stream::DEFAULT, Device(D, -1));
  }
  DeviceIndex deviceCount() const noexcept override {
    return 1;
  }

  DeviceCapability getDeviceCapability(Device /*unused*/) const override {
    DeviceCapability cap;
    if constexpr (D == DeviceType::Meta) {
      cap.capability_data.capability_bits = 0;
      // Meta only supports basic types for shape inference
      // Byte, Char, Short, Int, Long, Float, Double,
      // Bool, ComplexFloat, ComplexDouble
      cap.capability_data.capability_bits = (1ULL << kIndex_Byte) |
          (1ULL << kIndex_Char) | (1ULL << kIndex_Short) |
          (1ULL << kIndex_Int) | (1ULL << kIndex_Long) |
          (1ULL << kIndex_Float) | (1ULL << kIndex_Double) |
          (1ULL << kIndex_ComplexFloat) | (1ULL << kIndex_ComplexDouble) |
          (1ULL << kIndex_Bool);
    }
    return cap;
  }

  // Event-related functions
  void record(
      void** /*event*/,
      const Stream& /*stream*/,
      const DeviceIndex /*device_index*/,
      const EventFlag /*flag*/) const override {
    TORCH_CHECK(false, D, " backend doesn't support events.");
  }
  void block(void* /*event*/, const Stream& /*stream*/) const override {
    TORCH_CHECK(false, D, " backend doesn't support events.")
  }
  bool queryEvent(void* /*event*/) const override {
    TORCH_CHECK(false, D, " backend doesn't support events.")
  }
  void destroyEvent(void* /*event*/, const DeviceIndex /*device_index*/)
      const noexcept override {}

  // Stream-related functions
  bool queryStream(const Stream& /*stream*/) const override {
    return true;
  }
  void synchronizeStream(const Stream& /*stream*/) const override {
    // Don't wait for anything.
  }
};

// The registry is NON-owning.  Each stored pointer is std::atomic so
// that under all interleavings of registry calls the structure is
// race-free.  This doesn't cost us anything on reads in X86.  (An
// unsynchronized implementation probably is OK too, but I didn't want
// to prove that we never read from device_guard_impl_registry at the
// same time some registration is occurring.  Shiver.)
//
// I'd like this registry to be valid even at program destruction time
// (in case someone uses a DeviceGuard in a destructor to do some cleanup
// in the CUDA API.)  Since there are no direct accesses of the underlying
// owning objects which I can use to enforce initialization order (unlike
// in a Meyer singleton), it implies that you must *leak* objects when
// putting them in the registry.  This is done by deleting the destructor
// on DeviceGuardImplInterface.
extern C10_API std::array<
    std::atomic<const DeviceGuardImplInterface*>,
    static_cast<size_t>(DeviceType::COMPILE_TIME_MAX_DEVICE_TYPES)>
    device_guard_impl_registry;

// I can't conveniently use c10/util/Registry.h for the following reason:
// c10/util/Registry.h gives me a slow way of Create'ing a object of some
// interface from the registry, but no way of quickly accessing an already
// created object.  I'll be banging on getDeviceGuardImpl every time we do a
// DeviceGuard, so I really don't want to be doing an unordered_map lookup.
// Better if the registration mechanism directly drops its implementation
// into device_guard_impl_registry.

class C10_API DeviceGuardImplRegistrar {
 public:
  DeviceGuardImplRegistrar(
      DeviceType /*type*/,
      const DeviceGuardImplInterface* /*impl*/);
};

#define C10_REGISTER_GUARD_IMPL(DevType, DeviceGuardImpl)              \
  static ::c10::impl::DeviceGuardImplRegistrar C10_ANONYMOUS_VARIABLE( \
      g_##DeviceType)(::c10::DeviceType::DevType, new DeviceGuardImpl());

// Slow-path hook for getDeviceGuardImpl: returns a no-op guard for `type` if
// this thread is propagating fake tensors, otherwise nullptr. A FakeTensor
// reports its fake device, so a guard taken on it names a device type that
// need not be linked into this build; taking the guard is pointless anyway,
// since no kernel will run and no device state has to be saved or restored.
// Scoped to the thread that is propagating fakes so that code outside fake
// mode keeps getting the "not linked with support" error below. Compare
// device_lazy_init(), which likewise returns early under fake mode rather
// than touching a real device.
//
// The returned pointer is non-owning and has program lifetime; it is NOT
// placed in device_guard_impl_registry, so code that walks the registry
// directly (such as autograd's device-thread sizing) never sees it.
C10_API const DeviceGuardImplInterface* getNoOpDeviceGuardImplForFake(
    DeviceType type);

inline const DeviceGuardImplInterface* getDeviceGuardImpl(DeviceType type) {
  // Two adjacent int16_t fields DeviceType and DeviceIndex has field access
  // miscompiled on NVCC. To workaround this issue, we apply a mask to the
  // DeviceType. First check if the DeviceType is 16-bit.
  // FB employees can see
  //   https://fb.workplace.com/groups/llvm.gcc/permalink/4053565044692080/
  // for more details
  static_assert(sizeof(DeviceType) == 1, "DeviceType is not 8-bit");
  auto p = device_guard_impl_registry[static_cast<size_t>(type) & 0xFF].load();
  if (C10_LIKELY(p != nullptr)) {
    return p;
  }

  // Slow path: the backend is not linked in. Before erroring, check whether we
  // are only propagating fake tensors, in which case a no-op guard is enough.
  if (auto* fake_impl = getNoOpDeviceGuardImplForFake(type)) {
    return fake_impl;
  }

  // This seems to be the first place where you make use of a device
  // when you pass devices to factory functions.  Give a nicer error
  // message in this case.
  TORCH_CHECK(
      false, "PyTorch is not linked with support for ", type, " devices");
}

void C10_API
registerDeviceGuard(DeviceType type, const DeviceGuardImplInterface* impl);

inline bool hasDeviceGuardImpl(DeviceType type) {
  return device_guard_impl_registry[static_cast<size_t>(type)].load();
}

void C10_API ensureDeviceGuardSet(DeviceType type);

[[deprecated(
    "ensureCUDADeviceGuardSet is deprecated, use ensureDeviceGuardSet(DeviceType::CUDA) instead")]]
void C10_API ensureCUDADeviceGuardSet();

} // namespace impl
} // namespace c10
