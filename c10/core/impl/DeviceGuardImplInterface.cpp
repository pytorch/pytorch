#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/core/impl/FakeGuardImpl.h>
#include <c10/core/impl/FakeTensorModeTLS.h>
#include <array>

namespace c10::impl {

std::array<
    std::atomic<const DeviceGuardImplInterface*>,
    static_cast<size_t>(DeviceType::COMPILE_TIME_MAX_DEVICE_TYPES)>
    device_guard_impl_registry;

void registerDeviceGuard(
    DeviceType type,
    const DeviceGuardImplInterface* impl) {
  device_guard_impl_registry[static_cast<size_t>(type)].store(impl);
}

DeviceGuardImplRegistrar::DeviceGuardImplRegistrar(
    DeviceType type,
    const DeviceGuardImplInterface* impl) {
  registerDeviceGuard(type, impl);
}

namespace {

// One FakeGuardImpl per backend device type, shared by ensureDeviceGuardSet()
// and the fake-mode path of getDeviceGuardImpl(), so a fake device gets the
// same guard whether its backend is compiled in without a visible device or
// not compiled in at all.
const DeviceGuardImplInterface* fakeGuardFor(DeviceType type) {
  switch (type) {
#define CASE(D, _)                                  \
  case DeviceType::D: {                             \
    static FakeGuardImpl<DeviceType::D> fake_guard; \
    return &fake_guard;                             \
  }
    C10_FORALL_BACKEND_DEVICE_TYPES(CASE, unused)
#undef CASE
    default:
      return nullptr;
  }
}

bool allowFakeGuardWhenUnlinked(DeviceType type) {
  switch (type) {
    case DeviceType::CUDA:
    case DeviceType::HIP:
    case DeviceType::XPU:
    case DeviceType::MPS:
      return true;
    default:
      return false;
  }
}

// FakeTensorMode unsets its own dispatch-mode slot for the duration of
// __torch_dispatch__, so mode_active() covers user code and decompositions
// while in_kernel_invocation() covers the meta kernel underneath.
bool fakeTensorModeActive() {
  return FakeTensorModeTLS::in_kernel_invocation() ||
      FakeTensorModeTLS::mode_active();
}

} // namespace

// A non-null registry entry means the backend is compiled in;
// deviceCount() == 0 means no device is visible, so swap in a no-op guard.
// This lets us trace device kernels under FakeTensorMode without touching
// a physical device.
void ensureDeviceGuardSet(DeviceType type) {
  auto& slot = device_guard_impl_registry[static_cast<size_t>(type)];
  const DeviceGuardImplInterface* p = slot.load();
  if (!p || p->deviceCount() != 0) {
    return;
  }
  const auto* fake_guard = fakeGuardFor(type);
  TORCH_INTERNAL_ASSERT(fake_guard, "Unsupported device type: ", type);
  slot.store(fake_guard);
}

void ensureCUDADeviceGuardSet() {
  ensureDeviceGuardSet(DeviceType::CUDA);
}

namespace detail {

const DeviceGuardImplInterface* getDeviceGuardImplSlow(DeviceType type) {
  // See Note [Fake guard for unlinked device types].
  if (allowFakeGuardWhenUnlinked(type) && fakeTensorModeActive()) {
    if (const auto* fake_guard = fakeGuardFor(type)) {
      return fake_guard;
    }
  }
  // This seems to be the first place where you make use of a device
  // when you pass devices to factory functions.  Give a nicer error
  // message in this case.
  TORCH_CHECK(
      false, "PyTorch is not linked with support for ", type, " devices");
}

} // namespace detail

} // namespace c10::impl
