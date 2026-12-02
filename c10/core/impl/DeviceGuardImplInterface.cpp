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
// and the fake-mode slow path of getDeviceGuardImpl(), so a fake device gets
// the same guard whether its backend is compiled in without a visible device
// or not compiled in at all. Leaked on purpose, like registered guards (see
// the note above device_guard_impl_registry in DeviceGuardImplInterface.h).
const DeviceGuardImplInterface* fakeGuardFor(DeviceType type) {
  switch (type) {
#define CASE(D, _)                                                      \
  case DeviceType::D: {                                                 \
    static const auto* fake_guard = new FakeGuardImpl<DeviceType::D>(); \
    return fake_guard;                                                  \
  }
    C10_FORALL_BACKEND_DEVICE_TYPES(CASE, unused)
#undef CASE
    default:
      return nullptr;
  }
}

// True if a fake tensor mode is active on this thread. This is a per-thread
// check, not a per-tensor one: a real object created inside a fake mode block
// sees it too.
//
// The two signals cover disjoint scopes: FakeTensorMode unsets its own
// dispatch-mode slot for the duration of __torch_dispatch__, so mode_active()
// is true in user code and decompositions but not underneath a meta kernel,
// while in_kernel_invocation covers exactly that inner region. Not covered: a
// FakeTensor used outside its mode, and code under unset_fake_temporarily();
// those still get the "not linked with support" error.
//
// Deliberately does not test for Meta in the included dispatch key set: that
// bit is general-purpose TLS that return_and_correct_aliasing() sets for any
// wrapper subclass running an inplace-view op, so it would suppress the error
// for real tensors outside fake mode.
bool fakeTensorModeActive() {
  return FakeTensorModeTLS::in_kernel_invocation() ||
      FakeTensorModeTLS::mode_active();
}

} // namespace

// A non-null registry entry means the backend is compiled in;
// deviceCount() == 0 means no device is visible, so swap in a fake guard.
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
  // PrivateUse1 is excluded so that an extension that was never imported keeps
  // reporting "not linked with support" instead of silently tracing as a fake
  // device: unlike XLA, HPU, MTIA, IPU and VE, which are also registered at
  // runtime but each name one backend, PrivateUse1 is the generic out-of-tree
  // slot and an empty slot there is most often a missing import. This does not
  // shadow a late registration either way, since the slow path never writes to
  // device_guard_impl_registry.
  if (type != DeviceType::PrivateUse1 && fakeTensorModeActive()) {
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
