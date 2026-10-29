#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/core/impl/FakeGuardImpl.h>
#include <c10/core/impl/FakeTensorModeTLS.h>
#include <c10/core/impl/TorchDispatchModeTLS.h>
#include <array>
#include <utility>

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

  switch (type) {
#define CASE(D, _)                                  \
  case DeviceType::D: {                             \
    static FakeGuardImpl<DeviceType::D> fake_guard; \
    slot.store(&fake_guard);                        \
    break;                                          \
  }
    C10_FORALL_BACKEND_DEVICE_TYPES(CASE, unused)
#undef CASE
    default:
      TORCH_INTERNAL_ASSERT(false, "Unsupported device type: ", type);
  }
}

void ensureCUDADeviceGuardSet() {
  ensureDeviceGuardSet(DeviceType::CUDA);
}

namespace {

template <DeviceType D>
constexpr NoOpDeviceGuardImpl<D> noOpGuardFor{};

// True if this thread is propagating fake tensors, so a guard taken here
// cannot be guarding real device work.
//
// Both signals are needed because they cover disjoint scopes: FakeTensorMode
// unsets its own dispatch-mode slot for the duration of __torch_dispatch__
// (see FakeTensorMode.__torch_dispatch__, which asserts it is unset), so the
// mode slot is set in user code and decompositions but not underneath a meta
// kernel, while in_kernel_invocation covers exactly that inner region.
//
// Deliberately does not test for Meta in the included dispatch key set: that
// bit is general-purpose TLS that return_and_correct_aliasing() sets for any
// wrapper subclass running an inplace-view op, so it would suppress the
// "not linked with support" error for real tensors outside fake mode.
bool fakeTensorModeActive() {
  if (TorchDispatchModeTLS::get_mode(TorchDispatchModeKey::FAKE).has_value()) {
    return true;
  }
  // C++ fakes, and the in_kernel_invocation region of Python fakes.
  return FakeTensorModeTLS::get_state() != nullptr ||
      FakeTensorModeTLS::in_kernel_invocation();
}

// A NoOpDeviceGuardImpl for every device type, indexed by DeviceType. Reuses
// the template rather than a runtime-typed copy so the no-op guard a fake gets
// behaves exactly like the one CPU and Meta are registered with.
template <size_t... Is>
std::array<const DeviceGuardImplInterface*, sizeof...(Is)> noOpGuardTable(
    std::index_sequence<Is...> /*device_types*/) {
  static_assert(sizeof...(Is) > 0, "empty device type table");
  return {{&noOpGuardFor<static_cast<DeviceType>(Is)>...}};
}

} // namespace

const DeviceGuardImplInterface* getNoOpDeviceGuardImplForFake(DeviceType type) {
  if (!fakeTensorModeActive()) {
    return nullptr;
  }
  const auto idx = static_cast<size_t>(type);
  if (idx >= static_cast<size_t>(DeviceType::COMPILE_TIME_MAX_DEVICE_TYPES)) {
    return nullptr;
  }
  // One NoOpDeviceGuardImpl per device type, so the guard handed back always
  // reports the type the caller asked about. Function-local statics have
  // program lifetime, which a guard needs: it may outlive static destruction.
  static const auto table =
      noOpGuardTable(std::make_index_sequence<static_cast<size_t>(
                         DeviceType::COMPILE_TIME_MAX_DEVICE_TYPES)>{});
  return table[idx];
}

} // namespace c10::impl
