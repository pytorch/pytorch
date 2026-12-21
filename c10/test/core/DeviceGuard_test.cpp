#include <gtest/gtest.h>

#include <c10/core/DeviceGuard.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/core/impl/FakeGuardImpl.h>

#include <cstddef>
#include <thread>
#include <vector>

using namespace c10;
using namespace c10::impl;

// The tests here are mostly covered by InlineDeviceGuard_test, but there
// is some DeviceGuard specific functionality we must test.

// -- DeviceGuard -------------------------------------------------------

TEST(DeviceGuard, ResetDeviceDifferentDeviceType) {
  FakeGuardImpl<DeviceType::CUDA> cuda_impl;
  FakeGuardImpl<DeviceType::HIP> hip_impl;
  FakeGuardImpl<DeviceType::CUDA>::setDeviceIndex(0);
  FakeGuardImpl<DeviceType::HIP>::setDeviceIndex(0);
  DeviceGuard g(Device(DeviceType::CUDA, 1), &cuda_impl);
  g.reset_device(Device(DeviceType::HIP, 2), &hip_impl);
  ASSERT_EQ(FakeGuardImpl<DeviceType::CUDA>::getDeviceIndex(), 0);
  ASSERT_EQ(FakeGuardImpl<DeviceType::HIP>::getDeviceIndex(), 2);
  ASSERT_EQ(g.current_device(), Device(DeviceType::HIP, 2));
  ASSERT_EQ(g.original_device(), Device(DeviceType::HIP, 0));
}

// -- OptionalDeviceGuard -----------------------------------------------

TEST(OptionalDeviceGuard, ResetDeviceDifferentDeviceType) {
  FakeGuardImpl<DeviceType::CUDA> cuda_impl;
  FakeGuardImpl<DeviceType::HIP> hip_impl;
  FakeGuardImpl<DeviceType::CUDA>::setDeviceIndex(0);
  FakeGuardImpl<DeviceType::HIP>::setDeviceIndex(0);
  OptionalDeviceGuard g;
  g.reset_device(Device(DeviceType::CUDA, 1), &cuda_impl);
  g.reset_device(Device(DeviceType::HIP, 2), &hip_impl);
  ASSERT_EQ(FakeGuardImpl<DeviceType::CUDA>::getDeviceIndex(), 0);
  ASSERT_EQ(FakeGuardImpl<DeviceType::HIP>::getDeviceIndex(), 2);
  ASSERT_EQ(g.current_device(), Device(DeviceType::HIP, 2));
  ASSERT_EQ(g.original_device(), Device(DeviceType::HIP, 0));
}

// -- ensureDeviceGuardSet -------------------------------------------

namespace {

template <DeviceType D>
struct ZeroDeviceGuardImpl : public NoOpDeviceGuardImpl<D> {
  DeviceIndex deviceCount() const noexcept override {
    return 0;
  }
};

struct ScopedRegistryRestore {
  size_t idx;
  const DeviceGuardImplInterface* saved;
  ~ScopedRegistryRestore() {
    device_guard_impl_registry[idx].store(saved);
  }
};

} // namespace

// Regression test: ensureDeviceGuardSet() used to store a thread-local
// FakeGuardImpl* in the global device_guard_impl_registry.  When the owning
// thread exited its TLS was freed, leaving a dangling pointer that the next
// thread to call deviceCount() would dereference (segfault).
//
// The fix is a function-local static, which has program lifetime.  We verify
// that the pointer in the registry is still valid (and returns the expected
// deviceCount) after the threads that triggered guard installation have exited.
TEST(EnsureDeviceGuardSet, NoUseAfterFreeWhenThreadsExit) {
  constexpr auto cuda_idx = static_cast<size_t>(DeviceType::CUDA);
  ScopedRegistryRestore restore{
      cuda_idx, device_guard_impl_registry[cuda_idx].load()};

  // Simulate "CUDA compiled, no devices visible": a guard that is non-null but
  // returns deviceCount() == 0, which is the condition that triggers fake guard
  // installation in ensureDeviceGuardSet().
  static ZeroDeviceGuardImpl<DeviceType::CUDA> zero_impl;
  device_guard_impl_registry[cuda_idx].store(&zero_impl);

  // Phase 1: threads call ensureDeviceGuardSet(DeviceType::CUDA), detect
  // deviceCount()==0, and install a FakeGuardImpl in the global registry.
  {
    std::vector<std::thread> threads;
    for (int i = 0; i < 4; i++) {
      threads.emplace_back([] { ensureDeviceGuardSet(DeviceType::CUDA); });
    }
    for (auto& t : threads) {
      t.join();
    }
  }
  // The threads' TLS is now destroyed.  With the old code the registry now
  // holds a dangling pointer; with the fix it holds &fake_cuda_guard (static).

  // Phase 2: the pointer must still be valid and return the expected count.
  const auto* p = device_guard_impl_registry[cuda_idx].load();
  ASSERT_NE(p, nullptr);
  ASSERT_EQ(p->deviceCount(), kFakeGuardImplMaxDevices);
}

// Regression test: C10_REGISTER_GUARD_IMPL used to heap-allocate the guard
// with `new`, leaving device_guard_impl_registry as the sole pointer. When
// ensureDeviceGuardSet() overwrote the slot with FakeGuardImpl on hosts where
// deviceCount() == 0, the heap allocation became unreachable and triggered
// LeakSanitizer. Storing the guard in static storage avoids the heap
// allocation and leak.
TEST(EnsureDeviceGuardSet, NoLeakWhenOverwritingRegisteredGuard) {
  struct NoHeapZeroGuardImpl final
      : public ZeroDeviceGuardImpl<DeviceType::PrivateUse1> {
    static void* operator new(std::size_t size) {
      ADD_FAILURE()
          << "C10_REGISTER_GUARD_IMPL must not heap-allocate the guard";
      return ::operator new(size);
    }
  };

  static bool has_run = false;
  if (has_run) {
    // Function-local static registrar only runs once under --gtest_repeat.
    GTEST_SKIP() << "Static registrar already executed in a previous run";
  }
  has_run = true;

  constexpr auto idx = static_cast<size_t>(DeviceType::PrivateUse1);
  const auto* saved = device_guard_impl_registry[idx].load();
  ScopedRegistryRestore restore{idx, saved};

  C10_REGISTER_GUARD_IMPL(PrivateUse1, NoHeapZeroGuardImpl);
  const auto* registered = device_guard_impl_registry[idx].load();
  ASSERT_NE(registered, nullptr);
  ASSERT_NE(registered, saved);
  ASSERT_EQ(registered->deviceCount(), 0);

  ensureDeviceGuardSet(DeviceType::PrivateUse1);

  const auto* p = device_guard_impl_registry[idx].load();
  ASSERT_NE(p, nullptr);
  ASSERT_NE(p, registered);
  ASSERT_EQ(p->deviceCount(), kFakeGuardImplMaxDevices);
}
