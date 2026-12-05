#include <ATen/core/CachingHostAllocator.h>

#include <array>

#ifdef _WIN32
#include <windows.h>
#endif

namespace at {

bool isProcessTerminating() {
#ifdef _WIN32
  // RtlDllShutdownInProgress is in ntdll.dll but not the SDK import libs.
  // It is true only during ExitProcess; if missing, report false.
  using RtlDllShutdownInProgressFn = BOOLEAN(NTAPI*)();
  static const RtlDllShutdownInProgressFn fn = [] {
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    FARPROC proc =
        ntdll ? GetProcAddress(ntdll, "RtlDllShutdownInProgress") : nullptr;
    return reinterpret_cast<RtlDllShutdownInProgressFn>(
        reinterpret_cast<void*>(proc));
  }();
  return fn != nullptr && fn() != FALSE;
#else
  return false;
#endif
}

namespace {

std::array<HostAllocator*, at::COMPILE_TIME_MAX_DEVICE_TYPES>
    allocator_array{};
std::array<uint8_t, at::COMPILE_TIME_MAX_DEVICE_TYPES>
    allocator_priority{};

} // anonymous namespace

void setHostAllocator(
    at::DeviceType device_type,
    at::HostAllocator* allocator,
    uint8_t priority) {
  if (priority >= allocator_priority[static_cast<int>(device_type)]) {
    allocator_array[static_cast<int>(device_type)] = allocator;
    allocator_priority[static_cast<int>(device_type)] = priority;
  }
}

at::HostAllocator* getHostAllocator(at::DeviceType device_type) {
  auto* allocator = allocator_array[static_cast<int>(device_type)];
  TORCH_INTERNAL_ASSERT_DEBUG_ONLY(
      allocator, "Host Allocator for ", device_type, " is not set.");
  return allocator;
}

} // namespace at
