#include <c10/util/Exception.h>
#include <c10/util/env.h>
#include <c10/xpu/XPUDeviceAssertionHost.h>
#include <c10/xpu/XPUFunctions.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <string_view>
#include <unordered_map>

namespace c10::xpu {

namespace detail {
std::atomic<int> g_dsa_state{
    -1}; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
} // namespace detail

namespace {

constexpr std::size_t kLaunchRing = 1024;

// Host-side bookkeeping of one launch, indexed by serial % kLaunchRing.
struct LaunchInfo {
  std::string_view kernel_name;
  const char* launch_file = nullptr;
  uint32_t launch_line = 0;
  int64_t stream_id = 0;
  uint32_t serial = 0; // compared against the failure's launch_id: detects
                       // that the slot was reused by a later launch
};

struct QueueRecord {
  DeviceAssertionsData* data;
  c10::DeviceIndex device;
};

struct State {
  std::mutex mutex;
  // Keyed by queue identity (value), so copies of a pooled queue map to the
  // same record. Never erased: entries (and their queue copies) live until
  // process exit. Node-based map: references stay valid.
  std::unordered_map<sycl::queue, QueueRecord> records;
  std::array<LaunchInfo, kLaunchRing> launches{};
  uint32_t next_launch = 1;
};

State& state() {
  static State* s = new State(); // intentionally leaked: USM outlives statics
  return *s;
}

} // namespace

bool detail::dsa_enabled_slow() {
  auto& g_dsa_state = detail::g_dsa_state;
  int v = g_dsa_state.load(std::memory_order_relaxed);
  if (v < 0) {
    v = c10::utils::check_env("PYTORCH_USE_XPU_DSA").value_or(false) ? 1 : 0;
    // Do not override a concurrent set_dsa_enabled().
    int expected = -1;
    if (!g_dsa_state.compare_exchange_strong(expected, v)) {
      v = expected;
    }
  }
  return v == 1;
}

void set_dsa_enabled(bool enabled) {
  detail::g_dsa_state.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

namespace {

// The two helpers below expect the state mutex to be held.
uint32_t register_launch_locked(
    State& s,
    std::string_view kernel_name,
    int64_t stream_id,
    const std::source_location& launch_site) {
  uint32_t serial = s.next_launch++;
  if (serial == 0) { // 32-bit wrap: 0 is reserved for "disabled"
    serial = s.next_launch++;
  }
  s.launches[serial % kLaunchRing] = {
      kernel_name,
      launch_site.file_name(),
      launch_site.line(),
      stream_id,
      serial};
  return serial;
}

DeviceAssertionsData* record_for_locked(
    State& s,
    const sycl::queue& queue,
    c10::DeviceIndex device) {
  auto it = s.records.find(queue);
  if (it == s.records.end()) {
    auto& dev = get_raw_device(device);
    TORCH_CHECK(
        queue.get_device() == dev,
        "dsa_record_for: queue does not belong to XPU device ",
        static_cast<int>(device));
    // In the queue's own context (external streams may use another one).
    auto* r =
        sycl::malloc_shared<DeviceAssertionsData>(1, dev, queue.get_context());
    TORCH_CHECK(
        r != nullptr, "Failed to allocate the XPU device assert record");
    std::construct_at(r); // value-initialization: all zero
    it = s.records.emplace(queue, QueueRecord{r, device}).first;
  }
  return it->second.data;
}

} // namespace

uint32_t dsa_register_launch(
    std::string_view kernel_name,
    int64_t stream_id,
    std::source_location launch_site) {
  if (!dsa_enabled()) {
    return 0;
  }
  auto& s = state();
  const std::scoped_lock lock(s.mutex);
  return register_launch_locked(s, kernel_name, stream_id, launch_site);
}

DeviceAssertionsData* dsa_record_for(
    const sycl::queue& queue,
    c10::DeviceIndex device) {
  if (!dsa_enabled()) {
    return nullptr;
  }
  auto& s = state();
  const std::scoped_lock lock(s.mutex);
  return record_for_locked(s, queue, device);
}

DSAKernelArgs dsa_prepare_launch(
    const sycl::queue& queue,
    c10::DeviceIndex device,
    std::string_view kernel_name,
    int64_t stream_id,
    std::source_location launch_site) {
  if (!dsa_enabled()) {
    return {};
  }
  auto& s = state();
  const std::scoped_lock lock(s.mutex);
  return {
      record_for_locked(s, queue, device),
      register_launch_locked(s, kernel_name, stream_id, launch_site)};
}

} // namespace c10::xpu
