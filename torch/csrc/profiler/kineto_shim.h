#pragma once

#include <memory>
#include <string>
#include <vector>

// Skip Kineto dependency on mobile unless explicitly asked for.
// When is it explicitly asked for?
//   KinetoEdgeCPUProfiler uses KinetoProfiler for cpu
//   event profiling. This has a dependency on cpu only libkineto
#if defined(USE_KINETO) && defined(C10_MOBILE) && \
    !defined(EDGE_PROFILER_USE_KINETO)
#undef USE_KINETO
#endif

#include <ActivityType.h>

#include <torch/csrc/Export.h>
#include <torch/csrc/profiler/api.h>

#ifdef USE_KINETO
// Forward declarations so we don't have to include `libkineto.h` in a header.
namespace libkineto {
class GenericTraceActivity;
struct CpuTraceBuffer;
class ActivityTraceInterface;
} // namespace libkineto
#endif

#if defined(USE_KINETO) && defined(HAS_XPUPTI)
#include <XpuptiMetricQuery.h>
#endif

namespace torch {
namespace profiler {

#ifdef USE_KINETO
constexpr bool kKinetoAvailable{true};
#else
constexpr bool kKinetoAvailable{false};
#endif

namespace impl::kineto {

// ----------------------------------------------------------------------------
// -- Interface (Does not require Kineto) -------------------------------------
// ----------------------------------------------------------------------------
struct DeviceAndResource {
  int32_t device;
  int32_t resource;
};
const DeviceAndResource kineto_ids();

#ifdef USE_KINETO
using trace_t = libkineto::CpuTraceBuffer;
using interface_trace_t = libkineto::ActivityTraceInterface;
using activity_t = libkineto::GenericTraceActivity;
#else
struct DummyTraceBuffer {};
struct DummyTraceInterface {};

using trace_t = DummyTraceBuffer;
using interface_trace_t = DummyTraceBuffer;
struct activity_t;
#endif // USE_KINETO

void addMetadata(
    activity_t* activity,
    const std::string& key,
    const std::string& value,
    bool quote = false);

// Wraps: libkineto::CpuTraceBuffer
struct TraceWrapper {
  TraceWrapper(const int64_t start_time, const std::string& name);

  // The caller is expected to hold a mutex when calling `addCPUActivity`.
  activity_t* addCPUActivity(
      const std::string& name,
      const libkineto::ActivityType type,
      const DeviceAndResource device_and_resource,
      const uint64_t correlation_id,
      const int64_t start_time,
      const int64_t end_time);

  void transferCpuTrace(int64_t end_time);

  explicit operator bool() const;

  std::unique_ptr<trace_t>& get() {
    return cpu_trace_;
  }

 private:
  std::unique_ptr<trace_t> cpu_trace_;
};

// Wraps libkineto::ActivityTraceInterface
struct ActivityTraceWrapper {
  explicit ActivityTraceWrapper(std::unique_ptr<interface_trace_t>&& trace);
  ActivityTraceWrapper() = default;
  explicit operator bool() const;
  void save(const std::string& path);
  void savePerfetto(const std::string& path);

  const std::unique_ptr<interface_trace_t>& get() {
    return trace_;
  }

 private:
  std::unique_ptr<interface_trace_t> trace_;
#ifdef USE_KINETO
  bool saved_ = false; // Kineto's save is destructive
#endif
};

using ActivitySet = std::set<torch::autograd::profiler::ActivityType>;
using ActivityFilter = std::unordered_map<
    torch::autograd::profiler::ActivityType,
    std::unordered_set<std::string>>;
using ProfilerExtensionMap = std::unordered_map<std::string, std::string>;

// The device activities Kineto can trace in this process, not counting CPU.
// Empty without Kineto. For XPU this only says that PyTorch was built with XPU
// support. Out-of-tree backends (HPU, PrivateUse1) count once they have
// registered, which they have not yet done while torch._C initializes. Asking
// can initialize a device driver; for CUDA it calls cudaGetDeviceCount, as
// libkineto does anyway when a trace stops.
TORCH_API ActivitySet supportedDeviceActivities();
TORCH_API bool isKinetoPerfettoAvailable();

// The first call in a process registers libkineto, with device support if
// supportedDeviceActivities is not empty. A caller that needs libkineto without
// device support, such as a test, can register it first with libkineto_init.
// Each trace arms device tracing only if activities request a device.
TORCH_API void prepareTrace(
    const ActivitySet& activities,
    const torch::profiler::impl::ExperimentalConfig& config,
    const std::string& trace_id = "",
    const ActivityFilter& activity_filter = {},
    const ProfilerExtensionMap& profiler_extensions = {});

void toggleCollectionDynamic(const bool enable);
void stopCollection();
void startTrace();
ActivityTraceWrapper stopTrace();
void pushCorrelationId(uint64_t correlation_id);
void pushUserCorrelationId(uint64_t correlation_id);
void popCorrelationId();
void popUserCorrelationId();
void recordThreadInfo();
bool collectivesProfilerExists();

void logInvariantViolation(
    const std::string& assertion,
    const std::string& error,
    const std::string& profile_id,
    const std::string& group_profile_id);

#if defined(USE_KINETO) && defined(HAS_XPUPTI)
TORCH_API std::vector<libkineto::XpuMetricGroupNames> xpuAvailableMetrics(
    const libkineto::XpuDeviceUuid& deviceUuid);
#endif

} // namespace impl::kineto

} // namespace profiler

namespace autograd::profiler {
c10::DeviceType deviceTypeFromActivity(libkineto::ActivityType activity_type);

TORCH_API void addMetadataJson(
    const std::string& key,
    const std::string& value);

TORCH_API void profilerStep();

TORCH_API bool isKinetoStopped();

} // namespace autograd::profiler

} // namespace torch
