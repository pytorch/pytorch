#ifdef USE_KINETO

#include <ATen/mps/MPSActivityProfiler.h>
#include <ATen/mps/MPSStream.h>
#include <c10/core/DeviceType.h>
#include <c10/util/CallOnce.h>
#include <fmt/format.h>
#include <libkineto.h>

#include <atomic>
#include <chrono>
#include <mutex>
#include <set>
#include <vector>

namespace at::mps {
namespace detail {
std::atomic<MPSActivityProfilerSession*> activeSession{nullptr};
} // namespace detail

namespace {

using namespace libkineto;
using detail::activeSession;
using ActivityTypes = std::set<ActivityType>;

constexpr auto kMPSName = "MPS";
std::mutex sessionMutex;
thread_local std::vector<uint64_t> correlationIds;

int64_t toNs(CFTimeInterval seconds) {
  return std::chrono::round<std::chrono::nanoseconds>(std::chrono::duration<double>(seconds)).count();
}

} // namespace

class detail::MPSActivityProfilerSession final : public IActivityProfilerSession {
 public:
  ~MPSActivityProfilerSession() override {
    stop();
    dispatch_release(pending_);
  }

  void start() override {
    // Metal reports uptime in seconds. Kineto uses nanoseconds since the Unix epoch.
    epochOffset_ = clock_gettime_nsec_np(CLOCK_REALTIME) - clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    toggleCollectionDynamic(true);
  }

  void stop() override {
    toggleCollectionDynamic(false);
    // A command buffer may be complete before its completion handlers have run.
    dispatch_group_wait(pending_, DISPATCH_TIME_FOREVER);
  }

  void toggleCollectionDynamic(bool enable) override {
    if (enable) {
      synchronizeAllMPSStreams(SyncType::COMMIT);
    }
    std::lock_guard lock(sessionMutex);
    activeSession = enable ? this : nullptr;
  }

  void pushCorrelationId(uint64_t id) override {
    correlationIds.push_back(id);
  }

  void popCorrelationId() override {
    if (!correlationIds.empty()) {
      correlationIds.pop_back();
    }
  }

  void record(const char* name, MPSStream* stream) {
    trace_->emplace_activity(trace_->span, ActivityType::CONCURRENT_KERNEL, name);
    auto* activity = trace_->activities.back().get();
    activity->device = stream->device_index();
    activity->resource = stream->unwrap().id();
    activity->id = ++trace_->gpuOpCount;
    activity->addTypedMetadata("device", activity->deviceId());
    activity->addTypedMetadata("stream", activity->resourceId());
    activity->addTypedMetadata("correlation", static_cast<uint64_t>(activity->id));
    opIds_.push_back(correlationIds.empty() ? 0 : correlationIds.back());

    const auto offset = epochOffset_;
    auto pending = pending_;
    dispatch_group_enter(pending);
    [stream->commandBuffer() addCompletedHandler:^(id<MTLCommandBuffer> cb) {
      if (cb.status == MTLCommandBufferStatusCompleted) {
        activity->startTime = offset + toNs(cb.GPUStartTime);
        activity->endTime = offset + toNs(cb.GPUEndTime);
      }
      dispatch_group_leave(pending);
    }];
  }

  void processTrace(ActivityLogger& logger, getLinkedActivityCallback lookup, int64_t start, int64_t end) override {
    trace_->span = TraceSpan(start, end, kMPSName);
    for (size_t i = 0; i < opIds_.size(); ++i) {
      if (opIds_[i]) {
        trace_->activities[i]->linked = lookup(opIds_[i]);
      }
    }
    processTrace(logger);
  }

  void processTrace(ActivityLogger& logger) override {
    for (const auto& activity : trace_->activities) {
      // Failed command buffers leave the activity timestamps unset.
      if (activity->startTime != 0) {
        ++trace_->span.opCount;
        activity->log(logger);
      }
    }
  }

  std::unique_ptr<CpuTraceBuffer> getTraceBuffer() override {
    return std::move(trace_);
  }

  std::unique_ptr<DeviceInfo> getDeviceInfo() override {
    // id, sortIndex, name, label
    return std::make_unique<DeviceInfo>(DeviceInfo{0, 0, kMPSName, "GPU"});
  }

  std::vector<ResourceInfo> getResourceInfos() override {
    std::set<int64_t> streams;
    std::vector<ResourceInfo> resources;
    for (const auto& activity : trace_->activities) {
      auto stream = activity->resource;
      if (streams.insert(stream).second) {
        resources.push_back({stream, stream, activity->device, fmt::format("Stream {}", stream)});
      }
    }
    return resources;
  }

  std::vector<std::string> errors() override {
    return {};
  }

 private:
  std::unique_ptr<CpuTraceBuffer> trace_ = std::make_unique<CpuTraceBuffer>();
  std::vector<uint64_t> opIds_;
  dispatch_group_t pending_ = dispatch_group_create();
  int64_t epochOffset_ = 0;
};

namespace {

class MPSActivityProfiler final : public IActivityProfiler {
 public:
  const std::string& name() const override {
    static const std::string name = kMPSName;
    return name;
  }

  const ActivityTypes& availableActivities() const override {
    static const ActivityTypes types{ActivityType::CONCURRENT_KERNEL};
    return types;
  }

  std::unique_ptr<IActivityProfilerSession> configure(const ActivityTypes& types, const Config& config) override {
    // The factory stays registered even if PrivateUse1 later takes over CONCURRENT_KERNEL.
    if (!config.deviceTracingEnabled() || !types.contains(ActivityType::CONCURRENT_KERNEL) ||
        c10::is_privateuse1_backend_registered()) {
      return nullptr;
    }
    return std::make_unique<detail::MPSActivityProfilerSession>();
  }

  std::unique_ptr<IActivityProfilerSession> configure(int64_t,
                                                      int64_t,
                                                      const ActivityTypes& types,
                                                      const Config& config) override {
    return configure(types, config);
  }
};

} // namespace

void registerMPSActivityProfiler() {
  static c10::once_flag once;
  c10::call_once(
      once, [] { libkineto::api().registerProfilerFactory([] { return std::make_unique<MPSActivityProfiler>(); }); });
}

bool recordMPSKernel(const void* handle, MPSStream* stream) {
  id obj = (__bridge id)handle;
  if (!isMPSActivityProfilerEnabled() || [obj isKindOfClass:[MPSGraph class]]) {
    return false;
  }
  std::lock_guard lock(sessionMutex);
  if (auto* session = activeSession.load()) {
    auto name = [obj label] ?: NSStringFromClass([obj class]);
    session->record(name.UTF8String, stream);
    return true;
  }
  return false;
}

} // namespace at::mps

#endif // USE_KINETO
