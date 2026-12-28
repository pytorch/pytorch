#pragma once

#ifdef USE_KINETO
#include <atomic>

namespace at::mps {

class MPSStream;

namespace detail {
class MPSActivityProfilerSession;
// Non-null while a Kineto trace collects MPS activities.
extern std::atomic<MPSActivityProfilerSession*> activeSession;
} // namespace detail

void registerMPSActivityProfiler();
bool recordMPSKernel(const void* handle, MPSStream* stream);

inline bool isMPSActivityProfilerEnabled() {
  return detail::activeSession.load(std::memory_order_relaxed) != nullptr;
}

} // namespace at::mps
#endif
