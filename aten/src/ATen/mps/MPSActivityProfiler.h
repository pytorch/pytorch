#pragma once

#ifdef USE_KINETO
namespace at::mps {

class MPSStream;

void registerMPSActivityProfiler();
bool isMPSActivityProfilerEnabled();
bool recordMPSKernel(const void* handle, MPSStream* stream);

} // namespace at::mps
#endif
