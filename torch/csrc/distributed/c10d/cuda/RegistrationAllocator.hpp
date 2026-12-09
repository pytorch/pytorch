#pragma once

#include <memory>
#include <vector>

#include <c10/util/intrusive_ptr.h>
#include <torch/csrc/cuda/CUDAPluggableAllocator.h>

namespace c10d {

class Backend;

// Allocator behind dist._new_mem_pool. Its segments come from an inner
// allocator and are registered only with the selected backends (see
// Backend::registerSegment), outside the caching allocator's mutex. A backend's
// allocator hook can still wait for a registration while it holds that mutex;
// then every allocation on the device waits until the peers join.
class TORCH_CUDA_CPP_API RegistrationAllocator final
    : public torch::cuda::CUDAPluggableAllocator::CUDAPluggableAllocator {
 public:
  using CUDAAllocator = c10::cuda::CUDACachingAllocator::CUDAAllocator;

  // inner defaults to the allocator that the backends' getMemAllocator()
  // returns, which must be the same for all of them.
  static std::shared_ptr<RegistrationAllocator> create(
      std::vector<c10::intrusive_ptr<Backend>> backends,
      c10::DeviceIndex device,
      std::shared_ptr<CUDAAllocator> inner,
      bool symmetric);
  // The base class's alloc and free functions capture this.
  RegistrationAllocator(const RegistrationAllocator&) = delete;
  RegistrationAllocator& operator=(const RegistrationAllocator&) = delete;

  bool symmetric() const {
    return symmetric_;
  }
  // Whether backend, or a backend of the same process group, is one of this
  // allocator's backends.
  bool registersWith(const Backend& backend) const;
  // Used by allocator hooks to exclude segments registered by this allocator.
  static bool ownsSegment(void* ptr, c10::DeviceIndex device);

 private:
  RegistrationAllocator(
      std::vector<c10::intrusive_ptr<Backend>> backends,
      c10::DeviceIndex device,
      std::shared_ptr<CUDAAllocator> inner,
      bool symmetric);

  void* allocSegment(size_t size, cudaStream_t stream);
  void freeSegment(void* ptr);

  // Kept alive until the segments are freed, including wrappers. Sorted by
  // group name, so every rank registers with them in one order.
  const std::vector<c10::intrusive_ptr<Backend>> backends_;
  const c10::DeviceIndex device_;
  const std::shared_ptr<CUDAAllocator> inner_;
  const bool symmetric_;
};

} // namespace c10d
