#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include <c10/util/intrusive_ptr.h>
#include <torch/csrc/cuda/CUDAPluggableAllocator.h>

namespace c10d {

class Backend;

// Allocator behind dist._new_mem_pool. Its segments come from an inner
// allocator and are registered only on the selected backends. Symmetric
// registration is collective, so every rank must allocate the same sizes in
// the same order. Registration and teardown run outside the caching allocator's
// mutex; unrelated allocator hooks can still wait on the same communicator.
class TORCH_CUDA_CPP_API WindowAllocator final
    : public torch::cuda::CUDAPluggableAllocator::CUDAPluggableAllocator {
 public:
  using CUDAAllocator = c10::cuda::CUDACachingAllocator::CUDAAllocator;

  // inner defaults to the allocator that the backends' getMemAllocator()
  // returns, which must be the same for all of them. Each backend must accept
  // the allocator in attachWindowAllocator.
  static std::shared_ptr<WindowAllocator> create(
      std::vector<c10::intrusive_ptr<Backend>> backends,
      c10::DeviceIndex device,
      std::shared_ptr<CUDAAllocator> inner,
      bool symmetric);

  bool symmetric() const {
    return symmetric_;
  }
  c10::DeviceIndex device() const {
    return device_;
  }
  std::vector<size_t> liveSegmentSizes() const;
  // Used by allocator hooks to exclude segments registered by this allocator.
  static bool ownsSegment(void* ptr, c10::DeviceIndex device);
  // Registers live segments when a backend creates its communicator.
  void attach(const std::function<void(void*, size_t, bool)>& registerSegment);

 private:
  WindowAllocator(
      std::vector<c10::intrusive_ptr<Backend>> backends,
      c10::DeviceIndex device,
      std::shared_ptr<CUDAAllocator> inner,
      bool symmetric);

  void* allocSegment(size_t size, cudaStream_t stream);
  void freeSegment(void* ptr);
  struct Segment {
    void* ptr;
    size_t size;
  };

  // Retain registration endpoints through segment cleanup, including wrappers.
  // Sorted by group name, so every rank makes the window calls in one order.
  const std::vector<c10::intrusive_ptr<Backend>> backends_;
  const c10::DeviceIndex device_;
  const std::shared_ptr<CUDAAllocator> inner_;
  const bool symmetric_;
  // Held across the window calls, which are collective.
  mutable std::mutex mutex_;
  // In allocation order, which is the same on every rank.
  std::vector<Segment> segments_;
};

} // namespace c10d
