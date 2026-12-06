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
// allocator. With symmetric, each segment gets a symmetric window on each
// backend when it is allocated. That is collective, so every rank must allocate
// from the pool the same sizes in the same order. The caching allocator calls
// alloc and free without its mutex, so other allocations do not wait for peers.
// Freeing a segment removes its windows, which is local to the rank.
class TORCH_API WindowAllocator final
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
  // Sizes of the live segments, in the order attach visits them.
  std::vector<size_t> liveSegmentSizes() const;
  // With symmetric, calls registerWindow on each live segment under the
  // allocator's lock. A backend calls it to give the segments windows when it
  // creates a communicator, which is collective.
  void attach(const std::function<void(void*, size_t)>& registerWindow);

 private:
  WindowAllocator(
      std::vector<c10::weak_intrusive_ptr<Backend>> backends,
      c10::DeviceIndex device,
      std::shared_ptr<CUDAAllocator> inner,
      bool symmetric);

  void* allocSegment(size_t size, cudaStream_t stream);
  void freeSegment(void* ptr);
  // The backends that still exist.
  std::vector<c10::intrusive_ptr<Backend>> backends() const;

  struct Segment {
    void* ptr;
    size_t size;
  };

  // Sorted by group name, so every rank makes the window calls in one order.
  const std::vector<c10::weak_intrusive_ptr<Backend>> backends_;
  const c10::DeviceIndex device_;
  const std::shared_ptr<CUDAAllocator> inner_;
  const bool symmetric_;
  // Held across the window calls, which are collective.
  mutable std::mutex mutex_;
  // In allocation order, which is the same on every rank.
  std::vector<Segment> segments_;
};

} // namespace c10d
