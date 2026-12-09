#include <torch/csrc/distributed/c10d/cuda/WindowAllocator.hpp>

#include <algorithm>
#include <cstdint>
#include <map>

#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Logging.h>
#include <torch/csrc/distributed/c10d/Backend.hpp>

namespace c10d {

namespace {
struct OwnedSegments {
  std::mutex mutex;
  // Retain backing allocators if a failed deregistration prevents safe free.
  std::map<
      std::pair<c10::DeviceIndex, uintptr_t>,
      std::shared_ptr<WindowAllocator::CUDAAllocator>>
      segments;
};

OwnedSegments& ownedSegments() {
  // Allocator trace trackers can run during process teardown.
  static auto* registry = new OwnedSegments();
  return *registry;
}
} // namespace

bool WindowAllocator::ownsSegment(void* ptr, c10::DeviceIndex device) {
  auto& registry = ownedSegments();
  std::lock_guard<std::mutex> lock(registry.mutex);
  return registry.segments.contains({device, reinterpret_cast<uintptr_t>(ptr)});
}

std::shared_ptr<WindowAllocator> WindowAllocator::create(
    std::vector<c10::intrusive_ptr<Backend>> backends,
    c10::DeviceIndex device,
    std::shared_ptr<CUDAAllocator> inner,
    bool symmetric) {
  TORCH_CHECK(!backends.empty(), "_new_mem_pool requires at least one group");
  for (const auto& backend : backends) {
    TORCH_CHECK(
        std::ranges::count(backends, backend) == 1,
        "_new_mem_pool got the group ",
        backend->getGroupUid(),
        " more than once");
  }
  if (!inner) {
    for (const auto& backend : backends) {
      auto memAllocator =
          std::dynamic_pointer_cast<CUDAAllocator>(backend->getMemAllocator());
      TORCH_CHECK(
          memAllocator,
          "Backend ",
          backend->getBackendName(),
          " has no CUDA memory allocator; pass allocator=");
      TORCH_CHECK(
          !inner || memAllocator == inner,
          "The groups' backends use different memory allocators; pass "
          "allocator=");
      inner = std::move(memAllocator);
    }
  }
  std::ranges::stable_sort(backends, {}, &Backend::getGroupUid);
  // The constructor is private, so make_shared cannot call it.
  std::shared_ptr<WindowAllocator> allocator(new WindowAllocator(
      std::move(backends), device, std::move(inner), symmetric));
  for (const auto& backend : allocator->backends_) {
    backend->attachWindowAllocator(allocator);
  }
  return allocator;
}

WindowAllocator::WindowAllocator(
    std::vector<c10::intrusive_ptr<Backend>> backends,
    c10::DeviceIndex device,
    std::shared_ptr<CUDAAllocator> inner,
    bool symmetric)
    : CUDAPluggableAllocator(
          [this](size_t size, int /*device*/, cudaStream_t stream) {
            return allocSegment(size, stream);
          },
          [this](void* ptr, size_t /*size*/, int /*device*/, cudaStream_t) {
            freeSegment(ptr);
          }),
      backends_(std::move(backends)),
      device_(device),
      inner_(std::move(inner)),
      symmetric_(symmetric) {}

void* WindowAllocator::allocSegment(size_t size, cudaStream_t stream) {
  c10::cuda::CUDAGuard guard(device_);
  void* ptr = inner_->raw_alloc_with_stream(size, stream);
  if (ptr == nullptr) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  size_t registered = 0;
  auto& registry = ownedSegments();
  const auto key = std::make_pair(device_, reinterpret_cast<uintptr_t>(ptr));
  try {
    {
      std::lock_guard<std::mutex> registryLock(registry.mutex);
      registry.segments.emplace(key, inner_);
    }
    for (const auto& backend : backends_) {
      ++registered;
      backend->registerSegment(ptr, size, symmetric_);
    }
    segments_.push_back({ptr, size});
  } catch (...) {
    bool deregistered = true;
    while (registered > 0) {
      try {
        backends_[--registered]->deregisterSegment(ptr);
      } catch (...) {
        LOG(ERROR) << "Failed to roll back registration of segment " << ptr
                   << "; retaining its backing storage";
        deregistered = false;
      }
    }
    if (deregistered) {
      {
        std::lock_guard<std::mutex> registryLock(registry.mutex);
        registry.segments.erase(key);
      }
      inner_->raw_delete(ptr);
    }
    throw;
  }
  return ptr;
}

void WindowAllocator::freeSegment(void* ptr) {
  try {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = std::ranges::find(segments_, ptr, &Segment::ptr);
    TORCH_INTERNAL_ASSERT(it != segments_.end(), "freeing an unknown segment");
    for (const auto& backend : backends_) {
      backend->deregisterSegment(ptr);
    }
    segments_.erase(it);
  } catch (const std::exception& e) {
    // MemPool destruction cannot propagate callback errors. Retain storage
    // while a backend may still refer to it, including Python allocator state.
    LOG(ERROR) << "Failed to deregister segment " << ptr << ": " << e.what()
               << "; retaining its backing storage";
    return;
  } catch (...) {
    LOG(ERROR) << "Failed to deregister segment " << ptr
               << "; retaining its backing storage";
    return;
  }
  // SEGMENT_FREE precedes this callback. Clear ownership before address reuse.
  {
    auto& registry = ownedSegments();
    std::lock_guard<std::mutex> lock(registry.mutex);
    registry.segments.erase({device_, reinterpret_cast<uintptr_t>(ptr)});
  }
  inner_->raw_delete(ptr);
}

std::vector<size_t> WindowAllocator::liveSegmentSizes() const {
  std::unique_lock lock(mutex_, std::try_to_lock);
  TORCH_CHECK(
      lock.owns_lock(),
      "Cannot reconfigure while a MemPool allocation or cleanup is in progress");
  std::vector<size_t> sizes;
  sizes.reserve(segments_.size());
  for (const auto& segment : segments_) {
    sizes.push_back(segment.size);
  }
  return sizes;
}

void WindowAllocator::attach(
    const std::function<void(void*, size_t, bool)>& registerSegment) {
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& segment : segments_) {
    registerSegment(segment.ptr, segment.size, symmetric_);
  }
}

} // namespace c10d
