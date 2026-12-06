#include <torch/csrc/distributed/c10d/cuda/WindowAllocator.hpp>

#include <algorithm>

#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/distributed/c10d/Backend.hpp>

namespace c10d {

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
  std::vector<c10::weak_intrusive_ptr<Backend>> weakBackends(
      backends.begin(), backends.end());
  // The constructor is private, so make_shared cannot call it.
  std::shared_ptr<WindowAllocator> allocator(new WindowAllocator(
      std::move(weakBackends), device, std::move(inner), symmetric));
  for (const auto& backend : backends) {
    backend->attachWindowAllocator(allocator);
  }
  return allocator;
}

WindowAllocator::WindowAllocator(
    std::vector<c10::weak_intrusive_ptr<Backend>> backends,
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

std::vector<c10::intrusive_ptr<Backend>> WindowAllocator::backends() const {
  std::vector<c10::intrusive_ptr<Backend>> out;
  for (const auto& weak : backends_) {
    if (auto backend = weak.lock()) {
      out.push_back(std::move(backend));
    }
  }
  return out;
}

void* WindowAllocator::allocSegment(size_t size, cudaStream_t stream) {
  c10::cuda::CUDAGuard guard(device_);
  void* ptr = inner_->raw_alloc_with_stream(size, stream);
  std::lock_guard<std::mutex> lock(mutex_);
  if (symmetric_) {
    const auto live = backends();
    size_t registered = 0;
    try {
      for (const auto& backend : live) {
        backend->registerWindow(ptr, size);
        ++registered;
      }
    } catch (...) {
      for (size_t i = 0; i < registered; ++i) {
        live[i]->deregisterWindow(ptr);
      }
      inner_->raw_delete(ptr);
      throw;
    }
  }
  segments_.push_back({ptr, size});
  return ptr;
}

void WindowAllocator::freeSegment(void* ptr) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = std::ranges::find(segments_, ptr, &Segment::ptr);
    TORCH_INTERNAL_ASSERT(it != segments_.end(), "freeing an unknown segment");
    segments_.erase(it);
    if (symmetric_) {
      for (const auto& backend : backends()) {
        backend->deregisterWindow(ptr);
      }
    }
  }
  inner_->raw_delete(ptr);
}

std::vector<size_t> WindowAllocator::liveSegmentSizes() const {
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<size_t> sizes;
  sizes.reserve(segments_.size());
  for (const auto& segment : segments_) {
    sizes.push_back(segment.size);
  }
  return sizes;
}

void WindowAllocator::attach(
    const std::function<void(void*, size_t)>& registerWindow) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!symmetric_) {
    return;
  }
  for (const auto& segment : segments_) {
    registerWindow(segment.ptr, segment.size);
  }
}

} // namespace c10d
