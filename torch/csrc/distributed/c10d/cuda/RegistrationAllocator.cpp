#include <torch/csrc/distributed/c10d/cuda/RegistrationAllocator.hpp>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <map>
#include <mutex>

#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Logging.h>
#include <torch/csrc/distributed/c10d/Backend.hpp>

namespace c10d {

namespace {
using SegmentKey = std::pair<c10::DeviceIndex, uintptr_t>;

struct OwnedSegments {
  std::mutex mutex;
  // Retain backing allocators if a failed deregistration prevents safe free.
  std::map<SegmentKey, std::shared_ptr<RegistrationAllocator::CUDAAllocator>>
      segments;
};

OwnedSegments& ownedSegments() {
  // Allocator trace trackers can run during process teardown.
  static auto* registry = new OwnedSegments();
  return *registry;
}

std::string what(const std::exception_ptr& error) {
  try {
    std::rethrow_exception(error);
  } catch (const std::exception& e) {
    return e.what();
  } catch (...) {
    return "unknown exception";
  }
}
} // namespace

bool RegistrationAllocator::ownsSegment(void* ptr, c10::DeviceIndex device) {
  auto& registry = ownedSegments();
  std::lock_guard<std::mutex> lock(registry.mutex);
  return registry.segments.contains({device, reinterpret_cast<uintptr_t>(ptr)});
}

std::shared_ptr<RegistrationAllocator> RegistrationAllocator::create(
    std::vector<c10::intrusive_ptr<Backend>> backends,
    c10::DeviceIndex device,
    std::shared_ptr<CUDAAllocator> inner,
    bool symmetric) {
  TORCH_CHECK_VALUE(
      !backends.empty(), "_new_mem_pool requires at least one group");
  for (const auto& backend : backends) {
    TORCH_CHECK_VALUE(
        std::ranges::count(backends, backend) == 1,
        "_new_mem_pool got the group ",
        backend->getGroupUid(),
        " more than once");
    backend->checkSegmentRegistration(
        c10::Device(c10::DeviceType::CUDA, device), symmetric);
  }
  if (!inner) {
    for (const auto& backend : backends) {
      std::shared_ptr<c10::Allocator> allocator;
      try {
        allocator = backend->getMemAllocator();
      } catch (c10::Error& e) {
        TORCH_RETHROW(e, "Pass allocator= to choose the memory allocator");
      }
      auto memAllocator = std::dynamic_pointer_cast<CUDAAllocator>(allocator);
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
  return std::shared_ptr<RegistrationAllocator>(new RegistrationAllocator(
      std::move(backends), device, std::move(inner), symmetric));
}

RegistrationAllocator::RegistrationAllocator(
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

bool RegistrationAllocator::registersWith(const Backend& backend) const {
  const auto& uid = backend.getGroupUid();
  return std::ranges::any_of(backends_, [&](const auto& candidate) {
    return candidate.get() == &backend ||
        (!uid.empty() && candidate->getGroupUid() == uid);
  });
}

void* RegistrationAllocator::allocSegment(size_t size, cudaStream_t stream) {
  c10::cuda::CUDAGuard guard(device_);
  void* ptr = inner_->raw_alloc_with_stream(size, stream);
  if (ptr == nullptr) {
    return nullptr;
  }
  auto& registry = ownedSegments();
  const SegmentKey key{device_, reinterpret_cast<uintptr_t>(ptr)};
  {
    std::lock_guard<std::mutex> registryLock(registry.mutex);
    registry.segments.emplace(key, inner_);
  }
  size_t registered = 0;
  try {
    for (const auto& backend : backends_) {
      ++registered;
      backend->registerSegment(
          ptr, size, c10::Device(c10::DeviceType::CUDA, device_), symmetric_);
    }
  } catch (...) {
    bool deregistered = true;
    while (registered > 0) {
      try {
        backends_[--registered]->deregisterSegment(ptr);
      } catch (...) {
        LOG(ERROR) << "Failed to roll back registration of segment " << ptr
                   << ": " << what(std::current_exception())
                   << "; retaining its backing storage";
        deregistered = false;
      }
    }
    if (deregistered) {
      {
        std::lock_guard<std::mutex> registryLock(registry.mutex);
        registry.segments.erase(key);
      }
      try {
        inner_->raw_delete(ptr);
      } catch (...) {
        LOG(ERROR) << "Failed to free segment " << ptr
                   << " after its registration failed: "
                   << what(std::current_exception());
      }
    }
    throw;
  }
  return ptr;
}

void RegistrationAllocator::freeSegment(void* ptr) {
  c10::cuda::CUDAGuard guard(device_);
  bool deregistered = true;
  for (const auto& backend : backends_) {
    try {
      backend->deregisterSegment(ptr);
    } catch (...) {
      // MemPool destruction cannot propagate callback errors. Retain storage
      // while a backend may still refer to it, including Python allocator
      // state.
      LOG(ERROR) << "Failed to deregister segment " << ptr << ": "
                 << what(std::current_exception())
                 << "; retaining its backing storage";
      deregistered = false;
    }
  }
  if (!deregistered) {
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

} // namespace c10d
