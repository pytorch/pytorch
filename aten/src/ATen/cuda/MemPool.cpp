#include <ATen/core/CachingHostAllocator.h>
#include <ATen/cuda/MemPool.h>

namespace at::cuda {

// uid_ is incremented when a user creates a MemPool,
// for example: using graph_pool_handle() or c10::cuda::MemPool().
//
// uuid_ is incremented when CUDAGraph creates a MemPool
// as a result of a user not providing a pool.
//
// MempoolId_t of {0, 0} is used to denote when no MemPool has been
// passed to a function, either by user or CUDAGraphs. For example,
// default value of MempoolId_t for capture_begin function is {0, 0}.
// That's why uid_ and uuid_ start at 1.
std::atomic<CaptureId_t> MemPool::uid_{1};
std::atomic<CaptureId_t> MemPool::uuid_{1};

MemPool::MemPool(
    std::shared_ptr<CUDACachingAllocator::CUDAAllocator> allocator,
    bool is_user_created,
    bool use_on_oom,
    bool no_split)
    : is_user_created_(is_user_created), allocator_(allocator) {
  if (is_user_created_) {
    id_ = {0, uid_++};
  } else {
    id_ = {uuid_++, 0};
  }
  device_ = c10::cuda::current_device();
  CUDACachingAllocator::createOrIncrefPool(
      device_, id_, std::move(allocator));
  if (use_on_oom) {
    CUDACachingAllocator::setUseOnOOM(device_, id_, true);
  }
  if (no_split) {
    CUDACachingAllocator::setNoSplit(device_, id_);
  }
}

MemPool::~MemPool() {
  // TORCH_INTERNAL_ASSERT(use_count() == 1);
  // We used to assert that TORCH_INTERNAL_ASSERT(use_count() == 1);
  // However, this assertion is not true if a memory pool is shared
  // with a cuda graph. That CUDAGraph will increase the use count
  // until it is reset.
  CUDACachingAllocator::setUseOnOOM(device_, id_, false);
  CUDACachingAllocator::releasePool(device_, id_);
  c10::cuda::CUDACachingAllocator::emptyCache(id_);
}

MempoolId_t MemPool::id() {
  return id_;
}

int MemPool::use_count() {
  return CUDACachingAllocator::getPoolUseCount(device_, id_);
}

c10::DeviceIndex MemPool::device() {
  return device_;
}

std::optional<c10::DeviceIndex> MemPool::allocator_device() {
  if (allocator_) {
    return device_;
  }
  return std::nullopt;
}

std::shared_ptr<CUDACachingAllocator::CUDAAllocator> MemPool::allocator()
    const {
  return allocator_;
}

MempoolId_t MemPool::graph_pool_handle(bool is_user_created) {
  if (is_user_created) {
    return {0, uid_++};
  }
  return {uuid_++, 0};
}

HostMemPool::HostMemPool(std::shared_ptr<HostMemPoolAllocator> allocator)
    : id_(MemPool::graph_pool_handle(true)) {
  at::getHostAllocator(at::kCUDA)->create_pool(id_, std::move(allocator));
}

HostMemPool::~HostMemPool() {
  // release_pool frees the cached blocks, which can fail.
  try {
    at::getHostAllocator(at::kCUDA)->release_pool(id_);
  } catch (const std::exception& e) {
    TORCH_WARN("Failed to free the cached blocks of a HostMemPool: ", e.what());
  }
}

MempoolId_t HostMemPool::id() const {
  return id_;
}

int HostMemPool::use_count() const {
  return at::getHostAllocator(at::kCUDA)->get_pool_use_count(id_);
}

} // namespace at::cuda
