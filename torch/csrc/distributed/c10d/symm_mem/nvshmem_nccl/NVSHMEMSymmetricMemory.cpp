#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_nccl/NCCLGroupComm.hpp>

#include <torch/csrc/distributed/c10d/symm_mem/CUDASymmetricMemoryUtils.hpp>

#include <ATen/ceil_div.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Logging.h>
#include <c10/util/flat_hash_map.h>

#include <utility>

namespace c10d::symmetric_memory {

using nvshmem_extension::NCCLGroupComm;

// One allocation's NCCL window on one comm, with the peer pointers resolved
// from it. Shared by every group whose membership maps to that comm.
class NVSHMEMPeerAllocInfo : public c10::intrusive_ptr_target {
 public:
  NVSHMEMPeerAllocInfo(
      void* alloc_base,
      size_t buffer_size,
      size_t buffer_offset,
      int device_idx,
      NCCLGroupComm& group_comm)
      : buffer_size_(buffer_size),
        buffer_offset_(buffer_offset),
        device_idx_(device_idx),
        group_comm_(group_comm) {
    c10::cuda::CUDAGuard guard(device_idx_);
    // One window over [signal pad | data buffer], so only the ncclMemAlloc
    // base needs NCCL's window alignment.
    const size_t total_size = buffer_offset_ + at::round_up(buffer_size_, 16UL);
    NVSHMEM_NCCL_CHECK(
        ncclCommWindowRegister(
            group_comm_.comm,
            alloc_base,
            total_size,
            &window_,
            NCCL_WIN_COLL_SYMMETRIC),
        "ncclCommWindowRegister failed");

    const int world_size = group_comm_.world_size;
    signal_pads_.resize(world_size);
    buffers_.resize(world_size);
    world_within_cuda_p2p_ = true;
    for (int r = 0; r < world_size; ++r) {
      // NCCL's pointer for this rank is an alias mapping; like nvshmem_ptr,
      // hand out the local address instead. Null for peers outside the LSA
      // (NVLink) domain.
      if (r == group_comm_.rank) {
        signal_pads_[r] = alloc_base;
      } else {
        NVSHMEM_NCCL_CHECK(
            ncclGetPeerDevicePointer(window_, 0, r, &signal_pads_[r]),
            "ncclGetPeerDevicePointer failed");
      }
      if (signal_pads_[r] == nullptr) {
        world_within_cuda_p2p_ = false;
        buffers_[r] = nullptr;
      } else {
        buffers_[r] = static_cast<char*>(signal_pads_[r]) + buffer_offset_;
      }
    }

    const size_t arr_size = sizeof(void*) * world_size;
    buffers_dev_ = reinterpret_cast<void**>(
        c10::cuda::CUDACachingAllocator::raw_alloc(arr_size));
    signal_pads_dev_ = reinterpret_cast<void**>(
        c10::cuda::CUDACachingAllocator::raw_alloc(arr_size));
    AT_CUDA_CHECK(cudaMemcpy(
        buffers_dev_, buffers_.data(), arr_size, cudaMemcpyHostToDevice));
    AT_CUDA_CHECK(cudaMemcpy(
        signal_pads_dev_,
        signal_pads_.data(),
        arr_size,
        cudaMemcpyHostToDevice));

    // Not checked: a fabric manager in a bad NVLink SHARP state should cost
    // multicast, not the allocation.
    void* mc_addr = nullptr;
    if (device_has_multicast_support(device_idx_) &&
        ncclGetLsaMultimemDevicePointer(window_, buffer_offset_, &mc_addr) ==
            ncclSuccess) {
      mc_addr_ = mc_addr;
    }
  }

  NVSHMEMPeerAllocInfo(const NVSHMEMPeerAllocInfo&) = delete;
  NVSHMEMPeerAllocInfo& operator=(const NVSHMEMPeerAllocInfo&) = delete;

  ~NVSHMEMPeerAllocInfo() override {
    if (should_skip_cuda_cleanup(device_idx_)) {
      return;
    }
    c10::cuda::CUDAGuard guard(device_idx_);
    auto res = ncclCommWindowDeregister(group_comm_.comm, window_);
    if (res != ncclSuccess) {
      LOG(WARNING) << "ncclCommWindowDeregister failed: "
                   << ncclGetErrorString(res);
    }
    c10::cuda::CUDACachingAllocator::raw_delete(buffers_dev_);
    c10::cuda::CUDACachingAllocator::raw_delete(signal_pads_dev_);
  }

 private:
  size_t buffer_size_;
  size_t buffer_offset_;
  int device_idx_;
  NCCLGroupComm& group_comm_;
  ncclWindow_t window_{nullptr};
  std::vector<void*> buffers_;
  std::vector<void*> signal_pads_;
  void** buffers_dev_{nullptr};
  void** signal_pads_dev_{nullptr};
  bool world_within_cuda_p2p_{false};
  void* mc_addr_{nullptr}; // data buffer base in the multicast mapping

  friend class NVSHMEMSymmetricMemory;
};

struct NVSHMEMAllocation {
  // Layout (signal pad first):
  //   [0, buffer_offset)                            - signal pad
  //   [buffer_offset, buffer_offset + buffer_size)  - user data buffer
  // alloc_base is the ncclMemAlloc base; alloc() hands back
  // `alloc_base + buffer_offset` (the data buffer).
  void* alloc_base;
  size_t buffer_size;
  size_t buffer_offset;
  int device_idx;
  // Window and peer info per comm. Groups with the same membership share a
  // comm, so they share one window over this allocation.
  ska::flat_hash_map<ncclComm_t, c10::intrusive_ptr<NVSHMEMPeerAllocInfo>>
      peer_alloc_infos;

  NVSHMEMAllocation(
      void* alloc_base,
      size_t buffer_size,
      size_t buffer_offset,
      int device_idx)
      : alloc_base(alloc_base),
        buffer_size(buffer_size),
        buffer_offset(buffer_offset),
        device_idx(device_idx) {}

  bool contains(const void* ptr) const {
    auto ptr_int = reinterpret_cast<uintptr_t>(ptr);
    auto buffer_ptr = reinterpret_cast<uintptr_t>(alloc_base) + buffer_offset;
    return ptr_int >= buffer_ptr && ptr_int < buffer_ptr + buffer_size;
  }

  NVSHMEMAllocation(const NVSHMEMAllocation&) = delete;
  NVSHMEMAllocation& operator=(const NVSHMEMAllocation&) = delete;

  ~NVSHMEMAllocation() {
    // Deregister the windows before freeing the memory under them.
    peer_alloc_infos.clear();
    if (should_skip_cuda_cleanup(device_idx)) {
      return;
    }
    c10::cuda::CUDAGuard guard(device_idx);
    auto res = ncclMemFree(alloc_base);
    if (res != ncclSuccess) {
      LOG(WARNING) << "ncclMemFree failed: " << ncclGetErrorString(res);
    }
  }
};

} // namespace c10d::symmetric_memory
