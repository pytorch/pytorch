#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_nccl/NVSHMEMSymmetricMemory.hpp>

#include <torch/csrc/distributed/c10d/GroupRegistry.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/CUDASymmetricMemoryTypes.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/CUDASymmetricMemoryUtils.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/NVSHMEMSymmetricMemoryKernels.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_nccl/ShmemDeviceState.hpp>

#include <ATen/ceil_div.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Logging.h>
#include <c10/util/flat_hash_map.h>

#include <algorithm>
#include <mutex>
#include <utility>

namespace c10d::symmetric_memory {

using nvshmem_extension::NCCLGroupComm;
using nvshmem_extension::ShmemDeviceContext;

namespace {

StoreExchange storeExchange("NVSHMEMSymmetricMemory");

std::mutex rank_map_mutex;
std::unordered_map<std::string, std::vector<int>> rank_to_global_rank_map;
std::unordered_map<std::string, int*> rank_to_global_rank_dev_map;

// Returns the group's rank -> global rank map, exchanging it through the
// group's store on the first call for the group (collective over the group).
const std::vector<int>& exchange_rank_to_global_rank(
    const std::string& group_name) {
  std::lock_guard<std::mutex> lock(rank_map_mutex);
  auto it = rank_to_global_rank_map.find(group_name);
  if (it != rank_to_global_rank_map.end()) {
    return it->second;
  }
  auto group = resolve_process_group(group_name);
  auto global_rank = resolve_process_group("0")->getRank();
  auto ranks = storeExchange.all_gather(
      group->getStore(), group->getRank(), group->getSize(), global_rank);
  auto ranks_dev = reinterpret_cast<int*>(
      c10::cuda::CUDACachingAllocator::raw_alloc(sizeof(int) * ranks.size()));
  AT_CUDA_CHECK(cudaMemcpy(
      ranks_dev,
      ranks.data(),
      sizeof(int) * ranks.size(),
      cudaMemcpyHostToDevice));
  rank_to_global_rank_dev_map[group_name] = ranks_dev;
  return rank_to_global_rank_map.emplace(group_name, std::move(ranks))
      .first->second;
}

} // namespace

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
    // The signal pad starts the allocation, so the signal pad pointers are the
    // allocation's base on each peer.
    if (group_comm_.spans_world) {
      device_state_slot_ = ShmemDeviceContext::get(device_idx_)
                               .add(alloc_base, total_size, signal_pads_dev_);
    }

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
    if (device_state_slot_ >= 0) {
      ShmemDeviceContext::get(device_idx_).remove(device_state_slot_);
    }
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
  int device_state_slot_{-1};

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

NVSHMEMSymmetricMemory::NVSHMEMSymmetricMemory(
    c10::intrusive_ptr<NVSHMEMPeerAllocInfo> pai,
    std::string group_name,
    size_t offset)
    : pai_(std::move(pai)),
      group_name_(std::move(group_name)),
      offset_(offset) {}

std::vector<void*> NVSHMEMSymmetricMemory::get_buffer_ptrs() {
  return pai_->buffers_;
}

std::vector<void*> NVSHMEMSymmetricMemory::get_signal_pad_ptrs() {
  return pai_->signal_pads_;
}

void** NVSHMEMSymmetricMemory::get_buffer_ptrs_dev() {
  return pai_->buffers_dev_;
}

void** NVSHMEMSymmetricMemory::get_signal_pad_ptrs_dev() {
  return pai_->signal_pads_dev_;
}

size_t NVSHMEMSymmetricMemory::get_buffer_size() {
  return pai_->buffer_size_;
}

bool NVSHMEMSymmetricMemory::has_multicast_support() {
  return pai_->mc_addr_ != nullptr;
}

void* NVSHMEMSymmetricMemory::get_multicast_ptr() {
  if (!has_multicast_support()) {
    return nullptr;
  }
  return static_cast<char*>(pai_->mc_addr_) + offset_;
}

size_t NVSHMEMSymmetricMemory::get_offset() {
  return offset_;
}

void NVSHMEMSymmetricMemory::barrier(int channel, size_t timeout_ms) {
  TORCH_CHECK(
      pai_->world_within_cuda_p2p_,
      "NVSHMEMSymmetricMemory::barrier requires all peers to be reachable "
      "over direct load/store access (NVLink/P2P). NYI: signaling "
      "network-connected peers.");
  c10::cuda::CUDAGuard device_guard(pai_->device_idx_);
  launch_barrier_kernel(
      reinterpret_cast<uint32_t**>(pai_->signal_pads_dev_),
      channel,
      get_rank(),
      get_world_size(),
      timeout_ms);
}

void NVSHMEMSymmetricMemory::put_signal(
    int dst_rank,
    int channel,
    size_t timeout_ms) {
  check_rank(dst_rank, get_world_size());
  TORCH_CHECK(
      pai_->signal_pads_[dst_rank] != nullptr,
      "NVSHMEMSymmetricMemory::put_signal requires the destination rank to "
      "be reachable over direct load/store access (NVLink/P2P). NYI: "
      "signaling network-connected peers.");
  c10::cuda::CUDAGuard device_guard(pai_->device_idx_);
  launch_put_signal_kernel(
      reinterpret_cast<uint32_t**>(pai_->signal_pads_dev_),
      dst_rank,
      channel,
      get_rank(),
      get_world_size(),
      timeout_ms);
}

void NVSHMEMSymmetricMemory::wait_signal(
    int src_rank,
    int channel,
    size_t timeout_ms) {
  check_rank(src_rank, get_world_size());
  TORCH_CHECK(
      pai_->signal_pads_[src_rank] != nullptr,
      "NVSHMEMSymmetricMemory::wait_signal requires the source rank to be "
      "reachable over direct load/store access (NVLink/P2P). NYI: "
      "signaling network-connected peers.");
  c10::cuda::CUDAGuard device_guard(pai_->device_idx_);
  launch_wait_signal_kernel(
      reinterpret_cast<uint32_t**>(pai_->signal_pads_dev_),
      src_rank,
      channel,
      get_rank(),
      get_world_size(),
      timeout_ms);
}

int NVSHMEMSymmetricMemory::get_rank() {
  return pai_->group_comm_.rank;
}

std::string NVSHMEMSymmetricMemory::get_group_name() {
  return group_name_;
}

int NVSHMEMSymmetricMemory::get_world_size() {
  return pai_->group_comm_.world_size;
}

c10::Device NVSHMEMSymmetricMemory::get_device() {
  return c10::Device(c10::DeviceType::CUDA, pai_->device_idx_);
}

const std::vector<int>& NVSHMEMSymmetricMemory::get_rank_to_global_rank() {
  std::lock_guard<std::mutex> lock(rank_map_mutex);
  auto it = rank_to_global_rank_map.find(group_name_);
  TORCH_CHECK(
      it != rank_to_global_rank_map.end(),
      "Group name not found in rank_to_global_rank_map");
  return it->second;
}

int* NVSHMEMSymmetricMemory::get_rank_to_global_rank_dev() {
  std::lock_guard<std::mutex> lock(rank_map_mutex);
  auto it = rank_to_global_rank_dev_map.find(group_name_);
  TORCH_CHECK(
      it != rank_to_global_rank_dev_map.end(),
      "Group name not found in rank_to_global_rank_dev_map");
  return it->second;
}

bool NVSHMEMSymmetricMemory::world_within_direct_access() {
  return pai_->world_within_cuda_p2p_;
}

ncclWindow_t NVSHMEMSymmetricMemory::get_window() {
  return pai_->window_;
}

size_t NVSHMEMSymmetricMemory::get_window_offset() {
  return pai_->buffer_offset_ + offset_;
}

NCCLGroupComm& NVSHMEMSymmetricMemory::get_group_comm() {
  return pai_->group_comm_;
}

class NVSHMEMSymmetricMemoryAllocator : public SymmetricMemoryAllocator {
 public:
  // Allocates [signal pad | data buffer] with ncclMemAlloc and returns the
  // data buffer pointer. Not collective: windows are registered at rendezvous.
  void* alloc(
      size_t size,
      int device_idx,
      const std::optional<std::string>& group_name) override {
    TORCH_CHECK(
        group_name == std::nullopt,
        "NVSHMEMSymmetricMemoryAllocator::alloc "
        "must not be called with a group_name");
    c10::cuda::CUDAGuard guard(device_idx);
    device_idx = static_cast<int>(guard.current_device().index());
    const size_t buffer_offset =
        at::round_up(get_signal_pad_size(), signal_pad_alignment);
    const size_t total_size = buffer_offset + at::round_up(size, 16UL);
    void* alloc_base = nullptr;
    NVSHMEM_NCCL_CHECK(
        ncclMemAlloc(&alloc_base, total_size), "ncclMemAlloc failed");
    // ncclMemAlloc does not zero memory. Peers reach the pad only through a
    // window, i.e. after the rendezvous that follows this call.
    auto stream = at::cuda::getCurrentCUDAStream(
        static_cast<c10::DeviceIndex>(device_idx));
    AT_CUDA_CHECK(cudaMemsetAsync(alloc_base, 0, buffer_offset, stream));
    AT_CUDA_CHECK(cudaStreamSynchronize(stream));
    void* buffer_ptr = static_cast<char*>(alloc_base) + buffer_offset;
    std::lock_guard<std::mutex> lock(mutex_);
    allocations_.try_emplace(
        buffer_ptr,
        std::make_unique<NVSHMEMAllocation>(
            alloc_base, size, buffer_offset, device_idx));
    return buffer_ptr;
  }

  void free(void* ptr) override {
    std::lock_guard<std::mutex> lock(mutex_);
    auto alloc_it = allocations_.find(ptr);
    if (alloc_it == allocations_.end()) {
      return;
    }
    // Drop cached handles into this allocation: a later allocation may reuse
    // the address range.
    for (auto it = symm_mems_.begin(); it != symm_mems_.end();) {
      if (alloc_it->second->contains(it->first.first)) {
        it = symm_mems_.erase(it);
      } else {
        ++it;
      }
    }
    allocations_.erase(alloc_it);
  }

  size_t get_alloc_size(void* ptr) override {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = allocations_.find(ptr);
    TORCH_CHECK(
        it != allocations_.end(),
        ptr,
        " is not allocated with NVSHMEMSymmetricMemoryAllocator");
    return it->second->buffer_size;
  }

  c10::intrusive_ptr<SymmetricMemory> rendezvous(
      void* ptr,
      const std::optional<std::string>& group_name) override {
    TORCH_CHECK(group_name.has_value());
    std::lock_guard<std::mutex> lock(mutex_);
    SymmMemKey key{ptr, *group_name};
    if (auto it = symm_mems_.find(key); it != symm_mems_.end()) {
      return it->second;
    }
    // With a MemPool, ptr may point inside an allocation.
    auto alloc_it = find_allocation_covering(ptr);
    TORCH_CHECK(
        alloc_it != allocations_.end(),
        "Pointer not within any SymmetricMemory allocation, "
        "is the tensor allocated from SymmetricMemory?");
    auto& allocation = *alloc_it->second;
    void* buffer_ptr = alloc_it->first;

    key.first = buffer_ptr;
    c10::intrusive_ptr<NVSHMEMSymmetricMemory> symm_mem;
    if (auto it = symm_mems_.find(key); it != symm_mems_.end()) {
      symm_mem = it->second;
    } else {
      const auto& global_ranks = exchange_rank_to_global_rank(*group_name);
      auto& group_comm = nvshmem_extension::get_group_comm(
          *group_name, global_ranks, allocation.device_idx);
      auto& pai = allocation.peer_alloc_infos[group_comm.comm];
      if (!pai) {
        pai = c10::make_intrusive<NVSHMEMPeerAllocInfo>(
            allocation.alloc_base,
            allocation.buffer_size,
            allocation.buffer_offset,
            allocation.device_idx,
            group_comm);
      }
      symm_mem =
          c10::make_intrusive<NVSHMEMSymmetricMemory>(pai, *group_name, 0);
    }
    symm_mems_[std::move(key)] = symm_mem;

    if (ptr == buffer_ptr) {
      return symm_mem;
    }
    return c10::make_intrusive<NVSHMEMSymmetricMemory>(
        symm_mem->pai_,
        *group_name,
        reinterpret_cast<uintptr_t>(ptr) -
            reinterpret_cast<uintptr_t>(buffer_ptr));
  }

  bool has_multicast_support(int device_idx) override {
    return device_has_multicast_support(device_idx);
  }

  bool has_allocation(void* ptr) override {
    std::lock_guard<std::mutex> lock(mutex_);
    return find_allocation_covering(ptr) != allocations_.end();
  }

  c10::DeviceType supported_device_type() override {
    return c10::DeviceType::CUDA;
  }

  std::string name() override {
    return "NVSHMEM";
  }

 private:
  std::mutex mutex_;
  std::unordered_map<void*, std::unique_ptr<NVSHMEMAllocation>> allocations_;
  ska::flat_hash_map<
      SymmMemKey,
      c10::intrusive_ptr<NVSHMEMSymmetricMemory>,
      SymmMemKeyHash>
      symm_mems_;

  // Caller must hold mutex_.
  decltype(allocations_)::iterator find_allocation_covering(void* ptr) {
    return std::find_if(
        allocations_.begin(), allocations_.end(), [&](const auto& pair) {
          return pair.second->contains(ptr);
        });
  }
};

struct RegisterNVSHMEMSymmetricMemoryAllocator {
  RegisterNVSHMEMSymmetricMemoryAllocator() {
    auto allocator = c10::make_intrusive<NVSHMEMSymmetricMemoryAllocator>();
    if (getSymmMemBackendCUDA() == "NVSHMEM") {
      register_allocator(c10::DeviceType::CUDA, allocator);
    } else {
      // In case `set_backend` is called dynamically.
      register_availability("NVSHMEM", allocator);
    }
  }
};

static RegisterNVSHMEMSymmetricMemoryAllocator register_allocator_;

} // namespace c10d::symmetric_memory
