#pragma once

#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_nccl/NCCLGroupComm.hpp>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace c10d::nvshmem_extension {

// [base, base + size) on this rank is [peer_bases[pe], peer_bases[pe] + size)
// on world rank pe. peer_bases[pe] is null for peers outside the NVLink domain.
struct ShmemDeviceEntry {
  uint64_t base;
  uint64_t size;
  uint64_t peer_bases;
};

// What NVSHMEM-style Triton kernels read to resolve symmetric addresses and
// synchronize across ranks. _nvshmem_nccl_triton.py and _nvshmem_nccl_triton.ll
// mirror this layout.
struct ShmemDeviceState {
  int32_t rank;
  int32_t world_size;
  int32_t num_entries; // slots in use are below this index
  int32_t num_barriers;
  ShmemDeviceEntry* entries;
  ncclDevComm devcomm; // of the comm spanning all ranks
};

// One device's ShmemDeviceState, with the symmetric allocations registered on
// the comm that spans all ranks.
class ShmemDeviceContext {
 public:
  static ShmemDeviceContext& get(int device_idx);

  ShmemDeviceContext(const ShmemDeviceContext&) = delete;
  ShmemDeviceContext& operator=(const ShmemDeviceContext&) = delete;

  uintptr_t device_state() const {
    return reinterpret_cast<uintptr_t>(state_dev_);
  }

  void set_world_comm(const NCCLGroupComm& comm);

  // Returns the slot to pass to remove().
  int add(const void* base, size_t size, void* const* peer_bases_dev);
  void remove(int slot);

 private:
  explicit ShmemDeviceContext(int device_idx);

  int device_idx_;
  std::mutex mutex_;
  ShmemDeviceState* state_dev_;
  ShmemDeviceEntry* entries_dev_;
  // Host copy of the entries; size 0 marks a free slot.
  std::vector<ShmemDeviceEntry> entries_;
};

} // namespace c10d::nvshmem_extension
