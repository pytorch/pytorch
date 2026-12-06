#pragma once

#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_nccl/NCCLGroupComm.hpp>

namespace c10d::symmetric_memory {

class NVSHMEMPeerAllocInfo;

// The NVSHMEM backend's handle, built on an NCCL window over the allocation
// that is registered on the group's comm.
class NVSHMEMSymmetricMemory : public SymmetricMemory {
 public:
  NVSHMEMSymmetricMemory(
      c10::intrusive_ptr<NVSHMEMPeerAllocInfo> pai,
      std::string group_name,
      size_t offset);
  ~NVSHMEMSymmetricMemory() override = default;

  std::vector<void*> get_buffer_ptrs() override;
  std::vector<void*> get_signal_pad_ptrs() override;
  void** get_buffer_ptrs_dev() override;
  void** get_signal_pad_ptrs_dev() override;
  size_t get_buffer_size() override;
  bool has_multicast_support() override;
  void* get_multicast_ptr() override;
  size_t get_offset() override;
  void barrier(int channel, size_t timeout_ms) override;
  void put_signal(int dst_rank, int channel, size_t timeout_ms) override;
  void wait_signal(int src_rank, int channel, size_t timeout_ms) override;
  int get_rank() override;
  std::string get_group_name() override;
  int get_world_size() override;
  c10::Device get_device() override;
  const std::vector<int>& get_rank_to_global_rank() override;
  int* get_rank_to_global_rank_dev() override;
  bool world_within_direct_access() override;

  ncclWindow_t get_window();
  // Byte offset of this handle's data within the window. The window starts at
  // the signal pad, so this is the buffer offset plus get_offset().
  size_t get_window_offset();
  nvshmem_extension::NCCLGroupComm& get_group_comm();

 private:
  friend class NVSHMEMSymmetricMemoryAllocator;
  c10::intrusive_ptr<NVSHMEMPeerAllocInfo> pai_;
  std::string group_name_;
  size_t offset_; // in bytes, from the start of the data buffer
};

} // namespace c10d::symmetric_memory
