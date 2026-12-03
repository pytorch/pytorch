#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_nccl/ShmemDeviceState.hpp>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cstddef>
#include <map>
#include <memory>

namespace c10d::nvshmem_extension {

namespace {

constexpr size_t kMaxEntries = 4096;

static_assert(
    offsetof(ShmemDeviceState, entries) == 16 &&
        offsetof(ShmemDeviceState, devcomm) == 24,
    "_nvshmem_nccl_triton.py and _nvshmem_nccl_triton.ll hardcode this layout");

void upload(void* dst, const void* src, size_t size) {
  AT_CUDA_CHECK(cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice));
}

} // namespace

ShmemDeviceContext& ShmemDeviceContext::get(int device_idx) {
  static std::mutex mutex;
  static std::map<int, std::unique_ptr<ShmemDeviceContext>> contexts;
  std::lock_guard<std::mutex> lock(mutex);
  auto& ctx = contexts[device_idx];
  if (!ctx) {
    ctx.reset(new ShmemDeviceContext(device_idx));
  }
  return *ctx;
}

ShmemDeviceContext::ShmemDeviceContext(int device_idx)
    : device_idx_(device_idx) {
  c10::cuda::CUDAGuard guard(device_idx_);
  state_dev_ = static_cast<ShmemDeviceState*>(
      c10::cuda::CUDACachingAllocator::raw_alloc(sizeof(ShmemDeviceState)));
  entries_dev_ =
      static_cast<ShmemDeviceEntry*>(c10::cuda::CUDACachingAllocator::raw_alloc(
          sizeof(ShmemDeviceEntry) * kMaxEntries));
  ShmemDeviceState state{};
  state.rank = -1;
  state.num_barriers = kMaxBarrierSlots;
  state.entries = entries_dev_;
  upload(state_dev_, &state, sizeof(state));
}

void ShmemDeviceContext::set_world_comm(const NCCLGroupComm& comm) {
  std::lock_guard<std::mutex> lock(mutex_);
  c10::cuda::CUDAGuard guard(device_idx_);
  const int32_t rank_and_size[] = {comm.rank, comm.world_size};
  upload(&state_dev_->rank, rank_and_size, sizeof(rank_and_size));
  upload(&state_dev_->devcomm, &comm.devcomm, sizeof(comm.devcomm));
}

int ShmemDeviceContext::add(
    const void* base,
    size_t size,
    void* const* peer_bases_dev) {
  TORCH_INTERNAL_ASSERT(size > 0);
  std::lock_guard<std::mutex> lock(mutex_);
  c10::cuda::CUDAGuard guard(device_idx_);
  auto slot = static_cast<size_t>(
      std::find_if(
          entries_.begin(),
          entries_.end(),
          [](const ShmemDeviceEntry& e) { return e.size == 0; }) -
      entries_.begin());
  const bool append = slot == entries_.size();
  if (append) {
    TORCH_CHECK(
        entries_.size() < kMaxEntries,
        "The NVSHMEM backend supports at most ",
        kMaxEntries,
        " symmetric allocations rendezvoused on all ranks at once");
    entries_.emplace_back();
  }
  entries_[slot] = {
      reinterpret_cast<uint64_t>(base),
      size,
      reinterpret_cast<uint64_t>(peer_bases_dev)};
  // Write the entry before publishing it through num_entries.
  upload(entries_dev_ + slot, &entries_[slot], sizeof(ShmemDeviceEntry));
  if (append) {
    const auto num_entries = static_cast<int32_t>(entries_.size());
    upload(&state_dev_->num_entries, &num_entries, sizeof(num_entries));
  }
  return static_cast<int>(slot);
}

void ShmemDeviceContext::remove(int slot) {
  std::lock_guard<std::mutex> lock(mutex_);
  c10::cuda::CUDAGuard guard(device_idx_);
  entries_.at(slot) = {};
  upload(entries_dev_ + slot, &entries_[slot], sizeof(ShmemDeviceEntry));
}

} // namespace c10d::nvshmem_extension
