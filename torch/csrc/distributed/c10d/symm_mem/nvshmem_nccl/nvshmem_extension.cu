#include <ATen/ceil_div.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_extension.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_nccl/NVSHMEMSymmetricMemory.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_nccl/nccl_shmem.cuh>
#include <torch/custom_class.h>

#include <algorithm>

namespace c10d::nvshmem_extension {

using c10d::symmetric_memory::NVSHMEMSymmetricMemory;
using c10d::symmetric_memory::SymmetricMemory;
using shmem::SymBuf;

#define THREADS_PER_BLOCK 512

namespace {

NVSHMEMSymmetricMemory& as_nvshmem(
    const c10::intrusive_ptr<SymmetricMemory>& hdl) {
  auto nvshmem_hdl = dynamic_cast<NVSHMEMSymmetricMemory*>(hdl.get());
  TORCH_CHECK(
      nvshmem_hdl != nullptr,
      "Expected a symmetric memory handle from the NVSHMEM backend");
  return *nvshmem_hdl;
}

// `t`'s data within its allocation's window. Rendezvous keys handles by the
// storage pointer, so add the tensor's own offset into its storage.
SymBuf sym_buf(const at::Tensor& t, NVSHMEMSymmetricMemory& hdl) {
  auto storage_offset = static_cast<const char*>(t.const_data_ptr()) -
      static_cast<const char*>(t.storage().data());
  return {hdl.get_window(), hdl.get_window_offset() + storage_offset};
}

int p2p_num_blocks(size_t bytes) {
  // 16 bytes per thread, 4 accesses each.
  constexpr size_t kBytesPerBlock = 16 * THREADS_PER_BLOCK * 4;
  return static_cast<int>(
      std::clamp<size_t>(at::ceil_div(bytes, kBytesPerBlock), 1, 16));
}

struct Chunk {
  size_t offset;
  size_t len;
};

// This block's 16-byte aligned share of [0, bytes).
__device__ __forceinline__ Chunk block_chunk(size_t bytes) {
  size_t chunk = at::round_up(at::ceil_div(bytes, (size_t)gridDim.x), 16UL);
  size_t offset = min(chunk * blockIdx.x, bytes);
  return {offset, min(chunk, bytes - offset)};
}

__global__ void put_kernel(
    ncclDevComm comm,
    SymBuf dst,
    SymBuf src,
    size_t bytes,
    int peer) {
  auto [offset, len] = block_chunk(bytes);
  shmem::putmem_nbi_block(comm, dst, offset, src, offset, len, peer);
  shmem::quiet_block(comm);
}

__global__ void get_kernel(
    ncclDevComm comm,
    SymBuf dst,
    SymBuf src,
    size_t bytes,
    int peer) {
  auto [offset, len] = block_chunk(bytes);
  shmem::getmem_nbi_block(comm, dst, offset, src, offset, len, peer);
  shmem::quiet_block(comm);
}

// One block, so the signal can follow the whole payload.
__global__ void put_with_signal_kernel(
    ncclDevComm comm,
    SymBuf dst,
    SymBuf src,
    size_t bytes,
    SymBuf sig,
    uint64_t signal,
    int peer) {
  shmem::putmem_nbi_block(comm, dst, 0, src, 0, bytes, peer);
  shmem::quiet_block(comm);
  if (threadIdx.x == 0) {
    shmem::p<uint64_t>(comm, sig, 0, signal, peer);
  }
  shmem::quiet_block(comm);
}

__global__ void wait_for_signal_kernel(uint64_t* sig, uint64_t signal) {
  while (*reinterpret_cast<volatile uint64_t*>(sig) != signal) {
  }
  cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
}

__global__ void copy_kernel(char* dst, const char* src, size_t bytes) {
  auto [offset, len] = block_chunk(bytes);
  shmem::copy_block(dst + offset, src + offset, len);
}

} // namespace

bool is_nvshmem_available() {
  int version = 0;
  return ncclGetVersion(&version) == ncclSuccess &&
      version >= NCCL_VERSION(2, 30, 3);
}

// libnvshmem's values, which the Triton device functions also take.
ShmemOps shmem_ops() {
  return {
      static_cast<ShmemSignalOp>(9),
      static_cast<ShmemSignalOp>(10),
      static_cast<ShmemCompareOp>(0),
      static_cast<ShmemCompareOp>(1),
      static_cast<ShmemCompareOp>(2),
      static_cast<ShmemCompareOp>(5),
      static_cast<ShmemCompareOp>(4),
      static_cast<ShmemCompareOp>(3)};
}

void nvshmemx_cumodule_init(uintptr_t module) {
  TORCH_CHECK(
      false,
      "Triton NVSHMEM kernels are not supported yet by the NCCL-based "
      "NVSHMEM backend");
}

// Comms are keyed by membership and outlive their groups, so there is nothing
// to release per group.
void release_nvshmem_team_pool(const std::string& group_name) {}

void nvshmem_put(at::Tensor& tensor, const int64_t peer) {
  TORCH_CHECK(
      tensor.is_contiguous(),
      "put op currently supports contiguous tensors only");
  // TODO: rendezvous should remember the group name
  auto hdl = c10d::symmetric_memory::rendezvous(tensor, "0");
  auto& nvshmem_hdl = as_nvshmem(hdl);
  TORCH_CHECK(
      peer >= 0 && peer < hdl->get_world_size(),
      "peer must be smaller than world size");
  auto buf = sym_buf(tensor, nvshmem_hdl);
  size_t bytes = tensor.numel() * tensor.element_size();
  if (bytes == 0) {
    return;
  }
  c10::cuda::CUDAGuard guard(tensor.device());
  put_kernel<<<
      p2p_num_blocks(bytes),
      THREADS_PER_BLOCK,
      0,
      at::cuda::getCurrentCUDAStream()>>>(
      nvshmem_hdl.get_group_comm().devcomm, buf, buf, bytes, peer);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nvshmem_get(at::Tensor& tensor, const int64_t peer) {
  TORCH_CHECK(
      tensor.is_contiguous(),
      "get op currently supports contiguous tensors only");
  // TODO: rendezvous should remember the group name
  auto hdl = c10d::symmetric_memory::rendezvous(tensor, "0");
  auto& nvshmem_hdl = as_nvshmem(hdl);
  TORCH_CHECK(
      peer >= 0 && peer < hdl->get_world_size(),
      "peer must be smaller than world size");
  auto buf = sym_buf(tensor, nvshmem_hdl);
  size_t bytes = tensor.numel() * tensor.element_size();
  if (bytes == 0) {
    return;
  }
  c10::cuda::CUDAGuard guard(tensor.device());
  get_kernel<<<
      p2p_num_blocks(bytes),
      THREADS_PER_BLOCK,
      0,
      at::cuda::getCurrentCUDAStream()>>>(
      nvshmem_hdl.get_group_comm().devcomm, buf, buf, bytes, peer);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nvshmem_get_out(
    at::Tensor& dst,
    const c10::intrusive_ptr<SymmetricMemory>& hdl,
    int64_t offset,
    int64_t size,
    int64_t peer) {
  TORCH_CHECK(dst.is_cuda(), "symm_mem.get: expected a CUDA tensor");
  TORCH_CHECK(
      dst.device() == hdl->get_device(),
      "symm_mem.get: dst must be on the same device as hdl");
  TORCH_CHECK(
      dst.is_contiguous(),
      "symm_mem.get: dst must be backed by contiguous memory");
  TORCH_CHECK(offset >= 0, "symm_mem.get: offset must be non-negative");
  TORCH_CHECK(size >= 0, "symm_mem.get: size must be non-negative");
  TORCH_CHECK(
      dst.numel() >= size,
      "symm_mem.get: dst must contain at least `size` elements");
  TORCH_CHECK(
      peer >= 0 && peer < hdl->get_world_size(), "symm_mem.get: invalid peer");
  auto element_size = static_cast<size_t>(dst.element_size());
  auto buffer_offset = hdl->get_offset();
  TORCH_CHECK(
      buffer_offset % element_size == 0,
      "symm_mem.get: handle offset is not element-aligned");
  auto buffer_size = hdl->get_buffer_size();
  TORCH_CHECK(
      buffer_offset <= buffer_size,
      "symm_mem.get: handle offset exceeds symmetric allocation");
  auto available_bytes = buffer_size - buffer_offset;
  TORCH_CHECK(
      static_cast<size_t>(offset) <= available_bytes / element_size &&
          static_cast<size_t>(size) <=
              (available_bytes - static_cast<size_t>(offset) * element_size) /
                  element_size,
      "symm_mem.get: requested range exceeds symmetric allocation");
  auto nbytes = static_cast<size_t>(size) * element_size;
  if (nbytes == 0) {
    return;
  }
  // dst need not be symmetric, and a GIN get can only land in a window.
  auto peer_buffer = hdl->get_buffer_ptrs()[peer];
  TORCH_CHECK(
      peer_buffer != nullptr,
      "symm_mem.get: NYI for peers outside the NVLink domain");
  auto src = static_cast<const char*>(peer_buffer) + buffer_offset +
      static_cast<size_t>(offset) * element_size;
  c10::cuda::CUDAGuard guard(dst.device());
  copy_kernel<<<
      p2p_num_blocks(nbytes),
      THREADS_PER_BLOCK,
      0,
      at::cuda::getCurrentCUDAStream()>>>(
      static_cast<char*>(dst.mutable_data_ptr()), src, nbytes);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nvshmem_wait_for_signal(at::Tensor& sigpad, int64_t signal, int64_t peer) {
  c10::cuda::CUDAGuard guard(sigpad.device());
  wait_for_signal_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
      static_cast<uint64_t*>(sigpad.mutable_data_ptr()), signal);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nvshmem_put_with_signal(
    at::Tensor& tensor,
    at::Tensor& sigpad,
    int64_t signal,
    int64_t peer) {
  TORCH_CHECK(
      tensor.is_contiguous(),
      "put op currently supports contiguous tensors only");
  auto hdl = c10d::symmetric_memory::rendezvous(tensor, "0");
  auto& nvshmem_hdl = as_nvshmem(hdl);
  TORCH_CHECK(
      peer >= 0 && peer < hdl->get_world_size(),
      "peer must be smaller than world size");
  auto buf = sym_buf(tensor, nvshmem_hdl);
  // The signal is often in this allocation's signal pad, which sits at the
  // front of its window and cannot be rendezvoused on its own.
  auto window_base =
      static_cast<const char*>(tensor.const_data_ptr()) - buf.offset;
  auto window_size = nvshmem_hdl.get_window_offset() -
      nvshmem_hdl.get_offset() + hdl->get_buffer_size();
  auto sig_offset =
      static_cast<const char*>(sigpad.const_data_ptr()) - window_base;
  SymBuf sig{};
  c10::intrusive_ptr<SymmetricMemory> sig_hdl;
  if (sig_offset >= 0 && static_cast<size_t>(sig_offset) < window_size) {
    sig = {buf.win, static_cast<size_t>(sig_offset)};
  } else {
    sig_hdl = c10d::symmetric_memory::rendezvous(sigpad, "0");
    sig = sym_buf(sigpad, as_nvshmem(sig_hdl));
  }
  c10::cuda::CUDAGuard guard(tensor.device());
  put_with_signal_kernel<<<
      1,
      THREADS_PER_BLOCK,
      0,
      at::cuda::getCurrentCUDAStream()>>>(
      nvshmem_hdl.get_group_comm().devcomm,
      buf,
      buf,
      tensor.numel() * tensor.element_size(),
      sig,
      static_cast<uint64_t>(signal),
      peer);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace c10d::nvshmem_extension

namespace {

// Boxed function for `nvshmem_get_out`, which accepts the custom class
// `SymmetricMemory`. See the note in nccl_extension.cu about why a boxed
// kernel is needed for ops that take a TorchBind custom class.
void nvshmem_get_out_boxed(
    const c10::OperatorHandle& op,
    c10::DispatchKeySet ks,
    c10::Stack* stack) {
  auto peer = torch::jit::pop(*stack).toInt();
  auto size = torch::jit::pop(*stack).toInt();
  auto offset = torch::jit::pop(*stack).toInt();
  auto hdl = torch::jit::pop(*stack)
                 .toCustomClass<c10d::symmetric_memory::SymmetricMemory>();
  auto dst = torch::jit::pop(*stack).toTensor();
  c10d::nvshmem_extension::nvshmem_get_out(dst, hdl, offset, size, peer);
}

} // namespace

TORCH_LIBRARY_IMPL(symm_mem, CUDA, m) {
  m.impl("nvshmem_put", c10d::nvshmem_extension::nvshmem_put);
  m.impl("nvshmem_get", c10d::nvshmem_extension::nvshmem_get);
  m.impl(
      "nvshmem_get_out",
      torch::CppFunction::makeFromBoxedFunction<&nvshmem_get_out_boxed>());
  m.impl(
      "nvshmem_wait_for_signal",
      c10d::nvshmem_extension::nvshmem_wait_for_signal);
  m.impl(
      "nvshmem_put_with_signal",
      c10d::nvshmem_extension::nvshmem_put_with_signal);
}
