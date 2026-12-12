#include <ATen/ceil_div.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <torch/csrc/distributed/c10d/symm_mem/CUDASymmetricMemory-inl.cuh>
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/env.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_extension.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_nccl/NVSHMEMSymmetricMemory.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_nccl/nccl_shmem.cuh>
#include <torch/custom_class.h>

// Use torch's cub wrapper instead of CUDA's <cub/cub.cuh>, see #55292
#include <ATen/cuda/cub.cuh>

#include <algorithm>

namespace c10d::symmetric_memory {
// The CUDA backend's multimem kernels cover float and bf16; tile_reduce also
// takes half.
SPECIALIZE_MULTIMEM_LD_REDUCE_VEC_32(at::Half, ".f16x2", ".acc::f32");
} // namespace c10d::symmetric_memory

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

#define WARP_SIZE 32

// This is an exclusive prefix sum function that calculates read (or write) offsets for each peer.
__device__ int64_t prefixSum(int64_t *odata, int64_t *idata, int n) {
  // Specialize BlockScan for a 1D block of threads, of type int64_t.
  // - `BLOCK_SCAN_WARP_SCANS` is a low-latency scan algorithm (instead of high
  // throughput which we don't need here).
  // - `at_cuda_detail::cub` is torch's cub wrapper, see #55292.
  using BlockScanT = at_cuda_detail::cub::BlockScan<int64_t, THREADS_PER_BLOCK, at_cuda_detail::cub::BLOCK_SCAN_WARP_SCANS>;
  // Allocate shared memory for BlockScan
  __shared__ typename BlockScanT::TempStorage temp_storage;

  // TODO: currently it is assumed that the number of PE's is smaller than
  // `THREADS_PER_BLOCK`
  CUDA_KERNEL_ASSERT(n <= THREADS_PER_BLOCK);

  // Obtain input item for each thread
  int tid = threadIdx.x;
  int64_t thread_data = (tid < n) ? idata[tid] : 0;

  // Collectively compute the block-wide exclusive prefix sum
  int64_t block_aggregate;
  BlockScanT(temp_storage).ExclusiveSum(thread_data, thread_data, block_aggregate);

  // Store the result
  odata[tid] = thread_data;
  return block_aggregate;
}

// This kernel is used to exchange output splits and source offsets between peers.
// `out_splits_offsets` is of size (2, npes); its rows receive the output
// splits and the source offsets from the peers.
__global__ void exchangeSplitAndOffset(ncclDevComm comm, int64_t* input_splits, SymBuf out_splits_offsets) {
  int mype = comm.rank;
  int npes = comm.nRanks;
  int tid = threadIdx.x;

  CUDA_KERNEL_ASSERT(npes <= THREADS_PER_BLOCK);
  __shared__ int64_t peer_offsets[THREADS_PER_BLOCK];

  // Scan input splits to get the source offsets
  prefixSum(peer_offsets, input_splits, npes);
  __syncthreads();

  // Use 1 block to do the exchange
  if (tid < npes) {
    shmem::p(comm, out_splits_offsets, (npes + mype) * sizeof(int64_t), peer_offsets[tid], tid);
    shmem::p(comm, out_splits_offsets, mype * sizeof(int64_t), input_splits[tid], tid);
  }
  // This barrier ensures that all remote PEs see the updated values
  shmem::barrier_block(comm, 0);
}

// This kernel is used to do the actual data exchange.
// `out_splits_offsets` has the same definition as in `exchangeSplitAndOffset`.
// `stride` is the stride at dim 0, unit in byte.
__global__ void allToAllV(ncclDevComm comm, SymBuf send, SymBuf recv, int64_t* out_splits_offsets, size_t stride) {
  int mype = comm.rank;
  int npes = comm.nRanks;
  auto output_splits = out_splits_offsets;
  auto source_offsets = out_splits_offsets + npes;
  int bid = blockIdx.x;
  int blocks_per_peer = max(gridDim.x / npes, 1);

  // Calculate the output offsets
  CUDA_KERNEL_ASSERT(npes <= THREADS_PER_BLOCK);
  __shared__ int64_t peer_offsets[THREADS_PER_BLOCK];
  prefixSum(peer_offsets, output_splits, npes);
  __syncthreads();

  // Target a different peer based on bid
  for (int i = bid / blocks_per_peer; i < npes; i += gridDim.x / blocks_per_peer) {
    int peer = (mype + i) % npes;
    // Total amount from `peer`
    auto peer_size = output_splits[peer] * stride;
    // Amount to get from `peer` in this block
    auto block_size = peer_size / blocks_per_peer;
    // Being lazy here, we should handle the residual if the division is not exact
    CUDA_KERNEL_ASSERT(block_size * blocks_per_peer == peer_size);
    // This block's offset in the data from `peer`
    auto block_offset = block_size * (bid % blocks_per_peer);
    auto source_offset = source_offsets[peer] * stride + block_offset;
    auto write_offset = peer_offsets[peer] * stride + block_offset;
    shmem::getmem_nbi_block(comm, recv, write_offset, send, source_offset, block_size, peer);
  }
  // Make sure the gets finish
  shmem::quiet_block(comm);
}

// Writes the output offsets to the scratchpad line of `out_splits_offsets`, in
// a separate kernel because every block of `allToAllV` reads that line as
// `source_offsets`.
__global__ void writeOutputOffsets(int64_t* out_splits_offsets, int npes) {
  __shared__ int64_t peer_offsets[THREADS_PER_BLOCK];
  prefixSum(peer_offsets, out_splits_offsets, npes);
  __syncthreads();
  if (threadIdx.x < npes) {
    out_splits_offsets[npes + threadIdx.x] = peer_offsets[threadIdx.x];
  }
}

int get_a2a_nblocks(size_t size, int world_size, bool intra_node) {
  // Check user setting first
  int num_blocks = c10d::symmetric_memory::getenv_nblocks();
  if (num_blocks > 0) {  // set by user
    return num_blocks;
  }
  // 16B per thread, 8 loops
  constexpr size_t chunk_size = 16 * THREADS_PER_BLOCK * 8;
  num_blocks = at::ceil_div(size, chunk_size);
  // Allow kernel to target even number of blocks per peer
  num_blocks = at::round_up(num_blocks, world_size);
  const int max_blocks = intra_node ? 64 : 16;
  return std::min(num_blocks, max_blocks);
}

// Reduces this block's rows of a 2D tile with NVLS one-shot pull: after every
// rank's input is ready, `root` loads the sum of all ranks' copies through the
// multicast address and stores it to `dst`. The closing barrier keeps the
// other ranks from overwriting their inputs while `root` is still reading.
template <typename T, int Alignment>
__global__ void tile_reduce_kernel(
    ncclDevComm comm,
    T* mc_src,
    T* dst,
    int64_t rows,
    int64_t cols,
    int64_t stride0,
    int64_t root) {
  constexpr int64_t kElems = Alignment / sizeof(T);
  auto rows_per_block = at::ceil_div(rows, (int64_t)gridDim.x);
  auto row_begin = min(rows, rows_per_block * blockIdx.x);
  auto row_end = min(rows, row_begin + rows_per_block);
  shmem::barrier_block(comm, blockIdx.x);
  if (comm.rank == root) {
    auto vecs_per_row = cols / kElems;
    for (int64_t i = threadIdx.x; i < (row_end - row_begin) * vecs_per_row;
         i += blockDim.x) {
      auto offset =
          (row_begin + i / vecs_per_row) * stride0 + (i % vecs_per_row) * kElems;
      auto vec = c10d::symmetric_memory::multimem_ld_reduce_add<Alignment>(
          mc_src + offset);
      at::native::memory::st_vec<Alignment>(dst + offset, vec);
    }
  }
  shmem::barrier_block(comm, blockIdx.x);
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

at::Tensor nvshmem_broadcast(
    at::Tensor& input,
    const int64_t root,
    const std::string& group_name) {
  TORCH_CHECK(input.is_contiguous(), "nvshmem_broadcast: input must be contiguous");
  auto hdl = c10d::symmetric_memory::rendezvous(input, group_name);
  auto& group_comm = as_nvshmem(hdl).get_group_comm();
  TORCH_CHECK(
      root >= 0 && root < group_comm.world_size,
      "root must be smaller than group size");
  c10::cuda::CUDAGuard guard(input.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  void* buffer = input.mutable_data_ptr();
  NVSHMEM_NCCL_CHECK(
      ncclBroadcast(
          buffer,
          buffer,
          input.numel() * input.element_size(),
          ncclChar,
          root,
          group_comm.comm,
          stream),
      "ncclBroadcast failed");
  return input;
}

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

at::Tensor nvshmem_all_to_all(
    at::Tensor& input,
    at::Tensor& out,
    std::string group_name) {
  auto input_hdl = c10d::symmetric_memory::rendezvous(input, group_name);
  c10d::symmetric_memory::rendezvous(out, group_name);
  auto& group_comm = as_nvshmem(input_hdl).get_group_comm();
  int world_size = group_comm.world_size;
  TORCH_CHECK(input.is_contiguous() && out.is_contiguous());
  TORCH_CHECK_EQ(input.numel(), out.numel());
  TORCH_CHECK_EQ(input.dtype(), out.dtype());
  TORCH_CHECK_EQ(input.numel() % world_size, 0);
  size_t bytes_per_rank = input.numel() * input.element_size() / world_size;
  c10::cuda::CUDAGuard guard(input.device());
  NVSHMEM_NCCL_CHECK(
      ncclAlltoAll(
          input.const_data_ptr(),
          out.mutable_data_ptr(),
          bytes_per_rank,
          ncclChar,
          group_comm.comm,
          at::cuda::getCurrentCUDAStream()),
      "ncclAlltoAll failed");
  return out;
}

void all_to_all_vdev(
    at::Tensor& input,
    at::Tensor& out,
    at::Tensor& in_splits,
    at::Tensor& out_splits_offsets,
    std::string group_name) {
  /* Perform AllToAllv operation using NVSHMEM, with split information provided on device.
   * Arguments:
   *  - `input` is the input tensor
   *  - `out` is the output tensor
   *  - `in_splits` is a 1D tensor of size (npes), containing the input splits
   *  - `out_splits_offsets` is a 2D tensor of size (2, npes). The rows are (in order):
        output splits and output offsets.
  */
  auto input_hdl = c10d::symmetric_memory::rendezvous(input, group_name);
  auto out_hdl = c10d::symmetric_memory::rendezvous(out, group_name);
  c10d::symmetric_memory::rendezvous(in_splits, group_name);
  auto out_splits_offsets_hdl = c10d::symmetric_memory::rendezvous(out_splits_offsets, group_name);
  int world_size = input_hdl->get_world_size();

  int64_t* in_splits_ptr = (int64_t*)(in_splits.const_data_ptr());
  int64_t* out_splits_offsets_ptr = (int64_t*)(out_splits_offsets.mutable_data_ptr());

  TORCH_CHECK_EQ(input.device(), out.device());
  auto device = input.device();
  c10::cuda::CUDAGuard guard(device);
  auto stream = at::cuda::getCurrentCUDAStream(device.index());
  auto& comm = as_nvshmem(input_hdl).get_group_comm().devcomm;

  // Exchange output splits and source offsets
  exchangeSplitAndOffset<<<1, THREADS_PER_BLOCK, 0, stream>>>(
      comm,
      in_splits_ptr,
      sym_buf(out_splits_offsets, as_nvshmem(out_splits_offsets_hdl)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // CTA Tuning
  auto input_size = input.numel() * input.element_size();
  int num_blocks = get_a2a_nblocks(
    input_size,
    world_size,
    input_hdl->world_within_direct_access());

  // Stride at dim 0 (assuming input is contiguous, TODO)
  size_t stride_bytes = input.stride(0) * input.element_size();

  // All to all data exchange
  allToAllV<<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
      comm,
      sym_buf(input, as_nvshmem(input_hdl)),
      sym_buf(out, as_nvshmem(out_hdl)),
      out_splits_offsets_ptr,
      stride_bytes);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  writeOutputOffsets<<<1, THREADS_PER_BLOCK, 0, stream>>>(
      out_splits_offsets_ptr, world_size);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {

// Launches tile_reduce_kernel on `in_tile`, reducing into `out_tile` on `root`.
// Ranks that are not `root` only join the barriers.
void launch_tile_reduce(
    const at::Tensor& in_tile,
    at::Tensor& out_tile,
    int64_t root,
    NVSHMEMSymmetricMemory& in_hdl) {
  TORCH_CHECK(
      in_hdl.has_multicast_support(),
      "tile_reduce requires multicast (NVLink SHARP) support");
  TORCH_CHECK(
      in_tile.stride(1) == 1 && out_tile.stride(1) == 1,
      "tile_reduce requires tiles with contiguous rows");
  auto rows = in_tile.size(0);
  auto cols = in_tile.size(1);
  auto stride0 = in_tile.stride(0);
  auto element_size = in_tile.element_size();
  auto storage_offset = static_cast<const char*>(in_tile.const_data_ptr()) -
      static_cast<const char*>(in_tile.storage().data());
  auto mc_src = static_cast<char*>(in_hdl.get_multicast_ptr()) + storage_offset;
  void* dst = out_tile.mutable_data_ptr();
  // Widest access that every row start and row length allow.
  auto layout = reinterpret_cast<uintptr_t>(mc_src) |
      reinterpret_cast<uintptr_t>(dst) | stride0 * element_size |
      cols * element_size;
  int alignment = 16;
  while (alignment > 4 && layout % alignment != 0) {
    alignment /= 2;
  }
  TORCH_CHECK(
      layout % alignment == 0, "tile_reduce requires 4-byte aligned tile rows");
  // Ideally 16 bytes per thread. Each block uses the barrier slot of its index.
  int nblocks = std::min<int64_t>(
      at::ceil_div(
          in_tile.numel() * element_size, (int64_t)THREADS_PER_BLOCK * 16),
      24);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto& comm = in_hdl.get_group_comm().devcomm;
  auto launch = [&](auto zero) {
    using T = decltype(zero);
    auto kernel = alignment == 16 ? tile_reduce_kernel<T, 16>
        : alignment == 8          ? tile_reduce_kernel<T, 8>
                                  : tile_reduce_kernel<T, 4>;
    kernel<<<nblocks, THREADS_PER_BLOCK, 0, stream>>>(
        comm,
        reinterpret_cast<T*>(mc_src),
        static_cast<T*>(dst),
        rows,
        cols,
        stride0,
        root);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };
  AT_DISPATCH_SWITCH(
      in_tile.scalar_type(),
      "tile_reduce",
      AT_DISPATCH_CASE(at::kFloat, [&] { launch(scalar_t{}); })
      AT_DISPATCH_CASE(at::kHalf, [&] { launch(scalar_t{}); })
      AT_DISPATCH_CASE(at::kBFloat16, [&] { launch(scalar_t{}); }));
}

} // namespace

void tile_reduce(
    at::Tensor& in_tile,
    at::Tensor& out_tile,
    int64_t root,
    std::string group_name,
    std::string reduce_op) {
  /* Perform a tile reduce operation on the input tensor, with the root rank
   * receiving the reduced tensor. */
  TORCH_CHECK(reduce_op == "sum", "tile_reduce: only sum is supported for now");
  TORCH_CHECK(in_tile.dim() == 2 && out_tile.dim() == 2, "Only 2D tensors are supported");
  TORCH_CHECK_EQ(in_tile.dtype(), out_tile.dtype());
  TORCH_CHECK_EQ(in_tile.sizes(), out_tile.sizes());
  TORCH_CHECK_EQ(in_tile.strides(), out_tile.strides());
  TORCH_CHECK_EQ(in_tile.device(), out_tile.device());

  c10::cuda::CUDAGuard guard(in_tile.device());
  auto hdl = c10d::symmetric_memory::rendezvous(in_tile, group_name);
  c10d::symmetric_memory::rendezvous(out_tile, group_name);
  TORCH_CHECK(
      root >= 0 && root < hdl->get_world_size(),
      "root must be smaller than group size");
  launch_tile_reduce(in_tile, out_tile, root, as_nvshmem(hdl));
}

/* Multi-tile Communication */
void multi_root_tile_reduce(
    at::ArrayRef<at::Tensor> in_tiles,
    at::Tensor& out_tile,
    at::ArrayRef<int64_t> roots,
    std::string group_name,
    std::string reduce_op) {
  /* Perform multiple tile reductions concurrently, with each tile reduced to a separate root.
   Args:
     - `in_tiles` is a list of input tensors.
     - `out_tile` is the output tensor.
     - `roots` is a list of root ranks corresponding to each input tile, in the same order. A rank cannot be a root more than once.
     - `group_name` is the name of the group to use for the collective operation.
     - `reduce_op` is the reduction operation to perform. Currently only "sum" is supported.
   */
  TORCH_CHECK(reduce_op == "sum", "tile_reduce: only sum is supported for now");
  TORCH_CHECK(out_tile.dim() == 2, "Only 2D tensors are supported");
  TORCH_CHECK(roots.size() == in_tiles.size(), "Number of roots must match number of tiles");
  TORCH_CHECK(!in_tiles.empty(), "multi_root_tile_reduce needs at least one tile");

  c10::cuda::CUDAGuard guard(out_tile.device());
  // Rendezvous all tensors, and find the tile "I" need to reduce
  auto hdl = c10d::symmetric_memory::rendezvous(out_tile, group_name);
  int rank = hdl->get_rank();
  int world_size = hdl->get_world_size();
  // A rank with no tile still joins the barriers, with `root` naming no rank.
  size_t my_tile_idx = 0;
  int64_t root = world_size;
  for (size_t i = 0; i < in_tiles.size(); ++i) {
    TORCH_CHECK(in_tiles[i].dim() == 2, "Only 2D tensors are supported");
    TORCH_CHECK(roots[i] < world_size && roots[i] >= 0, "Invalid root");
    if (roots[i] == rank) {
      TORCH_CHECK(root == world_size, "Each rank can only be a root once");
      my_tile_idx = i;
      root = rank;
    }
  }
  std::vector<c10::intrusive_ptr<SymmetricMemory>> in_hdls;
  for (const auto& in_tile : in_tiles) {
    in_hdls.push_back(c10d::symmetric_memory::rendezvous(in_tile, group_name));
  }
  const auto& in_tile = in_tiles[my_tile_idx];
  TORCH_CHECK_EQ(in_tile.sizes(), out_tile.sizes());
  TORCH_CHECK_EQ(in_tile.strides(), out_tile.strides());
  launch_tile_reduce(in_tile, out_tile, root, as_nvshmem(in_hdls[my_tile_idx]));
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
  m.impl("nvshmem_broadcast", c10d::nvshmem_extension::nvshmem_broadcast);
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
  m.impl("nvshmem_all_to_all", c10d::nvshmem_extension::nvshmem_all_to_all);
  m.impl("all_to_all_vdev", c10d::nvshmem_extension::all_to_all_vdev);
  m.impl("tile_reduce", c10d::nvshmem_extension::tile_reduce);
  m.impl(
      "multi_root_tile_reduce",
      c10d::nvshmem_extension::multi_root_tile_reduce);
}
