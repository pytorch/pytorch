#include <ATen/ceil_div.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/driver_api.h>

#include <torch/csrc/distributed/c10d/symm_mem/CUDASymmetricMemory-inl.cuh>
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/env.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_extension.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_nccl/NVSHMEMSymmetricMemory.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_nccl/ShmemDeviceState.hpp>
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

// `exchangeSplitAndOffset_2d` is used to exchange output splits and source
// offsets between peers.

/* Arguments:
 * `in_splits_offsets`: input splits and offsets (optional), of size (2, nsplits), or (1, nsplits) if no offsets are provided.
 * `out_splits_offsets`: output splits and offsets, of size (2, nsplits).
 * `ne`: the number of experts.
 * `input_dim0`: the size of dim 0 of the input tensor.
 * `rank_is_row_in` is a boolean flag indicating whether the input has ranks as row or experts as row.
*/

/* Template parameters:
 * `HAS_IN_OFFSETS` is a boolean flag indicating whether `in_splits_offsets` has offsets (2nd row) or not.
*/
template <bool HAS_IN_OFFSETS>
__global__ void exchangeSplitAndOffset_2d(ncclDevComm comm, int64_t* in_splits_offsets, SymBuf out_splits_offsets, int ne, size_t input_dim0, bool rank_is_row_in) {
  int mype = comm.rank;
  int npes = comm.nRanks;
  int nsplits = npes * ne;
  auto input_splits = in_splits_offsets;
  int tid = threadIdx.x;

  int64_t* input_offsets = nullptr;
  if (HAS_IN_OFFSETS) {
    // input offset are provided, so we can use them directly
    input_offsets = in_splits_offsets + nsplits;
  } else {
    // input offset are not provided, so we need to calculate them.
    // Scan input splits to get the source offsets
    __shared__ int64_t peer_offsets[THREADS_PER_BLOCK];
    auto sum_of_splits = prefixSum(peer_offsets, input_splits, nsplits);
    __syncthreads();;
    CUDA_KERNEL_ASSERT(sum_of_splits <= input_dim0 && "sum of splits is larger than input dim\n");
    // Redirect the input splits to the calculated result
    input_offsets = peer_offsets;
  }

  // Use 1 block to do the exchange
  if (tid < nsplits) {
    int peer, e, dst_offset;
    if (rank_is_row_in) {
      peer = tid / ne;
      e = tid % ne;
      dst_offset = e * npes + mype;
    } else {  // expert is row in input
      peer = tid % npes;
      e = tid / npes;
      dst_offset = mype * ne + e;
    }
    // This does a transpose from rank-major order to expert-major order
    // (or vice versa).
    auto split_val = input_splits[tid];
    CUDA_KERNEL_ASSERT(split_val >= 0 && "split value is negative\n");
    // The second row of `out_splits_offsets` is borrowed as an exchange pad
    // for the source offsets.
    shmem::p(comm, out_splits_offsets, (nsplits + dst_offset) * sizeof(int64_t), input_offsets[tid], peer);
    shmem::p(comm, out_splits_offsets, dst_offset * sizeof(int64_t), split_val, peer);
  }
  // This barrier ensures that all remote PEs see the updated values
  shmem::barrier_block(comm, 0);
}

// This is a warp-scope, exclusive prefix sum. When called by a block of
// threads, each warp will perform an independent prefix sum, concurrently.
// Returns the sum of all elements in the warp.
// `NUM_WARPS` is the number of warps participating the concurrent prefix sum.
template <int NUM_WARPS>
__device__ int64_t prefixSum_warp(int64_t *odata, int64_t *idata, int n) {
  CUDA_KERNEL_ASSERT(n <= WARP_SIZE);

  // Specialize WarpScan for type int
  using WarpScan = at_cuda_detail::cub::WarpScan<int64_t>;
  // Allocate WarpScan shared memory for N warps
  __shared__ typename WarpScan::TempStorage temp_storage[NUM_WARPS];

  int warp_id = threadIdx.x / WARP_SIZE;
  if (warp_id >= NUM_WARPS) {
    return 0;
  }

  // Obtain input item for each thread
  int tid = threadIdx.x % WARP_SIZE;
  int64_t thread_data = (tid < n) ? idata[tid] : 0;

  // Total sum of all elements in the warp
  int64_t warp_aggregate;
  // Compute the warp-wide exclusive prefix sum
  WarpScan(temp_storage[warp_id]).ExclusiveSum(thread_data, thread_data, warp_aggregate);

  // Store the result. Callers size `odata` to `n`, not to WARP_SIZE, so the
  // lanes past `n` must not write.
  if (tid < n) {
    odata[tid] = thread_data;
  }
  return warp_aggregate;
}

// This is for abstracting a thread-group-scope, exclusive prefix sum.
// Since we use warp-scope prefix sum, the thread group size is limited to warp size.
#define A2AV_TILE_SIZE WARP_SIZE

// Computes each split's output offset, for `out_splits_offsets` laid out as in
// `exchangeSplitAndOffset_2d`, into `tile_prefix_sums[row][col]`. Every
// thread of the block must call it.
template <int NUM_TILES>
__device__ void outputOffsets_2d(
    int64_t (&tile_prefix_sums)[NUM_TILES][A2AV_TILE_SIZE],
    int64_t* output_splits,
    int minor_size,
    int major_size,
    int64_t major_align) {
  int nsplits = minor_size * major_size;
  int tid = threadIdx.x;
  int tileId = tid / A2AV_TILE_SIZE;
  int laneId = tid % A2AV_TILE_SIZE;
  // A tile takes care of minor_size worth of splits
  int nsplits_per_tile = min(minor_size, nsplits - tileId * minor_size);

  // Total length of each tile
  __shared__ int64_t len_per_tile[NUM_TILES];
  // Tiles with no splits skip the prefix sum below, and lanes past
  // `nsplits_per_tile` are never written by it. Zero both arrays first so the
  // second scan and the offset fix-up do not read uninitialized shared memory.
  // NUM_TILES * A2AV_TILE_SIZE == THREADS_PER_BLOCK, so this covers every entry.
  tile_prefix_sums[tileId][laneId] = 0;
  if (tid < NUM_TILES) {
    len_per_tile[tid] = 0;
  }
  __syncthreads();
  // When `nsplits` is small, not every tile gets data to sum. They can skip
  // this local prefix sum.
  if (nsplits_per_tile > 0) {
    // Each tile calculates its own prefix sum, return value is the sum of all elements in the tile.
    int64_t my_tile_len = prefixSum_warp<NUM_TILES>(tile_prefix_sums[tileId], output_splits + tileId * minor_size, nsplits_per_tile);
    // Last thread in each tile does the up aligning.
    if (laneId == A2AV_TILE_SIZE - 1) {
      if (major_align != 0) {  // Needs alignment
        auto aligned_len = (my_tile_len + major_align - 1) / major_align * major_align;
        // In case `aligned_len` is 0, we set it to `major_align` to avoid an
        // empty bin, bc cutlass currently does not support it. See
        // https://github.com/pytorch/pytorch/issues/152668.
        len_per_tile[tileId] = max(aligned_len, major_align);
      } else {  // 0 means alignment not needed
        len_per_tile[tileId] = my_tile_len;
      }
    }
  }
  __syncthreads();

  // Starting offset of each tile
  __shared__ int64_t start_offset_per_tile[NUM_TILES];
  // Prefix sum again to get the tiles' start offsets.
  // `NUM_TILES` is typically not greater than 32, because 32 tiles * 32 threads
  // = 1024 threads, and this kernel is launched within 1024 threads. Thus, we
  // can use warp-scope prefix sum.
  static_assert(NUM_TILES <= WARP_SIZE);
  // Only 1 warp is needed
  prefixSum_warp<1>(start_offset_per_tile, len_per_tile, NUM_TILES);
  __syncthreads();

  // Add tile offset to every element in the tile
  tile_prefix_sums[tileId][laneId] += start_offset_per_tile[tileId];
  __syncthreads();
}

// This kernel is used to do the actual data exchange.
// `stride` is the stride at dim 0, unit in byte.
// `major_align` is the alignment at dim 0, unit in element. If 0, no alignment is needed.

// `rank_is_row_out` is a boolean flag indicating whether the output has ranks as rows or experts as rows.
// In dispatch case, rank_is_row_out = false, major_size = ne, minor_size = npes.
// In combine case, rank_is_row_out = true, major_size = npes, minor_size = ne.
__global__ void allToAllV_2d(ncclDevComm comm, SymBuf send, SymBuf recv, int64_t* out_splits_offsets, size_t stride, int minor_size, int major_size, int64_t major_align, bool rank_is_row_out) {
  int nsplits = minor_size * major_size;
  auto output_splits = out_splits_offsets;
  auto source_offsets = out_splits_offsets + nsplits;
  int bid = blockIdx.x;

  constexpr int NUM_TILES = THREADS_PER_BLOCK / A2AV_TILE_SIZE;
  // TODO: currently it is assumed that the number of PE's is smaller than
  // `A2AV_TILE_SIZE` bc the warp-scope prefix sum can only handle up to
  // WARP_SIZE elements
  CUDA_KERNEL_ASSERT(minor_size <= A2AV_TILE_SIZE && "minor_size is too large\n");
  // Similarly, the number of experts per rank is also assumed to be smaller
  // than `NUM_TILES`
  CUDA_KERNEL_ASSERT(major_size <= NUM_TILES && "major_size is too large\n");
  __shared__ int64_t tile_prefix_sums[NUM_TILES][A2AV_TILE_SIZE];
  outputOffsets_2d<NUM_TILES>(tile_prefix_sums, output_splits, minor_size, major_size, major_align);

  // Target a different e based on bid
  for (int eid = bid; eid < nsplits; eid += gridDim.x) {
    int row = eid / minor_size;
    int col = eid % minor_size;
    // Amount from `peer` for `e`
    auto peer_size = output_splits[eid] * stride;
    auto source_offset = source_offsets[eid] * stride;
    auto write_offset = tile_prefix_sums[row][col] * stride;
    shmem::getmem_nbi_block(comm, recv, write_offset, send, source_offset, peer_size, rank_is_row_out ? row : col);
  }
  // Make sure the gets finish
  shmem::quiet_block(comm);
}

// Writes the output offsets to the scratchpad line of `out_splits_offsets`.
// This is a separate kernel, and not the tail of `allToAllV_2d`, because every
// block of `allToAllV_2d` reads that same line as `source_offsets` during the
// exchange, and that kernel has no grid-wide barrier to order the write after
// those reads. Recomputing the offsets in one block is cheaper than the
// synchronization would be, and the kernel boundary is the barrier.
__global__ void writeOutputOffsets_2d(
    int64_t* out_splits_offsets,
    int minor_size,
    int major_size,
    int64_t major_align) {
  int nsplits = minor_size * major_size;
  constexpr int NUM_TILES = THREADS_PER_BLOCK / A2AV_TILE_SIZE;
  __shared__ int64_t tile_prefix_sums[NUM_TILES][A2AV_TILE_SIZE];
  outputOffsets_2d<NUM_TILES>(tile_prefix_sums, out_splits_offsets, minor_size, major_size, major_align);
  int tid = threadIdx.x;
  if (tid < nsplits) {
    out_splits_offsets[nsplits + tid] = tile_prefix_sums[tid / minor_size][tid % minor_size];
  }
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

// Points the module's torch_nvshmem_state global (_nvshmem_nccl_triton.ll) at
// the current device's ShmemDeviceState.
void nvshmemx_cumodule_init(uintptr_t module) {
  CUdeviceptr global = 0;
  size_t size = 0;
  auto res = c10::cuda::DriverAPI::get()->cuModuleGetGlobal_(
      &global, &size, reinterpret_cast<CUmodule>(module), "torch_nvshmem_state");
  // The kernel does not use the state.
  if (res == CUDA_ERROR_NOT_FOUND) {
    return;
  }
  C10_CUDA_DRIVER_CHECK(res);
  const uint64_t state =
      ShmemDeviceContext::get(c10::cuda::current_device()).device_state();
  TORCH_CHECK(size == sizeof(state), "unexpected torch_nvshmem_state size");
  AT_CUDA_CHECK(cudaMemcpy(
      reinterpret_cast<void*>(global),
      &state,
      sizeof(state),
      cudaMemcpyHostToDevice));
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

void all_to_all_vdev_2d(
    at::Tensor& input,
    at::Tensor& out,
    at::Tensor& in_splits,
    at::Tensor& out_splits_offsets,
    std::string group_name,
    std::optional<int64_t> major_align) {
  /* Perform a 2D AllToAllv shuffle operation using NVSHMEM, with split information provided on device.
   * Arguments:
   *  - `input` is the input tensor
   *  - `out` is the output tensor
   *  - `in_out_splits` is a 2D tensor of size (3, `world_size` * `ne`). In the
        scenario of Mixture-of-Experts models, `ne` is the number of experts per
        rank. The rows of `in_out_splits` are (in order):
        input splits (IN)
        output splits (OUT) and
        output offsets (OUT).
   *  - `group_name` is the name of the group to use for the collective operation.
   *  - `major_align` is the alignment of the "major dimension" of the output
        sequence. See below for details.

   *  A 2D AllToAllv shuffle is illustrated below:
        (world_size = 2, ne = 2, total number of experts = 4)
        Source: |       Rank 0      |       Rank 1      |
                | c0 | c1 | c2 | c3 | d0 | d1 | d2 | d3 |

        Dest  : |       Rank 0      |       Rank 1      |
                | c0 | d0 | c1 | d1 | c2 | d2 | c3 | d3 |
        where each `c_i` / `d_i` are slices of the `input` tensor, targeting
        expert `i`, with length indicated by input splits (in
        `in_out_splits[0]`).  That is, the 2D AllToAllv shuffle achieves a
        transpose from rank-major order at input to expert-major order at
        output.

   *  If `major_align` is not 1, the output offsets of c1, c2, c3 will be
      up-aligned to this value. For example, if c0 has length 5 and d0 has
      length 7 (making a total of 12), and if the `major_align` is set to 16,
      the output offset of c1 will be 16. Similar for c2 and c3. This value has
      no effect on the offset of the minor dimension, i.e.  d0, d1, d2 and d3.
      Note: since cutlass does not support empty bins, we set the aligned length
      to `major_align` if it is 0. See
      https://github.com/pytorch/pytorch/issues/152668.
  */
  auto input_hdl = c10d::symmetric_memory::rendezvous(input, group_name);
  auto out_hdl = c10d::symmetric_memory::rendezvous(out, group_name);
  c10d::symmetric_memory::rendezvous(in_splits, group_name);
  auto out_splits_offsets_hdl = c10d::symmetric_memory::rendezvous(out_splits_offsets, group_name);
  int world_size = input_hdl->get_world_size();
  // TODO: world_size is currently limited by the number of elements in a WarpScan.
  TORCH_CHECK(world_size <= A2AV_TILE_SIZE, "world_size must be smaller than A2AV_TILE_SIZE", A2AV_TILE_SIZE);

  // If `major_align` is not provided, use 1 as the default value.
  int64_t major_align_val = major_align.value_or(1);
  TORCH_CHECK(major_align_val > 0, "major_align must be positive");

  int64_t* in_splits_ptr = (int64_t*)(in_splits.data_ptr());
  int64_t* out_splits_offsets_ptr = (int64_t*)(out_splits_offsets.mutable_data_ptr());

  // Shape checks
  TORCH_CHECK(in_splits.is_contiguous()
      && out_splits_offsets.is_contiguous()
      && input.is_contiguous()
      && out.is_contiguous(),
      "input, out, in_splits and out_splits_offsets must be contiguous");
  auto in_split_shape = in_splits.sizes();
  auto out_split_shape = out_splits_offsets.sizes();
  TORCH_CHECK(out_split_shape.size() == 2
      && out_split_shape[0] == 2
      && out_split_shape[1] == in_split_shape[0]
      && in_split_shape[0] % world_size == 0,
      "out_splits_offsets must be 2D with 2 rows, "
      "each row must be a multiple of world_size");

  // Consistency checks
  TORCH_CHECK(input.dtype() == out.dtype()
      && input.stride(0) == out.stride(0),
      "input and out must have the same dtype and same stride at dim 0");
  TORCH_CHECK(in_splits.scalar_type() == at::kLong
      && out_splits_offsets.scalar_type() == at::kLong,
      "splits and offsets must be int64");

  // Number of experts per rank
  int ne = in_split_shape[0] / world_size;
  constexpr int NUM_TILES = THREADS_PER_BLOCK / A2AV_TILE_SIZE;
  TORCH_CHECK(ne <= NUM_TILES, "Number of experts must be smaller than NUM_TILES", NUM_TILES);

  // Set device context for getting the stream and launching kernels below
  auto device = input.device();
  TORCH_CHECK(device.type() == at::DeviceType::CUDA &&
      out.device() == device &&
      in_splits.device() == device &&
      out_splits_offsets.device() == device,
      "all tensor arguments must be on the same CUDA device");
  c10::cuda::CUDAGuard guard(device);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto& comm = as_nvshmem(input_hdl).get_group_comm().devcomm;

  // Exchange output splits and source offsets
  size_t input_dim0 = input.size(0);
  exchangeSplitAndOffset_2d<false><<<1, THREADS_PER_BLOCK, 0, stream>>>(
      comm,
      in_splits_ptr,
      sym_buf(out_splits_offsets, as_nvshmem(out_splits_offsets_hdl)),
      ne,
      input_dim0,
      /*rank_is_row_in=*/true);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // CTA Tuning
  // Naive for now, use 1 block per expert.
  // Total number of blocks is limited to 64 (intra-node) or 8 (inter-node).
  int num_blocks = std::min(world_size * ne, world_size > 8 ? 8 : 64);

  // Stride at dim 0
  size_t stride_bytes = input.stride(0) * input.element_size();

  // All to all data exchange. The output has experts as rows, so
  // minor_size = world_size and major_size = ne.
  allToAllV_2d<<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
      comm,
      sym_buf(input, as_nvshmem(input_hdl)),
      sym_buf(out, as_nvshmem(out_hdl)),
      out_splits_offsets_ptr,
      stride_bytes,
      world_size,
      ne,
      major_align_val,
      /*rank_is_row_out=*/false);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  writeOutputOffsets_2d<<<1, THREADS_PER_BLOCK, 0, stream>>>(
      out_splits_offsets_ptr, world_size, ne, major_align_val);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void all_to_all_vdev_2d_offset(
    at::Tensor& input,
    at::Tensor& out,
    at::Tensor& in_splits_offsets,
    at::Tensor& out_splits_offsets,
    std::string group_name) {
  /* Perform a 2D AllToAllv shuffle operation, with input split and offset
   * information provided on device. The input offsets are not required to be
   * exact prefix sum of the input splits, i.e. paddings are allowed between the
   * split chunks. The paddings, however, will not be transferred to peer
   * ranks.

   * In Mixture of Experts models, this operation can be used to combine tokens
   * processed by experts on parallel ranks. This operation can be viewed as an
   * "reverse" operation to the `all_to_all_vdev_2d` operation (which shuffles
   * tokens to experts).

   * Arguments:
   *  - `input` is the input tensor
   *  - `out` is the output tensor
   *  - `in_splits_offsets` is a 2D tensor of size (2, `ne` * `world_size`). In the
        scenario of Mixture-of-Experts models, `ne` is the number of experts per
        rank. The rows of `in_splits_offsets` are (in order):
        input splits (IN) and
        input offsets (IN)
   *  - `out_splits_offsets` is a 2D tensor of size (2, `world_size` * `ne`). The
        rows are (in order):
        output splits (OUT) and
        output offsets (OUT).
   *  - `group_name` is the name of the group to use for the collective operation.
  */
  auto input_hdl = c10d::symmetric_memory::rendezvous(input, group_name);
  auto out_hdl = c10d::symmetric_memory::rendezvous(out, group_name);
  auto out_splits_offsets_hdl = c10d::symmetric_memory::rendezvous(out_splits_offsets, group_name);
  c10d::symmetric_memory::rendezvous(in_splits_offsets, group_name);
  int world_size = input_hdl->get_world_size();
  // TODO: world_size is currently limited by the number of elements in a WarpScan.
  constexpr int NUM_TILES = THREADS_PER_BLOCK / A2AV_TILE_SIZE;
  TORCH_CHECK(world_size <= NUM_TILES, "world_size must be smaller than NUM_TILES", NUM_TILES);

  int64_t major_align_val = 0;

  int64_t* out_splits_offsets_ptr = (int64_t*)(out_splits_offsets.mutable_data_ptr());
  int64_t* in_splits_offsets_ptr = (int64_t*)(in_splits_offsets.data_ptr());

  // Shape checks
  TORCH_CHECK(out_splits_offsets.is_contiguous()
      && in_splits_offsets.is_contiguous()
      && input.is_contiguous()
      && out.is_contiguous(),
      "input, out, in_splits_offsets and out_splits_offsets must be contiguous");
  auto out_split_shape = out_splits_offsets.sizes();
  auto in_split_shape = in_splits_offsets.sizes();
  TORCH_CHECK(in_split_shape.size() == 2
      && in_split_shape[0] == 2
      && in_split_shape[1] % world_size == 0,
      "in_splits_offsets must be 2D with 2 rows, "
      "each row must be a multiple of world_size");

  // Consistency checks
  TORCH_CHECK(input.dtype() == out.dtype()
      && input.stride(0) == out.stride(0),
      "input and out must have the same dtype and same stride at dim 0");
  TORCH_CHECK(out_splits_offsets.scalar_type() == at::kLong
      && in_splits_offsets.scalar_type() == at::kLong,
      "splits and offsets must be int64");

  // Number of experts per rank
  int ne = in_split_shape[1] / world_size;
  // TODO: Number of experts per rank is currently limited by the number of elements in a WarpScan.
  TORCH_CHECK(ne <= A2AV_TILE_SIZE, "Number of experts must be smaller than A2AV_TILE_SIZE", A2AV_TILE_SIZE);

  // Set device context for getting the stream and launching kernels below
  auto device = input.device();
  TORCH_CHECK(device.type() == at::DeviceType::CUDA &&
      out.device() == device &&
      in_splits_offsets.device() == device &&
      out_splits_offsets.device() == device,
      "all tensor arguments must be on the same CUDA device");
  c10::cuda::CUDAGuard guard(device);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto& comm = as_nvshmem(input_hdl).get_group_comm().devcomm;

  // Exchange output splits and source offsets
  size_t input_dim0 = input.size(0);
  exchangeSplitAndOffset_2d<true><<<1, THREADS_PER_BLOCK, 0, stream>>>(
      comm,
      in_splits_offsets_ptr,
      sym_buf(out_splits_offsets, as_nvshmem(out_splits_offsets_hdl)),
      ne,
      input_dim0,
      /*rank_is_row_in=*/false);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // CTA Tuning
  // Naive for now, use 1 block per expert.
  // Total number of blocks is limited to 64 (intra-node) or 8 (inter-node).
  int num_blocks = std::min(world_size * ne, world_size > 8 ? 8 : 64);

  // Stride at dim 0
  size_t stride_bytes = input.stride(0) * input.element_size();

  // All to all data exchange. The output has ranks as rows, so
  // minor_size = ne and major_size = world_size.
  allToAllV_2d<<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
      comm,
      sym_buf(input, as_nvshmem(input_hdl)),
      sym_buf(out, as_nvshmem(out_hdl)),
      out_splits_offsets_ptr,
      stride_bytes,
      ne,
      world_size,
      major_align_val,
      /*rank_is_row_out=*/true);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  writeOutputOffsets_2d<<<1, THREADS_PER_BLOCK, 0, stream>>>(
      out_splits_offsets_ptr, ne, world_size, major_align_val);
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
  m.impl("all_to_all_vdev_2d", c10d::nvshmem_extension::all_to_all_vdev_2d);
  m.impl(
      "all_to_all_vdev_2d_offset",
      c10d::nvshmem_extension::all_to_all_vdev_2d_offset);
  m.impl("tile_reduce", c10d::nvshmem_extension::tile_reduce);
  m.impl(
      "multi_root_tile_reduce",
      c10d::nvshmem_extension::multi_root_tile_reduce);
}
