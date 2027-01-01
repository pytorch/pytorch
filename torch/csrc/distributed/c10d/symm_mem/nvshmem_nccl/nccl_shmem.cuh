#pragma once

// NVSHMEM-style device API built on the NCCL device API.
//
// NVSHMEM addresses remote memory with a pointer into its symmetric heap.
// NCCL addresses it with a window and an offset, so remote references here
// are a SymBuf plus a byte offset. `pe` is a rank of the comm's group. Peers in
// the LSA (NVLink) domain are reached with loads and stores through peer
// pointers; other peers are reached over GIN, issued by one thread per CTA.
// The ordering rules follow NCCL's contrib/niin.

#include <c10/macros/Macros.h>
#include <nccl.h>
#include <nccl_device.h>

namespace c10d::nvshmem_extension::shmem {

// A symmetric buffer as kernels see it: its allocation's window on the
// group's comm, and the buffer's byte offset within that window.
struct SymBuf {
  ncclWindow_t win;
  size_t offset;
};

__device__ __forceinline__ bool is_lsa_peer(ncclDevComm const& comm, int pe) {
  return comm.lsaSize == comm.nRanks ||
      ncclTeamRankIsMember(ncclTeamLsa(comm), ncclTeamWorld(comm), pe);
}

__device__ __forceinline__ bool has_gin(ncclDevComm const& comm) {
  return comm.ginConnectionCount > 0;
}

// Each CTA issues its network operations on one GIN context (one QP per peer)
// so that quiet_block() only has to flush that context.
__device__ __forceinline__ int gin_context(ncclDevComm const& comm) {
  return blockIdx.x % comm.ginContextCount;
}

__device__ __forceinline__ void* local_ptr(SymBuf buf, size_t offset) {
  return ncclGetLocalPointer(buf.win, buf.offset + offset);
}

__device__ __forceinline__ void trap_no_route(int pe) {
  CUDA_KERNEL_ASSERT_PRINTF(
      false, "pe %d is outside the NVLink domain and GIN is unavailable", pe);
}

// Cooperative copy by all threads of the block, 16 bytes per access when both
// ends are 16-byte aligned.
__device__ __forceinline__ void copy_block(
    char* dst,
    const char* src,
    size_t bytes) {
  const size_t stride = blockDim.x;
  if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) &
       15) == 0) {
    constexpr int kUnroll = 4;
    const size_t n16 = bytes / 16;
    auto d = reinterpret_cast<int4*>(dst);
    auto s = reinterpret_cast<const int4*>(src);
    size_t i = threadIdx.x;
    for (; i + (kUnroll - 1) * stride < n16; i += kUnroll * stride) {
      int4 v[kUnroll];
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        v[u] = s[i + u * stride];
      }
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        d[i + u * stride] = v[u];
      }
    }
    for (; i < n16; i += stride) {
      d[i] = s[i];
    }
    dst += n16 * 16;
    src += n16 * 16;
    bytes -= n16 * 16;
  }
  for (size_t i = threadIdx.x; i < bytes; i += stride) {
    dst[i] = src[i];
  }
}

// nvshmem_<T>_p: writes `value` to `pe`'s `dst` at `offset`. Visible to `pe`
// after a following barrier_block() or quiet_block().
template <typename T>
__device__ __forceinline__ void p(
    ncclDevComm const& comm,
    SymBuf dst,
    size_t offset,
    T value,
    int pe) {
  if (is_lsa_peer(comm, pe)) {
    *reinterpret_cast<T*>(
        ncclGetPeerPointer(dst.win, dst.offset + offset, pe)) = value;
  } else if (has_gin(comm)) {
    ncclGin gin(comm, gin_context(comm));
    gin.putValue(
        ncclTeamWorld(comm), pe, dst.win, dst.offset + offset, value);
  } else {
    trap_no_route(pe);
  }
}

// nvshmemx_getmem_nbi_block: copies `bytes` from `pe`'s `src` into this
// rank's `dst`. Every thread of the block must call it. Network transfers
// complete at quiet_block().
__device__ __forceinline__ void getmem_nbi_block(
    ncclDevComm const& comm,
    SymBuf dst,
    size_t dst_offset,
    SymBuf src,
    size_t src_offset,
    size_t bytes,
    int pe) {
  if (is_lsa_peer(comm, pe)) {
    copy_block(
        static_cast<char*>(local_ptr(dst, dst_offset)),
        static_cast<const char*>(
            ncclGetPeerPointer(src.win, src.offset + src_offset, pe)),
        bytes);
  } else if (threadIdx.x == 0) {
    if (has_gin(comm)) {
      ncclGin gin(comm, gin_context(comm));
      gin.get(
          ncclTeamWorld(comm),
          pe,
          src.win,
          src.offset + src_offset,
          dst.win,
          dst.offset + dst_offset,
          bytes);
    } else {
      trap_no_route(pe);
    }
  }
}

// nvshmemx_putmem_nbi_block: copies `bytes` from this rank's `src` into
// `pe`'s `dst`. Every thread of the block must call it. Network transfers
// complete at quiet_block().
__device__ __forceinline__ void putmem_nbi_block(
    ncclDevComm const& comm,
    SymBuf dst,
    size_t dst_offset,
    SymBuf src,
    size_t src_offset,
    size_t bytes,
    int pe) {
  if (is_lsa_peer(comm, pe)) {
    copy_block(
        static_cast<char*>(
            ncclGetPeerPointer(dst.win, dst.offset + dst_offset, pe)),
        static_cast<const char*>(local_ptr(src, src_offset)),
        bytes);
  } else if (threadIdx.x == 0) {
    if (has_gin(comm)) {
      ncclGin gin(comm, gin_context(comm));
      gin.put(
          ncclTeamWorld(comm),
          pe,
          dst.win,
          dst.offset + dst_offset,
          src.win,
          src.offset + src_offset,
          bytes);
    } else {
      trap_no_route(pe);
    }
  }
}

// nvshmem_quiet for one block: completes the block's network transfers and
// makes its stores to peers visible. Every thread of the block must call it.
__device__ __forceinline__ void quiet_block(ncclDevComm const& comm) {
  __syncthreads();
  if (threadIdx.x == 0) {
    if (has_gin(comm)) {
      ncclGin gin(comm, gin_context(comm));
      gin.flush(ncclCoopThread{});
    }
    __threadfence_system();
  }
  __syncthreads();
}

// nvshmemx_barrier_block: synchronizes one CTA on every rank of the comm and
// orders the writes issued before it. CTAs that may run at the same time on
// one comm must use different `slot`s (< kMaxBarrierSlots).
__device__ __forceinline__ void barrier_block(
    ncclDevComm const& comm,
    int slot) {
  ncclCoopCta coop;
  if (comm.lsaSize == comm.nRanks) {
    ncclLsaBarrierSession<ncclCoopCta> bar(
        coop, comm, ncclTeamLsa(comm), comm.lsaBarrier, slot);
    bar.sync(coop, cuda::memory_order_acq_rel);
  } else if (has_gin(comm)) {
    // Fence every GIN context, since CTAs spread their transfers over them.
    ncclGinBarrierSession<ncclCoopCta> bar(
        coop, ncclGinAllContexts(comm), ncclTeamTagWorld{}, slot);
    bar.sync(
        coop,
        cuda::memory_order_acq_rel,
        ncclGinFenceLevel::Put | ncclGinFenceLevel::Get);
  } else {
    trap_no_route(-1);
  }
}

} // namespace c10d::nvshmem_extension::shmem
