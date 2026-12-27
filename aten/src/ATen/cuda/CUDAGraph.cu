#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/Exceptions.h>
#include <cstdint>

namespace at::cuda {

namespace {

#if !(defined(USE_ROCM)) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
__global__ void set_conditional_handle_kernel(
    cudaGraphConditionalHandle handle,
    const bool* value) {
  cudaGraphSetConditional(handle, *value);
}
#endif

#if !defined(USE_ROCM)

// Byte-granular fill kernel (16 B/thread) used by rewrite_small_memsets.
__global__ __launch_bounds__(kGraphFillBlockSize, 8) void graph_fill_16B_kernel(
    uint8_t* __restrict__ dst,
    uint8_t value,
    uint64_t nbytes) {
  const uint32_t v32 = static_cast<uint32_t>(value) * 0x01010101u;
  const uint4 v16 = make_uint4(v32, v32, v32, v32);
  const uint32_t prefix = static_cast<uint32_t>(
      (16u - (reinterpret_cast<uintptr_t>(dst) & 15u)) & 15u);
  if (blockIdx.x == 0 && threadIdx.x < prefix && threadIdx.x < nbytes) {
    dst[threadIdx.x] = value;
  }
  if (nbytes <= prefix) {
    return;
  }
  uint8_t* const d = dst + prefix;
  const uint64_t body = nbytes - prefix;
  const uint64_t nvec = body >> 4;
  const uint64_t idx =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t i = idx; i < nvec; i += stride) {
    reinterpret_cast<uint4*>(d)[i] = v16;
  }
  if (blockIdx.x == 0) {
    const uint64_t rem = nvec << 4;
    if (rem + threadIdx.x < body) {
      d[rem + threadIdx.x] = value;
    }
  }
}

struct __align__(32) u32x8 {
  uint32_t v[8];
};

__device__ __forceinline__ u32x8 ld_256(const void* ptr) {
  u32x8 r;
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12090 && \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile(
      "ld.global.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
        "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr));
#else
  const uint4* p = reinterpret_cast<const uint4*>(ptr);
  const uint4 a = p[0], b = p[1];
  r = {{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}};
#endif
  return r;
}

__device__ __forceinline__ void st_256(void* ptr, const u32x8& r) {
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12090 && \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile(
      "st.global.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
      :
      : "l"(ptr), "r"(r.v[0]), "r"(r.v[1]), "r"(r.v[2]), "r"(r.v[3]),
        "r"(r.v[4]), "r"(r.v[5]), "r"(r.v[6]), "r"(r.v[7]));
#else
  uint4* p = reinterpret_cast<uint4*>(ptr);
  p[0] = make_uint4(r.v[0], r.v[1], r.v[2], r.v[3]);
  p[1] = make_uint4(r.v[4], r.v[5], r.v[6], r.v[7]);
#endif
}

__device__ __forceinline__ uint4
shift_pair(uint4 a, uint4 b, uint32_t word_off, uint32_t bit_shift) {
  uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0;
  if (word_off == 0) {
    w0 = a.x; w1 = a.y; w2 = a.z; w3 = a.w; w4 = b.x;
  } else if (word_off == 1) {
    w0 = a.y; w1 = a.z; w2 = a.w; w3 = b.x; w4 = b.y;
  } else if (word_off == 2) {
    w0 = a.z; w1 = a.w; w2 = b.x; w3 = b.y; w4 = b.z;
  } else {
    w0 = a.w; w1 = b.x; w2 = b.y; w3 = b.z; w4 = b.w;
  }
  if (bit_shift == 0) {
    return make_uint4(w0, w1, w2, w3);
  }
  return make_uint4(
      __funnelshift_r(w0, w1, bit_shift),
      __funnelshift_r(w1, w2, bit_shift),
      __funnelshift_r(w2, w3, bit_shift),
      __funnelshift_r(w3, w4, bit_shift));
}

static_assert(
    (1u << kGraphMemcpyBulkShift) == kGraphMemcpyBlockSize * 128u,
    "bulk block size must be 128 bytes per thread");

// Single-kernel D2D copy for small/medium transfers (<= 2 MiB), specialized by
// bytes per thread (1 << kVecShift: 1B, 4B, or 16B) so profiler traces expose
// bytes/thread directly in the kernel name.
template <uint32_t kVecShift>
__device__ __forceinline__ void graph_memcpy_small_impl(
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ src,
    uint64_t nbytes) {
  const uint64_t idx =
      static_cast<uint64_t>(blockIdx.x) * kGraphMemcpyBlockSize + threadIdx.x;
  if constexpr (kVecShift == 0) {
    if (idx < nbytes) {
      dst[idx] = src[idx];
    }
  } else {
    constexpr uint32_t kAlign = 1u << kVecShift;
    constexpr uint32_t kAlignMask = kAlign - 1u;
    const uint32_t prefix = static_cast<uint32_t>(
        (kAlign - (reinterpret_cast<uintptr_t>(dst) & kAlignMask)) &
        kAlignMask);
    if (blockIdx.x == 0 && threadIdx.x < prefix && threadIdx.x < nbytes) {
      dst[threadIdx.x] = src[threadIdx.x];
    }
    if (nbytes <= prefix) {
      return;
    }
    uint8_t* const d = dst + prefix;
    const uint8_t* const s = src + prefix;
    const uint64_t body = nbytes - prefix;
    const uint64_t nvec = body >> kVecShift;
    if (idx < nvec) {
      if constexpr (kVecShift == 4) {
        reinterpret_cast<uint4*>(d)[idx] =
            reinterpret_cast<const uint4*>(s)[idx];
      } else {
        reinterpret_cast<uint32_t*>(d)[idx] =
            reinterpret_cast<const uint32_t*>(s)[idx];
      }
    }
    if (blockIdx.x == 0) {
      const uint64_t rem = nvec << kVecShift;
      if (rem + threadIdx.x < body) {
        d[rem + threadIdx.x] = s[rem + threadIdx.x];
      }
    }
  }
}

__global__ __launch_bounds__(kGraphMemcpyBlockSize, 8) void
    graph_memcpy_small_1B_kernel(
        uint8_t* __restrict__ dst,
        const uint8_t* __restrict__ src,
        uint64_t nbytes) {
  graph_memcpy_small_impl<0>(dst, src, nbytes);
}

__global__ __launch_bounds__(kGraphMemcpyBlockSize, 8) void
    graph_memcpy_small_4B_kernel(
        uint8_t* __restrict__ dst,
        const uint8_t* __restrict__ src,
        uint64_t nbytes) {
  graph_memcpy_small_impl<2>(dst, src, nbytes);
}

__global__ __launch_bounds__(kGraphMemcpyBlockSize, 8) void
    graph_memcpy_small_16B_kernel(
        uint8_t* __restrict__ dst,
        const uint8_t* __restrict__ src,
        uint64_t nbytes) {
  graph_memcpy_small_impl<4>(dst, src, nbytes);
}

// Single-kernel D2D copy for large transfers (> 2 MiB) with (src - dst) % 16 == 0.
// Wave-0 blocks [0, edge_blocks) copy prefix (<32B) and tail (<32KiB);
// bulk blocks [edge_blocks, ...) copy 128 B/thread (1 << kGraphMemcpyBulkShift).
__global__ __launch_bounds__(kGraphMemcpyBlockSize, 8) void
    graph_memcpy_aligned_128B_kernel(
        uint8_t* __restrict__ dst,
        const uint8_t* __restrict__ src,
        uint64_t nbytes,
        uint64_t num_full_blocks,
        uint32_t edge_blocks) {
  constexpr uint32_t kThreads = kGraphMemcpyBlockSize;
  constexpr uint32_t kStride256 = kThreads * 32u;
  const uint32_t tid = threadIdx.x;
  const uint64_t bid = blockIdx.x;
  const uint32_t prefix = static_cast<uint32_t>(
      (32u - (reinterpret_cast<uintptr_t>(dst) & 31u)) & 31u);
  uint8_t* const d_aligned = dst + prefix;
  const uint8_t* const s_shifted = src + prefix;

  if (bid >= edge_blocks) {
    const uint64_t blk_off = (bid - edge_blocks) << kGraphMemcpyBulkShift;
    if ((reinterpret_cast<uintptr_t>(s_shifted) & 31u) == 0) {
      const uint8_t* sp = s_shifted + blk_off + static_cast<uint64_t>(tid) * 32;
      uint8_t* dp = d_aligned + blk_off + static_cast<uint64_t>(tid) * 32;
#pragma unroll
      for (int k = 0; k < 4; k += 2) {
        u32x8 r0 = ld_256(sp + k * kStride256);
        u32x8 r1 = ld_256(sp + (k + 1) * kStride256);
        st_256(dp + k * kStride256, r0);
        st_256(dp + (k + 1) * kStride256, r1);
      }
    } else {
      const uint4* sp = reinterpret_cast<const uint4*>(s_shifted + blk_off) + tid;
      uint4* dp = reinterpret_cast<uint4*>(d_aligned + blk_off) + tid;
#pragma unroll
      for (int k = 0; k < 8; k += 4) {
        uint4 r0 = sp[(k + 0) * kThreads], r1 = sp[(k + 1) * kThreads];
        uint4 r2 = sp[(k + 2) * kThreads], r3 = sp[(k + 3) * kThreads];
        dp[(k + 0) * kThreads] = r0;
        dp[(k + 1) * kThreads] = r1;
        dp[(k + 2) * kThreads] = r2;
        dp[(k + 3) * kThreads] = r3;
      }
    }
    return;
  }

  if (bid == 0 && tid < prefix) {
    dst[tid] = src[tid];
  }
  const uint64_t bulk_bytes = num_full_blocks << kGraphMemcpyBulkShift;
  const uint64_t tail_bytes = (nbytes - prefix) - bulk_bytes;
  uint8_t* const dt = d_aligned + bulk_bytes;
  const uint8_t* const st = s_shifted + bulk_bytes;
  const uint64_t tail_vecs = tail_bytes >> 4;
  const uint64_t vec_idx = bid * kThreads + tid;
  if (vec_idx < tail_vecs) {
    reinterpret_cast<uint4*>(dt)[vec_idx] =
        reinterpret_cast<const uint4*>(st)[vec_idx];
  }
  if (bid == 0) {
    const uint64_t rem_off = tail_vecs << 4;
    if (rem_off + tid < tail_bytes) {
      dt[rem_off + tid] = st[rem_off + tid];
    }
  }
}

// Single-kernel D2D copy for large transfers (> 2 MiB) with (src - dst) % 16 != 0.
// Uses coalesced 16B loads (4-deep MLP) + __shfl_down_sync + __funnelshift_r +
// aligned 16B stores, zero shared memory, and Wave-0 edge blocks.
__global__ __launch_bounds__(kGraphMemcpyBlockSize, 4) void
    graph_memcpy_misaligned_128B_kernel(
        uint8_t* __restrict__ dst,
        const uint8_t* __restrict__ src,
        uint64_t nbytes,
        uint64_t num_full_blocks,
        uint32_t edge_blocks) {
  constexpr uint32_t kThreads = kGraphMemcpyBlockSize;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint64_t bid = blockIdx.x;
  const uint32_t prefix = static_cast<uint32_t>(
      (16u - (reinterpret_cast<uintptr_t>(dst) & 15u)) & 15u);
  uint8_t* const d_aligned = dst + prefix;
  const uint8_t* const s_shifted = src + prefix;
  const uint32_t byte_off =
      static_cast<uint32_t>(reinterpret_cast<uintptr_t>(s_shifted) & 15u);
  const uint32_t word_off = byte_off >> 2;
  const uint32_t bit_shift = (byte_off & 3u) << 3;

  if (bid >= edge_blocks) {
    const uint64_t blk_off = (bid - edge_blocks) << kGraphMemcpyBulkShift;
    // Align down within the same 16B line (same page/allocation); caller holds
    // >= 16 tail bytes so no load crosses src + nbytes.
    const uint4* sp16 = reinterpret_cast<const uint4*>(
        reinterpret_cast<uintptr_t>(s_shifted + blk_off) &
        ~static_cast<uintptr_t>(15));
    uint4* dp16 = reinterpret_cast<uint4*>(d_aligned + blk_off);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint64_t base = static_cast<uint64_t>(half) * (4 * kThreads) + tid;
      uint4 a0 = sp16[base + 0 * kThreads], a1 = sp16[base + 1 * kThreads];
      uint4 a2 = sp16[base + 2 * kThreads], a3 = sp16[base + 3 * kThreads];
      uint4 e0{}, e1{}, e2{}, e3{};
      if (lane == 31) {
        e0 = sp16[base + 0 * kThreads + 1];
        e1 = sp16[base + 1 * kThreads + 1];
        e2 = sp16[base + 2 * kThreads + 1];
        e3 = sp16[base + 3 * kThreads + 1];
      }
      auto get_b = [lane](uint4 a, uint4 e) {
        uint4 b{
            __shfl_down_sync(0xffffffffu, a.x, 1),
            __shfl_down_sync(0xffffffffu, a.y, 1),
            __shfl_down_sync(0xffffffffu, a.z, 1),
            __shfl_down_sync(0xffffffffu, a.w, 1)};
        return lane == 31 ? e : b;
      };
      dp16[base + 0 * kThreads] =
          shift_pair(a0, get_b(a0, e0), word_off, bit_shift);
      dp16[base + 1 * kThreads] =
          shift_pair(a1, get_b(a1, e1), word_off, bit_shift);
      dp16[base + 2 * kThreads] =
          shift_pair(a2, get_b(a2, e2), word_off, bit_shift);
      dp16[base + 3 * kThreads] =
          shift_pair(a3, get_b(a3, e3), word_off, bit_shift);
    }
    return;
  }

  if (bid == 0 && tid < prefix) {
    dst[tid] = src[tid];
  }
  const uint64_t bulk_bytes = num_full_blocks << kGraphMemcpyBulkShift;
  const uint64_t tail_bytes = (nbytes - prefix) - bulk_bytes;
  uint8_t* const dt = d_aligned + bulk_bytes;
  const uint8_t* const st = s_shifted + bulk_bytes;
  const uint64_t safe_vecs = (tail_bytes > 16) ? ((tail_bytes - 16) >> 4) : 0;
  const uint64_t vec_idx = bid * kThreads + tid;
  if (vec_idx < safe_vecs) {
    const uint4* sp16 = reinterpret_cast<const uint4*>(
        reinterpret_cast<uintptr_t>(st) & ~static_cast<uintptr_t>(15));
    reinterpret_cast<uint4*>(dt)[vec_idx] =
        shift_pair(sp16[vec_idx], sp16[vec_idx + 1], word_off, bit_shift);
  }
  if (bid == 0) {
    const uint64_t rem_off = safe_vecs << 4;
    for (uint64_t i = rem_off + tid; i < tail_bytes; i += kThreads) {
      dt[i] = st[i];
    }
  }
}

#endif // !defined(USE_ROCM)

} // namespace

void CUDAGraph::set_conditional_handle(
    cudaGraphConditionalHandle handle,
    const Tensor& scalar_cuda_pred_tensor) {
#if !(defined(USE_ROCM)) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  set_conditional_handle_kernel<<<1, 1, 0, getCurrentCUDAStream()>>>(
      handle, scalar_cuda_pred_tensor.const_data_ptr<bool>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
  AT_ERROR("not allowed");
  return;
#endif
}

#if !defined(USE_ROCM)
cudaFunction_t get_graph_fill_kernel(c10::DeviceIndex device) {
  CUDAGuard device_guard(device);
  cudaFunction_t fn = nullptr;
  C10_CUDA_CHECK(cudaGetFuncBySymbol(
      &fn, reinterpret_cast<const void*>(&graph_fill_16B_kernel)));
  return fn;
}

CUDAGraphMemcpyKernels get_graph_memcpy_kernels(c10::DeviceIndex device) {
  CUDAGuard device_guard(device);
  auto resolve = [](const void* sym) -> cudaFunction_t {
    cudaFunction_t fn = nullptr;
    C10_CUDA_CHECK(cudaGetFuncBySymbol(&fn, sym));
    return fn;
  };
  return {
      resolve(reinterpret_cast<const void*>(&graph_memcpy_small_1B_kernel)),
      resolve(reinterpret_cast<const void*>(&graph_memcpy_small_4B_kernel)),
      resolve(reinterpret_cast<const void*>(&graph_memcpy_small_16B_kernel)),
      resolve(reinterpret_cast<const void*>(&graph_memcpy_aligned_128B_kernel)),
      resolve(reinterpret_cast<const void*>(
          &graph_memcpy_misaligned_128B_kernel))};
}
#endif // !defined(USE_ROCM)

} // namespace at::cuda
