#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/Context.h>
#include <ATen/Dispatch.h>
#include <ATen/Dispatch_v2.h>
#include <ATen/ceil_div.h>
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/cuda/CachingHostAllocator.h>
#include <ATen/cuda/detail/ROCmArch.h>
#include <ATen/cuda/PeerToPeerAccess.h>
#include <ATen/detail/CUDAHooksInterface.h>
#include <ATen/native/Copy.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/cuda/Loops.cuh>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#else
#include <ATen/ops/empty_like.h>
#endif

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/CallOnce.h>
#include <ATen/cuda/CUDAGraphsUtils.cuh>

#include <array>

#if defined(CUDA_VERSION) && CUDA_VERSION >= 13000
#include <cuda_fp8.h>
#include <limits>
#endif

namespace at::native {

namespace {

// Initial pool size for CUDA events per device.
constexpr size_t kInitialEventPoolSize = 8;

at::cuda::CUDAEventPool::Event getEventFromPool(const at::DeviceIndex device_idx) {
  // Pre-populate the pool with events to avoid stalls in creating events
  static auto* event_pool = new at::cuda::CUDAEventPool(kInitialEventPoolSize);
  return event_pool->get(device_idx);
}

#ifdef USE_ROCM
// On gfx1250, hipMemcpyAsync device-to-device is lowered to the ROCclr
// copyBuffer blit, which is slower than the vectorized elementwise copy kernel
// for large copies but faster for small ones (kernel launch cost). The
// crossover was measured on MI455X-A0 (gfx1250-strict) with 16-byte aligned
// buffers; copies of at least this many bytes use the kernel.
constexpr int64_t kGfx1250ElementwiseCopyMinBytes = 8 << 20;
constexpr uintptr_t kGfx1250ElementwiseCopyAlignment = 16;

// Dtypes that were benchmarked and that direct_copy_kernel_cuda dispatches
// unconditionally. Everything else (quantized, sub-byte shell, bits, float8,
// float4) stays on memcpyAsync, which does not depend on the dtype.
inline bool gfx1250ElementwiseCopyDtype(ScalarType t) {
  return isIntegralType(t, /*includeBool=*/true) || isComplexType(t) ||
      t == kFloat || t == kDouble || t == kHalf || t == kBFloat16;
}
#endif

} // namespace

void neg_kernel_cuda(TensorIteratorBase &iter);
void conj_kernel_cuda(TensorIteratorBase &iter);

template <typename SrcT, typename DstT>
void converting_copy_kernel_cuda(TensorIteratorBase &iter) {
    gpu_kernel_nocast(iter, [] GPU_LAMBDA(SrcT value) {
        return static_cast<DstT>(value);
    });
}

template <typename SrcT>
struct ConvertToFloat8E4M3fnOp {
  __device__ __forceinline__ Float8_e4m3fn operator()(SrcT value) const {
#if defined(CUDA_VERSION) && CUDA_VERSION >= 13000 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __nv_fp8_storage_t x;
    if constexpr (std::is_same_v<SrcT, float>) {
      x = __nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
    } else if constexpr (std::is_same_v<SrcT, Half>) {
      x = __nv_cvt_halfraw_to_fp8(static_cast<__half>(value), __NV_SATFINITE, __NV_E4M3);
    } else if constexpr (std::is_same_v<SrcT, BFloat16>) {
      x = __nv_cvt_bfloat16raw_to_fp8(static_cast<__nv_bfloat16>(value), __NV_SATFINITE, __NV_E4M3);
    } else {
      x = __nv_cvt_float_to_fp8(static_cast<float>(value), __NV_SATFINITE, __NV_E4M3);
    }
    return Float8_e4m3fn(x, Float8_e4m3fn::from_bits());
#else
    return Float8_e4m3fn(value);
#endif
  }
};

// e5m2 intrinsics are correct but slower; only used for float on Blackwell
// to work around the ptxas subnormal codegen bug.
struct ConvertFloatToFloat8E5M2Op {
  __device__ __forceinline__ Float8_e5m2 operator()(float value) const {
#if defined(CUDA_VERSION) && CUDA_VERSION >= 13020 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    auto x = __nv_cvt_float_to_fp8(value, __NV_NOSAT, __NV_E5M2);
    return Float8_e5m2(x, Float8_e5m2::from_bits());
#else
    return Float8_e5m2(value);
#endif
  }
};

void float8_copy_kernel_cuda(TensorIteratorBase &iter) {
  ScalarType dtype = iter.dtype(0);
  ScalarType other_dtype = iter.dtype(1);
  if (dtype == kFloat8_e4m3fn) {
    switch (other_dtype) {
      case kFloat:
         gpu_kernel_nocast(iter, ConvertToFloat8E4M3fnOp<float>{});
         break;
      case kHalf:
         gpu_kernel_nocast(iter, ConvertToFloat8E4M3fnOp<Half>{});
         break;
      case kBFloat16:
         gpu_kernel_nocast(iter, ConvertToFloat8E4M3fnOp<BFloat16>{});
         break;
      default:
        gpu_kernel(iter, [] GPU_LAMBDA(Float8_e4m3fn x) { return x; });
        break;
    }
  } else if (dtype == kFloat8_e5m2) {
    switch (other_dtype) {
      case kFloat:
         gpu_kernel_nocast(iter, ConvertFloatToFloat8E5M2Op{});
         break;
      case kHalf:
         converting_copy_kernel_cuda<Half, Float8_e5m2>(iter);
         break;
      case kBFloat16:
         converting_copy_kernel_cuda<BFloat16, Float8_e5m2>(iter);
         break;
      default:
         gpu_kernel(iter, [] GPU_LAMBDA(Float8_e5m2 x) { return x; });
         break;
    }
  } else if (dtype == kFloat8_e4m3fnuz) {
    switch (other_dtype) {
      case kFloat:
         converting_copy_kernel_cuda<float, Float8_e4m3fnuz>(iter);
         break;
      case kHalf:
         converting_copy_kernel_cuda<Half, Float8_e4m3fnuz>(iter);
         break;
      case kBFloat16:
         converting_copy_kernel_cuda<BFloat16, Float8_e4m3fnuz>(iter);
         break;
      default:
        gpu_kernel(iter, [] GPU_LAMBDA(Float8_e4m3fnuz x) { return x; });
        break;
    }
  } else if (dtype == kFloat8_e5m2fnuz) {
    switch (other_dtype) {
      case kFloat:
         converting_copy_kernel_cuda<float, Float8_e5m2fnuz>(iter);
         break;
      case kHalf:
         converting_copy_kernel_cuda<Half, Float8_e5m2fnuz>(iter);
         break;
      case kBFloat16:
         converting_copy_kernel_cuda<BFloat16, Float8_e5m2fnuz>(iter);
         break;
      default:
         gpu_kernel(iter, [] GPU_LAMBDA(Float8_e5m2fnuz x) { return x; });
         break;
    }
  } else if (dtype == kFloat8_e8m0fnu) {
    // TODO(#146647): clean this up, too much copy-pasta
    switch (other_dtype) {
      case kFloat:
         converting_copy_kernel_cuda<float, Float8_e8m0fnu>(iter);
         break;
      case kHalf:
         converting_copy_kernel_cuda<Half, Float8_e8m0fnu>(iter);
         break;
      case kBFloat16:
         converting_copy_kernel_cuda<BFloat16, Float8_e8m0fnu>(iter);
         break;
      default:
         gpu_kernel(iter, [] GPU_LAMBDA(Float8_e8m0fnu x) { return x; });
         break;
    }
  } else if (dtype == kFloat8_e5m3fnu) {
    switch (other_dtype) {
      case kFloat:
         converting_copy_kernel_cuda<float, Float8_e5m3fnu>(iter);
         break;
      case kHalf:
         converting_copy_kernel_cuda<Half, Float8_e5m3fnu>(iter);
         break;
      case kBFloat16:
         converting_copy_kernel_cuda<BFloat16, Float8_e5m3fnu>(iter);
         break;
      default:
         gpu_kernel(iter, [] GPU_LAMBDA(Float8_e5m3fnu x) { return x; });
         break;
    }
  } else {
    TORCH_CHECK(false, "This supposed to be called only for Float8 types");
  }
}

#ifdef USE_ROCM
namespace {

// Copies of fewer elements are launch-bound. The kernels below are faster there
// too, but their launches cost more host time than the generic kernel's, so
// such copies keep the generic path.
constexpr int64_t kRocmCopyMinNumel = int64_t{1} << 21;
// Bytes per destination store of strided_gather_copy_kernel, the widest global
// store (memory::aligned_vector).
constexpr int kStridedGatherCopyVectorBytes = 16;
// The gather beats the generic kernel on gfx1250 only for source strides of at
// most this many bytes, and from about this many elements per CU (2^21 on 96
// CUs, 2^22 on 192).
constexpr int64_t kStridedGatherCopyMaxSrcStride = 4;
constexpr int64_t kStridedGatherCopyMinNumelPerCU = (int64_t{1} << 21) / 96;

// The smallest copy that takes strided_gather_copy_kernel on the device, or 0 if
// the device is not gfx1250.
int64_t strided_gather_copy_min_numel(c10::DeviceIndex device_index) {
  TORCH_INTERNAL_ASSERT(device_index >= 0 && device_index < C10_COMPILE_TIME_MAX_GPUS);
  static std::array<c10::once_flag, C10_COMPILE_TIME_MAX_GPUS> once_flags;
  static std::array<int64_t, C10_COMPILE_TIME_MAX_GPUS> results{};
  c10::call_once(once_flags[device_index], [device_index] {
    if (at::cuda::detail::is_gfx1250(device_index)) {
      results[device_index] = std::max(
          kRocmCopyMinNumel,
          kStridedGatherCopyMinNumelPerCU * at::cuda::getDeviceProperties(device_index)->multiProcessorCount);
    }
  });
  return results[device_index];
}

// Each thread gathers one destination vector of vec elements, read src_stride
// bytes apart in the source, and writes it with one 16-byte store. offsets
// gives the destination vector's offset and the source offset of its first
// element. In a 1-D copy the last vector may be partial.
template <typename T, int vec>
C10_LAUNCH_BOUNDS_1(num_threads())
__global__ void strided_gather_copy_kernel(char* dst, const char* src, OffsetCalculator<2> offsets, uint32_t num_vectors, uint32_t numel, uint32_t src_stride) {
#if defined(__gfx1250__) || defined(__gfx1250_strict__) || defined(__SPIRV__)
  const uint32_t vec_idx = blockIdx.x * num_threads() + threadIdx.x;
  if (vec_idx >= num_vectors) {
    return;
  }
  const auto offset = offsets.get(vec_idx);
  const char* src_first = src + offset[1];
  T* dst_first = reinterpret_cast<T*>(dst + offset[0]);
  const uint32_t remaining = numel - vec_idx * vec;
  if (remaining >= vec) {
    memory::aligned_vector<T, vec> v;
#pragma unroll
    for (int j = 0; j < vec; j++) {
      v.val[j] = *reinterpret_cast<const T*>(src_first + j * src_stride);
    }
    *reinterpret_cast<memory::aligned_vector<T, vec>*>(dst_first) = v;
  } else {
    for (uint32_t j = 0; j < remaining; j++) {
      dst_first[j] = *reinterpret_cast<const T*>(src_first + j * src_stride);
    }
  }
#else
  CUDA_KERNEL_ASSERT_MSG(
      false,
      "Fatal! strided_gather_copy_kernel supports only gfx1250. "
      "Please report an issue on GitHub.");
#endif
}

// True for a same-dtype (not bool) copy on one device, without shared storage
// and 32-bit indexable, of at least min_numel 1-, 2- or 4-byte elements, whose
// destination is contiguous along the inner dim with every destination vector
// 16-byte aligned while the source is strided along it with a non-negative
// inner stride of at most kStridedGatherCopyMaxSrcStride bytes (a strided slice
// of a narrow type, an inner-dim broadcast). Bool is excluded because raw
// element moves skip bool normalization (NOTE [Loading boolean values]); copies
// with a contiguous source row are left to maybe_strided_chunk_copy and the
// generic kernels. A single 4-byte element broadcast to the whole copy (1-D,
// source stride 0) is left to the generic kernel, which is faster for it on 192
// CUs up to 2^23 elements.
bool can_use_strided_gather_copy(TensorIteratorBase& iter, int64_t min_numel) {
  const int ndim = iter.ndim();
  const int64_t element_size = iter.element_size(0);
  if (ndim == 0 || ndim > MAX_DIMS || iter.numel() < min_numel || iter.dtype(0) != iter.dtype(1) ||
      iter.dtype(0) == kBool || iter.device(0) != iter.device(1) ||
      iter.tensor_base(0).is_alias_of(iter.tensor_base(1)) || !iter.can_use_32bit_indexing()) {
    return false;
  }
  if (element_size != 1 && element_size != 2 && element_size != 4) {
    return false;
  }
  const int64_t src_stride = iter.strides(1)[0];
  if (iter.strides(0)[0] != element_size || src_stride == element_size || src_stride < 0 ||
      src_stride > kStridedGatherCopyMaxSrcStride || (src_stride == 0 && element_size == 4 && ndim == 1)) {
    return false;
  }
  // The base pointer always; for N-D copies also the row length and every
  // outer destination stride.
  uint64_t alignment = reinterpret_cast<uintptr_t>(iter.data_ptr(0));
  if (ndim > 1) {
    alignment |= iter.shape()[0] * element_size;
    for (int d = 1; d < ndim; ++d) {
      if (iter.shape()[d] > 1) {
        alignment |= iter.strides(0)[d];
      }
    }
  }
  return alignment % kStridedGatherCopyVectorBytes == 0;
}

// Requires can_use_strided_gather_copy(iter, min_numel).
void launch_strided_gather_copy_kernel(TensorIteratorBase& iter) {
  const auto launch = [&](auto element) {
    using T = decltype(element);
    constexpr int vec = kStridedGatherCopyVectorBytes / sizeof(T);
    const int64_t src_stride = iter.strides(1)[0];
    const int64_t numel = iter.numel();
    // 1-D: one row of numel elements, the last vector possibly partial.
    const int64_t vecs_per_row = iter.ndim() == 1 ? at::ceil_div<int64_t>(numel, vec) : iter.shape()[0] / vec;
    const int64_t num_vectors = vecs_per_row * (numel / iter.shape()[0]);
    // The iterator's byte offsets, except dim 0 counts vectors instead of elements.
    auto offsets = make_offset_calculator<2>(iter);
    offsets.sizes_[0] = at::cuda::detail::IntDivider<uint32_t>(vecs_per_row);
    offsets.strides_[0][0] = kStridedGatherCopyVectorBytes;
    offsets.strides_[0][1] = vec * src_stride;
    const int64_t grid = at::ceil_div<int64_t>(num_vectors, num_threads());
    strided_gather_copy_kernel<T, vec><<<grid, num_threads(), 0, at::cuda::getCurrentCUDAStream()>>>(
        static_cast<char*>(iter.data_ptr(0)), static_cast<const char*>(iter.data_ptr(1)), offsets,
        static_cast<uint32_t>(num_vectors), static_cast<uint32_t>(numel), static_cast<uint32_t>(src_stride));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };
  switch (iter.element_size(0)) {
    case 1: launch(uint8_t{}); break;
    case 2: launch(uint16_t{}); break;
    default: launch(uint32_t{}); break;
  }
}

// gfx1250 only: on other ROCm GPUs the generic kernels win at these strides.
// The kernels run on the source device (copy_device_to_device launches there).
bool maybe_strided_gather_copy(TensorIteratorBase& iter) {
  const int64_t min_numel = strided_gather_copy_min_numel(iter.device(1).index());
  if (min_numel == 0 || !can_use_strided_gather_copy(iter, min_numel)) {
    return false;
  }
  launch_strided_gather_copy_kernel(iter);
  return true;
}

// For these pairs the statically typed copy beats the generic dynamic-cast copy
// on ROCm GPUs, except when the source is read with a large inner stride (a
// transposed source, a strided slice of a wide type), so it is taken only for
// an inner source stride of at most kRocmTypedCopyMaxInnerStride bytes
// (contiguous or offset sources, e.g. [:, ::2] of 1-, 2- or 4-byte types).
// static_cast is the conversion the generic path applies to these pairs
// (c10::convert); bool loads still normalize to 0/1.
constexpr int64_t kRocmTypedCopyMaxInnerStride = 8;

// Requires iter.numel() >= kRocmCopyMinNumel.
bool maybe_rocm_typed_converting_copy(TensorIteratorBase& iter) {
  if (iter.strides(1)[0] > kRocmTypedCopyMaxInnerStride) {
    return false;
  }
  const ScalarType dtype = iter.dtype(0);
  const ScalarType src_dtype = iter.dtype(1);
  if (src_dtype == kBool) {
    switch (dtype) {
      case kByte: converting_copy_kernel_cuda<bool, uint8_t>(iter); return true;
      case kChar: converting_copy_kernel_cuda<bool, int8_t>(iter); return true;
      case kShort: converting_copy_kernel_cuda<bool, int16_t>(iter); return true;
      case kInt: converting_copy_kernel_cuda<bool, int32_t>(iter); return true;
      case kHalf: converting_copy_kernel_cuda<bool, Half>(iter); return true;
      case kBFloat16: converting_copy_kernel_cuda<bool, BFloat16>(iter); return true;
      case kFloat: converting_copy_kernel_cuda<bool, float>(iter); return true;
      default: return false;
    }
  }
  if (src_dtype == kChar && dtype == kBFloat16) {
    converting_copy_kernel_cuda<int8_t, BFloat16>(iter);
  } else if (src_dtype == kChar && dtype == kHalf) {
    converting_copy_kernel_cuda<int8_t, Half>(iter);
  } else if (src_dtype == kBFloat16 && dtype == kHalf) {
    converting_copy_kernel_cuda<BFloat16, Half>(iter);
  } else if (src_dtype == kHalf && dtype == kBFloat16) {
    converting_copy_kernel_cuda<Half, BFloat16>(iter);
  } else if (src_dtype == kLong && dtype == kInt) {
    converting_copy_kernel_cuda<int64_t, int32_t>(iter);
  } else if (src_dtype == kLong && dtype == kFloat) {
    converting_copy_kernel_cuda<int64_t, float>(iter);
  } else if (src_dtype == kFloat && dtype == kLong) {
    converting_copy_kernel_cuda<float, int64_t>(iter);
  } else if (src_dtype == kFloat && dtype == kInt) {
    converting_copy_kernel_cuda<float, int32_t>(iter);
  } else {
    return false;
  }
  return true;
}

} // namespace
#endif

// TODO: We probably can use the opaque type trick to avoid creating duplicate
// kernels for equivalent bit lengths
void direct_copy_kernel_cuda(TensorIteratorBase &iter) {
#ifdef USE_ROCM
  if (iter.numel() >= kRocmCopyMinNumel &&
      (maybe_strided_gather_copy(iter) || maybe_rocm_typed_converting_copy(iter))) {
    return;
  }
#endif
  ScalarType dtype = iter.dtype(0);
  if (isQIntType(dtype)) {
    AT_DISPATCH_QINT_TYPES(dtype, "copy_", [&] {
      gpu_kernel(iter, [] GPU_LAMBDA(scalar_t x) { return x; });
    });
  } else if (isFloat8Type(dtype)) {
     float8_copy_kernel_cuda(iter);
  } else if (iter.dtype(1) == kFloat && (dtype == kBFloat16 || dtype == kHalf)) {
     if (dtype == kBFloat16) {
       converting_copy_kernel_cuda<float, BFloat16>(iter);
     } else {
       converting_copy_kernel_cuda<float, Half>(iter);
     }
  }
  else if ((iter.dtype(1) == kBFloat16 || iter.dtype(1) == kHalf) && dtype == kFloat) {
    if (iter.dtype(1) == kBFloat16) {
      converting_copy_kernel_cuda<BFloat16, float>(iter);
    } else {
      converting_copy_kernel_cuda<Half, float>(iter);
    }
  }
  else if (iter.dtype(1) == kInt && dtype == kLong) {
    converting_copy_kernel_cuda<int32_t, int64_t>(iter);
  }
  else if (iter.dtype(1) == kBool && dtype == kLong) {
    converting_copy_kernel_cuda<bool, int64_t>(iter);
  }
  else if (iter.dtype(1) == kBool && dtype == kDouble) {
    converting_copy_kernel_cuda<bool, double>(iter);
  }
  else if (isBitsType(dtype)) {
    TORCH_CHECK(dtype == iter.dtype(1), "copy_() does not support casting "
      "bits types to different bits types. Source dtype is ", iter.dtype(1), "target dtype is ", dtype);
    AT_DISPATCH_BIT_TYPES(dtype, "copy_", [&] {
      gpu_kernel_nocast(iter, [] GPU_LAMBDA(scalar_t x) { return x; });
    });
  } else if (dtype == ScalarType::Float4_e2m1fn_x2) {
    TORCH_CHECK(dtype == iter.dtype(1), "copy_() does not support casting "
      "Float4_e2m1fn_x2 to different types. Source dtype is ", iter.dtype(1), "target dtype is ", dtype);
    gpu_kernel_nocast(iter, [] GPU_LAMBDA(Float4_e2m1fn_x2 x) { return x; });
  } else {
    AT_DISPATCH_V2(
        dtype, "copy_", AT_WRAP([&] {
          gpu_kernel(iter, [] GPU_LAMBDA(scalar_t x) { return x; });
    }), AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX), kHalf, kBool, kBFloat16, kComplexHalf, kBComplex32, AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES));
  }
}

void neg_conj_kernel_cuda(TensorIteratorBase &iter) {
  AT_DISPATCH_COMPLEX_TYPES(iter.common_dtype(), "neg_conj_cuda", [&] {
    gpu_kernel(iter, [] GPU_LAMBDA(scalar_t x) { return -std::conj(x); });
  });
}

using namespace at::cuda;

namespace {

constexpr int kTransposeTile = 32;
constexpr int kTransposeRows = 8;
constexpr int kTransposeFp32Tile = 64;
// Vectorized tiles move 16 bytes per thread per access: four 32-bit words,
// each holding one fp32 or several packed 1- or 2-byte elements.
constexpr int kTransposeWordSize = sizeof(uint32_t);
constexpr int kTransposeAccessSize = 4;
constexpr int kTransposeVecBytes = kTransposeWordSize * kTransposeAccessSize;
// Batched slices with fewer useful elements per block than this leave most
// of a tile idle and lose to the generic kernel (measured on H100 for 1-, 2-,
// 4- and 8-byte types). Narrower types need more elements to amortize a
// vectorized tile; their 32x32 scalar tile only wins when nearly full. A
// slice row or column under 16 elements never wins.
constexpr int kTransposeMinSliceDim = 16;
inline int64_t transpose_min_elements_per_block(int64_t element_size, bool vectorized) {
  if (element_size <= 2) return vectorized ? (element_size == 1 ? 1024 : 768) : 896;
  return 512;
}

// Shared-memory banks are 4 bytes wide, so what must be coprime with 32 is
// the tile row stride measured in 32-bit words, not in elements. Padding by
// one element only achieves that for 4-byte types; 1- and 2-byte types need
// a wider pad. For 8-byte types a warp's access splits into two 16-lane
// phases that already cover all 32 banks.
template <typename T>
struct TransposeTilePad {
  static constexpr int value = sizeof(T) == 1 ? 4    // 36 B = 9 words
                             : sizeof(T) == 2 ? 2    // 68 B = 17 words
                                              : 1;   // 4 B: 33 words
};

// Slice index -> {dst, src} offsets over the dims that are not transposed.
// Like OffsetCalculator, but with 32-bit divisors (num_slices < 2^31, see the
// launch check) and 64-bit strides, so the per-block divide stays cheap while
// offsets cannot overflow.
struct TransposeSliceOffsets {
  int dims;
  at::cuda::detail::IntDivider<uint32_t> sizes[MAX_DIMS];
  int64_t strides[MAX_DIMS][2];

  // A plain runtime loop: unrolling over MAX_DIMS with a runtime break (as
  // OffsetCalculator does) costs every block the full predicated chain, which
  // is measurable on small scalar tiles and pure waste for 2D (dims == 0).
  C10_HOST_DEVICE std::array<int64_t, 2> get(uint32_t idx) const {
    std::array<int64_t, 2> off{0, 0};
    for (int d = 0; d < dims; ++d) {
      const auto dm = sizes[d].divmod(idx);
      idx = dm.div;
      off[0] += dm.mod * strides[d][0];
      off[1] += dm.mod * strides[d][1];
    }
    return off;
  }
};

// A set of 2D transposes, one per slice s in [0, num_slices):
// dst_s[x][y] = src_s[y][x], with the slice bases given by `outer`.
// num_slices == 1 is the plain 2D transpose. All sizes and strides are in
// elements of the kernel's T (words for the packed 1- and 2-byte instantiations).
struct TransposeCopyArgs {
  int64_t width;        // elements per src row == rows of dst
  int64_t height;       // rows of src == elements per dst row
  int64_t src_pitch;    // elements between consecutive src rows
  int64_t dst_pitch;    // elements between consecutive dst rows
  uint32_t num_slices;  // product of the outer dims
  TransposeSliceOffsets outer;
};

// kBatched == false is the plain 2D transpose with blockIdx.y as the tile row;
// any per-block slice math there, even a never-taken loop, measurably slows
// small scalar-tile transposes (latency-bound, so it adds to every block).
template <typename T, bool kBatched, int kVectorSize = 1, int kAccessSize = 1, int kTileSize = kTransposeTile>
__global__ void transpose_copy_tiled_kernel(const T* __restrict__ src, T* __restrict__ dst, TransposeCopyArgs a) {
  __shared__ T tile[kVectorSize][kTileSize][kTileSize + TransposeTilePad<T>::value];
  using Vec = memory::aligned_vector<T, kAccessSize>;
  constexpr int rows = kTransposeRows * kAccessSize;
  const int64_t width = a.width;
  const int64_t height = a.height;
  const int64_t src_pitch = a.src_pitch;
  const int64_t dst_pitch = a.dst_pitch;

  int64_t by = blockIdx.y;
  const T* __restrict__ src_b = src;
  T* __restrict__ dst_b = dst;
  if constexpr (kBatched) {
    // (slice, tile row) pairs are flattened over gridDim.y x gridDim.z, since
    // each is capped at 65535; blocks past the end only occur in the last z
    // slab. The launch check guarantees tiles_y * num_slices < 2^31.
    const uint32_t tiles_y = at::ceil_div<int64_t>(height, kTileSize);
    const uint32_t t = blockIdx.z * gridDim.y + blockIdx.y;
    if (t >= tiles_y * a.num_slices) return;
    by = t % tiles_y;
    const auto slice = a.outer.get(t / tiles_y);
    src_b += slice[1];
    dst_b += slice[0];
  }
  #pragma unroll
  for (int col = 0; col < kTileSize; col += kTransposeTile) {
    const int64_t x = static_cast<int64_t>(blockIdx.x) * kTileSize + threadIdx.x * kAccessSize + col;
    const int64_t y = by * kTileSize + threadIdx.y;

    #pragma unroll
    for (int j = 0; j < kTileSize; j += rows) {
      if (x < width && (y + j) < height) {
        Vec inputs[kVectorSize];
        #pragma unroll
        for (int i = 0; i < kVectorSize; ++i) {
          inputs[i] = *reinterpret_cast<const Vec*>(
              src_b + ((y + j) * kVectorSize + i) * src_pitch + x);
        }
        // Transpose each packed 2x2 or 4x4 block in registers. Separate
        // padded planes keep both shared-memory accesses bank-conflict free.
        #pragma unroll
        for (int k = 0; k < kAccessSize; ++k) {
          T values[kVectorSize];
          #pragma unroll
          for (int i = 0; i < kVectorSize; ++i) {
            values[i] = inputs[i].val[k];
          }
          // Lanes are numbered from the least significant 16 bits / byte.
          // 2x2 (two 16-bit lanes per word): [a0 a1], [b0 b1] -> [a0 b0], [a1 b1].
          // 4x4 (four bytes per word): first interleave word pairs into 16-bit
          // lane pairs, then interleave those, so row i of the output holds
          // byte i of each input word: [a_i b_i c_i d_i].
          if constexpr (kVectorSize == 2) {
            const auto a = values[0];
            const auto b = values[1];
            values[0] = __byte_perm(a, b, 0x5410);
            values[1] = __byte_perm(a, b, 0x7632);
          } else if constexpr (kVectorSize == 4) {
            const auto a = __byte_perm(values[0], values[1], 0x5140);
            const auto b = __byte_perm(values[0], values[1], 0x7362);
            const auto c = __byte_perm(values[2], values[3], 0x5140);
            const auto d = __byte_perm(values[2], values[3], 0x7362);
            values[0] = __byte_perm(a, c, 0x5410);
            values[1] = __byte_perm(a, c, 0x7632);
            values[2] = __byte_perm(b, d, 0x5410);
            values[3] = __byte_perm(b, d, 0x7632);
          }
          #pragma unroll
          for (int i = 0; i < kVectorSize; ++i) {
            tile[i][threadIdx.y + j][col + threadIdx.x * kAccessSize + k] = values[i];
          }
        }
      }
    }
  }
  __syncthreads();

  #pragma unroll
  for (int col = 0; col < kTileSize; col += kTransposeTile) {
    const int64_t x = by * kTileSize + threadIdx.x * kAccessSize + col;
    const int64_t y = static_cast<int64_t>(blockIdx.x) * kTileSize + threadIdx.y;

    #pragma unroll
    for (int j = 0; j < kTileSize; j += rows) {
      if (x < height && (y + j) < width) {
        #pragma unroll
        for (int i = 0; i < kVectorSize; ++i) {
          Vec output;
          #pragma unroll
          for (int k = 0; k < kAccessSize; ++k) {
            output.val[k] = tile[i][col + threadIdx.x * kAccessSize + k][threadIdx.y + j];
          }
          *reinterpret_cast<Vec*>(dst_b + ((y + j) * kVectorSize + i) * dst_pitch + x) = output;
        }
      }
    }
  }
}

// Vectorized tiles run on 32-bit words (1- and 2-byte types packed); scalar
// tiles run on the tensor's own element type.
template <bool kBatched>
void launch_tiled_transpose(int64_t element_size, bool vectorized, dim3 grid, dim3 block,
                            cudaStream_t stream, const void* src, void* dst, const TransposeCopyArgs& args) {
  if (vectorized) {
    if (element_size == 1) {
      transpose_copy_tiled_kernel<uint32_t, kBatched, 4, kTransposeAccessSize><<<grid, block, 0, stream>>>(static_cast<const uint32_t*>(src), static_cast<uint32_t*>(dst), args);
    } else if (element_size == 2) {
      transpose_copy_tiled_kernel<uint32_t, kBatched, 2, kTransposeAccessSize><<<grid, block, 0, stream>>>(static_cast<const uint32_t*>(src), static_cast<uint32_t*>(dst), args);
    } else {
      transpose_copy_tiled_kernel<uint32_t, kBatched, 1, kTransposeAccessSize, kTransposeFp32Tile><<<grid, block, 0, stream>>>(static_cast<const uint32_t*>(src), static_cast<uint32_t*>(dst), args);
    }
  } else {
    switch (element_size) {
      case 1: transpose_copy_tiled_kernel<uint8_t, kBatched><<<grid, block, 0, stream>>>(static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), args); break;
      case 2: transpose_copy_tiled_kernel<uint16_t, kBatched><<<grid, block, 0, stream>>>(static_cast<const uint16_t*>(src), static_cast<uint16_t*>(dst), args); break;
      case 4: transpose_copy_tiled_kernel<uint32_t, kBatched><<<grid, block, 0, stream>>>(static_cast<const uint32_t*>(src), static_cast<uint32_t*>(dst), args); break;
      case 8: transpose_copy_tiled_kernel<uint64_t, kBatched><<<grid, block, 0, stream>>>(static_cast<const uint64_t*>(src), static_cast<uint64_t*>(dst), args); break;
      default: TORCH_INTERNAL_ASSERT(false, "unsupported element size ", element_size);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// 3-byte elements (copied as [..., 3] byte views, see hasNonPowerOfTwoElementSize)
// have no typed kernel, so tiles are moved as 32-bit words: four elements span
// three words, and each thread transposes a 4x4 block of elements (four src rows
// of three words) in registers. The tile is stored already transposed, so the
// write-out copies whole dst rows. Sizes and strides are in words.
constexpr int kTranspose3ByteTile = 64;  // elements per tile side
constexpr int kTranspose3ByteThreads = (kTranspose3ByteTile / 4) * (kTranspose3ByteTile / 4);

// Word k of transposed row i (element i of each of four src rows, 12 bytes)
// gathers bytes from at most three of the twelve src words (row-major,
// three per row): __byte_perm(w0, w1, s01) assembles the bytes from w0 and
// w1, then __byte_perm(that, w2, s2) merges in the bytes from w2, if any.
struct Transpose3BytePerm {
  int w0 = -1, w1 = -1, w2 = -1;
  unsigned s01 = 0, s2 = 0;
};

__host__ __device__ constexpr Transpose3BytePerm transpose_3byte_perm(int i, int k) {
  Transpose3BytePerm p;
  for (int b = 0; b < 4; ++b) {
    const int m = 4 * k + b;       // byte of the output row
    const int n = 3 * i + m % 3;   // byte within src row m / 3
    const int w = m / 3 * 3 + n / 4;
    const unsigned byte = n % 4;
    if (p.w0 < 0 || p.w0 == w) {
      p.w0 = w;
      p.s01 |= byte << (4 * b);
      p.s2 |= unsigned(b) << (4 * b);
    } else if (p.w1 < 0 || p.w1 == w) {
      p.w1 = w;
      p.s01 |= (4 + byte) << (4 * b);
      p.s2 |= unsigned(b) << (4 * b);
    } else {
      p.w2 = w;
      p.s2 |= (4 + byte) << (4 * b);
    }
  }
  if (p.w1 < 0) p.w1 = p.w0;
  return p;
}

template <bool kBatched>
__global__ void transpose_copy_3byte_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, TransposeCopyArgs a) {
  constexpr int kBlocks = kTranspose3ByteTile / 4;         // 4x4 element blocks per tile side
  constexpr int kRowWords = kTranspose3ByteTile * 3 / 4;   // words per tile row
  // A row stride of 1 mod 8 words keeps the block stores below conflict free.
  __shared__ uint32_t tile[kTranspose3ByteTile][kRowWords + 1];
  const int64_t width = a.width / 3 * 4;  // elements
  const int64_t height = a.height / 3 * 4;

  int64_t by = blockIdx.y;
  const uint32_t* __restrict__ src_b = src;
  uint32_t* __restrict__ dst_b = dst;
  if constexpr (kBatched) {
    const uint32_t tiles_y = at::ceil_div<int64_t>(height, kTranspose3ByteTile);
    const uint32_t t = blockIdx.z * gridDim.y + blockIdx.y;
    if (t >= tiles_y * a.num_slices) return;
    by = t % tiles_y;
    const auto slice = a.outer.get(t / tiles_y);
    src_b += slice[1];
    dst_b += slice[0];
  }

  // A warp covers 8 block columns x 4 block rows: with 4-word row groups and
  // 3-word blocks, its shared-memory stores then hit 32 distinct banks.
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int bx = lane % 8 + 8 * (warp % (kBlocks / 8));
  const int bk = lane / 8 + 4 * (warp / (kBlocks / 8));
  const int64_t x = static_cast<int64_t>(blockIdx.x) * kTranspose3ByteTile + 4 * bx;
  const int64_t y = by * kTranspose3ByteTile + 4 * bk;
  // The launch requires width and height to be multiples of 4, so a block is
  // either fully inside or fully outside the tensor.
  if (x < width && y < height) {
    const uint32_t* __restrict__ p = src_b + y * a.src_pitch + x / 4 * 3;
    uint32_t in[12];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      #pragma unroll
      for (int k = 0; k < 3; ++k) {
        in[3 * r + k] = p[k];
      }
      p += a.src_pitch;
    }
    // Output row i holds element i of each input row.
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      #pragma unroll
      for (int k = 0; k < 3; ++k) {
        const auto perm = transpose_3byte_perm(i, k);
        uint32_t v = __byte_perm(in[perm.w0], in[perm.w1], perm.s01);
        if (perm.w2 >= 0) v = __byte_perm(v, in[perm.w2], perm.s2);
        tile[4 * bx + i][3 * bk + k] = v;
      }
    }
  }
  __syncthreads();

  // Each thread writes one word column of the tile, so the addressing is
  // hoisted out of the loop; the last 256 % 48 threads idle.
  constexpr int kRowsPerPass = kTranspose3ByteThreads / kRowWords;
  const int col = threadIdx.x % kRowWords;
  const int row0 = threadIdx.x / kRowWords;
  const int64_t dst_col = by * kRowWords + col;
  if (row0 >= kRowsPerPass || dst_col >= a.height) return;
  const int64_t rows_left = width - static_cast<int64_t>(blockIdx.x) * kTranspose3ByteTile;
  uint32_t* __restrict__ q = dst_b + (static_cast<int64_t>(blockIdx.x) * kTranspose3ByteTile + row0) * a.dst_pitch + dst_col;
  #pragma unroll
  for (int row = row0; row < kTranspose3ByteTile; row += kRowsPerPass) {
    if (row < rows_left) {
      *q = tile[row][col];
    }
    q += kRowsPerPass * a.dst_pitch;
  }
}

// Recognizes any permuted copy whose contiguous dim differs between src and
// dst: dim 0 is dst-contiguous (TensorIterator orders dims by increasing dst
// stride), some other dim is src-contiguous, and every remaining dim is an
// outer dim with arbitrary strides on both sides. This covers the dense 2D
// transpose, [B, C, L] <- [B, L, C] permutes, and higher-rank permutes that
// move the innermost dim. Permutes that keep the innermost dim have nothing
// to tile and, like any other arrangement, take the generic path.
bool maybe_tiled_transpose_copy(TensorIterator& iter) {
  int ndim = iter.ndim();
  // Two transposed dims; everything else must fit the outer offset table.
  if (ndim < 2 || ndim - 2 > MAX_DIMS) return false;
  // The generic path normalizes bool bytes on load (NOTE [Loading boolean
  // values]); this kernel copies raw bytes, so leave bool to the generic path.
  if (iter.dtype(0) == kBool) return false;
  int64_t element_size = iter.element_size(0);
  if (element_size > 8) return false;

  auto shape = iter.shape();
  auto os = iter.strides(0);   // bytes
  auto is = iter.strides(1);   // bytes
  // 3-byte dtypes are copied as [..., 3] byte views (see copy_), which show up
  // here as a leading size-3 dim dense in both tensors: treat it as one element.
  if (element_size == 1 && ndim > 2 && shape[0] == 3 && os[0] == 1 && is[0] == 1 &&
      iter.device(0) == iter.device(1)) {
    element_size = 3;
    shape = shape.slice(1);
    os = os.slice(1);
    is = is.slice(1);
    --ndim;
  }
  if (os[0] != element_size) return false;
  int tdim = -1;
  for (int d = 1; d < ndim; ++d) {
    if (is[d] == element_size) { tdim = d; break; }
  }
  if (tdim < 0) return false;

  // Kernel convention: src is h rows of w contiguous elements; dst is w rows
  // of h contiguous elements. Rows must not overlap.
  const int64_t h = shape[0];
  const int64_t w = shape[tdim];
  if (os[tdim] < element_size * h || is[0] < element_size * w) return false;

  // Every other dim is an outer dim (byte strides, converted below).
  int64_t outer_sizes[MAX_DIMS], outer_dst[MAX_DIMS], outer_src[MAX_DIMS];
  int num_outer = 0;
  int64_t num_slices = 1;
  for (int d = 1; d < ndim; ++d) {
    if (d == tdim) continue;
    outer_sizes[num_outer] = shape[d];
    outer_dst[num_outer] = os[d];
    outer_src[num_outer] = is[d];
    num_slices *= shape[d];
    ++num_outer;
  }

  const void* sp = iter.tensor(1).const_data_ptr();
  void* dp = iter.tensor(0).mutable_data_ptr();
  if (element_size == 3) {
    // Word tiles need whole 4-element blocks and word-aligned pitches, slice bases and pointers.
    const auto word_aligned = [](int64_t bytes) { return bytes % kTransposeWordSize == 0; };
    if (w % 4 != 0 || h % 4 != 0 || !word_aligned(os[tdim]) || !word_aligned(is[0]) ||
        !std::all_of(outer_dst, outer_dst + num_outer, word_aligned) ||
        !std::all_of(outer_src, outer_src + num_outer, word_aligned) ||
        !word_aligned(reinterpret_cast<uintptr_t>(sp)) || !word_aligned(reinterpret_cast<uintptr_t>(dp))) {
      return false;
    }
  }
  // Vectorized tiles need every row, pitch, slice base and pointer 16-byte aligned.
  const auto aligned = [](int64_t bytes) { return bytes % kTransposeVecBytes == 0; };
  const bool vectorized = element_size <= kTransposeWordSize && element_size != 3 &&
      aligned(w * element_size) && aligned(h * element_size) && aligned(os[tdim]) && aligned(is[0]) &&
      std::all_of(outer_dst, outer_dst + num_outer, aligned) &&
      std::all_of(outer_src, outer_src + num_outer, aligned) &&
      aligned(reinterpret_cast<uintptr_t>(sp)) && aligned(reinterpret_cast<uintptr_t>(dp));
  // Narrow vectorized copies benefit from tiling at smaller sizes.
  const int64_t min_bytes = (vectorized && element_size < kTransposeWordSize) || element_size == 3
      ? (int64_t(256) << 10) : (int64_t(4) << 20);
  if (num_slices * h * w * element_size < min_bytes) return false;

  // One word holds four bytes or two halfwords, giving 128x128 or 64x64 tiles.
  const int64_t unit = vectorized || element_size == 3 ? kTransposeWordSize : element_size;
  const int tile_size = element_size == 3 ? kTranspose3ByteTile
      : vectorized && element_size == kTransposeWordSize
      ? kTransposeFp32Tile : kTransposeTile * (vectorized ? kTransposeWordSize / element_size : 1);
  const int64_t tiles_x = at::ceil_div<int64_t>(w, tile_size);
  const int64_t tiles_y = at::ceil_div<int64_t>(h, tile_size);
  // Measured on batched copies; 2D transposes keep their previous routing
  // (a skinny 2D transpose at 50% tile utilization still beats the generic
  // kernel, so the per-slice rule does not transfer).
  if (num_outer > 0 &&
      (std::min(h, w) < kTransposeMinSliceDim ||
       h * w < transpose_min_elements_per_block(element_size, vectorized) * tiles_x * tiles_y)) {
    return false;
  }

  // Plain 2D transposes map tile rows to gridDim.y directly. Batched copies
  // (and 2D ones with more tile rows than gridDim.y allows) flatten (slice,
  // tile row) pairs over gridDim.y x gridDim.z and index the kernel in 31
  // bits; tile columns take gridDim.x. Anything larger is left to the
  // generic kernel.
  const auto* props = at::cuda::getCurrentDeviceProperties();
  const bool batched = num_outer > 0 || tiles_y > props->maxGridSize[1];
  const int64_t total_y = tiles_y * num_slices;
  const int64_t grid_y = std::min<int64_t>(total_y, props->maxGridSize[1]);
  const int64_t grid_z = batched ? at::ceil_div(total_y, grid_y) : 1;
  // IntDivider<uint32_t> requires divisors <= INT32_MAX, which bounds every outer size.
  if (total_y > std::numeric_limits<int32_t>::max() || tiles_x > props->maxGridSize[0] ||
      grid_z > props->maxGridSize[2]) {
    return false;
  }
  const int access_size = vectorized ? kTransposeAccessSize : 1;
  dim3 block(kTransposeTile / access_size, kTransposeRows * access_size);
  dim3 grid((unsigned)tiles_x, (unsigned)grid_y, (unsigned)grid_z);

  TransposeCopyArgs args{w * element_size / unit, h * element_size / unit,
                         /*src_pitch=*/is[0] / unit, /*dst_pitch=*/os[tdim] / unit,
                         static_cast<uint32_t>(num_slices), {}};
  args.outer.dims = num_outer;
  for (int i = 0; i < num_outer; ++i) {
    args.outer.sizes[i] = at::cuda::detail::IntDivider<uint32_t>(outer_sizes[i]);
    args.outer.strides[i][0] = outer_dst[i] / unit;
    args.outer.strides[i][1] = outer_src[i] / unit;
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  if (element_size == 3) {
    const auto* src_words = static_cast<const uint32_t*>(sp);
    auto* dst_words = static_cast<uint32_t*>(dp);
    if (batched) {
      transpose_copy_3byte_kernel<true><<<grid, kTranspose3ByteThreads, 0, stream>>>(src_words, dst_words, args);
    } else {
      transpose_copy_3byte_kernel<false><<<grid, kTranspose3ByteThreads, 0, stream>>>(src_words, dst_words, args);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (batched) {
    launch_tiled_transpose<true>(element_size, vectorized, grid, block, stream, sp, dp, args);
  } else {
    launch_tiled_transpose<false>(element_size, vectorized, grid, block, stream, sp, dp, args);
  }
  return true;
}

// Below 4 MiB the generic kernel is as fast or faster for fp32 and small permutes (measured on GB300).
constexpr int64_t kStridedCopyMinBytes = int64_t(4) << 20;

// Copies whose innermost dim is contiguous in both tensors but that are not contiguous overall
// (pitched rows, permutes that keep the last dim). Each row is moved as 16-byte chunks, so the
// offset is computed once per chunk instead of once per element.
bool maybe_strided_chunk_copy(TensorIteratorBase& iter) {
  constexpr int64_t kChunkBytes = 16;
  const int ndim = iter.ndim();
  // Raw bytes would skip bool normalization (NOTE [Loading boolean values]).
  // Keep P2P copies on the generic kernel until measured.
  if (ndim > MAX_DIMS || iter.dtype(0) == kBool || iter.device(0) != iter.device(1)) return false;
  // Conservatively exclude shared storage, including disjoint views.
  if (iter.tensor_base(0).is_alias_of(iter.tensor_base(1))) return false;
  const int64_t element_size = iter.element_size(0);
  // A one-element chunk is just the generic kernel.
  if (element_size >= kChunkBytes) return false;
  // Reject empty and 0-dim iterators before reading shape[0].
  if (iter.numel() * element_size < kStridedCopyMinBytes || !iter.has_contiguous_first_dim()) return false;

  // The row bytes, both base addresses and every outer stride must be 16-byte multiples,
  // so no chunk is misaligned or crosses a row.
  auto shape = iter.shape();
  uint64_t alignment = (shape[0] * element_size) |
      reinterpret_cast<uintptr_t>(iter.data_ptr(0)) | reinterpret_cast<uintptr_t>(iter.data_ptr(1));
  for (int d = 1; d < ndim; ++d) {
    if (shape[d] > 1) alignment |= iter.strides(0)[d] | iter.strides(1)[d];
  }
  if (alignment % kChunkBytes != 0) return false;

  if (!iter.can_use_32bit_indexing()) {
    // Splitting can change alignment; recheck each piece.
    for (auto& sub_iter : iter.with_32bit_indexing()) {
      if (!maybe_strided_chunk_copy(sub_iter)) direct_copy_kernel_cuda(sub_iter);
    }
    return true;
  }

  // The iterator's byte offsets, except dim 0 counts chunks instead of elements.
  using Chunk = memory::aligned_vector<uint32_t, kChunkBytes / sizeof(uint32_t)>;
  auto offsets = make_offset_calculator<2>(iter);
  offsets.sizes_[0] = at::cuda::detail::IntDivider<uint32_t>(shape[0] * element_size / kChunkBytes);
  offsets.strides_[0][0] = offsets.strides_[0][1] = kChunkBytes;
  char* dst = static_cast<char*>(iter.data_ptr(0));
  const char* src = static_cast<const char*>(iter.data_ptr(1));
  launch_legacy_kernel<128, 4>(iter.numel() * element_size / kChunkBytes, [=] C10_DEVICE(int idx) {
    const auto offset = offsets.get(idx);
    *reinterpret_cast<Chunk*>(dst + offset[0]) =
        memory::load_vector<kChunkBytes / sizeof(uint32_t)>(reinterpret_cast<const uint32_t*>(src + offset[1]), 0);
  });
  return true;
}

} // namespace

// device-to-device copy, does type conversion
void copy_device_to_device(TensorIterator& iter,
                           bool non_blocking,
                           bool p2p_enabled) {
  int64_t numel = iter.numel();

  // We can memcpy the memory if both tensors have the same type AND both
  // tensors are contiguous after dimension coalescing and reordering.
  bool same_type = iter.dtype(0) == iter.dtype(1);
  bool same_conj = iter.tensor(0).is_conj() == iter.tensor(1).is_conj();
  bool same_neg = iter.tensor(0).is_neg() == iter.tensor(1).is_neg();
  bool memcpy_eligible = same_type && same_conj && same_neg && iter.is_contiguous();

  Device dst_device = iter.device(0);
  Device src_device = iter.device(1);

  // On gfx1250 a large same-device contiguous copy is faster as an elementwise
  // kernel than as hipMemcpyAsync (see kGfx1250ElementwiseCopyMinBytes).
  // Cross-device copies and self copies (a no-op below) keep the memcpy path,
  // as do dtypes outside the benchmarked set (direct_copy_kernel_cuda cannot
  // dispatch every dtype that memcpy can copy) and buffers that are not
  // 16-byte aligned (not benchmarked, and the kernel then loses its vectorized
  // loads). The arch check is last so it only runs for large copies; the
  // gfx1250 substring match covers every gfx1250 variant.
  bool use_elementwise_copy = false;
#ifdef USE_ROCM
  use_elementwise_copy = memcpy_eligible && src_device == dst_device &&
      numel * iter.element_size(0) >= kGfx1250ElementwiseCopyMinBytes &&
      gfx1250ElementwiseCopyDtype(iter.dtype(0)) &&
      iter.data_ptr(0) != iter.data_ptr(1) &&
      reinterpret_cast<uintptr_t>(iter.data_ptr(0)) % kGfx1250ElementwiseCopyAlignment == 0 &&
      reinterpret_cast<uintptr_t>(iter.data_ptr(1)) % kGfx1250ElementwiseCopyAlignment == 0 &&
      at::detail::getCUDAHooks().isGPUArch({"gfx1250"}, src_device.index());
#endif

  CUDAGuard device_guard(src_device);

  // We always perform the copy on the source device, using the current stream
  // on the source device, and we fully synchronize on both src and dst's
  // current streams for completion of the copy. We have to explicitly do this
  // for non-contig copies. This mimics the behavior of cross-device
  // cudaMemcpyAsync on the default stream.
  CUDAStream copy_stream = getCurrentCUDAStream(src_device.index());
  if (src_device != dst_device) {
    // This is a cross-device copy on the src current stream and dst current
    // stream. We perform a two-way barrier between both devices' streams
    // before the copy. This ensures that any write-after-write and
    // write-after-read dependencies on the destination side are handled, so
    // that no one is operating on the dst memory when we perform the copy.
    // src waits on dst barrier (src already waits on src)

    // Use event pool for better performance instead of creating new events
    auto dst_ready = getEventFromPool(dst_device.index());
    device_guard.set_device(dst_device);
    dst_ready->record(getCurrentCUDAStream(dst_device.index()));

    device_guard.set_device(src_device);
    dst_ready->block(copy_stream);
  }

  if (use_elementwise_copy) {
    direct_copy_kernel_cuda(iter);
  } else if (memcpy_eligible) {
    void *dst = iter.data_ptr(0);
    void *src = iter.data_ptr(1);
    size_t size = numel * iter.element_size(0);
    if (src != dst || src_device != dst_device) {
      // Due to bizarre cuda driver intricacies, copies of
      // cudaMallocAsynced memory between devices that aren't
      // peer-to-peer-capable need "cudaMemcpyPeerAsync".
      // So we let the allocator implement the correct call
      // (either cudaMemcpyAsync or cudaMemcpyPeerAsync)
      AT_CUDA_CHECK(CUDACachingAllocator::memcpyAsync(
        dst, dst_device.index(),
        src, src_device.index(),
        size, copy_stream, p2p_enabled));
    }
  } else {
    if (same_type && same_neg && same_conj &&
        (maybe_tiled_transpose_copy(iter) || maybe_strided_chunk_copy(iter))) {
      // handled by the tiled transpose or strided chunk kernel
    } else if (same_neg) {
      if (!same_conj) {
        conj_kernel_cuda(iter);
      } else {
        direct_copy_kernel_cuda(iter);
      }
    } else {
      if (!same_conj) {
        neg_conj_kernel_cuda(iter);
      } else {
        neg_kernel_cuda(iter);
      }
    }
  }

  if (src_device != dst_device) {
    // dst waits on src barrier (dst already waits on dst). We cannot
    // operate on dst's copy until the copy is complete.

    // Still on src_device, record stream event
    auto src_ready = getEventFromPool(src_device.index());
    src_ready->record(copy_stream);

    device_guard.set_device(dst_device);
    src_ready->block(getCurrentCUDAStream(dst_device.index()));
  }

  AT_CUDA_CHECK(cudaGetLastError());
}

static bool copy_requires_temporaries(TensorIterator& iter, bool p2p_enabled) {
  Device dst_device = iter.device(0);
  Device src_device = iter.device(1);

  if (dst_device == src_device) {
    // We never require temporaries for copies on the same GPU.
    TORCH_INTERNAL_ASSERT(dst_device.is_cuda() && src_device.is_cuda());
    return false;
  }

  bool same_dtype = iter.dtype(0) == iter.dtype(1);
  if (same_dtype && iter.is_contiguous()) {
    // Contiguous same-dtype copies can always use cudaMemcpyAsync
    return false;
  } else if (dst_device.is_cuda() && src_device.is_cuda()) {
    // Copies between GPUs can use the copy kernel if P2P is supported
    return !p2p_enabled;
  } else {
    // The remaining cases require temporaries. For example, this includes
    // non-contiguous copies between CPU and GPU.
    return true;
  }
}

static bool maybe_enable_p2p_access(Device dst_device, Device src_device) {
  if (dst_device.is_cpu() || src_device.is_cpu()) {
    return false;
  }
  return at::cuda::get_p2p_access(src_device.index(), dst_device.index());
}

static void copy_kernel_cuda(TensorIterator& iter, bool non_blocking) {
  TORCH_CHECK(iter.ntensors() == 2);

  Device dst_device = iter.device(0);
  Device src_device = iter.device(1);

  // Enable p2p access between devices. (No-op if it involves the CPU)
  bool p2p_enabled = maybe_enable_p2p_access(dst_device, src_device);

  if (copy_requires_temporaries(iter, p2p_enabled)) {
    // NB: this involves recursive calls to copy. Be careful that those copies
    // don't require temporaries or you will cause an infinite recursion!
    auto& dst = iter.tensor(0);
    Tensor dst_contig;
    Tensor src_contig;

    // If non_blocking is true - type conversions are performed on the GPU
    // For blocking transfers conversions are performed on CPU to avoid allocating
    // extra GPU memory
    // for GPU-GPU transfers conversions are performed on the source device
    auto conversion_device = non_blocking ? kCUDA : kCPU;
    if (iter.device_type(1) == conversion_device) {
      dst_contig = dst.is_contiguous() ? dst : at::empty_like(dst, LEGACY_CONTIGUOUS_MEMORY_FORMAT);
      src_contig = iter.tensor(1).to(iter.dtype(0)).expand_as(dst).contiguous();
    } else {
      bool same_type = iter.dtype(0) == iter.dtype(1);
      dst_contig = (dst.is_contiguous() && same_type) ? dst : at::empty_like(dst, iter.dtype(1), LEGACY_CONTIGUOUS_MEMORY_FORMAT);
      src_contig = iter.tensor(1).expand_as(dst).contiguous();
    }

    // propagate the correct conjugate bit
    dst_contig._set_conj(dst.is_conj());
    src_contig._set_conj(iter.tensor(1).is_conj());

    dst_contig._set_neg(dst.is_neg());
    src_contig._set_neg(iter.tensor(1).is_neg());

    // perform a same-dtype copy on contiguous tensors
    TORCH_INTERNAL_ASSERT(dst_contig.sizes().equals(src_contig.sizes()));
    TORCH_INTERNAL_ASSERT(dst_contig.scalar_type() == src_contig.scalar_type());
    dst_contig.copy_(src_contig, non_blocking);

    // if necessary, copy back into dst
    if (!dst_contig.is_same(dst)) {
      TORCH_INTERNAL_ASSERT(dst_contig.device() == dst.device());
      dst.copy_(dst_contig, non_blocking);
    }
    return;
  }

  // Copy on GPU (or between GPUs)
  if (dst_device.is_cuda() && src_device.is_cuda()) {
    copy_device_to_device(iter, non_blocking, p2p_enabled);
    return;
  }

  // Copy between CPU and GPU
  cuda::OptionalCUDAGuard device_guard;
  cudaMemcpyKind kind;
  const Tensor* host_tensor = nullptr;
  if (dst_device.is_cuda() && src_device.is_cpu()) {
    device_guard.set_device(dst_device);
    kind = cudaMemcpyHostToDevice;
    host_tensor = &iter.tensor(1);
  } else if (dst_device.is_cpu() && src_device.is_cuda()) {
    device_guard.set_device(src_device);
    kind = cudaMemcpyDeviceToHost;
    host_tensor = &iter.tensor(0);
  } else {
    TORCH_INTERNAL_ASSERT(false, "unsupported devices in GPU copy_()");
  }

  // Check for unpinned CPU memory during CUDA graph capture
  if (at::cuda::currentStreamCaptureStatus() != at::cuda::CaptureStatus::None) {
    TORCH_CHECK(
        host_tensor->is_pinned(),
        "Cannot copy between CPU and CUDA tensors during CUDA graph capture ",
        "unless the CPU tensor is pinned. Please use tensor.pin_memory() or ",
        "allocate the tensor with pin_memory=True.");
  }

  void* dst = iter.data_ptr(0);
  void* src = iter.data_ptr(1);
  int64_t nbytes = iter.numel() * iter.element_size(0);
  CUDAStream stream = getCurrentCUDAStream();

  if (non_blocking) {
    AT_CUDA_CHECK(cudaMemcpyAsync(dst, src, nbytes, kind, stream));
    // we use both the storage context and the tensor data pointer as the key
    // for the caching host allocator. This allows us to better attribute the
    // events to the original tensor allocation correctly. The cases we seek to
    // handle are:

    // 1: a user can pass a pinned memory tensor with an alternative
    // context, for example if allocating memory directly from the pinned memory
    // allocator and constructing a tensor with torch::from_blob.

    // 2: a user can pass a tensor with a different base pointer to the original
    // allocation (via slicing).
    const auto& dst_tensor = iter.tensor(0);
    const auto& src_tensor = iter.tensor(1);
    const auto& host_tensor = (dst_device == kCPU ? dst_tensor : src_tensor);
    auto* ptr = (dst_device == kCPU ? dst : src);
    auto* ctx = host_tensor.storage().data_ptr().get_context();
    // TODO: warn on the return value.
    at::getHostAllocator(at::kCUDA)->record_event(ptr, ctx, stream.unwrap());
  } else {
    at::cuda::memcpy_and_sync(dst, src, nbytes, kind, stream);
  }

  if (iter.tensor(0).is_conj() != iter.tensor(1).is_conj()) {
     iter.tensor(0).conj_physical_();
  }
  if (iter.tensor(0).is_neg() != iter.tensor(1).is_neg()) {
     iter.tensor(0).neg_();
  }
}

REGISTER_DISPATCH(copy_stub, &copy_kernel_cuda)

} // namespace at::native
