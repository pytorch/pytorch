//  Copyright © 2022 Apple Inc.
#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/TensorIterator.h>
#include <ATen/mps/MPSAllocatorInterface.h>
#include <ATen/mps/MPSProfiler.h>
#include <ATen/native/UnaryOps.h>
#include <ATen/native/mps/Copy.h>
#include <ATen/native/mps/OperationUtils.h>
#include <ATen/native/mps/kernels/Copy.h>
#include <ATen/ops/from_blob.h>
#include <ATen/ops/imag.h>
#include <ATen/ops/neg.h>
#include <ATen/ops/real.h>
#include <ATen/ops/view_as_real.h>
#include <ATen/ops/zeros_like.h>
#include <fmt/format.h>
#include <utility>

namespace at::native {
#ifndef PYTORCH_JIT_COMPILE_SHADERS
static auto& lib = mps::MetalShaderLibrary::getBundledLibrary();
#else
#include <ATen/native/mps/Copy_metallib.h>
#endif

namespace mps {

// MPS->MPS dtype-and/or-conj/neg-bit copy via the unary-kernel cast path. One kernel per output dtype handles every
// input dtype the runtime switch covers; the (needs_conj, needs_neg) pair selects the functor. Conj+neg uses a fused
// copy_conj_neg functor for complex (the only case where it differs from neg); real types route through copy_neg.
// Strided iterators get the `_strided_castout_<in>` template; contiguous get `_dense_castout_*`.
void copy_cast_kernel_mps(at::Tensor& dst, const at::Tensor& src) {
  // float4_e2m1fn_x2 has no Metal type and copy_ rejects casts to or from it, so move its packed bytes.
  if (src.scalar_type() == kFloat4_e2m1fn_x2) {
    auto dst_bytes = dst.view(kByte);
    copy_cast_kernel_mps(dst_bytes, src.view(kByte));
    return;
  }
  const bool needs_conj = src.is_conj() != dst.is_conj();
  const bool needs_neg = src.is_neg() != dst.is_neg();

  // Strip conj/neg bits via aliases so TensorIterator reads/writes raw storage; the functor materializes the requested
  // bit flips. alias() gives a fresh TensorImpl over the same storage so we don't mutate the caller's tensors.
  Tensor src_view = src.alias();
  src_view._set_conj(false);
  src_view._set_neg(false);
  Tensor dst_view = dst.alias();
  dst_view._set_conj(false);
  dst_view._set_neg(false);

  auto build_iter = [&](at::Tensor& out) {
    return at::TensorIteratorConfig()
        .check_all_same_dtype(false)
        .set_check_mem_overlap(false)
        .resize_outputs(false)
        .add_output(out)
        .add_const_input(src_view)
        .build();
  };

  // conj is identity on real types, so conj+neg degenerates to plain neg; only complex needs the fused functor.
  const bool fused_conj_neg = needs_conj && needs_neg && c10::isComplexType(src_view.scalar_type());
  const std::string_view name = fused_conj_neg ? "copy_conj_neg"
      : needs_neg                              ? "copy_neg"
      : needs_conj                             ? "copy_conj"
                                               : "copy_identity";
  auto iter = build_iter(dst_view);
  // ILP castout only wins past ~128K elements; smaller copies underfill the GPU and
  // run faster through the plain (non-ILP) castout kernel.
  lib.exec_unary_kernel(iter, std::string(name), std::nullopt, std::nullopt, /*ilp_threshold=*/131072u);
}

// Byte-erased compute copy, not a blit: faster at small sizes and avoids the encoder switch.
// One dispatch per <=2GB chunk keeps chunk_bytes in uint.
static void copy_bytes_kernel(void* dst,
                              size_t dst_offset,
                              const void* src,
                              size_t src_offset,
                              size_t size,
                              at::OptionalTensorRef dst_tensor,
                              at::OptionalTensorRef src_tensor,
                              bool non_blocking) {
  MPSStream* stream = getCurrentMPSStream();
  uint64_t profile_id = getMPSProfiler().beginProfileCopy(
      src, dst, src_tensor, dst_tensor, size, stream, non_blocking, /*usesBlitter=*/false);
  auto* kernel = lib.getCachedKernelFunctionPtr("contiguous_byte_copy");
  constexpr size_t max_chunk = 0x80000000; // 2GB
  kernel->runCommandBlock([&] {
    kernel->startEncoding();
    auto encoder = stream->commandEncoder();
    [encoder setBuffer:(id<MTLBuffer>)dst offset:dst_offset atIndex:0];
    [encoder setBuffer:(id<MTLBuffer>)src offset:src_offset atIndex:1];
    for (size_t base = 0; base < size;) {
      const uint32_t chunk = static_cast<uint32_t>(std::min(max_chunk, size - base));
      kernel->setArg(2, chunk);
      kernel->setArg(3, static_cast<uint64_t>(base));
      kernel->dispatch((chunk + 15) / 16);
      base += chunk;
    }
  });
  if (profile_id) {
    getMPSProfiler().endProfileCopy(profile_id, SyncType::NONE, stream);
  }
}

template <typename I>
static void exec_inner_contiguous_scatter(const Tensor& input,
                                          const Tensor& output,
                                          uint64_t slice_bytes,
                                          uint64_t out_stride_bytes,
                                          uint64_t off_bytes) {
  MPSStream* stream = getCurrentMPSStream();
  const uint64_t nbytes = input.nbytes();
  uint64_t profile_id = getMPSProfiler().beginProfileCopy(getMTLBufferStorage(input),
                                                          getMTLBufferStorage(output),
                                                          input,
                                                          output,
                                                          nbytes,
                                                          stream,
                                                          /*non_blocking=*/true,
                                                          /*usesBlitter=*/false);
  auto* kernel = lib.getCachedKernelFunctionPtr(
      fmt::format("inner_contiguous_scatter{}", mtlIdxSuffix(std::is_same_v<I, uint32_t>)));
  constexpr uint64_t max_chunk = 0x80000000; // 2GB, so chunk_bytes fits the uint32 nbytes field
  StridedBlockParams<I> params;
  params.slice_bytes = static_cast<I>(slice_bytes);
  params.out_stride_bytes = static_cast<I>(out_stride_bytes);
  params.off_bytes = static_cast<I>(off_bytes);
  kernel->runCommandBlock([&] {
    kernel->startEncoding();
    kernel->setArg(0, input);
    kernel->setArg(1, output);
    for (uint64_t base = 0; base < nbytes;) {
      params.chunk_base = static_cast<I>(base);
      params.nbytes = static_cast<uint32_t>(std::min(max_chunk, nbytes - base));
      kernel->setArg(2, params);
      kernel->dispatch((params.nbytes + 15) / 16);
      base += params.nbytes;
    }
  });
  if (profile_id) {
    getMPSProfiler().endProfileCopy(profile_id, SyncType::NONE, stream);
  }
}

void inner_contiguous_scatter_mps(const Tensor& input,
                                  const Tensor& output,
                                  uint64_t slice_bytes,
                                  uint64_t out_stride_bytes,
                                  uint64_t off_bytes) {
  if (input.nbytes() == 0) { // nothing to copy; also avoids a slice_bytes==0 divide below
    return;
  }
  // Largest byte index the kernel addresses on either side; use a 64-bit index
  // only when it can't fit a 32-bit one.
  const uint64_t num_slices = (input.nbytes() + slice_bytes - 1) / slice_bytes;
  const uint64_t max_out = off_bytes + (num_slices ? (num_slices - 1) * out_stride_bytes + slice_bytes : 0);
  const uint64_t bound = std::max<uint64_t>(input.nbytes(), max_out);
  if (!std::in_range<uint32_t>(bound)) {
    exec_inner_contiguous_scatter<uint64_t>(input, output, slice_bytes, out_stride_bytes, off_bytes);
  } else {
    exec_inner_contiguous_scatter<uint32_t>(input, output, slice_bytes, out_stride_bytes, off_bytes);
  }
}

static void* pageAlignedBlockPtr(const void* ptr, NSUInteger size, NSUInteger* alignedBlockSize) {
  uintptr_t address = (uintptr_t)ptr;
  uintptr_t alignedAddress = address & ~(PAGE_SIZE - 1);
  uintptr_t alignedEnd = ((address + size) + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1);
  uint64_t alignedLength = alignedEnd - alignedAddress;

  assert(address >= alignedAddress);
  assert(address + size <= alignedAddress + alignedLength);

  *alignedBlockSize = alignedLength;
  return (void*)alignedAddress;
}

// Returns an MTLBuffer and byte offset for the host side of a CPU<->MPS copy that
// the caller must not release: a pinned tensor's own shared MTLBuffer is returned
// borrowed (kept alive by the tensor), otherwise the host pages are wrapped in an
// autoreleased newBufferWithBytesNoCopy (valid for the caller's @autoreleasepool),
// retaining the storage across an async copy so the pages outlive the in-flight blit.
static std::pair<id<MTLBuffer>, NSUInteger> buffer_with_offset_from_tensor(const at::Tensor& cpu_tensor,
                                                                           size_t nbytes,
                                                                           bool non_blocking) {
  const auto byte_offset = cpu_tensor.storage_offset() * cpu_tensor.itemsize();
  // Blit directly from/to the pinned tensor's own shared MTLBuffer, avoiding the
  // newBufferWithBytesNoCopy wrapper. Metal blit offsets must be 4-byte aligned.
  if (void* pinned = at::mps::getMPSPinnedMTLBuffer(cpu_tensor.storage().data()); pinned && byte_offset % 4 == 0) {
    // Mark the buffer so that if it is freed while this copy's blit is still in
    // flight, the allocator defers recycling it instead of handing it to a new
    // allocation that could CPU-overwrite it before the GPU is done.
    at::mps::getIMPSAllocator()->recordEvents({pinned});
    return {__builtin_bit_cast(id<MTLBuffer>, pinned), static_cast<NSUInteger>(byte_offset)};
  }
  id<MTLDevice> device = MPSDevice::getInstance()->device();
  const void* host = static_cast<const char*>(cpu_tensor.storage().data()) + byte_offset;
  NSUInteger alignedLength = 0;
  void* alignedPtr = pageAlignedBlockPtr(host, (NSUInteger)nbytes, &alignedLength);
  // Only capture on non_blocking: a blocking copy's caller keeps the tensor alive across the wait.
  auto* storage = non_blocking ? new c10::Storage(cpu_tensor.storage()) : nullptr;
  // Dropping a Python-owned storage takes the GIL and a thread that holds the GIL may be waiting for Metal's
  // completion thread, which runs the deallocator. So drop the storage from another thread.
  static dispatch_queue_t release_queue = dispatch_queue_create("mps host storage release", DISPATCH_QUEUE_SERIAL);
  MTLResourceOptions options = MTLResourceCPUCacheModeDefaultCache | MTLResourceStorageModeShared;
  id<MTLBuffer> buffer = [[device newBufferWithBytesNoCopy:alignedPtr
                                                    length:alignedLength
                                                   options:options
                                               deallocator:^(void*, NSUInteger) {
                                                 if (storage) {
                                                   dispatch_async(release_queue, ^{
                                                     delete storage;
                                                   });
                                                 }
                                               }] autorelease];
  return {buffer, static_cast<NSUInteger>(uintptr_t(host) - uintptr_t(alignedPtr))};
}

static bool use_copy_from_mps_strided(const Tensor& dst, const Tensor& src, size_t span_nbytes) {
  if (dst.dim() > static_cast<int64_t>(c10::metal::max_ndim) ||
      reinterpret_cast<uintptr_t>(dst.const_data_ptr()) % dst.itemsize() != 0 ||
      span_nbytes + 2 * PAGE_SIZE > [MPSDevice::getInstance()->device() maxBufferLength]) {
    return false;
  }
  // Wrapping dst costs time per byte of span, so past ~4x its data size the temporaries win (tuned on M5)
  if (span_nbytes > 4 * dst.nbytes()) {
    return false;
  }
  // copy_neg negates before casting, turning a uint8 1 into 255, so skip this path when a neg flip needs a cast
  if (dst.is_neg() != src.is_neg() && dst.dtype() != src.dtype()) {
    return false;
  }
  // The GPU is slow at scattering single elements into host memory, so dst needs a stride-1 dim
  for (const auto d : c10::irange(dst.dim())) {
    if (dst.stride(d) == 1 && dst.size(d) > 1) {
      return true;
    }
  }
  return false;
}

// Has the GPU write src directly into the CPU tensor dst, which must be aligned to its element size.
static void copy_from_mps_strided(const Tensor& dst, const Tensor& src, size_t span_nbytes, bool non_blocking) {
  const auto itemsize = dst.itemsize();
  MPSStream* stream = getCurrentMPSStream();

  @autoreleasepool {
    auto [host_buffer, host_offset] = buffer_with_offset_from_tensor(dst, span_nbytes, non_blocking);
    auto dst_mps = at::for_blob(__builtin_bit_cast(void*, host_buffer), dst.sizes())
                       .strides(dst.strides())
                       .storage_offset(static_cast<int64_t>(host_offset / itemsize))
                       .options(dst.options().device(src.device()))
                       .target_device(src.device())
                       .make_tensor();
    dst_mps._set_conj(dst.is_conj());
    dst_mps._set_neg(dst.is_neg());

    uint64_t profile_id = getMPSProfiler().beginProfileCopy(
        getMTLBufferStorage(src), host_buffer, src, dst, dst.nbytes(), stream, non_blocking, /*usesBlitter=*/false);
    copy_cast_kernel_mps(dst_mps, src);
    if (profile_id) {
      getMPSProfiler().endProfileCopy(profile_id, SyncType::NONE, stream);
    }

    dispatch_sync_with_rethrow(stream->queue(), ^() {
      stream->synchronize(non_blocking ? SyncType::COMMIT : SyncType::COMMIT_AND_WAIT);
    });
  }
}

static at::Tensor& copy_from_mps_(at::Tensor& dst_, const at::Tensor& src_, bool non_blocking) {
  MPSStream* stream = getCurrentMPSStream();
  Tensor dst = dst_;
  Tensor src = src_;

  // Equal strides alone don't make the flat blit/castout below valid: both
  // sides must also map a contiguous storage segment. Views like x[::2] share
  // strides yet have holes, so a flat copy reads/writes the wrong bytes and
  // clobbers out-of-view storage (the CPU-to-MPS direction already guards
  // this with is_dense_in_storage).
  // Bits must match too: the same-dtype path below is a raw blit that copies storage verbatim,
  // so a conj/neg difference between the two sides has to take a non-direct path instead.
  // Non-direct copies run the strided kernel directly into dst_'s wrapped host memory when
  // possible, and otherwise go through contiguous temporaries.
  const bool sameBits = src_.is_conj() == dst_.is_conj() && src_.is_neg() == dst_.is_neg();
  const bool direct_copy = dst_.strides() == src_.strides() && is_dense_in_storage(src_) && sameBits;

  if (src_.dtype() != dst_.dtype()) {
    // Metal can't store some dtypes (e.g. Double) and would silently skip the copy, so raise instead
    scalarToMetalTypeString(dst_.scalar_type());
  }

  if (!direct_copy) {
    const size_t span_nbytes = compute_storage_numel_distance(dst_) * dst_.itemsize();
    if (use_copy_from_mps_strided(dst_, src_, span_nbytes)) {
      copy_from_mps_strided(dst_, src_, span_nbytes, non_blocking);
      return dst_;
    }
    dst = at::empty_like(dst_, LEGACY_CONTIGUOUS_MEMORY_FORMAT);
    // The host-side copy out of the temporary at the end reads it on the CPU right away, so the GPU
    // must have finished writing it first. Like copy_to_mps_, a copy through temporaries can't stay in flight.
    non_blocking = false;
  }

  auto storage_byte_offset = src_.storage_offset() * src_.itemsize();
  if (!direct_copy) {
    // Materialize the view into a flat run, resolving src_'s conj/neg bits into the data: `dst` carries
    // no bits of its own, and dst_'s are applied by the host-side copy at the end.
    Tensor gathered = at::empty(src_.sizes(), src_.options());
    copy_cast_kernel_mps(gathered, src_);
    src = gathered;
    storage_byte_offset = 0;
  }

  id<MTLBuffer> sourceBuffer = getMTLBufferStorage(src);
  size_t dst_tensor_nbytes = dst.nbytes();

  @autoreleasepool {
    auto [destBuffer, destOffset] = buffer_with_offset_from_tensor(dst, dst_tensor_nbytes, non_blocking);

    id<MTLBuffer> blitSourceBuffer = sourceBuffer;
    Tensor blitSource = src;
    NSUInteger blitSourceOffset = storage_byte_offset;
    bool needsBlit = true;
    if (src_.dtype() != dst.dtype()) {
      // Unified memory: cast straight from the MPS source into the CPU-wrapped
      // destination buffer at the requested offsets. This avoids the temporary
      // that used to alias the live source buffer and blitting from it (see
      // #189563). src and dst are dense with identical strides here, so a linear
      // castout of numel elements from the source offset to the dest offset is a
      // faithful conversion.
      needsBlit = false;
      const bool needs_conj = src.is_conj() != dst.is_conj();
      const bool needs_neg = src.is_neg() != dst.is_neg();
      const bool fused_conj_neg = needs_conj && needs_neg && c10::isComplexType(src.scalar_type());
      const std::string_view name = fused_conj_neg ? "copy_conj_neg"
          : needs_neg                              ? "copy_neg"
          : needs_conj                             ? "copy_conj"
                                                   : "copy_identity";
      lib.exec_unary_kernel_raw(name,
                                sourceBuffer,
                                static_cast<uint32_t>(storage_byte_offset),
                                src.scalar_type(),
                                destBuffer,
                                static_cast<uint32_t>(destOffset),
                                dst.scalar_type(),
                                static_cast<uint32_t>(src.numel()),
                                /*ilp_threshold=*/0u);
      if (!non_blocking) {
        stream->synchronize(SyncType::COMMIT_AND_WAIT);
      }
    } else if (destOffset % 4 != 0 || storage_byte_offset % 4 != 0) {
      // Blits need 4-byte aligned offsets on macOS, which sub-4-byte dtypes at odd offsets violate (#119367)
      needsBlit = false;
      copy_bytes_kernel(
          destBuffer, destOffset, sourceBuffer, storage_byte_offset, src.nbytes(), dst, src, non_blocking);
      if (!non_blocking) {
        stream->synchronize(SyncType::COMMIT_AND_WAIT);
      }
    }

    if (needsBlit) {
      const size_t size_to_copy = (src.nbytes() / src.element_size()) * dst.element_size();

      // If there's anything wrong with source, we shouldn't return dst_ silently and must error out.
      TORCH_INTERNAL_ASSERT(blitSourceBuffer && dst_tensor_nbytes > 0);
      uint64_t profile_id = getMPSProfiler().beginProfileCopy(
          blitSourceBuffer, destBuffer, blitSource, dst, size_to_copy, stream, non_blocking);

      stream->copy_and_sync(
          blitSourceBuffer, destBuffer, size_to_copy, blitSourceOffset, destOffset, non_blocking, profile_id);
    }
  }
  if (!dst.is_same(dst_)) {
    dst_.copy_(dst, non_blocking);
  }

  return dst_;
}

// Copies tensor from cpu to mps backed by identical strided-contiguous data
static void copy_to_mps_stride_contig(at::Tensor& dst, const at::Tensor& src, bool non_blocking) {
  MPSStream* stream = getCurrentMPSStream();
  auto dst_byte_offset = dst.storage_offset() * dst.itemsize();
  id<MTLBuffer> destBuffer = getMTLBufferStorage(dst);
  const size_t size_to_copy = src.nbytes();

  TORCH_INTERNAL_ASSERT(src.dtype() == dst.dtype() && src.strides() == dst.strides() && is_dense_in_storage(src));

  @autoreleasepool {
    auto [sourceBuffer, sourceOffset] = buffer_with_offset_from_tensor(src, size_to_copy, non_blocking);
    uint64_t profile_id =
        getMPSProfiler().beginProfileCopy(sourceBuffer, destBuffer, src, dst, size_to_copy, stream, non_blocking);

    stream->copy_and_sync(
        sourceBuffer, destBuffer, size_to_copy, sourceOffset, dst_byte_offset, non_blocking, profile_id);
  }
}

static at::Tensor& copy_to_mps_(at::Tensor& dst_, const at::Tensor& src_, bool non_blocking) {
  // Typecast to dst_ if needed and expand, which is a no-op
  Tensor src = (src_.dtype() != dst_.dtype() ? src_.to(dst_.dtype()) : src_).expand_as(dst_);

  // If src is not densely mapped in storage it must be cloned
  // It does not mean that tensor is contiguous, but rather
  // that it could be represented as 1d view
  if (!is_dense_in_storage(src)) {
    src = src.clone();
    TORCH_INTERNAL_ASSERT(is_dense_in_storage(src));
  }
  Tensor dst = dst_;
  bool needs_copy = false;
  // If src and dst_ strides do not match, it means that
  // either dst_ is not representable as 1d view or its stride order is different
  // in that case create an empty storage like src, copy it to device and then do
  // reshaping on the device
  if (src.strides() != dst_.strides()) {
    needs_copy = true;
    dst = at::empty_like(src, at::device(at::kMPS));
  }
  copy_to_mps_stride_contig(dst, src, non_blocking && !needs_copy);
  return needs_copy ? dst_.copy_(dst) : dst_;
}

void copy_bytes_mps(void* dst, const void* src, size_t size) {
  copy_bytes_kernel(dst, 0, src, 0, size, {}, {}, /*non_blocking=*/false);
}

static at::Tensor& copy_kernel_mps(at::Tensor& dst_, const at::Tensor& src_, bool non_blocking) {
  const auto memFormat = dst_.suggest_memory_format();
  const bool sameMemFormat = src_.is_contiguous(memFormat) && dst_.is_contiguous(memFormat);
  const bool sameDataType =
      src_.dtype() == dst_.dtype() && src_.is_conj() == dst_.is_conj() && src_.is_neg() == dst_.is_neg();

  // Unless both sides are the same flat run, hand the whole copy to the strided cast kernel: it resolves
  // strides, dtype and conj/neg bits in one dispatch. Gathering into a contiguous temporary first would
  // cost a second pass and lose the bits the fast paths below still reason about.
  // (the copy_cast path also requires storage_offset to be applied before casting)
  if (!sameMemFormat || (src_.storage_offset() && !sameDataType)) {
    copy_cast_kernel_mps(dst_, src_);
    return dst_;
  }
  if (sameDataType) {
    copy_bytes_kernel(getMTLBufferStorage(dst_),
                      dst_.storage_offset() * dst_.itemsize(),
                      getMTLBufferStorage(src_),
                      src_.storage_offset() * src_.itemsize(),
                      src_.nbytes(),
                      dst_,
                      src_,
                      non_blocking);
  } else {
    copy_cast_kernel_mps(dst_, src_);
  }
  return dst_;
}

at::Tensor& mps_copy_(at::Tensor& dst, const at::Tensor& src, bool non_blocking) {
  TORCH_CHECK(dst.defined(), "dst is undefined");
  TORCH_CHECK(src.defined(), "src is undefined");

  bool needs_broadcasting = false;

  if (src.numel() == 0 || dst.is_same(src)) {
    return dst;
  }
  if (dst.numel() == 0) {
    dst.resize_as_(src);
  }

  TORCH_CHECK(
      dst.dim() >= src.dim(), "Destination ", dst.sym_sizes(), " doesn't match the broadcast shape ", src.sym_sizes());
  if (dst.dim() > src.dim()) {
    needs_broadcasting = true;
  } else {
    const IntArrayRef src_sizes = src.sizes();
    const IntArrayRef dst_sizes = dst.sizes();
    for (const auto j : c10::irange(src.dim())) {
      if (src_sizes[j] == 1 && dst_sizes[j] != 1) {
        needs_broadcasting = true;
        break;
      }
    }
  }

  if (src.device().type() == at::kMPS && dst.device().type() == at::kCPU) {
    return copy_from_mps_(dst, needs_broadcasting ? src.expand_as(dst) : src, non_blocking);
  }
  if (src.device().type() == at::kCPU && dst.device().type() == at::kMPS) {
    return copy_to_mps_(dst, needs_broadcasting ? src.expand_as(dst) : src, non_blocking);
  }

  if (src.device().type() == at::kMPS && dst.device().type() == at::kMPS) {
    return copy_kernel_mps(dst, needs_broadcasting ? src.expand_as(dst) : src, non_blocking);
  }
  TORCH_INTERNAL_ASSERT(src.device().type() == DeviceType::MPS, "mps_copy_ is implemented only for *->MPS; MPS->*");
  return dst;
}

} // namespace mps

static void conj_physical_kernel_mps(TensorIteratorBase& iter) {
  lib.exec_unary_kernel(iter, "copy_conj");
}

REGISTER_DISPATCH(conj_physical_stub, &conj_physical_kernel_mps)

} // namespace at::native
