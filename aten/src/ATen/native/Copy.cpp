#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/native/Copy.h>

#include <ATen/core/Tensor.h>
#include <ATen/Dispatch.h>
#include <ATen/Dispatch_v2.h>
#include <ATen/ExpandUtils.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/TensorSubclassLikeUtils.h>
#include <ATen/FunctionalTensorWrapper.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/quantized/Copy.h>
#include <ATen/native/mps/Copy.h>
#include <ATen/native/vulkan/ops/Copy.h>
#include <ATen/native/ForeachUtils.h>
#include <ATen/native/Resize.h>
#include <ATen/native/TensorShape.h>
#include <ATen/quantized/Quantizer.h>
#include <ATen/vulkan/Context.h>
#include <ATen/metal/Context.h>
#include <ATen/Parallel.h>
#include <c10/util/irange.h>

#include <cstring>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_copy_from.h>
#include <ATen/ops/_propagate_xla_data.h>
#include <ATen/ops/_propagate_xla_data_native.h>
#include <ATen/ops/copy.h>
#include <ATen/ops/copy_native.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/_foreach_copy.h>
#include <ATen/ops/_foreach_copy_native.h>
#include <ATen/ops/empty_strided.h>
#include <ATen/ops/expand_copy.h>
#endif

#ifdef USE_FBGEMM
C10_DIAGNOSTIC_PUSH_AND_IGNORED_IF_DEFINED("-Wextra-semi")
#include <fbgemm/Fbgemm.h>
#include <fbgemm/FbgemmConvert.h>
C10_DIAGNOSTIC_POP()
#endif

namespace {

using namespace at;

bool has_same_dense_layout(const Tensor& self, const Tensor& src) {
  return self.sizes().equals(src.sizes()) &&
      ((self.is_contiguous() && src.is_contiguous()) ||
       (self.is_non_overlapping_and_dense() &&
        self.strides().equals(src.strides())));
}

bool copy_transpose_valid(const Tensor& self, const Tensor& src) {
  const int MIN_SZ = 60 * 60;
  return self.is_contiguous() && src.numel() != 0 && src.dim() == 2 &&
      src.stride(0) == 1 && src.stride(1) == src.size(0) &&
      self.scalar_type() == src.scalar_type() &&
      !isBitsType(self.scalar_type()) &&
      self.sizes().equals(src.sizes()) &&
      self.is_neg() == src.is_neg() &&
      self.is_conj() == src.is_conj() &&
      self.numel() >= MIN_SZ;
}

#define _AT_DISPATCH_CP_TYPES(TYPE, NAME, ...)                              \
        AT_DISPATCH_V2(                             \
            TYPE, NAME, AT_WRAP(__VA_ARGS__), kComplexHalf, kBComplex32, kHalf, kBool, kBFloat16, \
            AT_EXPAND(AT_FLOAT8_TYPES), AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX), AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES))

// special case copy where tensor is contiguous and src is a transposed matrix
// This can be generalized to most copies, but it's trickier
void copy_same_type_transpose_(Tensor& self, const Tensor& src) {
  int64_t BLOCK_SZ = 0;
  if (self.scalar_type() == kByte) {
    // NOLINTNEXTLINE(cppcoreguidelines-avoid-magic-numbers)
    BLOCK_SZ = 120;
  } else {
    // NOLINTNEXTLINE(cppcoreguidelines-avoid-magic-numbers)
    BLOCK_SZ = 60;
  }

  // The code below is implemented with the assumption that sizes are equal
  TORCH_INTERNAL_ASSERT_DEBUG_ONLY(self.sizes().equals(src.sizes()));

  _AT_DISPATCH_CP_TYPES(self.scalar_type(), "copy_", [&] {
    const scalar_t* sp = src.const_data_ptr<scalar_t>();
    scalar_t* rp = self.data_ptr<scalar_t>();

    int64_t NR = src.size(0);
    int64_t NC = src.size(1);
    // Blocks write disjoint parts of self, so threads can take ranges of them
    // (in row-major block order); each range needs its own buffer.
    int64_t row_blocks = (NR + BLOCK_SZ - 1) / BLOCK_SZ;
    int64_t col_blocks = (NC + BLOCK_SZ - 1) / BLOCK_SZ;
    int64_t num_blocks = row_blocks * col_blocks;
    // Below this size, starting threads costs more than splitting the copy
    // saves (e.g. uint8 128 x 128, which is 4 blocks), so keep it on one.
    const int64_t MIN_SPLIT_BYTES = 24 << 10;
    int64_t grain_size = self.nbytes() < MIN_SPLIT_BYTES
        ? num_blocks
        : std::max<int64_t>(1, at::internal::GRAIN_SIZE / (BLOCK_SZ * BLOCK_SZ));
    at::parallel_for(0, num_blocks, grain_size, [&](int64_t first, int64_t last) {
      auto buf = std::make_unique<scalar_t[]>(BLOCK_SZ * BLOCK_SZ);
      scalar_t* bp = buf.get();
      for (const auto b : c10::irange(first, last)) {
        int64_t R = b / col_blocks * BLOCK_SZ;
        int64_t C = b % col_blocks * BLOCK_SZ;
        const scalar_t* spo = sp + R + C * NR;
        scalar_t* rpo = rp + C + R * NC;

        int nr = std::min(NR - R, BLOCK_SZ);
        int nc = std::min(NC - C, BLOCK_SZ);

        // 1. copy columns from src to buf
        for (const auto c : c10::irange(nc)) {
          memcpy(bp + c * BLOCK_SZ, spo + c * NR, nr * sizeof(scalar_t));
        }

        // 2. transpose buf in place
        int rc_max = std::max(nr, nc);
        int rc_min = std::min(nr, nc);
        for (const auto r : c10::irange(rc_max)) {
          int end = std::min(r, rc_min);
          for (const auto c : c10::irange(end)) {
            scalar_t tmp = bp[r + BLOCK_SZ * c];
            bp[r + BLOCK_SZ * c] = bp[r * BLOCK_SZ + c];
            bp[r * BLOCK_SZ + c] = tmp;
          }
        }

        // 3. copy rows from buf to dst
        for (const auto r : c10::irange(nr)) {
          memcpy(rpo + r * NC, bp + r * BLOCK_SZ, nc * sizeof(scalar_t));
        }
      }
    });
  });
}

// src is a stack of transposed matrices that copy_transpose_valid doesn't take:
// the last two dims have unit stride down the columns and a column pitch of at
// least the column length (padded or narrowed), and the leading (batch) dims may
// have any strides.
bool copy_batched_transpose_valid(const Tensor& self, const Tensor& src) {
  // The generic loop is faster unless the copy no longer fits in cache and each
  // matrix is large. With fewer columns, the source lines read for one row of
  // self stay in cache for the next rows.
  const int64_t MIN_BYTES = 4 << 20;
  const int64_t MIN_ROWS = 512;
  const int64_t MIN_COLS = 2048;
  return self.is_contiguous() && src.dim() >= 2 && src.stride(-2) == 1 &&
      src.stride(-1) >= src.size(-2) &&
      self.scalar_type() == src.scalar_type() &&
      !isBitsType(self.scalar_type()) &&
      self.sizes().equals(src.sizes()) &&
      self.is_neg() == src.is_neg() &&
      self.is_conj() == src.is_conj() &&
      src.nbytes() > MIN_BYTES && src.size(-2) >= MIN_ROWS &&
      src.size(-1) >= MIN_COLS && !self.is_alias_of(src);
}

// The blocked copy of copy_same_type_transpose_, run over every matrix and
// reading the source with its real column pitch.
void copy_batched_transpose_(Tensor& self, const Tensor& src) {
  int64_t BLOCK_SZ = 0;
  if (self.scalar_type() == kByte) {
    // NOLINTNEXTLINE(cppcoreguidelines-avoid-magic-numbers)
    BLOCK_SZ = 120;
  } else {
    // NOLINTNEXTLINE(cppcoreguidelines-avoid-magic-numbers)
    BLOCK_SZ = 60;
  }

  TORCH_INTERNAL_ASSERT_DEBUG_ONLY(self.sizes().equals(src.sizes()));

  _AT_DISPATCH_CP_TYPES(self.scalar_type(), "copy_", [&] {
    const scalar_t* sp = src.const_data_ptr<scalar_t>();
    scalar_t* rp = self.data_ptr<scalar_t>();

    int64_t NR = src.size(-2);
    int64_t NC = src.size(-1);
    int64_t LD = src.stride(-1);
    // Offset of each matrix in src, over the leading dims. self is contiguous,
    // so matrix m starts at m * NR * NC there.
    int64_t num_mats = src.numel() / (NR * NC);
    std::vector<int64_t> src_offsets(num_mats);
    for (const auto m : c10::irange(num_mats)) {
      int64_t rem = m, offset = 0;
      for (int64_t d = src.dim() - 3; d >= 0; --d) {
        offset += rem % src.size(d) * src.stride(d);
        rem /= src.size(d);
      }
      src_offsets[m] = offset;
    }
    int64_t row_blocks = (NR + BLOCK_SZ - 1) / BLOCK_SZ;
    int64_t col_blocks = (NC + BLOCK_SZ - 1) / BLOCK_SZ;
    int64_t blocks_per_mat = row_blocks * col_blocks;
    int64_t grain_size =
        std::max<int64_t>(1, at::internal::GRAIN_SIZE / (BLOCK_SZ * BLOCK_SZ));
    at::parallel_for(0, num_mats * blocks_per_mat, grain_size, [&](int64_t first, int64_t last) {
      auto buf = std::make_unique<scalar_t[]>(BLOCK_SZ * BLOCK_SZ);
      scalar_t* bp = buf.get();
      for (const auto i : c10::irange(first, last)) {
        int64_t m = i / blocks_per_mat;
        int64_t b = i % blocks_per_mat;
        int64_t R = b / col_blocks * BLOCK_SZ;
        int64_t C = b % col_blocks * BLOCK_SZ;
        const scalar_t* spo = sp + src_offsets[m] + R + C * LD;
        scalar_t* rpo = rp + m * NR * NC + C + R * NC;

        int nr = std::min(NR - R, BLOCK_SZ);
        int nc = std::min(NC - C, BLOCK_SZ);

        for (const auto c : c10::irange(nc)) {
          memcpy(bp + c * BLOCK_SZ, spo + c * LD, nr * sizeof(scalar_t));
        }
        int rc_max = std::max(nr, nc);
        int rc_min = std::min(nr, nc);
        for (const auto r : c10::irange(rc_max)) {
          int end = std::min(r, rc_min);
          for (const auto c : c10::irange(end)) {
            scalar_t tmp = bp[r + BLOCK_SZ * c];
            bp[r + BLOCK_SZ * c] = bp[r * BLOCK_SZ + c];
            bp[r * BLOCK_SZ + c] = tmp;
          }
        }
        for (const auto r : c10::irange(nr)) {
          memcpy(rpo + r * NC, bp + r * BLOCK_SZ, nc * sizeof(scalar_t));
        }
      }
    });
  });
}

// Devices directly supported by this copy implementation. Other device types
// (e.g. XLA) may be supported by overriding copy_ and _copy_from.
bool is_supported_device(Device device) {
  DeviceType device_type = device.type();
  return device_type == kCPU || device_type == kCUDA || device_type == kHIP || device_type == kVulkan || device_type == kMetal || device_type == kMPS || device_type == kXPU;
}

} // namespace

namespace at::native {

// Shell dtypes have no defined value conversion. Rejecting casts on the host
// keeps every backend consistent with tracing; on CUDA they would otherwise
// device-assert in the dynamic-cast kernel.
void check_shell_dtype_cast(ScalarType src, ScalarType dst) {
  if (dst == src || !(isShellType(dst) || isShellType(src))) {
    return;
  }
  if (dst == ScalarType::Float4_e2m1fn_x2 ||
      src == ScalarType::Float4_e2m1fn_x2) {
    TORCH_CHECK_NOT_IMPLEMENTED(
        false,
        "Casting from ", src, " to ", dst, " is not supported. "
        "torch.float4_e2m1fn_x2 packs two fp4 values per byte, so there is no "
        "elementwise conversion. To decode, use .view(torch.uint8) and unpack "
        "the nibbles (low 4 bits are the first element, high 4 bits the "
        "second); to encode, pack fp4 codes into torch.uint8 and "
        ".view(torch.float4_e2m1fn_x2).");
  }
  if (dst == ScalarType::Float6_e2m3fn_x4 ||
      src == ScalarType::Float6_e2m3fn_x4) {
    TORCH_CHECK_NOT_IMPLEMENTED(
        false,
        "Casting from ", src, " to ", dst, " is not supported. "
        "torch.float6_e2m3fn_x4 packs four fp6 values into three bytes, so "
        "there is no elementwise conversion. To decode, use "
        ".unsqueeze(-1).view(torch.uint8) "
        "and unpack each 3-byte group as a little-endian 24-bit word whose "
        "bits [6i, 6i + 6) hold value i; to encode, pack fp6 codes the same way "
        "into torch.uint8 and .view(torch.float6_e2m3fn_x4).");
  }
  TORCH_CHECK_NOT_IMPLEMENTED(
      false,
      "Casting from ", src, " to ", dst, " is not supported: ",
      isShellType(src) ? src : dst,
      " is a shell dtype with no defined conversions. Use .view() to "
      "reinterpret the bytes as a same-size integer dtype instead.");
}

static Tensor & copy_impl(Tensor & self, const Tensor & src, bool non_blocking) {
  // TODO: this should be handled during dispatch, but that's missing...
  TORCH_CHECK(self.defined(), "self is undefined");
  TORCH_CHECK(src.defined(), "src is undefined");

  // FBGeMM kernel support exists only for the following case,
  // 1. Memory Format for source and destination tensors is contiguous.
  // 2. Device for both the source and destination tensor is CPU.
  // 3. dtype conversion between FP32->FP16 and FP16->FP32.
  // This checks that self.sizes() == src.sizes() because this code path doesn't
  // support broadcasting. This also guards against out of bounds memory access
  // when copying, see fbgemm::Float16ToFloat_ref.
  // https://github.com/pytorch/pytorch/issues/88543
  #ifdef USE_FBGEMM
    if (((self.dtype() == at::kFloat && src.dtype() == at::kHalf) ||
        (self.dtype() == at::kHalf && src.dtype() == at::kFloat)) &&
        (self.device().is_cpu() && src.device().is_cpu()) &&
        has_same_dense_layout(self, src)) {
      if (src.dtype() == at::kFloat && self.dtype() == at::kHalf) {
        auto* output_ptr =
            reinterpret_cast<fbgemm::float16*>(self.data_ptr<at::Half>());
        if (self.numel() < at::internal::GRAIN_SIZE) {
          fbgemm::FloatToFloat16_simd(src.const_data_ptr<float>(), output_ptr, self.numel());
        } else {
          at::parallel_for(
              0,
              self.numel(),
              at::internal::GRAIN_SIZE,
              [&](int64_t begin, int64_t end) {
                fbgemm::FloatToFloat16_simd(
                    src.const_data_ptr<float>() + begin,
                    output_ptr + begin,
                  end - begin);
              });
        }
      } else {
        auto in_data = reinterpret_cast<const fbgemm::float16*>(
            src.const_data_ptr<at::Half>());
        auto* output_ptr = self.data_ptr<float>();
        if (self.numel() < at::internal::GRAIN_SIZE) {
          fbgemm::Float16ToFloat_simd(in_data, output_ptr, self.numel());
        } else {
          at::parallel_for(
              0,
              self.numel(),
              at::internal::GRAIN_SIZE,
              [&](int64_t begin, int64_t end) {
                fbgemm::Float16ToFloat_simd(
                    in_data + begin, output_ptr + begin, end - begin);
              });
        }
      }
      return self;
    }
  #endif

  if (self.is_same(src)) {
    return self;
  }

  // Checked for every device, including meta and out-of-tree backends, so
  // eager and FakeTensor tracing reject the same casts.
  check_shell_dtype_cast(src.scalar_type(), self.scalar_type());

  // Copies into meta self are OK and just ignored (similar to inplace)
  if (self.is_meta()) {
    auto shape = infer_size_symdimvector(self.sym_sizes(), src.sym_sizes());
    TORCH_CHECK(
        self.sym_sizes().equals(shape),
        "output with shape ",
        self.sym_sizes(),
        " doesn't match the broadcast shape ",
        shape);
    return self;
  }

  if (src.is_meta()) {
    TORCH_CHECK_NOT_IMPLEMENTED(false, "Cannot copy out of meta tensor; no data!")
  }

  if (hasNonPowerOfTwoElementSize(self.scalar_type())) {
    // Check broadcasting here so errors report shapes without the byte dim.
    auto shape = infer_size_symdimvector(self.sym_sizes(), src.sym_sizes());
    TORCH_CHECK(
        self.sym_sizes().equals(shape),
        "output with shape ",
        self.sym_sizes(),
        " doesn't match the broadcast shape ",
        shape);
    auto self_bytes = self.unsqueeze(-1).view(kByte);
    copy_impl(self_bytes, src.unsqueeze(-1).view(kByte), non_blocking);
    return self;
  }

  // Re-dispatch copies when either src or self device not implemented here (e.g. XLA).
  // _copy_from has a proper device dispatch setup.
  // This includes:
  //   cpu_tensor.copy_(xla_tensor) => xla_tensor._copy_from(cpu_tensor)
  //   xla_tensor.copy_(cpu_tensor) => cpu_tensor._copy_from(xla_tensor)
  // Both the _copy_from calls above will be dispatched to XLA's _copy_from kernels.

  if (!is_supported_device(src.device()) || !is_supported_device(self.device())) {
    at::_copy_from(src, self, non_blocking);
    return self;
  }

  if (self.is_quantized() && !src.is_quantized()) {
    return quantized_copy_from_float_(self, src);
  }

  if (self.is_quantized() && src.is_quantized()) {
    TORCH_CHECK(self.qscheme() == src.qscheme(),
                "Quantized Copy only works with same qscheme");
    TORCH_CHECK(self.scalar_type() == src.scalar_type());
    set_quantizer_(self, src.quantizer());
  }

  if (!self.is_quantized() && src.is_quantized()) {
    TORCH_CHECK(false, "Copying from quantized Tensor to non-quantized Tensor is not allowed, please use dequantize to get a float Tensor from a quantized Tensor");
  }

  if (self.device().type() == at::kVulkan || src.device().type() == at::kVulkan) {
  #ifdef USE_VULKAN_API
    return vulkan::ops::copy_(self, src);
  #else
    return at::vulkan::vulkan_copy_(self, src);
  #endif
  }

  if (self.device().type() == at::kMetal || src.device().type() == at::kMetal) {
    return at::metal::metal_copy_(self, src);
  }

  // Exit early if self and src are views of the same data
  const bool is_alias = self.is_alias_of(src);
  const bool is_same_data = (
      is_alias &&
      self.storage_offset() == src.storage_offset() &&
      self.strides().equals(src.strides()) &&
      self.sizes().equals(src.sizes()) &&
      self.scalar_type() == src.scalar_type() &&
      self.is_conj() == src.is_conj() &&
      self.is_neg() == src.is_neg()
    );
  if (is_same_data) {
    return self;
  }

  // The typed bool copy kernel canonicalizes non-standard true values, and
  // TensorIterator parallelizes copies at or above GRAIN_SIZE.
  if (self.numel() < at::internal::GRAIN_SIZE &&
      self.scalar_type() == src.scalar_type() &&
      self.scalar_type() != at::kBool &&
      self.device().is_cpu() && src.device().is_cpu() &&
      !self.is_quantized() &&
      self.is_conj() == src.is_conj() &&
      self.is_neg() == src.is_neg() &&
      !is_alias &&
      has_same_dense_layout(self, src)) {
    if (self.numel() > 0) {
      std::memcpy(
          self.data_ptr(),
          src.const_data_ptr(),
          static_cast<size_t>(self.numel()) * self.itemsize());
    }
    return self;
  }

  auto iter = TensorIteratorConfig()
    .add_output(self)
    .add_const_input(src)
    .resize_outputs(false)
    .check_all_same_dtype(false)
    .check_all_same_device(false)
    .build();

  if (iter.numel() == 0) {
    return self;
  }

  DeviceType device_type = iter.device_type(0);
  if (iter.device_type(1) == kCUDA) {
    device_type = kCUDA;
  } else if (iter.device_type(1) == kHIP) {
    device_type = kHIP;
  } else if (iter.device_type(1) == kMPS) {
    device_type = kMPS;
  } else if (iter.device_type(1) == kXPU){
    device_type = kXPU;
  }

  // TODO: if we need to, we can also enable this path for quantized tensor
  if (device_type == kCPU && copy_transpose_valid(self, src) && !self.is_quantized()) {
    copy_same_type_transpose_(self, src);
    return self;
  }
  if (device_type == kCPU && copy_batched_transpose_valid(self, src) && !self.is_quantized()) {
    copy_batched_transpose_(self, src);
    return self;
  }

#ifdef USE_MPS
  if (self.device().type() == at::kMPS || src.device().type() == at::kMPS) {
    return at::native::mps::mps_copy_(self, src, non_blocking);
  }
#endif

  if(!(self.is_complex() || self.dtype() == at::kBool) && src.is_complex()) {
    TORCH_WARN_ONCE("Casting complex values to real discards the imaginary part");
  }
  copy_stub(device_type, iter, non_blocking);
  return self;
}

Tensor copy_meta(const Tensor& self, const Tensor& src, bool non_blocking) {
  // Must directly use self(), so we can dispatch properly is self is a subclass
  auto r = clone_preserve_strides(self);
  r.copy_(src, non_blocking);
  return r;
}

Tensor copy(const Tensor& self, const Tensor& src, bool non_blocking) {
  at::Tensor r;
  // copy() is the "functional" form of copy_(). It exists so we can properly functionalize copy_(), but:
  // (1) It isn't exposed to the frontend (no python bindings)
  // (2) It isn't exposed to the backend (it's a composite, that decomposes into to() and expand_as() calls.
  auto self_storage = self.unsafeGetTensorImpl()->unsafe_storage().unsafeGetStorageImpl();
  // If self has no real storage, we can't actually clone it.
  // Instead, generate an empty tensor with the right sizes/strides, since we should be able to assume
  // that copy_() will fully overwrite all data with that of src
  if (self_storage->nbytes() == 0) {
    r = at::empty_strided(self.sizes(), self.strides(), self.options());
  } else {
    r = clone_preserve_strides(self);
  }
  r.copy_(src, non_blocking);
  return r;
}

Tensor& copy_out(const Tensor& self, const Tensor& src, bool non_blocking, Tensor& out) {
  // Functional copy() starts from clone_preserve_strides(self), which clones
  // all of self's storage. out= discards the result's strides and the copy
  // overwrites every element, so only self's sizes, dtype and device matter.
  // Quantized self keeps copy(): copy_() into an empty quantized tensor would
  // not get self's quantizer.
  const bool dense = !areAnyTensorSubclassLike({self, src, out}) &&
      self.layout() == kStrided && src.layout() == kStrided && out.layout() == kStrided &&
      !self.is_nested() && !src.is_nested() && !out.is_nested() &&
      (self.device().is_cpu() || self.device().is_cuda()) &&
      !self.is_quantized() && !isShellType(self.scalar_type());
  // get_overlap_status() compares storages, not addresses. Separate storages
  // can share memory (e.g. two from_file(shared=True) mappings of one file),
  // but every in-tree way to create them makes the storage non-resizable, so
  // resizable() is a conservative proxy for ruling that out.
  if (dense &&
      self.device() == src.device() && self.device() == out.device() &&
      self.scalar_type() == src.scalar_type() &&
      self.scalar_type() == out.scalar_type() &&
      self.sizes().equals(src.sizes()) && self.sizes().equals(out.sizes()) &&
      src.storage().resizable() && out.storage().resizable() &&
      at::get_overlap_status(src, out) == at::MemOverlapStatus::No) {
    return out.copy_(src, non_blocking);
  }

  auto result = dense ? at::empty(self.sizes(), self.options()).copy_(src, non_blocking)
                      : at::copy(self, src, non_blocking);
  // Same as resize_out_helper and copy_arg in
  // aten/src/ATen/templates/CompositeViewCopyKernels.cpp.
  resize_output(out, result.sizes());
  TORCH_CHECK(result.dtype() == out.dtype(),
      "Expected out tensor to have dtype ", result.dtype(), ", but got ", out.dtype(), " instead");
  TORCH_CHECK(result.device() == out.device(),
      "Expected out tensor to have device ", result.device(), ", but got ", out.device(), " instead");
  return out.copy_(result);
}

::std::vector<at::Tensor> _foreach_copy(at::TensorList self, at::TensorList src, bool non_blocking) {
  check_foreach_api_restrictions(self, src);
  std::vector<at::Tensor> outs;
  outs.reserve(self.size());
  // This is a very slow implementation, but needs to directly call the copy() kernel above to handle
  // when self has zero storage.
  // This kernel should never really be run, except with debugging using compile(backend="aot_eager")
  for (const auto i : c10::irange(src.size())) {
    const auto& curr_src = src[i];
    const auto& curr_self = self[i];
    outs.push_back(at::copy(curr_self, curr_src, non_blocking));
  }
  return outs;
}

Tensor& copy_(Tensor& self, const Tensor& src, bool non_blocking) {
  {
    if (self._is_zerotensor()) {
     TORCH_CHECK(false, "ZeroTensors are immutable. Please materialize the tensor using `.clone()`, if you want a mutable zero tensor.");
    }
    if (src._is_zerotensor()) {
      return self.zero_();
    }
    copy_impl(self, src, non_blocking);
  }
  return self;
}

void copy_ignoring_overlaps(const TensorBase &dst, const TensorBase &src) {
  // Called when we are copying into an overlapping index `dst`, but we don't
  // care which writer wins. Hacky but it works. This is only used by
  // CUDA_tensor_apply2 in case that there are write overlaps.
  // FIXME: really, overlapping writes should be illegal/an error in Torch
  auto iter = TensorIteratorConfig()
      .add_output(dst)
      .add_const_input(src)
      .resize_outputs(false)
      .set_check_mem_overlap(false)
      .check_all_same_dtype(true)
      .check_all_same_device(true)
      .build();
  copy_stub(iter.device_type(), iter, /*non_blocking=*/false);
}

void _propagate_xla_data(const Tensor& input, const Tensor& output) {
  TORCH_INTERNAL_ASSERT(input.device().type() == kXLA, "This op should only be called by XLA")
}

DEFINE_DISPATCH(copy_stub);

} // namespace at::native
