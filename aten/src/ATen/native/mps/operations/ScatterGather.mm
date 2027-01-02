//  Copyright © 2022 Apple Inc.
#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/Context.h>
#include <ATen/OpMathType.h>
#include <ATen/native/TensorAdvancedIndexing.h>
#include <ATen/native/mps/OperationUtils.h>
#include <c10/metal/common.h>
#include <optional>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/gather_native.h>
#include <ATen/ops/index_select.h>
#include <ATen/ops/scatter_add_native.h>
#include <ATen/ops/scatter_native.h>
#include <ATen/ops/view_as_real.h>
#endif

namespace at::native {

namespace mps {
#ifndef PYTORCH_JIT_COMPILE_SHADERS
static auto& lib = MetalShaderLibrary::getBundledLibrary();
#else
#include <ATen/native/mps/ScatterGather_metallib.h>
#endif

// Fast path applies when output, src, and index are all contiguous, src
// matches index's shape (no broadcasting), and index matches output's shape
// outside `dim`. Indexing math collapses to a single mod + div per thread.
static bool can_use_dense_scatter(const Tensor& output, const Tensor& index, int64_t dim) {
  if (!output.is_contiguous() || !index.is_contiguous()) {
    return false;
  }
  for (const auto i : c10::irange(output.dim())) {
    if (i == dim) {
      continue;
    }
    if (output.size(i) != index.size(i)) {
      return false;
    }
  }
  return true;
}

static int64_t dense_inner_size(const Tensor& output, int64_t dim) {
  int64_t inner = 1;
  for (int64_t i = dim + 1; i < output.dim(); ++i) {
    inner *= output.size(i);
  }
  return inner;
}

// In-place scatter with reduce='set'. `self` already holds the output's
// initial contents (scatter_impl in TensorAdvancedIndexing.cpp does the
// self->out copy before invoking the stub).
static void scatter_set_metal(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& src) {
  TORCH_CHECK(index.scalar_type() == ScalarType::Long || index.scalar_type() == ScalarType::Int,
              "scatter: expected index to be Long or Int, got ",
              index.scalar_type());

  const auto ndim = static_cast<uint32_t>(index.dim());
  TORCH_CHECK(
      ndim <= c10::metal::max_ndim, "scatter: tensor rank ", ndim, " exceeds Metal max of ", c10::metal::max_ndim);
  const int64_t output_dim_size = self.size(dim);
  const int64_t total = index.numel();
  const bool use_dense = can_use_dense_scatter(self, index, dim) && src.is_contiguous() && src.sizes() == index.sizes();

  MPSStream* stream = getCurrentMPSStream();
  dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      if (use_dense) {
        const int64_t inner_size = dense_inner_size(self, dim);
        const int64_t index_dim_size = index.size(dim);
        auto pso = lib.getPipelineStateForFunc(
            fmt::format("scatter_set_dense_{}_{}", scalarToMetalTypeString(self), scalarToMetalTypeString(index)));
        [encoder setComputePipelineState:pso];
        mtl_dispatch1DJobChunked(encoder, pso, total, [&](int64_t tid_offset) {
          mtl_setArgs(encoder,
                      self,
                      src,
                      index,
                      inner_size,
                      index_dim_size,
                      output_dim_size,
                      tid_offset,
                      stream->getErrorBuffer());
        });
      } else {
        auto sizes = index.sizes();
        c10::metal::vec3<uint32_t> ndim_dim = {ndim, static_cast<uint32_t>(dim), 0};
        auto pso = lib.getPipelineStateForFunc(
            fmt::format("scatter_set_{}_{}", scalarToMetalTypeString(self), scalarToMetalTypeString(index)));
        [encoder setComputePipelineState:pso];
        mtl_dispatch1DJobChunked(encoder, pso, total, [&](int64_t tid_offset) {
          mtl_setArgs(encoder,
                      self,
                      src,
                      index,
                      sizes,
                      self.strides(),
                      src.strides(),
                      index.strides(),
                      ndim_dim,
                      output_dim_size,
                      tid_offset,
                      stream->getErrorBuffer());
        });
      }
    }
  });
}

// Dense scatter with reduce='set' and a scalar source. Avoids the
// `at::empty + fill_` temp tensor the legacy path materialized for
// scatter.value. Falls back to allocating a src tensor and reusing
// scatter_set_metal when the dense layout assumptions don't hold.
static void scatter_fill_metal(const Tensor& self, int64_t dim, const Tensor& index, const Scalar& value) {
  if (!can_use_dense_scatter(self, index, dim) || !index.is_contiguous()) {
    Tensor src = at::empty(index.sizes(), self.options());
    src.fill_(value);
    scatter_set_metal(self, dim, index, src);
    return;
  }

  TORCH_CHECK(index.scalar_type() == ScalarType::Long || index.scalar_type() == ScalarType::Int,
              "scatter: expected index to be Long or Int, got ",
              index.scalar_type());
  const int64_t output_dim_size = self.size(dim);
  const int64_t inner_size = dense_inner_size(self, dim);
  const int64_t index_dim_size = index.size(dim);
  const int64_t total = index.numel();

  MPSStream* stream = getCurrentMPSStream();
  dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      // MPSScalar owns a DataPtr (non-copyable); construct inside the block so
      // ObjC's capture-by-value doesn't try to copy it. setBytes copies the
      // value into the command buffer, so the local lifetime is fine.
      MPSScalar mps_value = getMPSScalar(value, self.scalar_type());
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      auto pso = lib.getPipelineStateForFunc(
          fmt::format("scatter_set_dense_value_{}_{}", scalarToMetalTypeString(self), scalarToMetalTypeString(index)));
      [encoder setComputePipelineState:pso];
      mtl_dispatch1DJobChunked(encoder, pso, total, [&](int64_t tid_offset) {
        mtl_setArgs(encoder,
                    self,
                    mps_value,
                    index,
                    inner_size,
                    index_dim_size,
                    output_dim_size,
                    tid_offset,
                    stream->getErrorBuffer());
      });
    }
  });
}

// XOR every element's sign bit. Used as the pre- and post-pass that brackets
// a signed int64 amin/amax scatter (Metal's atomic_min/max work on ulong,
// so we encode signed values by flipping the sign bit to make signed order
// match unsigned order; the encoding is its own inverse).
static void dispatch_signbit_xor_long(id<MTLComputeCommandEncoder> encoder, MPSStream* stream, const Tensor& self) {
  TORCH_CHECK(self.is_contiguous(), "scatter_reduce(amin/amax) on int64 requires contiguous self");
  auto pso = lib.getPipelineStateForFunc("scatter_signbit_xor_long");
  [encoder setComputePipelineState:pso];
  mtl_dispatch1DJobChunked(
      encoder, pso, self.numel(), [&](int64_t tid_offset) { mtl_setArgs(encoder, self, tid_offset); });
}

// Atomic Metal scatter for one of {add, prod, amin, amax}. Picks the dense
// kernel when output/src/index are contiguous and shape-aligned outside dim,
// strided kernel otherwise.
static void scatter_reduce_metal(const Tensor& self,
                                 int64_t dim,
                                 const Tensor& index,
                                 const Tensor& src,
                                 std::string_view op) {
  TORCH_CHECK(index.scalar_type() == ScalarType::Long || index.scalar_type() == ScalarType::Int,
              "scatter_reduce: expected index to be Long or Int, got ",
              index.scalar_type());
  const auto ndim = static_cast<uint32_t>(index.dim());
  TORCH_CHECK(
      ndim <= c10::metal::max_ndim, "scatter: tensor rank ", ndim, " exceeds Metal max of ", c10::metal::max_ndim);
  const int64_t output_dim_size = self.size(dim);
  const int64_t total = index.numel();
  // See Note [Enabling Deterministic Operations]
  // The operation is normally nondeterministic because of atomic accumulation
  // across multiple threads. To make it deterministic, dispatch only one thread
  // per batch, so the accumulations are serialized.
  const bool serial = at::globalContext().deterministicAlgorithms() &&
      !c10::isIntegralType(self.scalar_type(), /*includeBool=*/true) && (op == "add" || op == "prod");
  const auto opmath_type = toOpMathType(self.scalar_type());
  if (serial && (self.scalar_type() != opmath_type || index.scalar_type() != ScalarType::Long)) {
    auto self_opmath = self.to(opmath_type);
    scatter_reduce_metal(self_opmath, dim, index.to(ScalarType::Long), src.to(opmath_type), op);
    self.copy_(self_opmath);
    return;
  }
  const bool use_dense =
      !serial && can_use_dense_scatter(self, index, dim) && src.is_contiguous() && src.sizes() == index.sizes();
  const int64_t dispatch_total = serial ? total / index.size(dim) : total;
  // Signed int64 amin/amax needs an encode/decode bracket so signed ordering
  // maps onto the unsigned atomic_min/max Metal exposes. Requires contiguous
  // self so we can sweep it as a flat ulong buffer. The ulong atomic_min/max
  // intrinsic is only available at runtime on macOS 15+.
  const bool needs_signbit_xor = self.scalar_type() == ScalarType::Long && (op == "amin" || op == "amax");
  if (needs_signbit_xor) {
    TORCH_CHECK(self.is_contiguous(), "scatter_reduce(amin/amax) on int64 currently requires contiguous self");
  }

  MPSStream* stream = getCurrentMPSStream();
  dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      if (needs_signbit_xor) {
        dispatch_signbit_xor_long(encoder, stream, self);
      }
      if (use_dense) {
        const int64_t inner_size = dense_inner_size(self, dim);
        const int64_t index_dim_size = index.size(dim);
        auto pso = lib.getPipelineStateForFunc(
            fmt::format("scatter_{}_dense_{}_{}", op, scalarToMetalTypeString(self), scalarToMetalTypeString(index)));
        [encoder setComputePipelineState:pso];
        mtl_dispatch1DJobChunked(encoder, pso, dispatch_total, [&](int64_t tid_offset) {
          mtl_setArgs(encoder,
                      self,
                      src,
                      index,
                      inner_size,
                      index_dim_size,
                      output_dim_size,
                      tid_offset,
                      stream->getErrorBuffer());
        });
      } else {
        auto sizes = index.sizes();
        c10::metal::vec3<uint32_t> ndim_dim = {ndim, static_cast<uint32_t>(dim), 0};
        auto pso = lib.getPipelineStateForFunc(fmt::format("scatter_{}_strided_{}_{}{}",
                                                           op,
                                                           scalarToMetalTypeString(self),
                                                           scalarToMetalTypeString(index),
                                                           serial ? "_serial" : ""));
        [encoder setComputePipelineState:pso];
        mtl_dispatch1DJobChunked(encoder, pso, dispatch_total, [&](int64_t tid_offset) {
          mtl_setArgs(encoder,
                      self,
                      src,
                      index,
                      sizes,
                      self.strides(),
                      src.strides(),
                      index.strides(),
                      ndim_dim,
                      output_dim_size,
                      tid_offset,
                      stream->getErrorBuffer());
        });
      }
      if (needs_signbit_xor) {
        dispatch_signbit_xor_long(encoder, stream, self);
      }
    }
  });
}

// Metal gather: output[c] = input[c with c[dim] replaced by index[c]] for
// every coord c in index's shape. No atomics needed since each output position
// is written exactly once.
static void gather_metal(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& output) {
  TORCH_CHECK(index.scalar_type() == ScalarType::Long || index.scalar_type() == ScalarType::Int,
              "gather: expected index to be Long or Int, got ",
              index.scalar_type());
  const auto ndim = static_cast<uint32_t>(index.dim());
  TORCH_CHECK(
      ndim <= c10::metal::max_ndim, "gather: tensor rank ", ndim, " exceeds Metal max of ", c10::metal::max_ndim);
  const int64_t input_dim_size = self.size(dim);
  const int64_t total = index.numel();
  // Dense fast path: output/index/self all contiguous (the dense offset
  // formula assumes self has row-major strides) and input.size(i) ==
  // output.size(i) for i != dim (no slicing).
  bool use_dense = output.is_contiguous() && index.is_contiguous() && self.is_contiguous();
  if (use_dense) {
    for (const auto i : c10::irange(self.dim())) {
      if (i != dim && self.size(i) != output.size(i)) {
        use_dense = false;
        break;
      }
    }
  }

  MPSStream* stream = getCurrentMPSStream();
  dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
      if (use_dense) {
        const int64_t inner_size = dense_inner_size(output, dim);
        const int64_t output_dim_size = output.size(dim);
        auto pso = lib.getPipelineStateForFunc(
            fmt::format("gather_dense_{}_{}", scalarToMetalTypeString(output), scalarToMetalTypeString(index)));
        [encoder setComputePipelineState:pso];
        mtl_dispatch1DJobChunked(encoder, pso, total, [&](int64_t tid_offset) {
          mtl_setArgs(encoder,
                      output,
                      self,
                      index,
                      inner_size,
                      output_dim_size,
                      input_dim_size,
                      tid_offset,
                      stream->getErrorBuffer());
        });
      } else {
        auto sizes = index.sizes();
        c10::metal::vec3<uint32_t> ndim_dim = {ndim, static_cast<uint32_t>(dim), 0};
        auto pso = lib.getPipelineStateForFunc(
            fmt::format("gather_strided_{}_{}", scalarToMetalTypeString(output), scalarToMetalTypeString(index)));
        [encoder setComputePipelineState:pso];
        mtl_dispatch1DJobChunked(encoder, pso, total, [&](int64_t tid_offset) {
          mtl_setArgs(encoder,
                      output,
                      self,
                      index,
                      sizes,
                      output.strides(),
                      self.strides(),
                      index.strides(),
                      ndim_dim,
                      input_dim_size,
                      tid_offset,
                      stream->getErrorBuffer());
        });
      }
    }
  });
}
} // namespace mps

static Tensor maybe_expand_0_dim(const Tensor& t) {
  return t.dim() == 0 ? t.view({1}) : t;
}

// For an index expanded along every dim but 0 (e.g. idx.view(-1, 1).expand_as(src)), returns its 1-D view.
static std::optional<Tensor> expanded_index_rows(const Tensor& index, int64_t dim, const Tensor& a, const Tensor& b) {
  if (dim != 0 || index.dim() < 2 || index.dim() > c10::metal::max_ndim || index.is_contiguous()) {
    return std::nullopt;
  }

  // index_add/index_select use 32-bit offsets; larger tensors keep the 64-bit strided kernels.
  if (!mps::offsetsFitIn<uint32_t>(index, a, b)) {
    return std::nullopt;
  }

  for (const auto d : c10::irange(1, index.dim())) {
    if (index.size(d) != 1 && index.stride(d) != 0) {
      return std::nullopt;
    }

    if (index.size(d) != a.size(d) || index.size(d) != b.size(d)) {
      return std::nullopt;
    }
  }

  return index.as_strided({index.size(0)}, {index.stride(0)});
}

// gather_stub: read input at indexed positions per the gather contract. The
// shared TORCH_IMPL_FUNC(gather_out) handles dim wrap and the empty-numel
// early return before invoking us. Complex flows through unchanged via
// float2/half2 templates (no view_as_real shim).
static void gather_mps_kernel(const Tensor& result, const Tensor& self, int64_t dim, const Tensor& index) {
  if (self.numel() == 0 || index.numel() == 0) {
    return;
  }
  TORCH_CHECK(self.scalar_type() == result.scalar_type(), "gather(): self and result must have the same scalar type");
  if (auto rows = expanded_index_rows(index, dim, self, result)) {
    Tensor out = result;
    at::index_select_out(out, self, 0, *rows);
    return;
  }
  auto self_view = self.dim() == 0 ? self.view({1}) : self;
  auto index_view = maybe_expand_0_dim(index);
  auto result_view = maybe_expand_0_dim(result);
  dim = at::maybe_wrap_dim(dim, self_view.dim());
  TORCH_CHECK(dim >= 0 && dim < self_view.dim(), "gather(): Indexing dim ", dim, " is out of bounds of tensor");
  TORCH_CHECK(index_view.dim() == self_view.dim() && index_view.dim() == result_view.dim(),
              "Input, index and result must have same rank");
  for (const auto i : c10::irange(self_view.dim())) {
    TORCH_CHECK(i == dim || index_view.size(i) <= self_view.size(i),
                "Index dim must not exceed input dim except at gathering axis");
    TORCH_CHECK(result_view.size(i) == index_view.size(i), "result and index must have matching sizes");
  }
  mps::gather_metal(self_view, dim, index_view, result_view);
}

REGISTER_DISPATCH(gather_stub, &gather_mps_kernel);

static std::string_view reduce_op_to_mps_string(const ReductionType& op) {
  switch (op) {
    case ReductionType::SUM:
      return "add";
    case ReductionType::PROD:
      return "prod";
    case ReductionType::MIN:
      return "amin";
    case ReductionType::MAX:
      return "amax";
    case ReductionType::MEAN:
      // Pre-existing behavior: scatter_reduce(mean) on MPS accumulated as
      // sum (no divide-by-count). True mean semantics is follow-up work.
      return "add";
  }
  TORCH_CHECK(false, "Unsupported reduction type: ", static_cast<int>(op));
}

// Common pre-dispatch shape/dtype checks shared by all reduce-mode stubs.
static void scatter_reduce_check(const Tensor& self, const Tensor& index, const Tensor& src) {
  TORCH_CHECK(self.scalar_type() == src.scalar_type(), "scatter(): self and src must have the same scalar type");
  TORCH_CHECK(index.dim() == self.dim() && index.dim() == src.dim(), "Input, index and src must have same rank");
}

// scatter_stub: in-place set with a Tensor src. self is the writable output
// (pre-loaded by scatter_impl in TensorAdvancedIndexing.cpp).
static void scatter_mps_kernel(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& src) {
  if (self.numel() == 0 || index.numel() == 0 || src.numel() == 0) {
    return;
  }
  TORCH_CHECK(self.scalar_type() == src.scalar_type(), "scatter(): self and src must have the same scalar type");
  // Complex types map to float2/half2 in the Metal kernels (see
  // scalarToMetalTypeString), so no view_as_real shim is needed.
  auto self_view = self.dim() == 0 ? self.view({1}) : self;
  auto src_view = maybe_expand_0_dim(src);
  auto index_view = maybe_expand_0_dim(index);
  dim = at::maybe_wrap_dim(dim, self_view.dim());
  TORCH_CHECK(dim >= 0 && dim < self_view.dim(), "scatter(): Indexing dim ", dim, " is out of bounds of tensor");
  TORCH_CHECK(index_view.dim() == self_view.dim() && index_view.dim() == src_view.dim(),
              "Input, index and src must have same rank");
  for (const auto i : c10::irange(self_view.dim())) {
    TORCH_CHECK(index_view.size(i) <= src_view.size(i), "Index dim must not exceed src dim");
    TORCH_CHECK(i == dim || index_view.size(i) <= self_view.size(i),
                "Index dim must not exceed input dim except at gathering axis");
  }
  mps::scatter_set_metal(self_view, dim, index_view, src_view);
}

// scatter_fill_stub: in-place set with a scalar value. Uses the dense
// scatter_set_dense_value kernel when possible (skips temp-src materialization).
static void scatter_fill_mps_kernel(const Tensor& self, int64_t dim, const Tensor& index, const Scalar& value) {
  if (self.numel() == 0 || index.numel() == 0) {
    return;
  }
  // MPSScalar carries c10::complex<float>/<Half> via its union and Metal kernels
  // are templated on float2/half2, so complex scalars flow through unchanged.
  auto self_view = self.dim() == 0 ? self.view({1}) : self;
  auto index_view = maybe_expand_0_dim(index);
  dim = at::maybe_wrap_dim(dim, self_view.dim());
  TORCH_CHECK(dim >= 0 && dim < self_view.dim(), "scatter(): Indexing dim ", dim, " is out of bounds of tensor");
  TORCH_CHECK(index_view.dim() == self_view.dim(), "Input and index must have same rank");
  for (const auto i : c10::irange(self_view.dim())) {
    TORCH_CHECK(i == dim || index_view.size(i) <= self_view.size(i),
                "Index dim must not exceed input dim except at gathering axis");
  }
  mps::scatter_fill_metal(self_view, dim, index_view, value);
}

// Shared scatter-reduce dispatch used by add / reduce / scalar_reduce /
// reduce_two stubs. mean accumulates as sum here; the divide-by-count
// post-pass for scatter_reduce.two happens in shared scatter_reduce_two.
static void scatter_reduce_dispatch(const Tensor& self,
                                    int64_t dim,
                                    const Tensor& index,
                                    const Tensor& src,
                                    const ReductionType& reduce) {
  if (self.numel() == 0 || index.numel() == 0 || src.numel() == 0) {
    return;
  }
  // Match CPU: scatter_reduce(mean) isn't defined for bool.
  TORCH_CHECK(reduce != ReductionType::MEAN || self.scalar_type() != ScalarType::Bool,
              "scatter_reduce: reduce='mean' not implemented for 'Bool'");
  auto self_view = self.dim() == 0 ? self.view({1}) : self;
  auto src_view = maybe_expand_0_dim(src);
  auto index_view = maybe_expand_0_dim(index);
  dim = at::maybe_wrap_dim(dim, self_view.dim());
  scatter_reduce_check(self_view, index_view, src_view);
  mps::scatter_reduce_metal(self_view, dim, index_view, src_view, reduce_op_to_mps_string(reduce));
}

static void scatter_add_mps_kernel(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& src) {
  // Keep the current kernel in deterministic mode (index_add_ is not deterministic for floating types)
  // and for complex types (index_add_ multiplies by alpha, which turns (inf, 0) into (inf, nan)).
  if (!at::globalContext().deterministicAlgorithms() && !self.is_complex()) {
    if (auto rows = expanded_index_rows(index, dim, self, src)) {
      self.index_add_(0, *rows, src.narrow(0, 0, index.size(0)));
      return;
    }
  }
  scatter_reduce_dispatch(self, dim, index, src, ReductionType::SUM);
}

static void scatter_reduce_mps_kernel(const Tensor& self,
                                      int64_t dim,
                                      const Tensor& index,
                                      const Tensor& src,
                                      const ReductionType& reduce) {
  scatter_reduce_dispatch(self, dim, index, src, reduce);
}

static void scatter_scalar_reduce_mps_kernel(const Tensor& self,
                                             int64_t dim,
                                             const Tensor& index,
                                             const Scalar& value,
                                             const ReductionType& reduce) {
  Tensor src = at::empty(index.sizes(), self.options());
  src.fill_(value);
  scatter_reduce_dispatch(self, dim, index, src, reduce);
}

static void scatter_reduce_two_mps_kernel(const Tensor& self,
                                          const int64_t dim,
                                          const Tensor& index,
                                          const Tensor& src,
                                          const ReductionType& reduce) {
  scatter_reduce_dispatch(self, dim, index, src, reduce);
}

REGISTER_DISPATCH(scatter_stub, &scatter_mps_kernel);
REGISTER_DISPATCH(scatter_fill_stub, &scatter_fill_mps_kernel);
REGISTER_DISPATCH(scatter_add_stub, &scatter_add_mps_kernel);
REGISTER_DISPATCH(scatter_reduce_stub, &scatter_reduce_mps_kernel);
REGISTER_DISPATCH(scatter_scalar_reduce_stub, &scatter_scalar_reduce_mps_kernel);
REGISTER_DISPATCH(scatter_reduce_two_stub, &scatter_reduce_two_mps_kernel);
} // namespace at::native
