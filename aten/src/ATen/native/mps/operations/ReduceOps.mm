//  Copyright © 2022 Apple Inc.
#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/CollapseDims.h>
#include <ATen/ExpandUtils.h>
#include <ATen/OpMathType.h>
#include <ATen/TensorUtils.h>
#include <ATen/ceil_div.h>
#include <ATen/native/Pool.h>
#include <ATen/native/ReduceOps.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <ATen/native/mps/OperationUtils.h>
#include <ATen/native/mps/kernels/ReduceOps.h>
#include <c10/util/irange.h>
#include <c10/util/safe_conv.h>
#include <c10/util/strides.h>
#include <algorithm>
#include <bit>
#include <numeric>
#include <utility>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/all_native.h>
#include <ATen/ops/amax.h>
#include <ATen/ops/amax_native.h>
#include <ATen/ops/amin.h>
#include <ATen/ops/amin_native.h>
#include <ATen/ops/any_native.h>
#include <ATen/ops/argmax_native.h>
#include <ATen/ops/argmin_native.h>
#include <ATen/ops/count_nonzero_native.h>
#include <ATen/ops/imag.h>
#include <ATen/ops/max_native.h>
#include <ATen/ops/min_native.h>
#include <ATen/ops/nansum_native.h>
#include <ATen/ops/real.h>
#include <ATen/ops/std_native.h>
#include <ATen/ops/sum.h>
#include <ATen/ops/sum_native.h>
#include <ATen/ops/trace_native.h>
#include <ATen/ops/var_native.h>
#endif

namespace at::native {
using namespace mps;

#ifndef PYTORCH_JIT_COMPILE_SHADERS
static auto& lib = MetalShaderLibrary::getBundledLibrary();
#else
#include <ATen/native/mps/ReduceOps_metallib.h>
#endif

enum MPSReductionType {
  MAX,
  MIN,
};

static void argmax_argmin_out_mps(const Tensor& input_t,
                                  std::optional<int64_t> dim,
                                  bool keepdim,
                                  const Tensor& output_t,
                                  MPSReductionType reduction_type,
                                  const std::string& func_name);
static void value_reduction_kernel_mps(TensorIterator& iter, const std::string& op_prefix);

static Tensor min_max_mps_impl(const Tensor& input_t, MPSReductionType reduction_type, const std::string& func_name) {
  Tensor output_t = at::empty({}, input_t.scalar_type(), std::nullopt, kMPS, std::nullopt, std::nullopt);
  if (output_t.numel() == 0 || input_t.numel() == 0) {
    return output_t;
  }
  auto iter = at::meta::make_reduction(input_t, output_t, IntArrayRef{}, /*keepdim=*/false, input_t.scalar_type());
  value_reduction_kernel_mps(iter, reduction_type == MPSReductionType::MIN ? "min_" : "max_");
  return output_t;
}

static void min_max_out_mps(const Tensor& input_t,
                            int64_t dim,
                            bool keepdim,
                            const Tensor& output_t,
                            const Tensor& indices_t,
                            MPSReductionType reduction_type,
                            const std::string& func_name) {
  if (output_t.numel() == 0) {
    return;
  }
  if (input_t.numel() == 1 && input_t.dim() == 0) {
    output_t.fill_(input_t);
    indices_t.fill_(0);
    return;
  }

  int64_t dim_ = maybe_wrap_dim(dim, input_t.dim());
  argmax_argmin_out_mps(input_t, dim_, keepdim, indices_t, reduction_type, func_name);
  int64_t dims[1] = {dim_};
  auto iter = at::meta::make_reduction(input_t, output_t, IntArrayRef(dims, 1), keepdim, input_t.scalar_type());
  value_reduction_kernel_mps(iter, reduction_type == MPSReductionType::MIN ? "min_" : "max_");
}

// Min/Max with dim
static std::tuple<Tensor, Tensor> min_max_mps_impl(const Tensor& input_t,
                                                   int64_t dim,
                                                   bool keepdim,
                                                   MPSReductionType reduction_type,
                                                   const std::string& func_name) {
  int64_t dim_ = maybe_wrap_dim(dim, input_t.dim());
  native::zero_numel_check_dims(input_t, dim_, "max()");

  // Calculate the output shape according to keepdim=True
  // If there is no dim argument, the input shape is flattened
  IntArrayRef input_shape = input_t.sizes();
  int64_t num_input_dims = input_shape.size();
  NSMutableArray<NSNumber*>* apparent_out_shape = nil;
  // Use this if keepdim is false
  int64_t num_output_dims = num_input_dims - 1;

  std::vector<int64_t> vec_apparent_out_shape(num_input_dims);
  std::vector<int64_t> vec_out_shape(num_output_dims);

  apparent_out_shape = [NSMutableArray<NSNumber*> arrayWithCapacity:num_input_dims];
  // Counter for shape when keepdim is false
  int out_i = 0;
  for (const auto i : c10::irange(num_input_dims)) {
    if (dim_ == i) {
      apparent_out_shape[i] = @1;
      vec_apparent_out_shape[i] = 1;
    } else {
      apparent_out_shape[i] = [NSNumber numberWithInt:input_shape[i]];
      vec_apparent_out_shape[i] = input_shape[i];
      vec_out_shape[out_i] = input_shape[i];
      out_i++;
    }
  }

  Tensor output_t;
  Tensor indices_t;
  if (!keepdim) {
    output_t =
        at::empty(IntArrayRef(vec_out_shape), input_t.scalar_type(), std::nullopt, kMPS, std::nullopt, std::nullopt);
    indices_t = at::empty(IntArrayRef(vec_out_shape), ScalarType::Long, std::nullopt, kMPS, std::nullopt, std::nullopt);
  } else {
    output_t = at::empty(
        IntArrayRef(vec_apparent_out_shape), input_t.scalar_type(), std::nullopt, kMPS, std::nullopt, std::nullopt);
    indices_t = at::empty(
        IntArrayRef(vec_apparent_out_shape), ScalarType::Long, std::nullopt, kMPS, std::nullopt, std::nullopt);
  }

  if (output_t.numel() == 0 || input_t.numel() == 0) {
    return std::tuple<Tensor, Tensor>{output_t, indices_t};
  }

  min_max_out_mps(input_t, dim, keepdim, output_t, indices_t, reduction_type, func_name);

  return std::tuple<Tensor, Tensor>{output_t, indices_t};
}

// Kernels view the input as [outer, dim, inner] with the middle `dim` reduced:
// e.g. reducing dim 1 of a [2, 3, 4, 5] tensor gives outer=2, dim=3, inner=20
enum class ReductionKernel {
  Generic, // fallback for any layout, one threadgroup per output
  Innermost, // inner == 1, contiguous rows: one simdgroup per outer (row)
  InnermostChunk, // Innermost with dim <= 256, several rows per simdgroup
  Outer, // inner > 1: threadgroups of 32 columns x 32 threads splitting `dim`
  OuterSmallDim, // inner > 1 and short dim (<= 256): one thread reduces a whole column
  Narrow, // contiguous Outer with inner < 32: one threadgroup reduces all inner columns at once
  Flat, // large full reduction (single output): pass 1 over contiguous slices
  FlatStrided, // Flat over a non-contiguous input that collapses to [rows, run]
  ArgCombine // argmax/argmin pass 2: merges segments, first occurrence wins
};

struct ReductionLayout {
  uint32_t outer_size;
  uint32_t dim_size;
  uint32_t inner_size;
  std::array<uint32_t, 4> strides;
  bool is_contiguous;

  static ReductionLayout contiguous(uint32_t outer_size, uint32_t dim_size, uint32_t inner_size) {
    return {outer_size, dim_size, inner_size, {inner_size, 1, dim_size * inner_size, 0}, true};
  }
};

struct ReductionPlan {
  ReductionKernel kernel = ReductionKernel::Generic;
  ReductionLayout layout;
  uint32_t num_segments = 1;
  uint32_t lanes = c10::metal::simdgroup_size;
  // FlatStrided only: [rows, chunk_len, chunks_per_row, 0] and
  // [row_stride, element_stride, 0, 0]; see reduction_flat_strided.
  std::array<uint32_t, 4> flat_sizes{};
  std::array<uint32_t, 4> flat_strides{};
  int64_t peel_dim = -1;
};

// Full reduction over a non-contiguous input without copying it first. Usable
// when the dims collapse to at most two blocks, [rows, run], so every element
// is a multiply-add off a per-row base. Anything more fragmented returns
// nullopt and keeps the .contiguous() + Flat path.
static std::optional<ReductionPlan> select_flat_strided(const Tensor& input, uint32_t num_groups) {
  c10::DimVector sizes(input.sizes().begin(), input.sizes().end());
  c10::DimVector strides(input.strides().begin(), input.strides().end());
  const auto ndim = at::collapse_dims(sizes.data(), strides.data(), input.dim()).second;
  if (ndim < 1 || ndim > 2) {
    return std::nullopt;
  }
  const bool has_rows = ndim == 2;
  const auto rows = has_rows ? c10::safe_conv<uint32_t, int64_t>(sizes[0], "uint32_t") : 1u;
  const auto run = c10::safe_conv<uint32_t, int64_t>(sizes[ndim - 1], "uint32_t");
  // Split long runs so rows * chunks can occupy every threadgroup a few times
  // over. Only exact divisors, so the kernel needs no ragged tail.
  constexpr uint32_t MIN_CHUNK = 1024;
  uint32_t chunks = 1;
  if (rows < num_groups * 4 && run >= 2 * MIN_CHUNK) {
    chunks = std::min(at::ceil_div(num_groups * 4, rows), run / MIN_CHUNK);
    while (chunks > 1 && run % chunks != 0) {
      chunks--;
    }
  }
  // A single run that could not be split would serialise on one threadgroup;
  // the copy is cheaper than that.
  if (rows * chunks < num_groups) {
    return std::nullopt;
  }
  ReductionPlan plan{
      .kernel = ReductionKernel::FlatStrided,
      .layout = ReductionLayout::contiguous(1, c10::safe_conv<uint32_t, int64_t>(input.numel(), "uint32_t"), 1),
      .num_segments = num_groups};
  plan.flat_sizes = {rows, run / chunks, chunks, 0};
  plan.flat_strides = {has_rows ? c10::safe_conv<uint32_t, int64_t>(strides[0], "uint32_t") : 0u,
                       c10::safe_conv<uint32_t, int64_t>(strides[ndim - 1], "uint32_t"),
                       0,
                       0};
  return plan;
}

static std::optional<ReductionLayout> outer_reduction_layout(const Tensor& input, int64_t reduced_dim) {
  c10::DimVector sizes(input.sizes().begin(), input.sizes().end());
  c10::DimVector strides(input.strides().begin(), input.strides().end());
  const auto [collapsed_dim, collapsed_ndim] =
      at::collapse_dims(sizes.data(), strides.data(), input.dim(), reduced_dim);
  // Usable when at most one collapsed block remains on each side of the
  // reduced dim: [dim], [dim, inner], [outer, dim] or [outer, dim, inner].
  if (collapsed_ndim > 2 && !(collapsed_ndim == 3 && collapsed_dim == 1)) {
    return std::nullopt;
  }
  const bool has_outer = collapsed_dim > 0;
  const bool has_inner = collapsed_dim < collapsed_ndim - 1;
  return ReductionLayout{has_outer ? c10::safe_conv<uint32_t, int64_t>(sizes[0], "uint32_t") : 1u,
                         c10::safe_conv<uint32_t, int64_t>(sizes[collapsed_dim], "uint32_t"),
                         has_inner ? c10::safe_conv<uint32_t, int64_t>(sizes[collapsed_dim + 1], "uint32_t") : 1u,
                         {c10::safe_conv<uint32_t, int64_t>(strides[collapsed_dim], "uint32_t"),
                          has_inner ? c10::safe_conv<uint32_t, int64_t>(strides[collapsed_dim + 1], "uint32_t") : 0u,
                          has_outer ? c10::safe_conv<uint32_t, int64_t>(strides[0], "uint32_t") : 0u,
                          0},
                         input.is_contiguous()};
}

static ReductionPlan select_outer_reduction(const ReductionLayout& layout, bool is_arg, int64_t numel) {
  const auto [outer_size, dim_size, inner_size, strides, is_contiguous] = layout;
  const auto natural_tgs = outer_size * at::ceil_div(inner_size, OUTER_TG_WIDTH);
  // Tall skinny case (few columns, long reduced dim): too few
  // threadgroups to fill the GPU, so split the reduced dim into segments
  // and fold the [num_segs, inner_size] partials in a second pass.
  const bool split = outer_size == 1 && dim_size >= OUTER_SPLIT_MIN_DIM_SIZE && natural_tgs < OUTER_SPLIT_MIN_TGS;
  // Short reduced dim: a 32-row threadgroup would idle most rows, so use
  // the small-dim layout (one thread walks the whole reduced dim) when
  // there are enough columns to fill the GPU with 32-wide threadgroups.
  const bool small_dim = dim_size <= (is_arg ? ARG_SMALL_DIM_MAX_SIZE : OUTER_SMALL_DIM_MAX_SIZE) &&
      natural_tgs >= (is_arg ? ARG_SMALL_DIM_MIN_TGS : SPLIT_MIN_TGS);
  // inner_size narrower than a threadgroup row: the narrow layout is the
  // only one that keeps a full threadgroup busy. Tensors below
  // CHUNK_MIN_NUMEL are enqueue-bound and stay on the single-dispatch
  // outer kernel below. When the small-dim layout is available and the
  // reduced dim is short, its serial row walk beats narrow's mostly-idle
  // threadgroups.
  // argmax/argmin only have the narrow pass-1 layout, so they take it only
  // when splitting.
  const bool use_narrow =
      is_arg ? split : numel >= CHUNK_MIN_NUMEL && !(small_dim && dim_size < NARROW_BATCHED_MIN_DIM_SIZE);
  ReductionPlan plan{.kernel = ReductionKernel::Outer, .layout = layout};

  if (is_contiguous && inner_size < OUTER_TG_WIDTH && use_narrow) {
    plan.kernel = ReductionKernel::Narrow;
    // Narrow routing:
    // batched or single-threadgroup single dispatch, or split-K two-pass. A
    // single narrow threadgroup saturates at ~NARROW_SPLIT_ELEMS_PER_TG
    // elements; past that, split the reduced dim into segments reduced in
    // parallel and fold the [num_segs, inner_size] partials in a second pass.
    plan.num_segments = outer_size > 1
        ? 1u
        : std::clamp(dim_size * inner_size / NARROW_SPLIT_ELEMS_PER_TG, is_arg ? 2u : 1u, SPLIT_MAX_SEGS);
  } else if (small_dim) {
    plan.kernel = ReductionKernel::OuterSmallDim;
  } else if (split) {
    plan.num_segments = is_contiguous && !is_arg
        ? std::min(dim_size / OUTER_SPLIT_MIN_SEG_LEN, std::max(2u, OUTER_SPLIT_MAX_TGS / natural_tgs))
        : std::clamp(OUTER_SPLIT_STRIDED_TARGET_TGS / natural_tgs, 2u, std::min(dim_size, SPLIT_MAX_SEGS));
  }
  return plan;
}

static ReductionPlan select_inner_reduction(const ReductionLayout& layout, bool is_arg, int64_t numel) {
  const auto num_rows = layout.outer_size;
  const auto row_len = layout.dim_size;
  ReductionPlan plan{.kernel = ReductionKernel::Innermost, .layout = layout};

  // Tensors too small to fill the GPU gain nothing from packing rows
  // into simdgroups; keep them on the innermost kernel below (the pre-chunk
  // routing, whose enqueue floor measures ~10% lower there).
  if (!is_arg && row_len <= CHUNK_MAX_ROW_LEN && numel >= CHUNK_MIN_NUMEL) {
    plan.kernel = ReductionKernel::InnermostChunk;
    // Smallest power-of-two lane count keeping at most CHUNK_ELEMS_PER_LANE
    // elements per lane; the chunk kernel then packs simdgroup_size / lanes
    // rows into one simdgroup instead of letting a short row idle most lanes.
    plan.lanes = std::min(c10::metal::simdgroup_size, std::bit_ceil(at::ceil_div(row_len, CHUNK_ELEMS_PER_LANE)));
    return plan;
  }

  // Skinny-M/huge-K: one simdgroup per row would leave the GPU
  // under-occupied below SPLIT_MIN_TGS threadgroups, so split each
  // row into segments and fold the [num_rows, num_segs] partials in
  // pass 2.
  const auto num_tgs = at::ceil_div(num_rows, INNER_TG_SIZE / c10::metal::simdgroup_size);
  if (num_tgs < (is_arg ? ARG_SPLIT_MIN_TGS : SPLIT_MIN_TGS) && row_len >= SPLIT_MIN_ROW_LEN) {
    uint32_t segments;
    if (is_arg) {
      segments = std::clamp(ARG_SPLIT_TARGET_PARTIALS / num_rows, 2u, std::max(row_len / ARG_SPLIT_MIN_SEG_LEN, 2u));
    } else {
      plan.kernel = ReductionKernel::InnermostChunk;
      // Segments per row for split-K: aim for ~SPLIT_TARGET_PARTIALS partials
      // (rows * segments) so pass 1 fills the GPU, cap so a segment keeps
      // >= SPLIT_MIN_SEG_LEN elements, then round so the segments come out
      // equal-sized.
      const auto max_segments = std::min(SPLIT_MAX_SEGS, at::ceil_div(row_len, SPLIT_MIN_SEG_LEN));
      segments = std::clamp(at::ceil_div(SPLIT_TARGET_PARTIALS, num_rows), 2u, std::max(max_segments, 2u));
    }
    plan.num_segments = at::ceil_div(row_len, at::ceil_div(row_len, segments));
  }
  return plan;
}

static ReductionPlan select_reduction_plan(const Tensor& input, const Tensor& output, bool is_arg) {
  const auto reduction_size = c10::safe_conv<uint32_t, int64_t>(input.numel() / output.numel(), "uint32_t");
  const auto num_outputs = c10::safe_conv<uint32_t, int64_t>(output.numel(), "uint32_t");
  ReductionPlan plan{.layout = ReductionLayout::contiguous(num_outputs, reduction_size, 1)};

  // Two-pass for large full reductions: pass 1 splits input into <=512
  // contiguous slices, each TG reduces one slice to a partial; pass 2
  // collapses the num_groups partials into the final scalar.
  if (num_outputs == 1 && !is_arg) {
    auto num_groups = std::min(512u, at::ceil_div(reduction_size, MAX_THREADGROUP_SIZE * SUM_NCHAINS));
    // The strided kernel grid-strides over rows, so unlike Flat it does not
    // need num_groups to divide the element count. It is also budgeted for
    // fewer elements per threadgroup: Flat's contiguous quad loads keep a few
    // threadgroups busy, but a strided walk over short rows is latency-bound,
    // and at Flat's budget a 16K-element view would run on two threadgroups.
    if (!input.is_contiguous() && num_groups > 1 && canUse32BitIndexMath(input)) {
      constexpr uint32_t STRIDED_ELEMS_PER_GROUP = 256 * SUM_NCHAINS;
      const auto strided_groups = std::min(512u, at::ceil_div(reduction_size, STRIDED_ELEMS_PER_GROUP));
      if (auto strided = select_flat_strided(input, strided_groups)) {
        return *strided;
      }
    }
    while (num_groups > 1 && reduction_size % num_groups != 0) {
      num_groups--;
    }
    if (num_groups > 1) {
      plan.kernel = ReductionKernel::Flat;
      plan.num_segments = num_groups;
    }
    return plan;
  }
  // The outer and innermost kernels index in 32 bits.
  if (output.is_contiguous() && canUse32BitIndexMath(input)) {
    int num_reduced = 0;
    int64_t first_reduced = input.dim();
    int64_t reduced_dim = -1;
    int64_t largest_reduced = -1;
    for (const auto d : c10::irange(input.dim())) {
      if (input.size(d) != output.size(d)) {
        num_reduced++;
        first_reduced = std::min(first_reduced, d);
        reduced_dim = d;
        if (largest_reduced < 0 || input.size(d) > input.size(largest_reduced)) {
          largest_reduced = d;
        }
      }
    }
    const bool reduced_dims_adjacent = num_reduced == (reduced_dim - first_reduced + 1);
    if (num_reduced == 1 && reduced_dim < input.dim() - 1) {
      if (auto layout = outer_reduction_layout(input, reduced_dim)) {
        return select_outer_reduction(*layout, is_arg, input.numel());
      }
    } else if (num_reduced <= 1 && input.is_contiguous()) {
      // Innermost dim, which also covers the flattened dim=None argmax/argmin view.
      return select_inner_reduction(plan.layout, is_arg, input.numel());
    } else if (num_reduced == 1) {
      // Innermost dim of a view with contiguous rows that are not adjacent, e.g. x[::2] or x[:, :k]
      if (auto layout = outer_reduction_layout(input, reduced_dim); layout && layout->strides[0] == 1) {
        auto inner = select_inner_reduction(*layout, is_arg, input.numel());
        // reduction_generic gives each row a threadgroup of up to 1024 threads, which measures faster than splitting
        // few long rows into segments, and for arg reductions than fewer than 64 split rows of 2K to 16K elements or
        // unsplit rows of 768 or more elements that are over 16 times as long as there are rows
        const auto rows = layout->outer_size, row_len = layout->dim_size;
        const bool split = inner.num_segments > 1;
        const bool generic_faster =
            !is_arg ? split : row_len >= 768 && (split ? rows < 64 && row_len < 16384 : row_len > 16 * rows);
        if (!generic_faster) {
          return inner;
        }
      }
    } else if (input.is_contiguous() && reduced_dims_adjacent) {
      return select_reduction_plan(
          input.flatten(first_reduced, reduced_dim), output.flatten(first_reduced, reduced_dim), is_arg);
    } else if (input.is_contiguous()) {
      // reaching this branch means that we are reducing on 2 or more dims and those dims are not adjacent
      // and of course input is contiguous
      const bool reduces_last_dim = reduced_dim == input.dim() - 1;
      const bool peel_last_dim = reduces_last_dim && input.size(reduced_dim) >= PEEL_LAST_DIM_MIN_SIZE;
      plan.peel_dim = peel_last_dim ? reduced_dim : largest_reduced;
    }
  }
  // Generic single-pass fallback.
  return plan;
}

static ReductionPlan reduction_combine_plan(const ReductionPlan& plan, bool is_arg) {
  if (is_arg) {
    return {
        .kernel = ReductionKernel::ArgCombine,
        .layout = ReductionLayout::contiguous(plan.layout.outer_size * plan.layout.inner_size, plan.num_segments, 1)};
  }
  auto kernel = plan.kernel;
  if (kernel == ReductionKernel::InnermostChunk) {
    kernel = ReductionKernel::Innermost;
  } else if (kernel == ReductionKernel::Flat || kernel == ReductionKernel::FlatStrided) {
    kernel = ReductionKernel::Generic;
  }
  return {.kernel = kernel,
          .layout = ReductionLayout::contiguous(plan.layout.outer_size, plan.num_segments, plan.layout.inner_size)};
}

static const char* reduction_kernel_suffix(ReductionKernel kernel) {
  switch (kernel) {
    case ReductionKernel::Generic:
      return "";
    case ReductionKernel::Innermost:
      return "_innermost";
    case ReductionKernel::InnermostChunk:
      return "_innermost_chunk";
    case ReductionKernel::Outer:
      return "_outer";
    case ReductionKernel::OuterSmallDim:
      return "_outer_small_dim";
    case ReductionKernel::Narrow:
      return "_narrow";
    case ReductionKernel::Flat:
      return "_flat";
    case ReductionKernel::FlatStrided:
      return "_flat_strided";
    case ReductionKernel::ArgCombine:
      return "_combine";
  }
  TORCH_INTERNAL_ASSERT(false, "Unknown reduction kernel");
}

struct MetalType {
  MetalType(ScalarType dtype) : name(scalarToMetalTypeString(dtype)), size(c10::elementSize(dtype)) {}
  MetalType(std::string name, size_t size) : name(std::move(name)), size(size) {}
  std::string name;
  size_t size;
};

struct ReductionOp {
  // True for argmax/argmin, which reduce to indices rather than values.
  bool is_arg;
  std::string prefix;
  MetalType input_type;
  MetalType output_type;
  float param = 0;
  std::optional<Tensor> mean;
};

struct ReductionPartials {
  Tensor values;
  Tensor indices;
};

// Grid and threadgroup sizes of a reduction pass, computed in 64 bits so callers can detect grids that do not fit
// Metal's 32-bit thread positions
static std::pair<MTLSize, MTLSize> reduction_launch_size(const ReductionPlan& plan, bool is_arg, int64_t num_outputs) {
  const auto& layout = plan.layout;
  switch (plan.kernel) {
    case ReductionKernel::Innermost:
    case ReductionKernel::InnermostChunk:
    case ReductionKernel::ArgCombine: {
      // One simdgroup per row (or segment), several rows per simdgroup for the chunk kernel
      uint32_t num_simdgroups = layout.outer_size * plan.num_segments;
      if (!is_arg && plan.kernel == ReductionKernel::InnermostChunk) {
        num_simdgroups = at::ceil_div(num_simdgroups, c10::metal::simdgroup_size / plan.lanes);
      }
      const auto num_tgs = at::ceil_div(num_simdgroups, INNER_TG_SIZE / c10::metal::simdgroup_size);
      // 64-bit so callers see grids past 2**32 threads instead of a wrapped size
      return {MTLSizeMake(static_cast<uint64_t>(num_tgs) * INNER_TG_SIZE, 1, 1), MTLSizeMake(INNER_TG_SIZE, 1, 1)};
    }
    case ReductionKernel::Outer:
    case ReductionKernel::OuterSmallDim: {
      const auto height = plan.kernel == ReductionKernel::OuterSmallDim ? 1u : OUTER_TG_HEIGHT;
      const auto num_tgs = at::ceil_div(layout.inner_size, OUTER_TG_WIDTH);
      return {MTLSizeMake(num_tgs * OUTER_TG_WIDTH, plan.num_segments * height, layout.outer_size),
              MTLSizeMake(OUTER_TG_WIDTH, height, 1)};
    }
    case ReductionKernel::Narrow: {
      const auto active = (NARROW_TG_SIZE / layout.inner_size) * layout.inner_size;
      return {MTLSizeMake(active, plan.num_segments, layout.outer_size), MTLSizeMake(active, 1, 1)};
    }
    case ReductionKernel::Flat:
    case ReductionKernel::FlatStrided: {
      constexpr uint32_t TPG = 256;
      return {MTLSizeMake(plan.num_segments * TPG, 1, 1), MTLSizeMake(TPG, 1, 1)};
    }
    case ReductionKernel::Generic: {
      // Round per-TG thread count up to a full simdgroup (32 lanes). With
      // fewer threads, inactive lanes still participate in simd_shuffle but
      // carry register-zero, corrupting min/max reductions whose identity
      // is not zero. Padding threads load Op::identity() and contribute
      // nothing to the result.
      const auto threads = std::min(MAX_THREADGROUP_SIZE, c10::metal::round_up(layout.dim_size, 32u));
      return {MTLSizeMake(static_cast<uint64_t>(num_outputs) * threads, 1, 1), MTLSizeMake(threads, 1, 1)};
    }
  }
  TORCH_INTERNAL_ASSERT(false, "Unknown reduction kernel");
}

static void encode_reduction(MPSStream* stream,
                             const Tensor& input,
                             const Tensor& output,
                             const ReductionPlan& plan,
                             const ReductionOp& op,
                             const std::string& profile_name,
                             const ReductionPartials& partials = {}) {
  const auto& layout = plan.layout;
  const bool split_arg = op.is_arg && plan.num_segments > 1;
  const auto name = op.prefix + "reduction" + reduction_kernel_suffix(plan.kernel);
  std::string kernel_name;
  if (split_arg) {
    kernel_name = fmt::format("{}_p1_{}", name, op.input_type.name);
  } else if (plan.kernel == ReductionKernel::ArgCombine) {
    kernel_name = fmt::format("{}_{}", name, op.input_type.name);
  } else {
    kernel_name = fmt::format("{}_{}_{}", name, op.input_type.name, op.output_type.name);
  }
  auto encoder = stream->commandEncoder();
  auto pipeline = lib.getPipelineStateForFunc(kernel_name);
  getMPSProfiler().beginProfileKernel(pipeline, profile_name.empty() ? name : profile_name, {input}, stream);
  [encoder setComputePipelineState:pipeline];
  mtl_setArgs<5>(encoder, op.mean);
  if (split_arg && plan.kernel != ReductionKernel::Narrow) {
    mtl_setArgs<4>(encoder, partials.values, partials.indices);
  } else if (plan.kernel == ReductionKernel::ArgCombine) {
    mtl_setArgs<3>(encoder, partials.indices);
  }

  switch (plan.kernel) {
    case ReductionKernel::Innermost:
    case ReductionKernel::InnermostChunk:
    case ReductionKernel::ArgCombine: {
      if (op.is_arg) {
        const std::array<uint32_t, 4> sizes{layout.outer_size * plan.num_segments,
                                            at::ceil_div(layout.dim_size, plan.num_segments),
                                            plan.num_segments,
                                            layout.dim_size};
        mtl_setArgs(encoder, input, output, sizes);
        mtl_setArgs<6>(encoder, layout.strides);
      } else if (plan.kernel == ReductionKernel::InnermostChunk) {
        const std::array<uint32_t, 4> sizes{layout.outer_size, layout.dim_size, plan.lanes, plan.num_segments};
        mtl_setArgs(encoder, input, output, sizes, op.param, layout.strides);
      } else {
        const std::array<uint32_t, 2> sizes{layout.outer_size, layout.dim_size};
        mtl_setArgs(encoder, input, output, sizes, op.param, layout.strides);
      }
      break;
    }
    case ReductionKernel::Outer:
    case ReductionKernel::OuterSmallDim:
    case ReductionKernel::Narrow: {
      const bool narrow = plan.kernel == ReductionKernel::Narrow;
      const std::array<uint32_t, 4> sizes{layout.dim_size, layout.inner_size, plan.num_segments, 0};
      if (op.is_arg && narrow) {
        mtl_setArgs(encoder, input, partials.values, partials.indices, sizes);
      } else if (op.is_arg) {
        mtl_setArgs(encoder, input, output, sizes, layout.strides);
      } else {
        mtl_setArgs(encoder, input, output, sizes, op.param);
        if (!narrow) {
          mtl_setArgs<4>(encoder, layout.strides);
        }
      }
      break;
    }
    case ReductionKernel::Flat: {
      const std::array<uint32_t, 2> sizes{plan.num_segments, layout.dim_size / plan.num_segments};
      mtl_setArgs(encoder, input, output, sizes);
      break;
    }
    case ReductionKernel::FlatStrided: {
      mtl_setArgs(encoder, input, output, plan.flat_sizes, plan.flat_strides);
      break;
    }
    case ReductionKernel::Generic: {
      NormParams params{};
      params.ndim = input.dim();
      params.p = op.param;
      params.reduction_size = layout.dim_size;
      for (const auto d : c10::irange(input.dim())) {
        params.input_sizes[d] = input.size(d);
        params.input_strides[d] = input.stride(d);
        params.output_sizes[d] = output.size(d);
        params.output_strides[d] = output.stride(d);
      }
      mtl_setArgs(encoder, input, output, params);
      break;
    }
  }
  const auto [grid, group] = reduction_launch_size(plan, op.is_arg, output.numel());
  [encoder dispatchThreads:grid threadsPerThreadgroup:group];
  getMPSProfiler().endProfileKernel(pipeline, stream);
}

static void reduction_dispatch_split_mps(const Tensor& input,
                                         const Tensor& output,
                                         const ReductionOp& op,
                                         const MetalType& partial_type,
                                         const std::string& combine_prefix,
                                         const std::string& profile_name,
                                         int64_t min_chunks = 1);

static void reduction_dispatch_mps(Tensor input,
                                   Tensor output,
                                   const ReductionOp& op,
                                   const MetalType& partial_type,
                                   const std::string& combine_prefix,
                                   const std::string& profile_name = {}) {
  TORCH_INTERNAL_ASSERT(input.numel() > 0 && output.numel() > 0);
  TORCH_INTERNAL_ASSERT(output.dim() == input.dim());
  // Output views with few elements but strides needing 64-bit offsets (e.g. out= big[::2**20]) go through
  // contiguous temporaries; outputs with as many elements are narrowed by the input split instead
  auto needs_temp = [](const Tensor& t) {
    return t.numel() < std::numeric_limits<int32_t>::max() && !canUse32BitIndexMath(t);
  };
  if (needs_temp(output) || (op.mean && needs_temp(*op.mean))) {
    auto temp_op = op;
    if (op.mean) {
      temp_op.mean = at::empty(op.mean->sizes(), op.mean->options());
    }
    const auto temp = at::empty(output.sizes(), output.options());
    reduction_dispatch_mps(input, temp, temp_op, partial_type, combine_prefix, profile_name);
    output.copy_(temp);
    if (op.mean) {
      op.mean->copy_(*temp_op.mean);
    }
    return;
  }
  if (!canUse32BitIndexMath(input)) {
    reduction_dispatch_split_mps(input, output, op, partial_type, combine_prefix, profile_name);
    return;
  }
  // most fast kernels need a contiguous input. Transposed or permuted inputs
  // are contiguous in memory but have reordered dims. This restores the memory
  // order by sorting dims by stride and permute the output to match. Example:
  // `y = torch.randn(4, 8).t()` has sizes `[8, 4]` and strides `[1, 8]`,
  // so it isn't contiguous.
  // Sorting dims descendingly by stride gives `perm = [1, 0]`, and `y.permute(1, 0)` has sizes `[4, 8]`,
  // strides `[8, 1]`: contiguous. So `y.sum(1)` runs as a dim-0 sum over that view.
  // this is done so such cases do not fallback to slow(er) general kernel.
  if (!op.is_arg && !input.is_contiguous()) {
    c10::DimVector perm(input.dim());
    std::iota(perm.begin(), perm.end(), 0);
    std::ranges::stable_sort(perm, std::greater{}, [&](int64_t d) { return input.stride(d); });
    auto permuted = input.permute(perm);
    if (permuted.is_contiguous()) {
      input = std::move(permuted);
      output = output.permute(perm);
    }
  }

  const auto plan = select_reduction_plan(input, output, op.is_arg);
  if (plan.peel_dim >= 0) {
    DimVector sizes(input.sizes());
    sizes[plan.peel_dim] = 1;
    const auto bytes = c10::multiply_integers(sizes) * static_cast<int64_t>(partial_type.size);
    const auto partial =
        at::empty({bytes}, output.options().dtype(kByte)).as_strided(sizes, c10::contiguous_strides(sizes));
    const ReductionOp first_op{/*is_arg=*/false, op.prefix, op.input_type, partial_type};
    const ReductionOp combine_op{/*is_arg=*/false, combine_prefix, partial_type, op.output_type, op.param, op.mean};
    reduction_dispatch_mps(input, partial, first_op, partial_type, combine_prefix, profile_name);
    reduction_dispatch_mps(partial, output, combine_op, partial_type, combine_prefix, profile_name);
    return;
  }
  // Metal thread positions are 32-bit, so a grid with more threads in some dim is sliced into chunks of outputs
  auto grid_threads = [&](const ReductionPlan& p) {
    const auto grid = reduction_launch_size(p, op.is_arg, output.numel()).first;
    return std::max({grid.width, grid.height, grid.depth});
  };
  const auto threads =
      std::max(grid_threads(plan), plan.num_segments > 1 ? grid_threads(reduction_combine_plan(plan, op.is_arg)) : 0);
  if (!std::in_range<uint32_t>(threads)) {
    const auto min_chunks = static_cast<int64_t>(at::ceil_div<uint64_t>(threads, std::numeric_limits<int32_t>::max()));
    reduction_dispatch_split_mps(input, output, op, partial_type, combine_prefix, profile_name, min_chunks);
    return;
  }
  auto stream = getCurrentMPSStream();
  // for 1 pass plans we need to just dispatch the reduction and return
  if (plan.num_segments == 1) {
    dispatch_sync_with_rethrow(stream->queue(), ^() {
      @autoreleasepool {
        encode_reduction(stream, input, output, plan, op, profile_name);
      }
    });
    return;
  }
  // build pass 2 plan based on the pass 1 plan.
  const auto combine_plan = reduction_combine_plan(plan, op.is_arg);
  // Flat needs a contiguous input.
  if (plan.kernel == ReductionKernel::Flat) {
    input = input.contiguous();
  }
  ReductionPartials partials;
  // pass-1 output dtype: opmath of output.scalar_type() for sum
  // (fp16/bf16/chalf partials would round once per segment),
  // output.scalar_type() for min/max, uchar for all/any.
  const auto num_partials = output.numel() * plan.num_segments;
  partials.values = at::empty({num_partials * static_cast<int64_t>(partial_type.size)}, output.options().dtype(kByte));
  if (op.is_arg) {
    partials.indices = at::empty({num_partials}, output.options().dtype(kInt));
  }

  // Two-pass paths divide on the final pass only, while the accumulator is
  // still in opmath_t; sum and value kernels always take the param buffer, so
  // pass 1 binds a no-op 0 (arg kernels take none).
  const ReductionOp first_op{op.is_arg, op.prefix, op.input_type, partial_type};
  const ReductionOp combine_op{op.is_arg, combine_prefix, partial_type, op.output_type, op.param, op.mean};
  dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      encode_reduction(stream, input, op.is_arg ? output : partials.values, plan, first_op, profile_name, partials);
      encode_reduction(stream, partials.values, output, combine_plan, combine_op, profile_name, partials);
    }
  });
}

// The reduction kernels index in 32 bits, so larger inputs are split along their outermost dim into chunks that fit.
// Splitting a kept dim reduces each chunk into its slice of the output. Splitting a reduced dim reduces each chunk
// to unfinalized partials (param 0 skips the mean divide and the l2 sqrt), then combines them like pass 2 does.
static void reduction_dispatch_split_mps(const Tensor& input,
                                         const Tensor& output,
                                         const ReductionOp& op,
                                         const MetalType& partial_type,
                                         const std::string& combine_prefix,
                                         const std::string& profile_name,
                                         int64_t min_chunks) {
  constexpr int64_t max_elems = std::numeric_limits<int32_t>::max();
  const auto out_numel = output.numel();
  int64_t extent = 1, outer_kept = -1, outer_reduced = -1;
  for (const auto i : c10::irange(input.dim())) {
    extent += (input.size(i) - 1) * input.stride(i);
    auto& outer = output.size(i) == input.size(i) ? outer_kept : outer_reduced;
    if (input.size(i) > 1 && (outer < 0 || input.stride(i) > input.stride(outer))) {
      outer = i;
    }
  }
  // Largest chunk along dim i whose numel and max offset fit, or 0 if a single slice does not
  auto max_chunk = [&](int64_t i) {
    const auto size = input.size(i), stride = input.stride(i);
    const auto slice_extent = extent - (size - 1) * stride;
    auto n = (max_elems - 1) / (input.numel() / size);
    if (stride > 0) {
      n = std::min(n, slice_extent > max_elems ? 0 : (max_elems - slice_extent) / stride + 1);
    }
    return n;
  };
  // Split the outermost dim. A reduced one only when its slices and the [num_chunks, output.numel()] partials both
  // fit, so the raw-byte partial views below are never split again; otherwise the outermost kept one.
  // min_chunks > 1 slices an oversized grid, which only a kept dim can shrink
  int64_t d = outer_reduced;
  if (outer_kept >= 0 &&
      (min_chunks > 1 || d < 0 || input.stride(outer_kept) > input.stride(d) || max_chunk(d) == 0 ||
       at::ceil_div(input.size(d), max_chunk(d)) * out_numel >= max_elems)) {
    d = outer_kept;
  }
  TORCH_INTERNAL_ASSERT(min_chunks == 1 || d == outer_kept, "a grid too large to dispatch needs a kept dim to split");
  const auto size = input.size(d);
  // Balanced chunks instead of full ones plus a tail, so power-of-two sizes split into power-of-two chunks
  const auto wanted =
      std::max(at::ceil_div(size, std::clamp<int64_t>(max_chunk(d), 1, size)), std::min(min_chunks, size));
  const auto chunk = at::ceil_div(size, wanted);
  const auto num_chunks = at::ceil_div(size, chunk);
  auto chunk_of = [&](const Tensor& t, int64_t k) { return t.narrow(d, k * chunk, std::min(chunk, size - k * chunk)); };
  auto dispatch = [&](const Tensor& in, const Tensor& out, const ReductionOp& chunk_op) {
    reduction_dispatch_mps(in, out, chunk_op, partial_type, combine_prefix, profile_name);
  };

  if (output.size(d) == size) {
    for (const auto k : c10::irange(num_chunks)) {
      auto chunk_op = op;
      if (op.mean) {
        chunk_op.mean = chunk_of(*op.mean, k);
      }
      dispatch(chunk_of(input, k), chunk_of(output, k), chunk_op);
    }
    return;
  }
  // Partials are [num_chunks, output.numel()] with the chunk index along d; elem_size scales offsets for raw bytes
  DimVector chunk_sizes(output.sizes());
  chunk_sizes[d] = 1;
  const auto chunk_strides = c10::contiguous_strides(chunk_sizes);
  auto partial_sizes = chunk_sizes;
  auto partial_strides = chunk_strides;
  partial_sizes[d] = num_chunks;
  partial_strides[d] = out_numel;
  auto chunk_partial = [&](const Tensor& t, int64_t k, int64_t elem_size = 1) {
    return t.as_strided(chunk_sizes, chunk_strides, k * out_numel * elem_size);
  };
  auto all_partials = [&](const Tensor& t) { return t.as_strided(partial_sizes, partial_strides); };

  if (op.is_arg) {
    // Chunk indices are local, so offset them and keep the one from the chunk whose value wins. Ties go to the
    // lowest chunk, preserving first-occurrence semantics.
    const auto indices = at::empty({num_chunks * out_numel}, output.options());
    // argmax/argmin reject bool, so the winning chunk is picked on char values
    const auto value_dtype = input.scalar_type() == kBool ? kChar : input.scalar_type();
    const auto values = at::empty({num_chunks * out_numel}, input.options().dtype(value_dtype));
    for (const auto k : c10::irange(num_chunks)) {
      const auto in = chunk_of(input, k);
      auto idx = chunk_partial(indices, k);
      dispatch(in, idx, op);
      chunk_partial(values, k).copy_(in.gather(d, idx));
      idx.add_(k * chunk);
    }
    const auto all_values = all_partials(values);
    const auto winner = op.prefix == "argmax_" ? all_values.argmax(d, true) : all_values.argmin(d, true);
    output.copy_(all_partials(indices).gather(d, winner));
    return;
  }
  // Like the two-pass path, partials live in raw bytes since std/var accumulate float3
  const auto partial_size = static_cast<int64_t>(partial_type.size);
  const auto storage = at::empty({num_chunks * out_numel * partial_size}, output.options().dtype(kByte));
  const ReductionOp chunk_op{/*is_arg=*/false, op.prefix, op.input_type, partial_type};
  for (const auto k : c10::irange(num_chunks)) {
    dispatch(chunk_of(input, k), chunk_partial(storage, k, partial_size), chunk_op);
  }
  dispatch(all_partials(storage),
           output,
           {/*is_arg=*/false, combine_prefix, partial_type, op.output_type, op.param, op.mean});
}

static void argmax_argmin_out_mps(const Tensor& input_t,
                                  std::optional<int64_t> dim,
                                  bool keepdim,
                                  const Tensor& output_t,
                                  MPSReductionType reduction_type,
                                  const std::string& func_name) {
  const bool is_argmax = (reduction_type == MPSReductionType::MAX);
  const char* op_name = is_argmax ? "argmax()" : "argmin()";

  int64_t dim_ = -1;
  if (dim.has_value()) {
    dim_ = maybe_wrap_dim(dim.value(), input_t.dim());
    zero_numel_check_dims(input_t, dim_, op_name);
  } else {
    TORCH_CHECK_INDEX(
        input_t.numel() != 0, op_name, ": Expected reduction dim to be specified for input.numel() == 0.");
  }

  if (output_t.numel() == 0) {
    return;
  }
  // 0-dim input: only index 0 is reachable.
  if (input_t.dim() == 0) {
    output_t.fill_(0);
    return;
  }

  // For full reduction (dim==None) we materialize a contiguous 1-D view so the
  // returned linear index follows the standard "as-if-contiguous" convention,
  // regardless of input strides.
  Tensor input;
  Tensor output_view;
  if (dim.has_value()) {
    input = input_t;
    output_view = keepdim ? output_t : output_t.unsqueeze(dim_);
    // A permuted view becomes contiguous once the reduced dim is moved
    // innermost or outermost (free for transposes); sliced or padded views
    // stay strided and are handled by the strided outer path below.
    // output_view moves along so the generic fallback still sees matching
    // input/output dim order.
    if (!input.is_contiguous()) {
      if (auto moved_inner = input_t.movedim(dim_, -1); moved_inner.is_contiguous()) {
        input = std::move(moved_inner);
        output_view = output_view.movedim(dim_, -1);
      } else if (auto moved_outer = input_t.movedim(dim_, 0); moved_outer.is_contiguous()) {
        input = std::move(moved_outer);
        output_view = output_view.movedim(dim_, 0);
      }
    }
  } else {
    input = input_t.contiguous().view(-1);
    output_view = output_t.view({1});
  }
  TORCH_CHECK(static_cast<uint32_t>(input.dim()) <= c10::metal::max_ndim,
              func_name,
              ": tensor rank > ",
              c10::metal::max_ndim,
              " is not supported");

  // Metal has no simd_min/max for bool; remap to 1-byte char (identical 0/1
  // layout). Complex types have no ordering, so argmax/argmin is undefined.
  ScalarType in_kdtype = input.scalar_type();
  TORCH_CHECK(!c10::isComplexType(in_kdtype), func_name, ": not implemented for ", in_kdtype);
  if (in_kdtype == kBool) {
    in_kdtype = kChar;
  }
  // Size-1 reduced dim: only index 0 is reachable.
  if (dim.has_value() && input_t.size(dim_) == 1) {
    output_t.fill_(0);
    return;
  }

  const ReductionOp op{/*is_arg=*/true, is_argmax ? "argmax_" : "argmin_", in_kdtype, kLong};
  // Winning values are input elements, so the value partials keep the input
  // dtype (no upcast needed) and the index partials are int32.
  reduction_dispatch_mps(input, output_view, op, in_kdtype, op.prefix, func_name);
}

// Shared implementation for sum/nansum/count_nonzero/mean. `divisor` > 0
// divides the accumulator (in opmath_t) before casting to output, enabling
// fused mean.
static void sum_nansum_kernel_mps(TensorIterator& iter, const std::string& kernel_prefix, float divisor = 0.0f) {
  const Tensor& input = iter.input(0);
  const Tensor& output = iter.output(0);
  if (input.numel() == 0) {
    output.zero_();
    return;
  }
  if (output.numel() == 0) {
    return;
  }
  // Pass 2 always sums partials (count_nonzero's partials are per-block
  // counts -- counting again would be wrong, so always use sum_).
  const ReductionOp op{/*is_arg=*/false, kernel_prefix, input.scalar_type(), output.scalar_type(), divisor};
  reduction_dispatch_mps(input, output, op, at::toOpMathType(output.scalar_type()), "sum_");
}

static void sum_kernel_mps(TensorIterator& iter) {
  sum_nansum_kernel_mps(iter, "sum_");
}

static void nansum_kernel_mps(TensorIterator& iter) {
  auto in_dtype = iter.input(0).scalar_type();
  bool is_float = c10::isFloatingType(in_dtype) || c10::isComplexType(in_dtype);
  sum_nansum_kernel_mps(iter, is_float ? "nansum_" : "sum_");
}

static void mean_kernel_mps(TensorIterator& iter) {
  auto output = iter.output(0);
  auto input = iter.input(0);
  if (input.numel() == 0 || output.numel() == 0) {
    sum_nansum_kernel_mps(iter, "sum_");
    return;
  }
  int64_t reduction_size = input.numel() / output.numel();
  // Fused divide: the sum kernel divides the accumulator (in opmath_t)
  // before casting to output, so fp32 accumulation precision is preserved
  // for fp16/bf16/half2 without an intermediate tensor.
  sum_nansum_kernel_mps(iter, "sum_", static_cast<float>(reduction_size));
}

static void count_nonzero_kernel_mps(TensorIterator& iter) {
  sum_nansum_kernel_mps(iter, "count_nonzero_");
}

static void prod_kernel_mps(TensorIterator& iter) {
  const auto in_dtype = iter.input_dtype() == kBool ? kByte : iter.input_dtype();
  const auto dtype = iter.dtype() == kBool ? kByte : iter.dtype();
  const ReductionOp op{/*is_arg=*/false, "prod_", in_dtype, dtype};
  reduction_dispatch_mps(iter.input(0), iter.output(0), op, at::toOpMathType(dtype), "prod_");
}

static void norm_kernel_mps(TensorIterator& iter, const Scalar& p_scalar) {
  const Tensor& output = iter.output(0);
  Tensor input = iter.input(0);
  auto p = p_scalar.to<double>();

  if (input.numel() == 0) {
    output.fill_((p < 0) ? INFINITY : 0);
    return;
  }

  if (output.numel() == 0) {
    return;
  }

  if (input.is_complex()) {
    input = input.abs();
  }
  const auto dtype = input.scalar_type();
  const auto acc_type = at::toOpMathType(dtype);
  if (p == INFINITY || p == -INFINITY) {
    const ReductionOp op{/*is_arg=*/false, p > 0 ? "norm_inf_" : "norm_neginf_", dtype, dtype};
    reduction_dispatch_mps(std::move(input), output, op, dtype, p > 0 ? "max_" : "min_");
  } else if (p == 0 || p == 1 || p == 2) {
    const auto prefix = p == 0 ? "norm_l0_" : p == 1 ? "norm_l1_" : "norm_l2_";
    const ReductionOp op{/*is_arg=*/false, prefix, dtype, dtype, p == 2 ? 1.0f : 0.0f};
    reduction_dispatch_mps(std::move(input), output, op, acc_type, p == 2 ? "norm_l2_combine_" : "sum_");
  } else {
    // Sum and take the root in float, then cast: sum(|x|^p) can overflow half/bf16 even if the norm fits
    auto acc = at::empty(output.sizes(), output.options().dtype(acc_type));
    const ReductionOp op{/*is_arg=*/false, "sum_", acc_type, acc_type};
    reduction_dispatch_mps(input.abs().to(acc_type).pow_(p), acc, op, acc_type, "sum_");
    output.copy_(acc.pow_(1 / p));
  }
}

// Value reductions: min/max (Op + identity load on T), all/any (Op +
// predicate load with uchar accumulator). Delegates to the shared
// reduction_dispatch_mps.
static void value_reduction_kernel_mps(TensorIterator& iter, const std::string& op_prefix) {
  const Tensor& input = iter.input(0);
  const Tensor& output = iter.output(0);
  if (input.numel() == 0 || output.numel() == 0) {
    return;
  }
  const bool is_predicate = op_prefix == "all_" || op_prefix == "any_";
  // For min/max, Metal's simd_min/simd_max have no bool overload; remap
  // BOTH input and output to char (identical 1-byte 0/1 layout). all/any
  // outputs uchar partials regardless of input dtype.
  ScalarType in_kdtype = input.scalar_type();
  ScalarType out_kdtype = output.scalar_type();
  if (!is_predicate && in_kdtype == kBool) {
    in_kdtype = out_kdtype = kChar;
  } else if (is_predicate) {
    out_kdtype = kByte;
  }
  // all/any partials are uchar (the predicate-reduction accumulator); pass 2
  // collapses uchar partials with min/max. For min/max, partial == output.
  ScalarType partial_dtype = is_predicate ? kByte : out_kdtype;
  std::string pass2_prefix = op_prefix;
  if (op_prefix == "all_") {
    pass2_prefix = "min_";
  } else if (op_prefix == "any_") {
    pass2_prefix = "max_";
  }
  const ReductionOp op{/*is_arg=*/false, op_prefix, in_kdtype, out_kdtype};
  reduction_dispatch_mps(input, output, op, partial_dtype, pass2_prefix);
}

static void min_values_kernel_mps(TensorIterator& iter) {
  value_reduction_kernel_mps(iter, "min_");
}

static void max_values_kernel_mps(TensorIterator& iter) {
  value_reduction_kernel_mps(iter, "max_");
}

static void and_kernel_mps(TensorIterator& iter) {
  value_reduction_kernel_mps(iter, "all_");
}

static void or_kernel_mps(TensorIterator& iter) {
  value_reduction_kernel_mps(iter, "any_");
}

Tensor trace_mps(const Tensor& self) {
  TORCH_CHECK(self.dim() == 2, "trace: expected a matrix, but got tensor with dim ", self.dim());
  // trace is just sum-of-diagonal; route through the Metal sum kernel via
  // .diagonal().sum() instead of a dedicated MPSGraph reduction.
  return self.diagonal().sum();
}

static void aminmax_kernel_mps(const Tensor& self, int64_t dim, bool keepdim, Tensor& min, Tensor& max) {
  TORCH_CHECK(!c10::isComplexType(self.scalar_type()), "aminmax not implemented for ", self.scalar_type());
  at::amin_outf(self, IntArrayRef(&dim, 1), keepdim, min);
  at::amax_outf(self, IntArrayRef(&dim, 1), keepdim, max);
}

static void aminmax_allreduce_kernel_mps(const Tensor& self, Tensor& min, Tensor& max) {
  TORCH_CHECK(!c10::isComplexType(self.scalar_type()), "aminmax not implemented for ", self.scalar_type());
  at::amin_outf(self, IntArrayRef{}, /*keepdim=*/false, min);
  at::amax_outf(self, IntArrayRef{}, /*keepdim=*/false, max);
}

Tensor count_nonzero_mps(const Tensor& self, IntArrayRef dims) {
  Tensor result = create_reduction_result(self, dims, /*keepdim=*/false, ScalarType::Long);
  auto iter =
      make_reduction("count_nonzero_mps", result, self, dims, /*keepdim=*/false, self.scalar_type(), ScalarType::Long);
  count_nonzero_kernel_mps(iter);
  return result;
}

static void std_var_kernel_mps(TensorIterator& iter, double correction, bool take_sqrt) {
  const auto prefix = take_sqrt ? "std_" : "var_";
  const auto dtype = iter.dtype();
  auto mean = iter.noutputs() == 2 ? std::make_optional(iter.output(1)) : std::nullopt;
  const ReductionOp op{/*is_arg=*/false, prefix, dtype, dtype, static_cast<float>(correction), std::move(mean)};
  reduction_dispatch_mps(iter.input(0), iter.output(0), op, MetalType("float3", 16), prefix);
}

static Tensor std_var_mps(const Tensor& self,
                          at::OptionalIntArrayRef dim,
                          const std::optional<Scalar>& correction,
                          bool keepdim,
                          bool take_sqrt) {
  TORCH_CHECK_TYPE(self.is_floating_point() || self.is_complex(),
                   "std and var only support floating point and complex dtypes");
  // Variance of a complex tensor is real: var(z) = var(Re z) + var(Im z).
  if (self.is_complex()) {
    auto var = std_var_mps(at::real(self), dim, correction, keepdim, /*take_sqrt=*/false);
    var.add_(std_var_mps(at::imag(self), dim, correction, keepdim, /*take_sqrt=*/false));
    return take_sqrt ? var.sqrt_() : var;
  }
  const auto dims = dim.value_or(IntArrayRef{});
  Tensor result = create_reduction_result(self, dims, keepdim, self.scalar_type());
  auto iter = make_reduction("std_var_mps", result, self, dims, keepdim, self.scalar_type(), self.scalar_type());
  if (self.numel() == 0) {
    return result.fill_(std::numeric_limits<float>::quiet_NaN());
  }
  if (result.numel() == 0) {
    return result;
  }
  std_var_kernel_mps(iter, correction.value_or(1).toDouble(), take_sqrt);
  return result;
}

Tensor var_mps(const Tensor& input_t,
               at::OptionalIntArrayRef dim,
               const std::optional<Scalar>& correction,
               bool keepdim) {
  return std_var_mps(input_t, dim, correction, keepdim, /*take_sqrt=*/false);
}

Tensor std_mps(const Tensor& input_t,
               at::OptionalIntArrayRef dim,
               const std::optional<Scalar>& correction,
               bool keepdim) {
  return std_var_mps(input_t, dim, correction, keepdim, /*take_sqrt=*/true);
}

//-----------------------------------------------------------------------
// Min and max functions

// Max entire tensor into scalar result
Tensor max_mps(const Tensor& input_t) {
  return min_max_mps_impl(input_t, MPSReductionType::MAX, "max_mps");
}

// Min entire tensor into scalar result
Tensor min_mps(const Tensor& input_t) {
  return min_max_mps_impl(input_t, MPSReductionType::MIN, "min_mps");
}

// Max out with dim
TORCH_IMPL_FUNC(max_out_mps)
(const Tensor& input_t, int64_t dim, bool keepdim, const Tensor& output_t, const Tensor& indices_t) {
  int64_t dim_ = maybe_wrap_dim(dim, input_t.dim());
  native::zero_numel_check_dims(input_t, dim_, "max()");

  min_max_out_mps(input_t, dim, keepdim, output_t, indices_t, MPSReductionType::MAX, "max_out_mps");
}

// Min out with dim
TORCH_IMPL_FUNC(min_out_mps)
(const Tensor& input_t, int64_t dim, bool keepdim, const Tensor& output_t, const Tensor& indices_t) {
  int64_t dim_ = maybe_wrap_dim(dim, input_t.dim());
  native::zero_numel_check_dims(input_t, dim_, "min()");

  min_max_out_mps(input_t, dim, keepdim, output_t, indices_t, MPSReductionType::MIN, "min_out_mps");
}

TORCH_IMPL_FUNC(argmax_out_mps)
(const Tensor& input_t, std::optional<int64_t> dim, bool keepdim, const Tensor& output_t) {
  argmax_argmin_out_mps(input_t, dim, keepdim, output_t, MPSReductionType::MAX, "argmax_out_mps");
}

TORCH_IMPL_FUNC(argmin_out_mps)
(const Tensor& input_t, std::optional<int64_t> dim, bool keepdim, const Tensor& output_t) {
  argmax_argmin_out_mps(input_t, dim, keepdim, output_t, MPSReductionType::MIN, "argmin_out_mps");
}

// Max with dim
static std::tuple<Tensor, Tensor> max_mps(const Tensor& input_t, int64_t dim, bool keepdim) {
  return min_max_mps_impl(input_t, dim, keepdim, MPSReductionType::MAX, "max_mps");
}

// Min with dim
static std::tuple<Tensor, Tensor> min_mps(const Tensor& input_t, int64_t dim, bool keepdim) {
  return min_max_mps_impl(input_t, dim, keepdim, MPSReductionType::MIN, "min_mps");
}

REGISTER_DISPATCH(std_var_stub, &std_var_kernel_mps)
REGISTER_DISPATCH(norm_stub, &norm_kernel_mps)
REGISTER_DISPATCH(sum_stub, &sum_kernel_mps)
REGISTER_DISPATCH(nansum_stub, &nansum_kernel_mps)
REGISTER_DISPATCH(prod_stub, &prod_kernel_mps)
REGISTER_DISPATCH(mean_stub, &mean_kernel_mps)
REGISTER_DISPATCH(min_values_stub, &min_values_kernel_mps)
REGISTER_DISPATCH(max_values_stub, &max_values_kernel_mps)
REGISTER_DISPATCH(and_stub, &and_kernel_mps)
REGISTER_DISPATCH(or_stub, &or_kernel_mps)
REGISTER_DISPATCH(aminmax_stub, &aminmax_kernel_mps)
REGISTER_DISPATCH(aminmax_allreduce_stub, &aminmax_allreduce_kernel_mps)

} // namespace at::native
