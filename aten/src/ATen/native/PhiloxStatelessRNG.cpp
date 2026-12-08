#define TORCH_ASSERT_ONLY_METHOD_OPERATORS

#include <ATen/core/Tensor.h>
#include <ATen/cpu/StatelessPhilox4x32.h>
#include <ATen/Dispatch.h>
#include <ATen/Dispatch_v2.h>
#include <ATen/ExpandUtils.h>
#include <ATen/core/TransformationHelper.h>
#include <ATen/Parallel.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/PhiloxStatelessRNG.h>
#include <ATen/native/cpu/Loops.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_philox_dropout_native.h>
#include <ATen/ops/_philox_key_fold_in_native.h>
#include <ATen/ops/_philox_key_split_native.h>
#include <ATen/ops/_philox_normal_native.h>
#include <ATen/ops/_philox_normal_shard_native.h>
#include <ATen/ops/_philox_randint_native.h>
#include <ATen/ops/_philox_uniform_native.h>
#include <ATen/ops/_philox_uniform_shard_native.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#endif

#include <c10/util/irange.h>
#include <cmath>
#include <limits>
#include <type_traits>

namespace at::native {

using at::cpu::philox_4x32;

namespace {

// Derive a new (seed, offset) key from 4 random uint32 values.
inline void philox_derive_key(
    std::array<uint32_t, 4> r,
    uint64_t* out_seed,
    uint64_t* out_offset) {
  *out_seed = static_cast<uint64_t>(r[0]) | (static_cast<uint64_t>(r[1]) << 32);
  *out_offset = static_cast<uint64_t>(r[2]) | (static_cast<uint64_t>(r[3]) << 32);
}

// Box-Muller: convert 4 uniform uint32 values into 4 standard normal floats.
inline std::array<float, 4> box_muller_float(std::array<uint32_t, 4> r) {
  constexpr float M = 2.3283064365386963e-10f; // 1/2^32
  constexpr float TWO_PI = 6.2831853071795864f;
  float u1 = std::fma(static_cast<float>(r[0]), M, M * 0.5f);
  float u2 = std::fma(static_cast<float>(r[1]), M, M * 0.5f);
  float u3 = std::fma(static_cast<float>(r[2]), M, M * 0.5f);
  float u4 = std::fma(static_cast<float>(r[3]), M, M * 0.5f);

  float radius1 = std::sqrt(-2.0f * std::log(u1));
  float radius2 = std::sqrt(-2.0f * std::log(u3));
  float s1 = std::sin(TWO_PI * u2);
  float c1 = std::cos(TWO_PI * u2);
  float s2 = std::sin(TWO_PI * u4);
  float c2 = std::cos(TWO_PI * u4);
  return {radius1 * c1, radius1 * s1, radius2 * c2, radius2 * s2};
}

// Box-Muller: convert 4 uint32 values into 2 standard normal doubles.
inline std::array<double, 2> box_muller_double(std::array<uint32_t, 4> r) {
  constexpr double M = 2.3283064365386963e-10; // 1/2^32
  constexpr double TWO_PI = 6.2831853071795864;
  double u1 = std::fma(static_cast<double>(r[0]), M,
                  static_cast<double>(r[1]) * M * M + M * M * 0.5);
  double u2 = std::fma(static_cast<double>(r[2]), M,
                  static_cast<double>(r[3]) * M * M + M * M * 0.5);

  double radius = std::sqrt(-2.0 * std::log(u1));
  return {radius * std::cos(TWO_PI * u2), radius * std::sin(TWO_PI * u2)};
}

// double packs the four uint32 Philox outputs into two 64-bit values.
template <typename scalar_t>
inline auto uniform_sample(uint64_t seed, uint64_t offset) {
  auto r = philox_4x32(seed, offset);
  if constexpr (std::is_same_v<scalar_t, double>) {
    return std::array<uint64_t, 2>{
        (static_cast<uint64_t>(r[0]) << 32) | r[1],
        (static_cast<uint64_t>(r[2]) << 32) | r[3]};
  } else {
    return r;
  }
}

// Distribution dispatch for uniform/normal.
template <typename scalar_t, typename sample_func_t, typename param_func_t>
void philox_distribution_kernel(
    const char* op_name,
    Tensor& self, const Tensor& key,
    const sample_func_t& sample_func, const param_func_t& param_func) {
  philox_check_gen_args(op_name, self, key);

  if (self.numel() == 0) {
    return;
  }

  // Flatten keys + make them contiguous for simplicity.
  int64_t num_keys = 1;
  int64_t elems_per_key = self.numel();
  Tensor key_flat;
  if (key.dim() == 1) {
    key_flat = key.contiguous();
  } else {
    // Trailing key dims of size 1 broadcast over the output, so each key covers
    // the product of those output dims.
    int64_t key_dims = self.dim();
    elems_per_key = 1;
    for (int64_t i = self.dim() - 1; i >= 0; i--) {
      if (key.size(i) != 1) break;
      elems_per_key *= self.size(i);
      key_dims--;
    }
    num_keys = self.numel() / elems_per_key;

    // Expand the leading (distinct-key) dims to the output shape, pad the
    // broadcast dims with 1, then flatten to (num_keys, 2).
    std::vector<int64_t> expand_sizes(
        self.sizes().begin(), self.sizes().begin() + key_dims);
    expand_sizes.resize(self.dim(), 1);
    expand_sizes.push_back(2);
    key_flat = key.expand(expand_sizes).reshape({num_keys, 2}).contiguous();
  }

  // Generate values; each chunk is one Philox call producing epc elements.
  Tensor output = self.is_contiguous() ? self : at::empty(self.sizes(), self.options());
  scalar_t* out_ptr = output.mutable_data_ptr<scalar_t>();
  const uint64_t* keys_ptr = key_flat.const_data_ptr<uint64_t>();
  constexpr int epc = elems_per_call<scalar_t>;
  int64_t chunks_per_key = (elems_per_key + epc - 1) / epc;
  at::parallel_for(0, num_keys * chunks_per_key, at::internal::GRAIN_SIZE / epc, [&](int64_t begin, int64_t end) {
    for (const auto c : c10::irange(begin, end)) {
      int64_t key_idx = c / chunks_per_key;
      int64_t chunk = c % chunks_per_key;
      auto sample = sample_func(keys_ptr[key_idx * 2], keys_ptr[key_idx * 2 + 1] + static_cast<uint64_t>(chunk));
      int64_t base = key_idx * elems_per_key + chunk * epc;
      int64_t remaining = std::min(static_cast<int64_t>(epc), elems_per_key - chunk * epc);
      for (const auto j : c10::irange(remaining)) {
        out_ptr[base + j] = param_func(sample[j]);
      }
    }
  });

  if (output.data_ptr() != self.data_ptr()) {
    self.copy_(output);
  }
}

// Fills self with its region of the global tensor that key would fill, without
// generating the rest of the global tensor. Element i of each run is global
// element start + i, which is value (start + i) % epc of the Philox call at
// offset + (start + i) / epc.
template <typename scalar_t, typename sample_func_t, typename param_func_t>
void philox_shard_kernel(
    const char* op_name,
    Tensor& self, const Tensor& key,
    IntArrayRef global_shape, IntArrayRef global_offset,
    const sample_func_t& sample_func, const param_func_t& param_func) {
  auto layout = philox_shard_layout(op_name, self, key, global_shape, global_offset);
  if (self.numel() == 0) {
    return;
  }

  Tensor output = layout.needs_buffer ? at::empty(self.sizes(), self.options()) : self;
  scalar_t* out_ptr = output.mutable_data_ptr<scalar_t>();
  auto key_contig = key.contiguous();
  const uint64_t seed = key_contig.const_data_ptr<uint64_t>()[0];
  const uint64_t offset = key_contig.const_data_ptr<uint64_t>()[1];
  constexpr int64_t epc = elems_per_call<scalar_t>;
  const int64_t run_len = layout.run_len;
  // Split the flat output across threads; a range can start or end mid-run.
  at::parallel_for(0, layout.num_runs * run_len, at::internal::GRAIN_SIZE, [&](int64_t begin, int64_t end) {
    for (int64_t run = begin / run_len, i = begin % run_len; begin < end; run++, i = 0) {
      uint64_t start = layout.base;
      int64_t out_start = 0;
      int64_t rest = run;
      for (const auto d : c10::irange(layout.grid_sizes.size())) {
        int64_t idx = rest % layout.grid_sizes[d];
        start += static_cast<uint64_t>(idx * layout.grid_strides[d]);
        out_start += idx * layout.out_grid_strides[d];
        rest /= layout.grid_sizes[d];
      }
      scalar_t* run_ptr = out_ptr + out_start;
      const int64_t stop = std::min(run_len, i + (end - begin));
      begin += stop - i;
      while (i < stop) {
        const uint64_t g = start + static_cast<uint64_t>(i);
        auto sample = sample_func(seed, offset + g / epc);
        for (auto lane = static_cast<int64_t>(g % epc); lane < epc && i < stop; lane++, i++) {
          run_ptr[i] = param_func(sample[lane]);
        }
      }
    }
  });

  if (output.data_ptr() != self.data_ptr()) {
    self.copy_(output);
  }
}

template <typename scalar_t>
auto normal_sample(uint64_t seed, uint64_t offset) {
  if constexpr (std::is_same_v<scalar_t, double>) {
    return box_muller_double(philox_4x32(seed, offset));
  } else {
    return box_muller_float(philox_4x32(seed, offset));
  }
}

} // anonymous namespace

Tensor _philox_key_split_cpu(const Tensor& key, int64_t num_splits) {
  TORCH_CHECK(key.dim() >= 1 && key.size(-1) == 2,
      "_philox_key_split: key must have shape (*batch, 2), got shape ",
      key.sizes());
  TORCH_CHECK(key.scalar_type() == kUInt64,
      "_philox_key_split: key must have dtype uint64, got ",
      key.scalar_type());
  TORCH_CHECK(num_splits > 0,
      "_philox_key_split: num_splits must be positive, got ",
      num_splits);

  auto output_sizes = key.sizes().vec();
  output_sizes.insert(output_sizes.begin(), num_splits);
  Tensor output = at::empty(output_sizes, key.options());

  int64_t num_keys = key.numel() / 2;
  if (num_keys == 0) {
    return output;
  }

  auto key_contig = key.contiguous();
  const uint64_t* input = key_contig.const_data_ptr<uint64_t>();
  uint64_t* out_ptr = output.data_ptr<uint64_t>();
  for (const auto key_idx : c10::irange(num_keys)) {
    uint64_t seed = input[key_idx * 2];
    uint64_t offset = input[key_idx * 2 + 1];
    for (const auto split_idx : c10::irange(num_splits)) {
      auto r = philox_4x32(seed, offset + static_cast<uint64_t>(split_idx));
      int64_t out = (split_idx * num_keys + key_idx) * 2;
      philox_derive_key(r, &out_ptr[out], &out_ptr[out + 1]);
    }
  }

  return output;
}

static Tensor philox_key_fold_in_impl(const Tensor& key, uint64_t fold) {
  TORCH_CHECK(key.dim() >= 1 && key.size(-1) == 2,
      "_philox_key_fold_in: key must have shape (*batch, 2), got shape ",
      key.sizes());
  TORCH_CHECK(key.scalar_type() == kUInt64,
      "_philox_key_fold_in: key must have dtype uint64, got ",
      key.scalar_type());

  Tensor output = at::empty(key.sizes(), key.options());
  int64_t num_keys = key.numel() / 2;
  if (num_keys == 0) {
    return output;
  }

  auto key_contig = key.contiguous();
  const uint64_t* input = key_contig.const_data_ptr<uint64_t>();
  uint64_t* out_ptr = output.data_ptr<uint64_t>();
  for (const auto idx : c10::irange(num_keys)) {
    uint64_t seed = input[idx * 2];
    uint64_t offset = input[idx * 2 + 1];
    auto r = philox_4x32(seed, offset + fold);
    philox_derive_key(r, &out_ptr[idx * 2], &out_ptr[idx * 2 + 1]);
  }
  return output;
}

Tensor _philox_key_fold_in_cpu(const Tensor& key, int64_t data) {
  // Reinterpret the int64 schema arg as uint64.
  return philox_key_fold_in_impl(key, static_cast<uint64_t>(data));
}

Tensor _philox_key_fold_in_tensor_cpu(const Tensor& key, const Tensor& data) {
  TORCH_CHECK(data.scalar_type() == kUInt64 || data.scalar_type() == kLong,
      "_philox_key_fold_in: data must have dtype uint64 or int64, got ",
      data.scalar_type());
  // TODO: Relax this and allow for arbitrary data shape that broadcasts with
  // batched keys?
  TORCH_CHECK(data.numel() == 1,
      "_philox_key_fold_in: data must be a single value, got ",
      data.numel(), " elements");
  // Read int64 as uint64, matching the int overload's remap of negative values.
  auto* data_ptr = static_cast<const uint64_t*>(data.const_data_ptr());
  return philox_key_fold_in_impl(key, data_ptr[0]);
}

Tensor& _philox_uniform_cpu_(Tensor& self, const Tensor& key, double low, double high) {
  TORCH_CHECK(self.is_floating_point(),
      "_philox_uniform_: self must be a floating point tensor, got ",
      self.scalar_type());
  AT_DISPATCH_FLOATING_TYPES_AND2(
      kHalf, kBFloat16, self.scalar_type(), "_philox_uniform_", [&] {
    auto lo = static_cast<scalar_t>(low);
    auto hi = static_cast<scalar_t>(high);
    auto param_func = [lo, hi](auto rand) {
      return static_cast<scalar_t>(
          at::transformation::uniform_real(rand, lo, hi));
    };

    philox_distribution_kernel<scalar_t>(
        "_philox_uniform_", self, key, uniform_sample<scalar_t>, param_func);
  });
  return self;
}

Tensor& _philox_uniform_tensor_cpu_(
    Tensor& self, const Tensor& key, const Tensor& low, const Tensor& high) {
  TORCH_CHECK(self.is_floating_point(),
      "_philox_uniform_: self must be a floating point tensor, got ",
      self.scalar_type());
  auto lo = philox_prepare_bound("_philox_uniform_", "low", low, self, self.scalar_type());
  auto hi = philox_prepare_bound("_philox_uniform_", "high", high, self, self.scalar_type());
  // Sample with the default [0, 1) bounds, then rescale in a second pass.
  _philox_uniform_cpu_(self, key, 0.0, 1.0);
  auto iter = TensorIteratorConfig()
      .add_output(self)
      .add_const_input(self)
      .add_const_input(lo)
      .add_const_input(hi)
      .build();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      kHalf, kBFloat16, self.scalar_type(), "_philox_uniform_", [&] {
    cpu_kernel(iter, [](scalar_t x, scalar_t lo, scalar_t hi) -> scalar_t {
      return static_cast<scalar_t>(static_cast<dist_acctype<scalar_t>>(x) * (hi - lo) + lo);
    });
  });
  return self;
}

Tensor& _philox_uniform_shard_cpu_(
    Tensor& self, const Tensor& key, IntArrayRef global_shape,
    IntArrayRef global_offset, double low, double high) {
  TORCH_CHECK(self.is_floating_point(),
      "_philox_uniform_shard_: self must be a floating point tensor, got ",
      self.scalar_type());
  AT_DISPATCH_FLOATING_TYPES_AND2(
      kHalf, kBFloat16, self.scalar_type(), "_philox_uniform_shard_", [&] {
    auto lo = static_cast<scalar_t>(low);
    auto hi = static_cast<scalar_t>(high);
    auto param_func = [lo, hi](auto rand) {
      return static_cast<scalar_t>(
          at::transformation::uniform_real(rand, lo, hi));
    };
    philox_shard_kernel<scalar_t>(
        "_philox_uniform_shard_", self, key, global_shape, global_offset,
        uniform_sample<scalar_t>, param_func);
  });
  return self;
}

Tensor _philox_dropout_cpu(const Tensor& self, const Tensor& key, double p) {
  TORCH_CHECK(self.is_floating_point(),
      "_philox_dropout: self must be a floating point tensor, got ",
      self.scalar_type());
  TORCH_CHECK(p >= 0 && p <= 1, "_philox_dropout: p must be in [0, 1], got ", p);
  auto samples = at::empty(self.sizes(), self.options().dtype(
      self.scalar_type() == kDouble ? kDouble : kFloat));
  auto result = at::empty_like(self);
  auto iter = TensorIteratorConfig()
      .add_output(result)
      .add_const_input(self)
      .add_const_input(samples)
      .check_all_same_dtype(false)
      .build();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      kHalf, kBFloat16, self.scalar_type(), "_philox_dropout", [&] {
    using compute_t = dist_acctype<scalar_t>;
    // The mask comes from uniform samples in the compute dtype, so it is the
    // same for every input dtype that shares one.
    auto sample_func = [](uint64_t seed, uint64_t offset) {
      return uniform_sample<compute_t>(seed, offset);
    };
    auto param_func = [](auto rand) {
      return at::transformation::uniform_real(rand, compute_t(0), compute_t(1));
    };
    philox_distribution_kernel<compute_t>(
        "_philox_dropout", samples, key, sample_func, param_func);
    auto threshold = static_cast<compute_t>(p);
    auto scale = static_cast<compute_t>(p == 1 ? 0.0 : 1.0 / (1.0 - p));
    // Note: Multiply rather than select so NaN and inf propagate like native dropout.
    cpu_kernel(iter, [threshold, scale](scalar_t x, compute_t u) -> scalar_t {
      return static_cast<scalar_t>(
          static_cast<compute_t>(x) * (u >= threshold ? scale : compute_t(0)));
    });
  });
  return result;
}

Tensor& _philox_normal_cpu_(Tensor& self, const Tensor& key, double mean, double stddev) {
  TORCH_CHECK(self.is_floating_point(),
      "_philox_normal_: self must be a floating point tensor, got ",
      self.scalar_type());
  AT_DISPATCH_FLOATING_TYPES_AND2(
      kHalf, kBFloat16, self.scalar_type(), "_philox_normal_", [&] {
    using compute_t = std::conditional_t<std::is_same_v<scalar_t, double>, double, float>;
    auto mu = static_cast<compute_t>(mean);
    auto sigma = static_cast<compute_t>(stddev);
    auto param_func = [mu, sigma](compute_t rand) {
      return static_cast<scalar_t>(rand * sigma + mu);
    };

    philox_distribution_kernel<scalar_t>(
        "_philox_normal_", self, key, normal_sample<scalar_t>, param_func);
  });
  return self;
}

Tensor& _philox_normal_tensor_cpu_(
    Tensor& self, const Tensor& key, const Tensor& mean, const Tensor& std) {
  TORCH_CHECK(self.is_floating_point(),
      "_philox_normal_: self must be a floating point tensor, got ",
      self.scalar_type());
  AT_DISPATCH_FLOATING_TYPES_AND2(
      kHalf, kBFloat16, self.scalar_type(), "_philox_normal_", [&] {
    using compute_t = std::conditional_t<std::is_same_v<scalar_t, double>, double, float>;
    constexpr auto compute_dtype = c10::CppTypeToScalarType<compute_t>::value;
    auto mu = philox_prepare_bound("_philox_normal_", "mean", mean, self, compute_dtype);
    auto sigma = philox_prepare_bound("_philox_normal_", "std", std, self, compute_dtype);
    philox_check_gen_args("_philox_normal_", self, key);
    // Sample in compute_t so that half and bfloat16 samples aren't rounded
    // before scaling, then rescale in a second pass.
    Tensor z = self.scalar_type() == compute_dtype
        ? self
        : at::empty(self.sizes(), self.options().dtype(compute_dtype));
    _philox_normal_cpu_(z, key, 0.0, 1.0);
    auto iter = TensorIteratorConfig()
        .check_all_same_dtype(false)
        .add_output(self)
        .add_const_input(z)
        .add_const_input(mu)
        .add_const_input(sigma)
        .build();
    cpu_kernel(iter, [](compute_t z, compute_t mu, compute_t sigma) -> scalar_t {
      return static_cast<scalar_t>(z * sigma + mu);
    });
  });
  return self;
}

Tensor& _philox_normal_shard_cpu_(
    Tensor& self, const Tensor& key, IntArrayRef global_shape,
    IntArrayRef global_offset, double mean, double stddev) {
  TORCH_CHECK(self.is_floating_point(),
      "_philox_normal_shard_: self must be a floating point tensor, got ",
      self.scalar_type());
  AT_DISPATCH_FLOATING_TYPES_AND2(
      kHalf, kBFloat16, self.scalar_type(), "_philox_normal_shard_", [&] {
    using compute_t = std::conditional_t<std::is_same_v<scalar_t, double>, double, float>;
    auto mu = static_cast<compute_t>(mean);
    auto sigma = static_cast<compute_t>(stddev);
    auto param_func = [mu, sigma](compute_t rand) {
      return static_cast<scalar_t>(rand * sigma + mu);
    };
    philox_shard_kernel<scalar_t>(
        "_philox_normal_shard_", self, key, global_shape, global_offset,
        normal_sample<scalar_t>, param_func);
  });
  return self;
}

Tensor& _philox_randint_cpu_(
    Tensor& self,
    const Tensor& key,
    std::optional<int64_t> low,
    std::optional<int64_t> high) {
  auto st = self.scalar_type();
  TORCH_CHECK(isIntegralType(st, /*includeBool=*/false),
      "_philox_randint_: self must have an integer dtype, got ", st);
  AT_DISPATCH_V2(st, "_philox_randint_", AT_WRAP([&] {
    // 8-byte types pack the four uint32 outputs into two 64-bit values; all
    // narrower types take one raw uint32 each.
    auto sample_func = [](uint64_t seed, uint64_t offset) {
      auto r = philox_4x32(seed, offset);
      if constexpr (sizeof(scalar_t) == 8) {
        return std::array<uint64_t, 2>{
            (static_cast<uint64_t>(r[0]) << 32) | r[1],
            (static_cast<uint64_t>(r[2]) << 32) | r[3]};
      } else {
        return r;
      }
    };
    // An absent high means the dtype's exclusive upper limit; callers must pass
    // it as None since max + 1 is not representable as int64 for every dtype.
    constexpr int64_t dtype_low = static_cast<int64_t>(std::numeric_limits<scalar_t>::min());
    const bool spans_low = !low.has_value() || *low == dtype_low;
    const bool spans_high = !high.has_value();

    if (spans_low && spans_high) {
      // Full range: every value of the dtype is equally likely, so the raw bits
      // are already the answer.
      auto param_func = [](auto rand) { return static_cast<scalar_t>(rand); };
      philox_distribution_kernel<scalar_t>(
          "_philox_randint_", self, key, sample_func, param_func);
      return;
    }

    // Reduce in the sampled width, not the output width, so dtypes narrower
    // than the sample keep all of their random bits.
    using u_t = std::conditional_t<sizeof(scalar_t) == 8, uint64_t, uint32_t>;
    // Number of values the dtype holds, which wraps to 0 when the dtype fills
    // the sampled width. Shifting in two steps keeps this well-defined.
    constexpr u_t dtype_count = (u_t{1} << (8 * sizeof(scalar_t) - 1)) << 1;
    u_t lo = low.has_value() ? static_cast<u_t>(*low) : static_cast<u_t>(dtype_low);
    u_t hi = high.has_value()
        ? static_cast<u_t>(*high)
        : static_cast<u_t>(static_cast<u_t>(dtype_low) + dtype_count);
    u_t range = hi - lo;
    TORCH_CHECK(range != 0,
        "_philox_randint_: [low, high) must be non-empty; pass high=None for the "
        "dtype's full range");
    // Each element of a 32-bit sample draws 32 random bits, so reducing them
    // modulo a large range noticeably oversamples the low end (up to 2x). A
    // range that divides the sampled width evenly is exact at any size, so only
    // guard the ranges that actually skew. (0 - range) is 2^32 - range, whose
    // remainder is 2^32 % range without needing a literal that does not fit.
    if constexpr (sizeof(u_t) == 4) {
      u_t remainder = static_cast<u_t>(u_t{0} - range) % range;
      TORCH_CHECK(remainder == 0 || static_cast<uint64_t>(range) < kMaxRange32,
          "_philox_randint_: range (high - low = ", range, ") does not divide "
          "2^32 evenly and is too large for the output dtype ", st, ". Each "
          "element draws only 32 random bits, so a non-dividing range >= 2^28 "
          "gives a significantly biased distribution. Use a range that divides "
          "2^32 (a power of two), or a 64-bit dtype (torch.int64 or "
          "torch.uint64).");
    }
    auto param_func = [lo, range](auto rand) {
      return static_cast<scalar_t>(static_cast<u_t>(lo + static_cast<u_t>(rand) % range));
    };
    philox_distribution_kernel<scalar_t>(
        "_philox_randint_", self, key, sample_func, param_func);
  }), AT_EXPAND(AT_INTEGRAL_TYPES_V2));
  return self;
}

} // namespace at::native
