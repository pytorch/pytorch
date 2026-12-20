#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <algorithm>
#include <array>
#include <bit>

#include <ATen/core/Tensor.h>
#include <ATen/Dispatch.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/OpMathType.h>
#include <ATen/cpu/vec/vec.h>
#include <ATen/cpu/vec/functional.h>
#include <ATen/native/ReduceOps.h>
#include <ATen/native/Resize.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/SharedReduceOps.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <ATen/native/cpu/Reduce.h>
#include <ATen/native/cpu/LogAddExp.h>
#include <ATen/native/cpu/SumKernel.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#else
#include <ATen/ops/imag.h>
#endif

#include <c10/util/irange.h>
#include <ATen/AccumulateType.h>

namespace at::native { namespace {

using namespace vec;

template <typename scalar_t, typename func_t>
inline void cpu_cum_base_kernel(const Tensor& result,
    const Tensor& self,
    int64_t dim,
    const func_t& f,
    scalar_t init_val) {
  if (result.sizes() != self.sizes()) {
    at::native::resize_output(result, self.sizes());
  }
  if (self.numel() == 0) {
    return;
  }
  const auto input_ndim = self.dim();
  if (input_ndim == 0) {
    result.fill_(self);
    return;
  }

  // TODO This probably should be using at::native::make_reduction
  auto iter = TensorIteratorConfig()
    .check_all_same_dtype(false)
    .resize_outputs(false)
    .declare_static_shape(self.sizes(), /*squash_dims=*/dim)
    .add_output(result)
    .add_const_input(self)
    .build();

  auto result_dim_stride = ensure_nonempty_stride(result, dim);
  auto self_dim_stride = ensure_nonempty_stride(self, dim);

  auto loop = [&](char** data, const int64_t* strides, int64_t n) {
    auto* result_data_bytes = data[0];
    const auto* self_data_bytes = data[1];

    for ([[maybe_unused]] const auto i : c10::irange(n)) {
      f((scalar_t*)result_data_bytes,
        result_dim_stride,
        (scalar_t*)self_data_bytes,
        self_dim_stride,
        init_val);
      result_data_bytes += strides[0];
      self_data_bytes += strides[1];
    }
  };

  int64_t grain_size = internal::GRAIN_SIZE / std::max(int64_t{1}, self.size(dim));
  iter.for_each(loop, grain_size);
}

// cumsum over a dim that is not the innermost one of contiguous tensors. A
// strided scan of one column at a time misses the cache (and TLB) on every
// step, so walk the rows instead and keep running sums for a block of
// contiguous columns. Each column still adds its elements in the same order.
template <typename scalar_t>
void cumsum_outer_dim(const Tensor& result, const Tensor& self, int64_t dim) {
  // TensorIterator checks this on the strided path.
  at::assert_no_partial_overlap(result, self);
  using acc_t = at::acc_type<scalar_t, false>;
  constexpr int64_t kBlock = 256;
  const int64_t n = self.size(dim);
  const int64_t inner = c10::multiply_integers(self.sizes().slice(dim + 1));
  const int64_t outer = self.numel() / (n * inner);
  // Narrower column blocks when there are fewer full ones than threads, e.g. for a 2-D input.
  const int64_t splits = divup(int64_t{at::get_num_threads()}, outer);
  // At least a cache line per block, so that adjacent tasks do not write into the same line.
  constexpr int64_t kMinBlock = std::max<int64_t>(16, 64 / sizeof(scalar_t));
  const int64_t block = std::clamp(divup(divup(inner, splits), kMinBlock) * kMinBlock, kMinBlock, kBlock);
  const int64_t blocks = divup(inner, block);
  const scalar_t* in = self.const_data_ptr<scalar_t>();
  scalar_t* out = result.data_ptr<scalar_t>();
  const int64_t grain_size = std::max(int64_t{1}, internal::GRAIN_SIZE / (n * block));
  at::parallel_for(0, outer * blocks, grain_size, [&](int64_t begin, int64_t end) {
    std::array<acc_t, kBlock> acc;
    for (const auto task : c10::irange(begin, end)) {
      const int64_t col = (task % blocks) * block;
      const int64_t len = std::min(block, inner - col);
      const int64_t offset = task / blocks * n * inner + col;
      std::fill_n(acc.begin(), len, acc_t(0));
      for (const auto i : c10::irange(n)) {
        const scalar_t* src = in + offset + i * inner;
        scalar_t* dst = out + offset + i * inner;
        int64_t j = 0;
        // The compiler does not vectorize the scalar loop for half and bfloat16.
        if constexpr (is_reduced_floating_point_v<scalar_t>) {
          using bVec = Vectorized<scalar_t>;
          using fVec = Vectorized<float>;
          for (; j + bVec::size() <= len; j += bVec::size()) {
            auto [x0, x1] = convert_to_float<scalar_t>(bVec::loadu(src + j));
            auto a0 = fVec::loadu(acc.data() + j) + x0;
            auto a1 = fVec::loadu(acc.data() + j + fVec::size()) + x1;
            a0.store(acc.data() + j);
            a1.store(acc.data() + j + fVec::size());
            convert_from_float<scalar_t>(a0, a1).store(dst + j);
          }
        }
        for (; j < len; ++j) {
          acc[j] += src[j];
          dst[j] = (scalar_t)acc[j];
        }
      }
    }
  });
}

void cumsum_cpu_kernel(const Tensor& result, const Tensor& self, int64_t dim) {
  auto wrap_dim = maybe_wrap_dim(dim, self.dim());
  int64_t self_dim_size = ensure_nonempty_size(self, wrap_dim);

  // With only size-1 dims after it, the scan dim is contiguous and the strided kernel is faster.
  const bool has_inner = c10::multiply_integers(self.sizes().slice(wrap_dim + 1)) > 1;
  if (has_inner && self.is_contiguous() && result.is_contiguous()) {
    AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2(kBFloat16, kHalf, self.scalar_type(), "cumsum_out_cpu", [&] {
      cumsum_outer_dim<scalar_t>(result, self, wrap_dim);
    });
    return;
  }

  AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2(kBFloat16, kHalf, self.scalar_type(), "cumsum_out_cpu", [&] {
    cpu_cum_base_kernel<scalar_t>(result, self, wrap_dim, [&] (
      scalar_t* result_data, auto result_dim_stride,
      const scalar_t* self_data, auto self_dim_stride, scalar_t init_val) {
        // NOLINTNEXTLINE(bugprone-signed-char-misuse)
        auto cum_number = (at::acc_type<scalar_t, false>)init_val;
        for (const auto i : c10::irange(self_dim_size)) {
          cum_number += self_data[i * self_dim_stride];
          result_data[i * result_dim_stride] = (scalar_t)cum_number;
        }
      }, /*init_val=*/ 0
    );
  });
}

void cumprod_cpu_kernel(const Tensor& result, const Tensor& self, int64_t dim) {
  auto wrap_dim = maybe_wrap_dim(dim, self.dim());
  int64_t self_dim_size = ensure_nonempty_size(self, wrap_dim);

  AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2(kBFloat16, kHalf, self.scalar_type(), "cumprod_out_cpu", [&] {
    cpu_cum_base_kernel<scalar_t>(result, self, wrap_dim, [&] (
      scalar_t* result_data, auto result_dim_stride,
      const scalar_t* self_data, auto self_dim_stride, scalar_t init_val) {
        // NOLINTNEXTLINE(bugprone-signed-char-misuse)
        auto cum_number = (at::acc_type<scalar_t, false>)init_val;
        for (const auto i : c10::irange(self_dim_size)) {
          cum_number *= self_data[i * self_dim_stride];
          result_data[i * result_dim_stride] = (scalar_t)cum_number;
        }
      }, /*init_val=*/ 1
    );
  });
}

void logcumsumexp_cpu_kernel(Tensor& result, const Tensor& self, int64_t dim) {
  auto wrap_dim = maybe_wrap_dim(dim, self.dim());
  int64_t self_dim_size = ensure_nonempty_size(self, wrap_dim);

  AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2(kBFloat16, kHalf, self.scalar_type(), "logcumsumexp_out_cpu", [&] {
    cpu_cum_base_kernel<scalar_t>(result, self, wrap_dim, [&] (
      scalar_t* result_data, auto result_dim_stride,
      const scalar_t* self_data, auto self_dim_stride, scalar_t init_val) {
        using accscalar_t = at::acc_type<scalar_t, false>;
        auto cum_number = (accscalar_t)init_val;
        for (const auto i : c10::irange(self_dim_size)) {
          accscalar_t x = self_data[i * self_dim_stride];

          cum_number = _log_add_exp_helper(x, cum_number);
          result_data[i * result_dim_stride] = static_cast<scalar_t>(cum_number);
        }
      }, /*init_val=*/ -std::numeric_limits<scalar_t>::infinity()
    );
  });
}

void std_var_kernel_impl(TensorIterator& iter, double correction, bool take_sqrt) {
  AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16, iter.dtype(), "std_cpu", [&] {
    binary_kernel_reduce(
        iter,
        WelfordOps<
            scalar_t,
            double,
            int64_t,
            std::tuple<scalar_t, scalar_t>>{correction, take_sqrt},
        WelfordData<double, int64_t>());
  });
}

template <typename T>
struct LowPrecisionProd {
  float reduce(float a, T b, int64_t) const { return a * static_cast<float>(b); }
  float combine(float a, float b) const { return a * b; }
  float translate_idx(float a, int64_t) const { return a; }
  T project(float a) const { return T(a); }
};

// Keep independent FP32 products in registers over a short run of rows.
// Advance along contiguous columns before the next run to reuse cache lines.
template <typename scalar_t>
void outer_prod(const scalar_t* input, scalar_t* output,
                int64_t rows, int64_t cols, int64_t stride) {
  using Vec = Vectorized<scalar_t>;
  using Acc = Vectorized<float>;
  constexpr int64_t group = 4;
  constexpr int64_t width = group * Vec::size();
  constexpr int64_t tile = 256;
  constexpr int64_t depth = 32;
  const auto blocks = std::max<int64_t>(1, cols / width);
  at::parallel_for(0, blocks, 1, [&](int64_t begin, int64_t end) {
    alignas(64) float partial[tile];
    const auto stop = end == blocks ? cols : end * width;
    for (auto offset = begin * width; offset < stop; offset += tile) {
      const auto n = std::min(tile, stop - offset);
      std::fill_n(partial, n, 1.0f);
      for (int64_t row = 0; row < rows; row += depth) {
        const auto limit = std::min(row + depth, rows);
        int64_t j = 0;
        for (; j + width <= n; j += width) {
          Acc acc[2 * group];
          for (int k = 0; k < 2 * group; ++k) {
            acc[k] = Acc::loadu(partial + j + k * Acc::size());
          }
          for (int64_t i = row; i < limit; ++i) {
            const auto* p = input + i * stride + offset + j;
            for (int k = 0; k < group; ++k) {
              auto [lo, hi] = convert_to_float<scalar_t>(Vec::loadu(p + k * Vec::size()));
              acc[2*k] = acc[2*k] * lo;
              acc[2*k+1] = acc[2*k+1] * hi;
            }
          }
          for (int k = 0; k < 2 * group; ++k) {
            acc[k].store(partial + j + k * Acc::size());
          }
        }
        for (int64_t i = row; i < limit; ++i) {
          const auto* p = input + i * stride + offset;
          int64_t k = j;
          for (; k + Vec::size() <= n; k += Vec::size()) {
            auto [lo, hi] = convert_to_float<scalar_t>(Vec::loadu(p + k));
            auto* q = partial + k;
            (Acc::loadu(q) * lo).store(q);
            (Acc::loadu(q + Acc::size()) * hi).store(q + Acc::size());
          }
          for (; k < n; ++k) {
            partial[k] *= static_cast<float>(p[k]);
          }
        }
      }
      std::copy_n(partial, n, output + offset);
    }
  });
}

void prod_kernel_impl(TensorIterator& iter) {
  if ((iter.dtype() == kHalf || iter.dtype() == kBFloat16) &&
      iter.dtype(1) == iter.dtype()) {
    AT_DISPATCH_REDUCED_FLOATING_TYPES(iter.dtype(), "prod_low_precision_cpu", [&] {
      if (is_reduce_lastdim(iter)) {
        binary_kernel_reduce_lastdim(iter, [](char* out, char* in, int64_t size) {
          const auto* x = reinterpret_cast<const scalar_t*>(in);
          auto multiply = [](Vectorized<float> a, Vectorized<float> b) { return a * b; };
          auto chunk = [&](int64_t start, int64_t end, float acc) {
            return acc * vec::reduce_all<scalar_t>(multiply, x + start, end - start);
          };
          // Combine thread-local products before narrowing the final result.
          float result = size <= at::internal::GRAIN_SIZE
              ? chunk(0, size, 1.0f)
              : at::parallel_reduce(0, size, at::internal::GRAIN_SIZE,
                                    1.0f, chunk, std::multiplies<float>());
          *reinterpret_cast<scalar_t*>(out) = scalar_t(result);
        });
      } else if ((iter.ndim() == 2 || iter.ndim() == 3) && iter.shape()[0] > 1 &&
                 iter.shape()[1] >= Vectorized<scalar_t>::size() &&
                 iter.strides(0)[0] == 0 && iter.strides(0)[1] == iter.element_size(0) &&
                 iter.strides(1)[1] == iter.element_size(1)) {
        const auto* input = static_cast<const scalar_t*>(iter.data_ptr(1));
        auto* output = static_cast<scalar_t*>(iter.data_ptr(0));
        const auto stride = iter.strides(1)[0] / iter.element_size(1);
        const auto rows = iter.shape()[0];
        const auto cols = iter.shape()[1];
        if (iter.ndim() == 2) {
          outer_prod(input, output, rows, cols, stride);
        } else {
          // A middle reduction leaves an independent outer batch.
          const auto x_step = iter.strides(1)[2] / iter.element_size(1);
          const auto y_step = iter.strides(0)[2] / iter.element_size(0);
          at::parallel_for(0, iter.shape()[2], 1, [&](int64_t begin, int64_t end) {
            for (auto b = begin; b < end; ++b) {
              outer_prod(input + b * x_step, output + b * y_step, rows, cols, stride);
            }
          });
        }
      } else {
        binary_kernel_reduce(iter, LowPrecisionProd<scalar_t>(), 1.0f);
      }
    });
    return;
  }
  // Workaround for the error: '*' in boolean context, suggest '&&' instead
  if (iter.dtype() == ScalarType::Bool) {
    using scalar_t = bool;
    binary_kernel_reduce_vec(
        iter,
        [=](scalar_t a, scalar_t b)
            -> scalar_t { return a && b; },
        [=](Vectorized<scalar_t> a, Vectorized<scalar_t> b)
            { return a && b; },
        /*ident=*/1);
  } else {
    AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2(kBFloat16, kHalf, iter.dtype(), "prod_out_cpu", [&] {
      binary_kernel_reduce_vec(
          iter,
          [=](scalar_t a, scalar_t b)
              -> scalar_t { return a * b; },
          [=](Vectorized<scalar_t> a, Vectorized<scalar_t> b)
              { return a * b; },
          /*ident=*/1);
    });
  }
}

template <typename scalar_t, typename out_t=typename scalar_value_type<scalar_t>::type>
void norm_kernel_cpu_impl(TensorIterator& iter, const double& val) {
  // This reduction accumulates results as the type `acc_t`.
  using acc_t = at::opmath_type<typename scalar_value_type<scalar_t>::type>;
  if (val == 0.0) {
    binary_kernel_reduce(iter, NormZeroOps<scalar_t, acc_t, out_t>(), acc_t(0));
  } else if (val == 1.0) {
    binary_kernel_reduce(iter, NormOneOps<scalar_t, acc_t, out_t>(), acc_t(0));
  } else if (val == 2.0) {
    binary_kernel_reduce(iter, NormTwoOps<scalar_t, acc_t, out_t>(), acc_t(0));
  } else if (val == INFINITY) {
    binary_kernel_reduce(iter, AbsMaxOps<scalar_t, acc_t, out_t>(), acc_t(0));
  } else if (val == -INFINITY) {
    binary_kernel_reduce(iter, AbsMinOps<scalar_t, acc_t, out_t>(), std::numeric_limits<acc_t>::infinity());
  } else {
    binary_kernel_reduce(iter, NormOps<scalar_t, acc_t, out_t>{acc_t(val)}, acc_t(0));
  }
}

void norm_kernel_tensor_iterator_impl(
    TensorIterator& iter,
    const Scalar& p) {
  double val = 0;
  if (p.isIntegral(false)) {
    val = p.to<int64_t>();
  } else if (p.isFloatingPoint()) {
    val = p.to<double>();
  } else {
    TORCH_CHECK(false, "norm_kernel_cpu expects norm to be integer or float");
  }
  if (iter.numel() == 0) {
    iter.output().fill_((val < 0) ? INFINITY : 0);
    return;
  }

  if (!cascade_powsum_kernel(iter, val, /*is_norm=*/true)) {
    if (iter.input_dtype() == kHalf && iter.dtype(0) == kFloat) {
      // type promotion that does cast and reduction in a single kernel
      norm_kernel_cpu_impl<at::Half, float>(iter, val); return;
    } else if (iter.input_dtype() == kBFloat16 && iter.dtype(0) == kFloat) {
      // type promotion that does cast and reduction in a single kernel
      norm_kernel_cpu_impl<at::BFloat16, float>(iter, val); return;
    }

    AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND3(kHalf, kBFloat16, kComplexHalf, iter.input_dtype(), "norm_cpu", [&] {
      norm_kernel_cpu_impl<scalar_t>(iter, val);
    });

    // For complex outputs, the above kernels do not touch the imaginary values,
    // so we must zero them out
    if (isComplexType(iter.output().scalar_type())) {
      at::imag(iter.output()).zero_();
    }
  }
}

void and_kernel_impl(TensorIterator& iter) {
  if (iter.dtype() == ScalarType::Byte) {
    // Refer [all, any : uint8 compatibility]
    binary_kernel_reduce_vec(
        iter,
        [=](uint8_t a, uint8_t b) -> uint8_t { return (a && b) ? 1 : 0; },
        [=](Vectorized<uint8_t> a, Vectorized<uint8_t> b) {
          // NB: != returns 0xFF rather than 0x01, so we must negate to get
          // the desired result
          return (a != Vectorized<uint8_t>(0)).neg() & (b != Vectorized<uint8_t>(0)).neg();
        },
        /*ident=*/true);
  } else {
    binary_kernel_reduce_vec(
        iter,
        [=](bool a, bool b) -> bool { return a && b; },
        [=](Vectorized<bool> a, Vectorized<bool> b) {
          // Adding the implementation here instead of in vec256_base to avoid
          // return value inconsistency. Other comparison operators in
          // vec256_base return -1/0 (all bit 1 / all bit 0) as true/false to
          // follow the AVX2 convention. This would be convenient when combined
          // with other vectorized operations. For example, one can use the
          // logical operation results as a mask for a bit operation to
          // retrieve/reset multiple elements in a vector.
          //
          // In this method, users would expect, e.g., all(), to return 1/0 as
          // true/false.
          Vectorized<bool> c = Vectorized<bool>();

          for (decltype(c.size()) i = 0; i != Vectorized<bool>::size(); i++) {
            c[i] = a[i] && b[i];
          }
          return c;
        },
        /*ident=*/true);
  }
}

void or_kernel_impl(TensorIterator& iter) {
  if (iter.dtype() == ScalarType::Byte) {
    // Refer [all, any : uint8 compatibility]
    binary_kernel_reduce_vec(
        iter,
        [=](uint8_t a, uint8_t b) -> uint8_t { return (a || b) ? 1 : 0; },
        [=](Vectorized<uint8_t> a, Vectorized<uint8_t> b) {
          return (a != Vectorized<uint8_t>(0)).neg() | (b != Vectorized<uint8_t>(0)).neg();
        },
        /*ident=*/false);
  } else {
    binary_kernel_reduce_vec(
        iter,
        [=](bool a, bool b) -> bool { return a || b; },
        [=](Vectorized<bool> a, Vectorized<bool> b) {
          Vectorized<bool> c = Vectorized<bool>();

          for (decltype(c.size()) i = 0; i != Vectorized<bool>::size(); i++) {
            c[i] = a[i] || b[i];
          }
          return c;
        },
        /*ident=*/false);
  }
}

template<typename scalar_t>
struct MinValuesOps: public at::native::MinOps<scalar_t> {
  using arg_t = typename MinOps<scalar_t>::arg_t;
  static scalar_t project(arg_t arg) {
    return arg.first;
  }
};

void min_values_kernel_impl(TensorIterator& iter) {
  if (iter.dtype() == kLong) {
    // This case is special because of Vectorized<int64_t> does not
    // handle upper_bound<int64_t>().
    // See: https://github.com/pytorch/pytorch/issues/43254
    using scalar_t = int64_t;
    binary_kernel_reduce(
      iter,
      MinValuesOps<scalar_t>{},
      std::pair<scalar_t, int64_t>(upper_bound<scalar_t>(), -1));
    return;
  }
  AT_DISPATCH_ALL_TYPES_AND3(kBFloat16, kHalf, kBool, iter.dtype(), "min_values_cpu", [&iter] {
    binary_kernel_reduce_vec(
      iter,
      [](scalar_t a, scalar_t b) -> scalar_t { return min_impl(a, b); },
      [](Vectorized<scalar_t> a, Vectorized<scalar_t> b) { return minimum(a, b); },
      static_cast<double>(upper_bound<scalar_t>()));
  });
}

void max_values_kernel_impl(TensorIterator& iter) {
  AT_DISPATCH_ALL_TYPES_AND3(kBFloat16, kHalf, kBool, iter.dtype(), "max_values_cpu", [&iter] {
    binary_kernel_reduce_vec(
      iter,
      [](scalar_t a, scalar_t b) -> scalar_t { return max_impl(a, b); },
      [](Vectorized<scalar_t> a, Vectorized<scalar_t> b) { return maximum(a, b); },
      lower_bound<scalar_t>());
  });
}

void argmax_kernel_impl(TensorIterator &iter) {
  AT_DISPATCH_ALL_TYPES_AND2(kHalf, kBFloat16, iter.dtype(1), "argmax_cpu", [&] {
    if (is_reduce_lastdim(iter)) {
      using arg_t = std::pair<scalar_t, int64_t>;
      auto op = ArgMaxOps<scalar_t>{};
      binary_kernel_reduce_lastdim(iter, [&](char* result_data_bytes, char* self_data_bytes, int64_t size) {
        int64_t* result_data = (int64_t*)result_data_bytes;
        scalar_t* self_data = (scalar_t*)self_data_bytes;

        arg_t acc = arg_t(lower_bound<scalar_t>(), 0);
        for (int64_t i = 0; i < size; i++) {
          acc = op.reduce(acc, self_data[i], i);
        }
        result_data[0] = acc.second;
      });
      return;
    }
    binary_kernel_reduce(
      iter,
      ArgMaxOps<scalar_t>{},
      std::pair<scalar_t, int64_t>(lower_bound<scalar_t>(), 0));
  });
}

void argmin_kernel_impl(TensorIterator &iter) {
  AT_DISPATCH_ALL_TYPES_AND2(kHalf, kBFloat16, iter.dtype(1), "argmin_cpu", [&] {
    if (is_reduce_lastdim(iter)) {
      using arg_t = std::pair<scalar_t, int64_t>;
      auto op = ArgMinOps<scalar_t>{};
      binary_kernel_reduce_lastdim(iter, [&](char* result_data_bytes, char* self_data_bytes, int64_t size) {
        int64_t* result_data = (int64_t*)result_data_bytes;
        scalar_t* self_data = (scalar_t*)self_data_bytes;

        arg_t acc = arg_t(upper_bound<scalar_t>(), 0);
        for (int64_t i = 0; i < size; i++) {
          acc = op.reduce(acc, self_data[i], i);
        }
        result_data[0] = acc.second;
      });
      return;
    }
    binary_kernel_reduce(
      iter,
      ArgMinOps<scalar_t>{},
      std::pair<scalar_t, int64_t>(upper_bound<scalar_t>(), 0));
  });
}

template <typename scalar_t, typename acc_t = uint64_t, typename out_t = acc_t>
struct XorSumOps {
  inline C10_DEVICE acc_t reduce(acc_t acc, scalar_t data, int64_t /*idx*/) const {
    if constexpr (
        std::is_same<scalar_t, float>::value ||
        std::is_same<scalar_t, double>::value ||
        std::is_same<scalar_t, at::BFloat16>::value ||
        std::is_same<scalar_t, at::Half>::value) {
      return acc ^ std::bit_cast<acc_t>(static_cast<double>(data));
    } else {
      return acc ^ static_cast<uint64_t>(data);
    }
  }

  inline C10_DEVICE acc_t combine(acc_t a, acc_t b) const {
    return a ^ b;
  }

  inline C10_DEVICE out_t project(acc_t a) const {
    return a;
  }

  static C10_DEVICE acc_t translate_idx(acc_t acc, int64_t /*base_idx*/) {
    return acc;
  }
};

void xor_sum_kernel_impl(TensorIterator& iter) {
  // Use iter.dtype(1) to dispatch based on the type of the input tensor
  AT_DISPATCH_ALL_TYPES_AND3(
      kBFloat16, kHalf, kBool, iter.dtype(1), "xor_sum_cpu", [&] {
        binary_kernel_reduce(
            iter, XorSumOps<scalar_t>(), static_cast<uint64_t>(0));
      });
}

// powsum: computes sum(|x|^p) without the final root
template <typename scalar_t, typename out_t=typename scalar_value_type<scalar_t>::type>
void powsum_kernel_cpu_impl(TensorIterator& iter, const double& val) {
  using acc_t = at::opmath_type<typename scalar_value_type<scalar_t>::type>;
  if (val == 2.0) {
    binary_kernel_reduce(iter, NormTwoOps<scalar_t, acc_t, out_t, false>(), acc_t(0));
  } else {
    binary_kernel_reduce(iter, NormOps<scalar_t, acc_t, out_t, false>{acc_t(val)}, acc_t(0));
  }
}

void powsum_kernel_tensor_iterator_impl(
    TensorIterator& iter,
    const Scalar& p) {
  double val = 0;
  if (p.isIntegral(false)) {
    val = p.to<int64_t>();
  } else if (p.isFloatingPoint()) {
    val = p.to<double>();
  } else {
    TORCH_CHECK(false, "powsum_kernel_cpu expects ord to be integer or float");
  }
  if (iter.numel() == 0) {
    iter.output().fill_(0);
    return;
  }

  if (!cascade_powsum_kernel(iter, val, /*is_norm=*/false)) {
    if (iter.input_dtype() == kHalf && iter.dtype(0) == kFloat) {
      powsum_kernel_cpu_impl<at::Half, float>(iter, val); return;
    } else if (iter.input_dtype() == kBFloat16 && iter.dtype(0) == kFloat) {
      powsum_kernel_cpu_impl<at::BFloat16, float>(iter, val); return;
    }

    AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND3(kHalf, kBFloat16, kComplexHalf, iter.input_dtype(), "powsum_cpu", [&] {
      powsum_kernel_cpu_impl<scalar_t>(iter, val);
    });

    if (isComplexType(iter.output().scalar_type())) {
      at::imag(iter.output()).zero_();
    }
  }
}

}  // anonymous namespace

REGISTER_DISPATCH(std_var_stub, &std_var_kernel_impl)
REGISTER_DISPATCH(prod_stub, &prod_kernel_impl)
// mean implementation for CPU is in aten/src/ATen/native/ReduceOps.cpp
// but mean_stub must be defined for CPU as well
REGISTER_DISPATCH(mean_stub, nullptr)
REGISTER_DISPATCH(norm_stub, &norm_kernel_tensor_iterator_impl)
REGISTER_DISPATCH(powsum_stub, &powsum_kernel_tensor_iterator_impl)
REGISTER_DISPATCH(and_stub, &and_kernel_impl)
REGISTER_DISPATCH(or_stub, &or_kernel_impl)
REGISTER_DISPATCH(min_values_stub, &min_values_kernel_impl)
REGISTER_DISPATCH(max_values_stub, &max_values_kernel_impl)
REGISTER_DISPATCH(argmax_stub, &argmax_kernel_impl)
REGISTER_DISPATCH(argmin_stub, &argmin_kernel_impl)
REGISTER_DISPATCH(xor_sum_stub, &xor_sum_kernel_impl)

REGISTER_DISPATCH(cumprod_stub, &cumprod_cpu_kernel)
REGISTER_DISPATCH(cumsum_stub, &cumsum_cpu_kernel)
REGISTER_DISPATCH(logcumsumexp_stub, &logcumsumexp_cpu_kernel)

}  // namespace at::native
