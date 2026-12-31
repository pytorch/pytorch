#define TORCH_ASSERT_NO_OPERATORS
#include <ATen/native/RoundedConversion.h>

#include <ATen/Dispatch_v2.h>
#include <ATen/native/TensorIterator.h>
#include <c10/core/DynamicCast.h>

namespace at::native {
namespace {

using torch::headeronly::detail::convert_to_format;
using torch::headeronly::detail::FloatFormat;

// A loop per source dtype: the destination format and dtype are arguments
// rather than template parameters.
void to_dtype_rounded_kernel(
    TensorIteratorBase& iter,
    FloatFormat dst,
    ScalarType bits_dtype,
    c10::FloatRoundingMode mode) {
  AT_DISPATCH_V2(
      iter.input_dtype(),
      "to_dtype_rounded_cpu",
      AT_WRAP([&] {
        // Narrower floating-point dtypes widen to float exactly.
        using wide_t =
            std::conditional_t<std::is_same_v<scalar_t, double>, double, float>;
        iter.for_each([&](char** data, const int64_t* strides, int64_t n) {
          // Locals: the stores (as unsigned char) could alias the captures.
          const FloatFormat format = dst;
          const c10::FloatRoundingMode rounding = mode;
          const ScalarType out_dtype = bits_dtype;
          for (int64_t i = 0; i < n; ++i) {
            const auto x = static_cast<wide_t>(
                *reinterpret_cast<const scalar_t*>(data[1] + i * strides[1]));
            const uint32_t bits = convert_to_format(x, format, rounding);
            c10::cast_and_store(out_dtype, data[0] + i * strides[0], bits);
          }
        });
      }),
      kDouble,
      kFloat,
      kHalf,
      kBFloat16,
      AT_EXPAND(AT_FLOAT8_TYPES));
}

} // namespace

REGISTER_ALL_CPU_DISPATCH(to_dtype_rounded_stub, &to_dtype_rounded_kernel)

} // namespace at::native
