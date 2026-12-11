#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/native/RoundedConversion.h>

#include <ATen/Dispatch_v2.h>
#include <ATen/TensorIterator.h>
#include <c10/core/FloatLimits.h>

#include <optional>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_to_dtype_rounded_native.h>
#endif

namespace at::native {
namespace {

c10::FloatRoundingMode parse_rounding_mode(std::string_view round) {
  if (round == "to_nearest_even") {
    return c10::FloatRoundingMode::ToNearestEven;
  } else if (round == "toward_zero") {
    return c10::FloatRoundingMode::TowardZero;
  } else if (round == "toward_positive") {
    return c10::FloatRoundingMode::TowardPositive;
  } else if (round == "toward_negative") {
    return c10::FloatRoundingMode::TowardNegative;
  }
  TORCH_CHECK_VALUE(
      false,
      "the rounding mode must be one of 'to_nearest_even', 'toward_zero', ",
      "'toward_positive' or 'toward_negative', but got '",
      round,
      "'");
}

// Checks that dst cannot represent all values of src, both floating-point.
void check_rounded_conversion(ScalarType src, ScalarType dst) {
  const auto& s = c10::float_limits(src);
  const auto& d = c10::float_limits(dst);
  // Complex dtypes have their real part's limits.
  const bool is_narrowing = s && d && !isComplexType(src) &&
      !isComplexType(dst) &&
      (d->digits < s->digits || d->max < s->max ||
       d->denorm_min > s->denorm_min || (s->is_signed && !d->is_signed) ||
       (s->has_infinity && !d->has_infinity));
  TORCH_CHECK(
      is_narrowing,
      "rounding is only supported when converting a floating-point tensor to ",
      "a dtype that cannot represent every value of the tensor's dtype, but got a ",
      "conversion from torch.",
      c10::getDtypeNames(src).first,
      " to torch.",
      c10::getDtypeNames(dst).first);
}

} // namespace

c10::FloatRoundingMode check_to_dtype_rounded(
    const TensorBase& self,
    ScalarType dtype,
    std::string_view round) {
  TORCH_CHECK(
      self.layout() == kStrided && !self.is_nested(),
      "rounding is only supported for strided, non-nested tensors, but got ",
      self.is_nested() ? "a nested tensor" : c10::str(self.layout()));
  check_rounded_conversion(self.scalar_type(), dtype);
  return parse_rounding_mode(round);
}

DEFINE_DISPATCH(to_dtype_rounded_stub);

Tensor& _to_dtype_rounded_out(
    const Tensor& self,
    ScalarType dtype,
    std::string_view round,
    std::optional<MemoryFormat> /*memory_format*/,
    Tensor& out) {
  const auto rounding = check_to_dtype_rounded(self, dtype, round);
  TORCH_CHECK(
      out.scalar_type() == dtype,
      "_to_dtype_rounded: expected out to have dtype torch.",
      c10::getDtypeNames(dtype).first,
      ", but got torch.",
      c10::getDtypeNames(out.scalar_type()).first);
  auto iter = TensorIteratorConfig()
                  .set_check_mem_overlap(true)
                  .check_all_same_dtype(false)
                  .add_output(out)
                  .add_const_input(self)
                  .build();
  if (!out.is_meta()) {
    using torch::headeronly::detail::Bits;
    using torch::headeronly::detail::kFloatFormat;
    torch::headeronly::detail::FloatFormat dst{};
    ScalarType bits_dtype{};
    AT_DISPATCH_V2(
        dtype,
        "_to_dtype_rounded",
        AT_WRAP([&] {
          dst = kFloatFormat<scalar_t>;
          bits_dtype = c10::CppTypeToScalarType<Bits<scalar_t>>::value;
        }),
        kFloat,
        kHalf,
        kBFloat16,
        AT_EXPAND(AT_FLOAT8_TYPES));
    to_dtype_rounded_stub(iter.device_type(), iter, dst, bits_dtype, rounding);
  }
  return out;
}

} // namespace at::native
