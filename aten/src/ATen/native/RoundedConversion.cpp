#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/native/RoundedConversion.h>

#include <ATen/Dispatch_v2.h>
#include <ATen/TensorIterator.h>

#include <limits>
#include <optional>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_to_dtype_rounded_native.h>
#endif

namespace at::native {
namespace {

c10::RoundingMode parse_rounding_mode(std::string_view round) {
  if (round == "to_nearest_even") {
    return c10::RoundingMode::ToNearestEven;
  } else if (round == "toward_zero") {
    return c10::RoundingMode::TowardZero;
  } else if (round == "toward_positive") {
    return c10::RoundingMode::TowardPositive;
  } else if (round == "toward_negative") {
    return c10::RoundingMode::TowardNegative;
  }
  TORCH_CHECK_VALUE(
      false,
      "the rounding mode must be one of 'to_nearest_even', 'toward_zero', ",
      "'toward_positive' or 'toward_negative', but got '",
      round,
      "'");
}

// What decides which values a floating-point dtype represents.
struct Representable {
  int digits;
  double max;
  double min_positive;
  bool is_signed;
  bool has_infinity;
};

std::optional<Representable> representable(ScalarType t) {
  if (!(t == kDouble || t == kFloat || t == kHalf || t == kBFloat16 ||
        isFloat8Type(t))) {
    return std::nullopt;
  }
  Representable r{};
  AT_DISPATCH_V2(
      t,
      "representable",
      AT_WRAP([&] {
        using L = std::numeric_limits<scalar_t>;
        const auto min_positive =
            L::has_denorm == std::denorm_present ? L::denorm_min() : L::min();
        r = {
            L::digits,
            static_cast<double>(L::max()),
            static_cast<double>(min_positive),
            L::is_signed,
            L::has_infinity};
      }),
      kDouble,
      kFloat,
      kHalf,
      kBFloat16,
      AT_EXPAND(AT_FLOAT8_TYPES));
  return r;
}

// Checks that dst cannot represent all values of src, both floating-point.
void check_rounded_conversion(ScalarType src, ScalarType dst) {
  const auto is_narrowing = [&]() {
    const auto s = representable(src);
    const auto d = representable(dst);
    return s && d &&
        (d->digits < s->digits || d->max < s->max ||
         d->min_positive > s->min_positive || (s->is_signed && !d->is_signed) ||
         (s->has_infinity && !d->has_infinity));
  };
  TORCH_CHECK(
      is_narrowing(),
      "rounding is only supported when converting a floating-point tensor to ",
      "a dtype that cannot represent every value of the tensor's dtype, but got a ",
      "conversion from torch.",
      c10::getDtypeNames(src).first,
      " to torch.",
      c10::getDtypeNames(dst).first);
}

} // namespace

c10::RoundingMode check_to_dtype_rounded(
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
    using torch::headeronly::detail::FloatFormatOf;
    torch::headeronly::detail::FloatFormat dst{};
    ScalarType bits_dtype{};
    AT_DISPATCH_V2(
        dtype,
        "_to_dtype_rounded",
        AT_WRAP([&] {
          dst = FloatFormatOf<scalar_t>::value;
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
