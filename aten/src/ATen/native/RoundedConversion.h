#pragma once

#include <ATen/native/DispatchStub.h>
#include <c10/core/ScalarType.h>
#include <c10/util/FloatRounding.h>

#include <string_view>

namespace at {
class TensorBase;
struct TensorIteratorBase;
} // namespace at

namespace at::native {

// Checks the arguments of _to_dtype_rounded, in the same order as its meta
// function.
TORCH_API c10::FloatRoundingMode check_to_dtype_rounded(
    const TensorBase& self,
    ScalarType dtype,
    std::string_view round);

// dst is the output dtype's format, whose encodings are stored as bits_dtype,
// the unsigned integer dtype of its width.
using to_dtype_rounded_fn = void (*)(
    TensorIteratorBase&,
    torch::headeronly::detail::FloatFormat dst,
    ScalarType bits_dtype,
    c10::FloatRoundingMode);
DECLARE_DISPATCH(to_dtype_rounded_fn, to_dtype_rounded_stub)

} // namespace at::native
