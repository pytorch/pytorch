#pragma once

#include <ATen/cpu/vec/vec_base.h>

// The first include selects the ordering definitions for this translation unit.
#if defined(CPU_CAPABILITY_ZVECTOR) && !defined(TORCH_HEADERONLY_VEC128_ZARCH_H)
#include <c10/util/Exception.h>

#define TORCH_HEADERONLY_ZARCH_USE_ATEN_CHECK
#include <torch/headeronly/cpu/vec/vec128/zarch/vec128_zarch.h>
#undef TORCH_HEADERONLY_ZARCH_USE_ATEN_CHECK

namespace at::vec::inline CPU_CAPABILITY {

#define TORCH_HEADERONLY_ZARCH_COMPLEX_ORDERING(op, modifier)             \
  template <typename T>                                                   \
  Vectorized<T> modifier                                                  \
  Vectorized<T, std::enable_if_t<is_zarch_implemented_complex<T>()>>::op( \
      const Vectorized<T>&) const {                                       \
    TORCH_CHECK(false, "not supported for complex numbers");              \
  }

TORCH_HEADERONLY_ZARCH_COMPLEX_ORDERING(operator<, C10_ALWAYS_INLINE)
TORCH_HEADERONLY_ZARCH_COMPLEX_ORDERING(operator<=, C10_ALWAYS_INLINE)
TORCH_HEADERONLY_ZARCH_COMPLEX_ORDERING(operator>, C10_ALWAYS_INLINE)
TORCH_HEADERONLY_ZARCH_COMPLEX_ORDERING(operator>=, C10_ALWAYS_INLINE)
TORCH_HEADERONLY_ZARCH_COMPLEX_ORDERING(lt, inline)
TORCH_HEADERONLY_ZARCH_COMPLEX_ORDERING(le, inline)
TORCH_HEADERONLY_ZARCH_COMPLEX_ORDERING(gt, inline)
TORCH_HEADERONLY_ZARCH_COMPLEX_ORDERING(ge, inline)

#undef TORCH_HEADERONLY_ZARCH_COMPLEX_ORDERING

} // namespace at::vec::inline CPU_CAPABILITY
#endif
