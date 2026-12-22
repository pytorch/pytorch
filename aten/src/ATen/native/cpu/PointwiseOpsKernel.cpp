// Ternary and higher-order pointwise operations
#define TORCH_ASSERT_NO_OPERATORS
#include <cmath>

#include <ATen/Dispatch.h>
#include <ATen/native/PointwiseOps.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/cpu/Loops.h>
#include <c10/core/Scalar.h>
#include <ATen/cpu/vec/functional.h>
namespace at::native {
namespace {

// Match the CUDA kernel's rounding for real floating-point types: one FMA
// for value=1 and value=-1, and otherwise round tensor1 * tensor2 before
// scaling it. Both forms ask for the FMA explicitly, rather than relying
// on the compiler to contract a multiply and an add.
template <typename T>
inline T addcmul_scalar(T self, T tensor1, T tensor2, T value) {
  if constexpr (std::is_floating_point_v<T>) {
    if (value == T(1)) {
      return std::fma(tensor1, tensor2, self);
    }
    if (value == T(-1)) {
      return std::fma(-tensor1, tensor2, self);
    }
    return std::fma(value, tensor1 * tensor2, self);
  } else {
    return self + value * tensor1 * tensor2;
  }
}

template <typename T>
constexpr bool kHasVecFma =
#if defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512) || \
    defined(CPU_CAPABILITY_ZVECTOR) || defined(__aarch64__)
    true;
#elif defined(CPU_CAPABILITY_VSX)
    std::is_same_v<T, double>;
#else
    false;
#endif

// Generic vec::fmadd falls back to unfused a * b + c on targets without a
// specialization (x86 DEFAULT, VSX float), which would disagree with
// addcmul_scalar's std::fma and with compiled Inductor CPU code.
template <typename T>
inline Vectorized<T> fused_mul_add(
    const Vectorized<T>& a,
    const Vectorized<T>& b,
    const Vectorized<T>& c) {
  if constexpr (!std::is_floating_point_v<T> || kHasVecFma<T>) {
    return vec::fmadd(a, b, c);
  } else {
    __at_align__ T va[Vectorized<T>::size()];
    __at_align__ T vb[Vectorized<T>::size()];
    __at_align__ T vc[Vectorized<T>::size()];
    a.store(va);
    b.store(vb);
    c.store(vc);
    for (int i = 0; i != Vectorized<T>::size(); i++) {
      va[i] = std::fma(va[i], vb[i], vc[i]);
    }
    return Vectorized<T>::loadu(va);
  }
}

template <typename T>
inline Vectorized<T> addcmul_vec(
    const Vectorized<T>& self,
    const Vectorized<T>& tensor1,
    const Vectorized<T>& tensor2,
    const Vectorized<T>& value_vec,
    T value) {
  if constexpr (std::is_floating_point_v<T>) {
    if (value == T(1)) {
      return fused_mul_add(tensor1, tensor2, self);
    }
    if (value == T(-1)) {
      return fused_mul_add(tensor1.neg(), tensor2, self);
    }
    return fused_mul_add(value_vec, tensor1 * tensor2, self);
  } else {
    return fused_mul_add(value_vec * tensor1, tensor2, self);
  }
}

void addcmul_cpu_kernel(TensorIteratorBase& iter, const Scalar& value) {
  ScalarType dtype = iter.common_dtype();
  if (at::isReducedFloatingType(dtype)) {
    AT_DISPATCH_REDUCED_FLOATING_TYPES(dtype, "addcmul_cpu_out", [&]() {
      float float_val = value.to<float>();
      auto float_vec = Vectorized<float>(float_val);
      cpu_kernel_vec(
          iter,
          [=](scalar_t self_val, scalar_t t1_val, scalar_t t2_val) -> scalar_t {
            return addcmul_scalar<float>(
                float(self_val), float(t1_val), float(t2_val), float_val);
          },
          [=](Vectorized<scalar_t> self_vec,
            Vectorized<scalar_t> t1_vec,
            Vectorized<scalar_t> t2_vec) -> Vectorized<scalar_t> {
            auto [self_vec0, self_vec1] = convert_to_float<scalar_t>(self_vec);
            auto [t1_vec0, t1_vec1] = convert_to_float<scalar_t>(t1_vec);
            auto [t2_vec0, t2_vec1] = convert_to_float<scalar_t>(t2_vec);
            self_vec0 = addcmul_vec(self_vec0, t1_vec0, t2_vec0, float_vec, float_val);
            self_vec1 = addcmul_vec(self_vec1, t1_vec1, t2_vec1, float_vec, float_val);
            return convert_from_float<scalar_t>(self_vec0, self_vec1);
          });
    });
  } else {
    AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND(at::ScalarType::ComplexHalf,
                                           dtype, "addcmul_cpu_out", [&] {
      scalar_t scalar_val = value.to<scalar_t>();
      auto scalar_vec = Vectorized<scalar_t>(scalar_val);
      cpu_kernel_vec(
          iter,
          [=](scalar_t self_val, scalar_t t1_val, scalar_t t2_val) -> scalar_t {
            return addcmul_scalar(self_val, t1_val, t2_val, scalar_val);
          },
          [=](Vectorized<scalar_t> self_vec,
              Vectorized<scalar_t> t1_vec,
              Vectorized<scalar_t> t2_vec) {
            return addcmul_vec(self_vec, t1_vec, t2_vec, scalar_vec, scalar_val);
          });
    });
  }
}

} // anonymous namespace

REGISTER_DISPATCH(addcmul_stub, &addcmul_cpu_kernel)

} // namespace at::native
