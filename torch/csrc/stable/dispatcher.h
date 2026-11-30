#pragma once

#include <torch/csrc/stable/c/shim.h>
#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/version.h>

HIDDEN_NAMESPACE_BEGIN(torch, stable)

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_10_0 && \
    TORCH_FEATURE_VERSION < TORCH_VERSION_2_16_0
namespace detail {
// Match v2's signature to call its undeclared symbol on older targets.
[[maybe_unused]] static AOTITorchError call_dispatcher_v2_fallback(
    const char* op_name,
    const char* overload_name,
    StableIValue* stack,
    uint64_t extension_build_version,
    uint64_t /*extension_target_version*/) {
  return torch_call_dispatcher(
      op_name, overload_name, stack, extension_build_version);
}
} // namespace detail
#endif // TORCH_FEATURE_VERSION >= 2.10 && TORCH_FEATURE_VERSION < 2.16

/// Calls a PyTorch dispatcher overload with a stack of StableIValues.
///
/// The caller boxes arguments in schema order and provides space for the larger
/// of the number of arguments and returns. The call replaces the stack with
/// boxed returns: ret0 at index 0, ret1 at index 1, and so on. Owning arguments
/// transfer to libtorch, so do not unbox, reuse, or free input values. On
/// failure, partially consumed inputs may leak. The caller owns returned values
/// and must unbox them.
///
/// call_dispatcher dispatches to C dispatcher APIs according to availability:
/// - Targets >=2.16 call v2 directly
/// - Targets 2.10-2.15 will dynamically call v2 when the runtime >=2.16. If
///   the runtime is older or the v2 symbol cannot be resolved, they will call
///   torch_call_dispatcher (v1).
/// - Target 2.9 always uses aoti_torch_call_dispatcher.
/// We prefer calling V2 whenever possible as it tracks build and target
/// metadata needed for versioning; v1 receives only build; the AOTI entrypoint
/// doesn't support versioning.
///
/// Minimum compatible version: PyTorch 2.9.
/// Build time minimum version: PyTorch 2.16.
///
/// @param op_name Qualified operator name, e.g. "aten::add".
/// @param overload_name Overload name, e.g. "Tensor", or "" for the default.
/// @param stack Boxed arguments on input; boxed returns on success.
/// @return AOTITorchError; check it with STABLE_TORCH_ERROR_CODE_CHECK.
[[nodiscard]] inline AOTITorchError call_dispatcher(
    const char* op_name,
    const char* overload_name,
    StableIValue* stack) {
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
  return torch_call_dispatcher_v2(
      op_name, overload_name, stack, TORCH_ABI_VERSION, TORCH_FEATURE_VERSION);
#elif TORCH_FEATURE_VERSION >= TORCH_VERSION_2_10_0
  return TORCH_DYNAMIC_VERSION_CALL_2_16_0(
      torch_call_dispatcher_v2,
      torch::stable::detail::call_dispatcher_v2_fallback,
      op_name,
      overload_name,
      stack,
      TORCH_ABI_VERSION,
      TORCH_FEATURE_VERSION);
#else
  return aoti_torch_call_dispatcher(op_name, overload_name, stack);
#endif
}

HIDDEN_NAMESPACE_END(torch, stable)
