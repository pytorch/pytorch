#pragma once

#include <torch/csrc/stable/c/shim.h>
#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/version.h>

HIDDEN_NAMESPACE_BEGIN(torch, stable)

/// Calls a PyTorch dispatcher overload with a stack of StableIValues.
///
/// The caller boxes arguments in schema order and provides space for the larger
/// of the number of arguments and returns. The call replaces the stack with
/// boxed returns: ret0 at index 0, ret1 at index 1, and so on. Owning arguments
/// transfer to libtorch, so do not unbox, reuse, or free input values. On
/// failure, partially consumed inputs may leak. The caller owns returned values
/// and must unbox them.
///
/// TORCH_TARGET_VERSION (or the build version when no target is defined)
/// selects the C dispatcher API: targets >=2.16 call torch_call_dispatcher_v2;
/// targets 2.10-2.15 call torch_call_dispatcher (v1); target 2.9 calls
/// aoti_torch_call_dispatcher. V2 receives build and effective target metadata;
/// v1 receives only build; the AOTI entrypoint receives neither.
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
  return torch_call_dispatcher(
      op_name, overload_name, stack, TORCH_ABI_VERSION);
#else
  return aoti_torch_call_dispatcher(op_name, overload_name, stack);
#endif
}

HIDDEN_NAMESPACE_END(torch, stable)
