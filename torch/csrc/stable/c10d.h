#pragma once

#include <torch/csrc/stable/c/shim.h>
#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/csrc/stable/version.h>
#include <torch/headeronly/macros/Macros.h>

#include <string>
#include <vector>

HIDDEN_NAMESPACE_BEGIN(torch, stable, c10d)

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_17_0

/// Starts an in-place reduction on a registered process group and returns
/// the input. Call wait_tensor() before using the result.
///
/// Minimum compatible version: PyTorch 2.17.
/// Build time minimum version: PyTorch 2.17.
inline Tensor& all_reduce_(
    Tensor& input,
    const std::string& reduce_op,
    const std::string& group_name) {
  STABLE_TORCH_ERROR_CODE_CHECK(torch_c10d_all_reduce_(
      input.get(), reduce_op.c_str(), group_name.c_str()));
  return input;
}

/// Starts one coalesced in-place reduction and returns aliases of the inputs.
/// Call wait_tensor() on each result.
///
/// Minimum compatible version: PyTorch 2.17.
/// Build time minimum version: PyTorch 2.17.
inline std::vector<Tensor> all_reduce_coalesced_(
    std::vector<Tensor> inputs,
    const std::string& reduce_op,
    const std::string& group_name) {
  std::vector<AtenTensorHandle> handles;
  handles.reserve(inputs.size());
  for (const auto& input : inputs) {
    handles.push_back(input.get());
  }
  STABLE_TORCH_ERROR_CODE_CHECK(torch_c10d_all_reduce_coalesced_(
      handles.data(), handles.size(), reduce_op.c_str(), group_name.c_str()));
  return inputs;
}

/// Waits for pending collectives on the input's storage and returns an alias.
///
/// Minimum compatible version: PyTorch 2.17.
/// Build time minimum version: PyTorch 2.17.
inline Tensor wait_tensor(const Tensor& input) {
  STABLE_TORCH_ERROR_CODE_CHECK(torch_c10d_wait_tensor(input.get()));
  return input;
}

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_17_0

HIDDEN_NAMESPACE_END(torch, stable, c10d)
