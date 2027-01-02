#pragma once

#include <ATen/Context.h>
#include <ATen/Parallel.h>
#include <ATen/PythonTorchFunctionTLS.h>
#include <ATen/autocast_mode.h>
#include <c10/core/DefaultDtype.h>
#include <c10/core/GradMode.h>
#include <c10/util/irange.h>
#include <torch/csrc/python_headers.h>
#include <torch/csrc/utils/disable_torch_function.h>

#include <array>
#include <cstdint>
#include <sstream>
#include <string>
#include <utility>

namespace torch::dynamo {

struct AutocastState {
  static constexpr auto& DEVICES = at::autocast::_AUTOCAST_SUPPORTED_DEVICES;
  std::array<bool, DEVICES.size()> enabled{};
  std::array<at::ScalarType, DEVICES.size()> dtype{};
  bool cache_enabled;
  // Excluded autocast dispatch keys, equivalent to `enabled` but checkable in
  // one mask compare.
  c10::DispatchKeySet disabled_keys;

  AutocastState() : cache_enabled(at::autocast::is_autocast_cache_enabled()) {
    for (const auto i : c10::irange(DEVICES.size())) {
      enabled[i] = at::autocast::is_autocast_enabled(DEVICES[i]);
      dtype[i] = at::autocast::get_autocast_dtype(DEVICES[i]);
    }
    disabled_keys = c10::impl::tls_local_dispatch_key_set().excluded_ &
        c10::autocast_dispatch_keyset;
  }

  // Compares all enabled flags at once via the TLS excluded set, and only
  // fetches dtypes for enabled devices.
  bool matches_current() const {
    const auto& excluded{c10::impl::tls_local_dispatch_key_set().excluded_};
    if ((excluded & c10::autocast_dispatch_keyset) != disabled_keys) {
      return false;
    }

    for (const auto i : c10::irange(DEVICES.size())) {
      if (enabled[i] &&
          dtype[i] != at::autocast::get_autocast_dtype(DEVICES[i])) {
        return false;
      }
    }

    return cache_enabled == at::autocast::is_autocast_cache_enabled();
  }

  std::string reason(const AutocastState& o) const {
    std::ostringstream os;
    for (const auto i : c10::irange(DEVICES.size())) {
      if (enabled[i] == false && o.enabled[i] == false) {
        continue;
      }
      if (enabled[i] != o.enabled[i]) {
        os << "autocast(" << DEVICES[i] << ")_enabled ";
      }
      if (enabled[i] && o.enabled[i] && dtype[i] != o.dtype[i]) {
        os << "autocast(" << DEVICES[i] << ")_dtype ";
      }
    }
    if (cache_enabled != o.cache_enabled) {
      os << "autocast_cache_enabled ";
    }
    return std::move(os).str();
  }

  template <typename T>
  friend void to_json(T& json_j, const AutocastState& json_t) {
    json_j["enabled"] = json_t.enabled;
    json_j["dtype"] = json_t.dtype;
    json_j["cached_enabled"] = json_t.cache_enabled;
  }

  template <typename T>
  friend void from_json(const T& json_j, AutocastState& json_t) {
    json_t.enabled = json_j.at("enabled");
    json_t.dtype = json_j.at("dtype");
    json_t.cache_enabled = json_j.at("cached_enabled");

    // Rebuild disabled_keys from enabled
    json_t.disabled_keys = c10::DispatchKeySet();
    for (const auto i : c10::irange(DEVICES.size())) {
      if (!json_t.enabled[i]) {
        json_t.disabled_keys = json_t.disabled_keys.add(
            at::autocast::get_autocast_dispatch_key_from_device_type(
                DEVICES[i]));
      }
    }
  }
};

// TODO (janimesh) - Remove the PyObject_HEAD part when C++ guard manager is
// merged.
// NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
struct GlobalStateGuard {
  PyObject_HEAD

  void init() {
    auto& ctx = at::globalContext();
    _grad_mode = at::GradMode::is_enabled();
    _autocast_state = AutocastState();
    // The below two flags disambiguate
    // if torch function disabled state is
    // 1) enabled, 2) all disabled, 3) subclasses disabled
    // we guard on the stack separately
    _torch_function = torch::torch_function_enabled();
    _torch_function_all_disabled = at::impl::torch_function_all_disabled();
    _deterministic_algorithms = ctx.deterministicAlgorithms();
    _deterministic_algorithms_warn_only = ctx.deterministicAlgorithmsWarnOnly();
    // Under an override, the global setter does not change the resolved
    // setting, so a traced setter-then-getter is only valid for the same
    // override state.
    _deterministic_algorithms_override_set =
        at::getDeterministicAlgorithmsOverride().has_value();
    _cuda_matmul_precision =
        ctx.float32Precision(at::Float32Backend::CUDA, at::Float32Op::MATMUL);
    _uses_legacy_allow_tf32 = false;
    _allow_fp16_reduce = ctx.allowFP16ReductionCuBLAS();
    _allow_bf16_reduce = ctx.allowBF16ReductionCuBLAS();
    _allow_fp16_accumulation_onednn = ctx.allowFP16AccumulationOneDNN();
    _num_threads = at::get_num_threads();
    _default_dtype = at::get_default_dtype();
  }

  bool cudaMatmulPrecisionMatches(const at::Context& ctx) const {
    const auto precision =
        ctx.float32Precision(at::Float32Backend::CUDA, at::Float32Op::MATMUL);
    return _uses_legacy_allow_tf32
        ? precision != at::Float32Precision::BF16X9 &&
            (_cuda_matmul_precision == at::Float32Precision::TF32) ==
                (precision == at::Float32Precision::TF32)
        : _cuda_matmul_precision == precision;
  }

  bool check() const {
    auto& ctx = at::globalContext();
    return (_grad_mode == at::GradMode::is_enabled() &&
            _autocast_state.matches_current() &&
            _torch_function == torch::torch_function_enabled() &&
            _torch_function_all_disabled ==
                at::impl::torch_function_all_disabled() &&
            _deterministic_algorithms == ctx.deterministicAlgorithms() &&
            _deterministic_algorithms_warn_only ==
                ctx.deterministicAlgorithmsWarnOnly() &&
            _deterministic_algorithms_override_set ==
                at::getDeterministicAlgorithmsOverride().has_value() &&
            cudaMatmulPrecisionMatches(ctx) &&
            _allow_fp16_reduce == ctx.allowFP16ReductionCuBLAS() &&
            _allow_bf16_reduce == ctx.allowBF16ReductionCuBLAS() &&
            _allow_fp16_accumulation_onednn ==
                ctx.allowFP16AccumulationOneDNN() &&
            _num_threads == at::get_num_threads()) &&
        _default_dtype == at::get_default_dtype();
  }

  std::string reason() const {
    std::ostringstream os;
    auto& ctx = at::globalContext();
    if (_grad_mode != at::GradMode::is_enabled())
      os << "grad_mode ";
    if (!_autocast_state.matches_current())
      os << _autocast_state.reason(AutocastState{});
    if (_torch_function != torch::torch_function_enabled())
      os << "torch_function ";
    if (_deterministic_algorithms != ctx.deterministicAlgorithms())
      os << "deterministic_algorithms ";
    if (_deterministic_algorithms_warn_only !=
        ctx.deterministicAlgorithmsWarnOnly())
      os << "deterministic_algorithms_warn_only ";
    if (_deterministic_algorithms_override_set !=
        at::getDeterministicAlgorithmsOverride().has_value())
      os << "deterministic_algorithms_override ";
    if (!cudaMatmulPrecisionMatches(ctx))
      os << "cuda_matmul_precision ";
    if (_allow_fp16_reduce != ctx.allowFP16ReductionCuBLAS())
      os << "allow_fp16_reduce ";
    if (_allow_bf16_reduce != ctx.allowBF16ReductionCuBLAS())
      os << "allow_bf16_reduce ";
    if (_allow_fp16_accumulation_onednn != ctx.allowFP16AccumulationOneDNN())
      os << "allow_fp16_accumulation_onednn ";
    if (_num_threads != at::get_num_threads())
      os << "num_threads ";
    if (_default_dtype != at::get_default_dtype())
      os << "default_dtype ";
    return std::move(os).str();
  }

  template <typename T>
  friend void to_json(T& json_j, const GlobalStateGuard& json_t) {
    json_j["grad_mode"] = json_t._grad_mode;
    json_j["autocast_state"] = json_t._autocast_state;
    json_j["torch_function"] = json_t._torch_function;
    json_j["torch_function_all_disabled"] = json_t._torch_function_all_disabled;
    json_j["deterministic_algorithms"] = json_t._deterministic_algorithms;
    json_j["deterministic_algorithms_warn_only"] =
        json_t._deterministic_algorithms_warn_only;
    json_j["deterministic_algorithms_override_set"] =
        json_t._deterministic_algorithms_override_set;
    if (json_t._uses_legacy_allow_tf32) {
      json_j["allow_tf32"] =
          json_t._cuda_matmul_precision == at::Float32Precision::TF32;
    } else {
      // Older readers cannot represent BF16X9, so make them reject that
      // payload instead of treating it as allow_tf32=false.
      if (json_t._cuda_matmul_precision != at::Float32Precision::BF16X9) {
        json_j["allow_tf32"] =
            json_t._cuda_matmul_precision == at::Float32Precision::TF32;
      }
      json_j["cuda_matmul_precision"] =
          static_cast<int64_t>(json_t._cuda_matmul_precision);
    }
    json_j["allow_fp16_reduce"] =
        static_cast<int64_t>(json_t._allow_fp16_reduce);
    json_j["allow_bf16_reduce"] =
        static_cast<int64_t>(json_t._allow_bf16_reduce);
    json_j["allow_fp16_accumulation_onednn"] =
        json_t._allow_fp16_accumulation_onednn;
    json_j["num_threads"] = json_t._num_threads;
    json_j["default_dtype"] = json_t._default_dtype.toScalarType();
  }

  template <typename T>
  friend void from_json(const T& json_j, GlobalStateGuard& json_t) {
    json_t._grad_mode = json_j.at("grad_mode");
    json_t._autocast_state = json_j.at("autocast_state");
    json_t._torch_function = json_j.at("torch_function");
    json_t._torch_function_all_disabled =
        json_j.at("torch_function_all_disabled");
    json_t._deterministic_algorithms = json_j.at("deterministic_algorithms");
    json_t._deterministic_algorithms_warn_only =
        json_j.at("deterministic_algorithms_warn_only");
    json_t._deterministic_algorithms_override_set =
        json_j.contains("deterministic_algorithms_override_set") &&
        json_j.at("deterministic_algorithms_override_set").template get<bool>();
    if (json_j.contains("cuda_matmul_precision")) {
      json_t._cuda_matmul_precision = static_cast<at::Float32Precision>(
          static_cast<int64_t>(json_j.at("cuda_matmul_precision")));
      json_t._uses_legacy_allow_tf32 = false;
    } else {
      const bool allow_tf32 = json_j.at("allow_tf32");
      json_t._cuda_matmul_precision =
          allow_tf32 ? at::Float32Precision::TF32 : at::Float32Precision::IEEE;
      json_t._uses_legacy_allow_tf32 = true;
    }
    json_t._allow_fp16_reduce = static_cast<at::CuBLASReductionOption>(
        static_cast<int64_t>(json_j.at("allow_fp16_reduce")));
    json_t._allow_bf16_reduce = static_cast<at::CuBLASReductionOption>(
        static_cast<int64_t>(json_j.at("allow_bf16_reduce")));
    // Guards serialized before this field existed were taken with it off.
    json_t._allow_fp16_accumulation_onednn =
        json_j.value("allow_fp16_accumulation_onednn", false);
    json_t._num_threads = json_j.at("num_threads");
    json_t._default_dtype =
        caffe2::TypeMeta::fromScalarType(json_j.at("default_dtype"));
  }

  bool _grad_mode;
  AutocastState _autocast_state;
  bool _torch_function;
  bool _torch_function_all_disabled;
  bool _deterministic_algorithms;
  bool _deterministic_algorithms_warn_only;
  bool _deterministic_algorithms_override_set;
  at::Float32Precision _cuda_matmul_precision;
  bool _uses_legacy_allow_tf32;
  at::CuBLASReductionOption _allow_fp16_reduce;
  at::CuBLASReductionOption _allow_bf16_reduce;
  bool _allow_fp16_accumulation_onednn;
  int _num_threads;
  caffe2::TypeMeta _default_dtype;
  // TODO(jansel): we should guard on more state as inductor starts using it
};

extern PyTypeObject GlobalStateGuardType;

// Adds the GlobalStateGuard type to `module`. Returns false with a Python error
// set on failure.
bool add_global_state_guard_type(PyObject* module);

} // namespace torch::dynamo
