#pragma once

#include <torch/csrc/stable/c/shim.h>
#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/stableivalue_conversions.h>

#include <array>
#include <cstdint>
#include <type_traits>

namespace schema_adaptation_poc {

// All versions here are SIMULATED metadata; this fixture uses real 2.16
// headers and runtime.
constexpr uint64_t kPocV14 = 0x020e000000000000ULL;
constexpr uint64_t kPocV16 = 0x0210000000000000ULL;
constexpr uint64_t kPocV17 = 0x0211000000000000ULL;

struct RuntimeCapabilities {
  uint64_t version; // Test-only proxy for aoti_torch_abi_version().
  const char* op_name;
};

inline RuntimeCapabilities simulated_runtime(uint64_t version) {
  return {
      version,
      version >= kPocV17 ? "_test_schema_poc_v17::example"
                         : "_test_schema_poc_v14::example"};
}

enum class ApiRoute { None, Legacy, DirectV2 };

struct CallTrace {
  ApiRoute route = ApiRoute::None;
  size_t slots = 0;
  uint64_t build = 0;
  uint64_t target = 0; // Unknown for the legacy API.
};

// Models future build-selected headers, without overriding version macros.
// Target selects the minimum runtime and C API, not the public argument list.
template <uint64_t Build, uint64_t Target>
class Example {
 public:
  static_assert(Target != 0 && Target <= Build, "target must be <= build");

  Example(RuntimeCapabilities runtime, CallTrace& trace)
      : runtime_(runtime), trace_(trace) {}

  template <
      uint64_t B = Build,
      std::enable_if_t<B == Build && (B < kPocV17), int> = 0>
  torch::stable::Tensor example(const torch::stable::Tensor& x, int64_t n) {
    return invoke(x, n, false);
  }

  template <
      uint64_t B = Build,
      std::enable_if_t<B == Build && (B >= kPocV17), int> = 0>
  torch::stable::Tensor example(
      const torch::stable::Tensor& x,
      int64_t n,
      bool new_mode = false) {
    return invoke(x, n, new_mode);
  }

 private:
  torch::stable::Tensor invoke(
      const torch::stable::Tensor& x,
      int64_t n,
      bool new_mode) {
    // Production future headers would check aoti_torch_abi_version() here.
    // Injected versions and operator names allow one-process schema fixtures.
    STD_TORCH_CHECK(runtime_.version >= Target, "runtime is older than target");
    if constexpr (Build >= kPocV17) {
      if (runtime_.version >= kPocV17) {
        return invoke_schema<3>(x, n, new_mode);
      }
      STD_TORCH_CHECK(!new_mode, "old runtime does not support new_mode=True");
    }
    return invoke_schema<2>(x, n, false);
  }

  template <size_t Slots>
  torch::stable::Tensor invoke_schema(
      const torch::stable::Tensor& x,
      int64_t n,
      bool new_mode) {
    std::array<StableIValue, Slots> stack{};
    stack[0] = torch::stable::detail::from(x); // New owning handle.
    stack[1] = torch::stable::detail::from(n);
    if constexpr (Slots == 3) {
      stack[2] = torch::stable::detail::from(new_mode);
    }
    // Mirrors #205828's compile-time C API selection. The actual default
    // target is 16, so simulated Target 14 must explicitly use its v1 branch.
    // Pass simulated Build explicitly; real wrappers use TORCH_ABI_VERSION.
    AOTITorchError err;
    if constexpr (Target >= kPocV16) {
      trace_ = {ApiRoute::DirectV2, Slots, Build, Target};
      err = torch_call_dispatcher_v2(
          runtime_.op_name, "", stack.data(), Build, Target);
    } else {
      trace_ = {ApiRoute::Legacy, Slots, Build, 0};
      err = torch_call_dispatcher(runtime_.op_name, "", stack.data(), Build);
    }
    // Both C routes consume the boxed input handle. Only the return is unboxed.
    STABLE_TORCH_ERROR_CODE_CHECK(err);
    return torch::stable::detail::to<torch::stable::Tensor>(stack[0]);
  }

  RuntimeCapabilities runtime_;
  CallTrace& trace_;
};

} // namespace schema_adaptation_poc
