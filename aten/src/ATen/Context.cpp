#include <ATen/Config.h>

#include <ATen/Context.h>
#include <ATen/detail/CUDAHooksInterface.h>
#include <ATen/detail/HIPHooksInterface.h>
#include <ATen/detail/HPUHooksInterface.h>
#include <ATen/detail/MPSHooksInterface.h>
#include <ATen/detail/MTIAHooksInterface.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <ATen/detail/XLAHooksInterface.h>
#include <ATen/detail/XPUHooksInterface.h>

#include <c10/core/CPUAllocator.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <string>
#include <string_view>

#if defined(USE_ROCM) && defined(__has_include) && \
    __has_include(<ATen/ROCmCKSDPAConfig.h>)
#include <ATen/ROCmCKSDPAConfig.h>
#endif
#ifndef AT_ROCM_CK_SDPA_ARCHS
// Non-CMake ROCm builds (e.g. Buck) do not generate the header but still
// build CK SDPA, so fall back to the archs it supported before the header
// existed. An empty list here would make ckSDPASupported() return false and
// silently reroute a CK preference to AOTriton, which internal builds stub
// out with a runtime error.
#define AT_ROCM_CK_SDPA_ARCHS "gfx942,gfx950"
#endif

#if defined(USE_ROCM) && defined(__has_include) && \
    __has_include(<ATen/ROCmCKGEMMConfig.h>)
#include <ATen/ROCmCKGEMMConfig.h>
#endif
#ifndef TORCH_CK_GEMM_ARCH_LIST
// Non-CMake ROCm builds (e.g. Buck) do not generate the header; fall back to
// the default CK GEMM allowlist.
#define TORCH_CK_GEMM_ARCH_LIST "gfx90a,gfx942,gfx950"
#endif

#include <ATen/cpu/FlushDenormal.h>

#ifdef USE_FBGEMM
C10_DIAGNOSTIC_PUSH_AND_IGNORED_IF_DEFINED("-Wextra-semi")
#include <fbgemm/Fbgemm.h>
C10_DIAGNOSTIC_POP()
#endif // USE_FBGEMM
#if defined(__aarch64__) && !defined(C10_MOBILE)
#include <cpuinfo.h>
#endif
namespace at {

namespace {

std::atomic<bool> xnnpack_backend_available{false};

} // namespace

namespace native::xnnpack::internal {

// NOLINTNEXTLINE(misc-use-internal-linkage)
TORCH_API void register_backend() {
  xnnpack_backend_available.store(true, std::memory_order_relaxed);
}

} // namespace native::xnnpack::internal

/*
  These const variables defined the fp32 precisions for different backend
  We have "generic", "cuda", "mkldnn" backend now and we can choose fp32
  precision from "ieee", "tf32", "bf16", "bfx9", and "none". The "ieee"
  precision means IEEE standard floating point format. "tf32", "bf16", and
  "bfx9" allow reduced-precision arithmetic internally for fp32 computations.
  "none" means it is override-able by its parent node.

  generic->mkldnn->matmul
                ->conv
                ->rnn
         ->cuda ->matmul
                ->conv
                ->rnn
*/

Float32Backend str2backend(const std::string& name) {
  if (name == "generic")
    return Float32Backend::GENERIC;
  else if (name == "cuda")
    return Float32Backend::CUDA;
  else if (name == "mkldnn")
    return Float32Backend::MKLDNN;
  TORCH_CHECK(false, "Unknown backend: ", name);
}

Float32Op str2op(const std::string& name) {
  if (name == "all")
    return Float32Op::ALL;
  else if (name == "conv")
    return Float32Op::CONV;
  else if (name == "rnn")
    return Float32Op::RNN;
  else if (name == "matmul")
    return Float32Op::MATMUL;
  TORCH_CHECK(false, "Unknown op: ", name);
}

Float32Precision str2precision(const std::string& name) {
  if (name == "none")
    return Float32Precision::NONE;
  else if (name == "ieee")
    return Float32Precision::IEEE;
  else if (name == "tf32")
    return Float32Precision::TF32;
  else if (name == "bf16")
    return Float32Precision::BF16;
  else if (name == "bfx9")
    return Float32Precision::BF16X9;
  TORCH_CHECK(false, "Unknown precision: ", name);
}

std::string precision2str(Float32Precision prec) {
  switch (prec) {
    case Float32Precision::NONE:
      return "none";
    case Float32Precision::IEEE:
      return "ieee";
    case Float32Precision::TF32:
      return "tf32";
    case Float32Precision::BF16:
      return "bf16";
    case Float32Precision::DEFAULT:
      // DEFAULT is an internal sentinel and should be resolved before reaching here
      TORCH_CHECK(false, "DEFAULT precision should not be visible externally");
    case Float32Precision::BF16X9:
      return "bfx9";
  }
  TORCH_CHECK(false, "Invalid enum Float32Precision(", static_cast<int>(prec), ")");
}

CuDNNDepthwiseKernel str2cudnn_depthwise(const std::string& name) {
  if (name == "auto")
    return CuDNNDepthwiseKernel::AUTO;
  else if (name == "cudnn")
    return CuDNNDepthwiseKernel::CUDNN;
  else if (name == "native")
    return CuDNNDepthwiseKernel::NATIVE;
  TORCH_CHECK(false, "Unknown cuDNN depthwise kernel mode: ", name,
              ". Expected one of: auto, cudnn, native");
}

std::string cudnn_depthwise2str(CuDNNDepthwiseKernel k) {
  switch (k) {
    case CuDNNDepthwiseKernel::AUTO:
      return "auto";
    case CuDNNDepthwiseKernel::CUDNN:
      return "cudnn";
    case CuDNNDepthwiseKernel::NATIVE:
      return "native";
  }
  TORCH_CHECK(false, "Invalid enum CuDNNDepthwiseKernel(", static_cast<int>(k), ")");
}

#ifdef USE_ROCM
static constexpr const auto rocm_allow_group_gemm_ck = "ROCM_ALLOW_GROUP_GEMM_CK";
static constexpr const auto rocm_allow_group_gemm_ck_tile = "ROCM_ALLOW_GROUP_GEMM_CK_TILE";
#endif

Context::Context() = default;

const AcceleratorHooksInterface& Context::getAcceleratorHooksInterface(
    std::optional<c10::DeviceType> opt_device_type) {
  if (!opt_device_type.has_value()) {
    opt_device_type = at::getAccelerator(true);
  }
  if (opt_device_type == at::kCUDA) {
    return at::detail::getCUDAHooks();
  } else if (opt_device_type == at::kXPU) {
    return at::detail::getXPUHooks();
  } else if (opt_device_type == at::kMPS) {
    return at::detail::getMPSHooks();
  } else if (opt_device_type == at::kPrivateUse1) {
    return at::detail::getPrivateUse1Hooks();
  } else if (opt_device_type == at::kMTIA) {
    return at::detail::getMTIAHooks();
  } else if (opt_device_type == at::kHIP) {
    return at::detail::getHIPHooks();
  } else if (opt_device_type == at::kHPU) {
    return at::detail::getHPUHooks();
  } else if (opt_device_type == at::kXLA) {
    return at::detail::getXLAHooks();
  } else {
    TORCH_CHECK(
        false,
        opt_device_type.has_value()
            ? c10::DeviceTypeName(opt_device_type.value())
            : "None",
        " device type not an accelerator.");
  }
}

bool Context::hasMAGMA() {
  return detail::getCUDAHooks().hasMAGMA();
}

bool Context::hasCUDA() {
  return detail::getCUDAHooks().hasCUDA();
}

bool Context::hasMTIA() {
  return detail::getMTIAHooks().hasMTIA();
}

bool Context::hasCUDART() {
  return detail::getCUDAHooks().hasCUDART();
}

long Context::versionCUDART() {
  return detail::getCUDAHooks().versionCUDART();
}

bool Context::hasCuDNN() {
  return detail::getCUDAHooks().hasCuDNN();
}

long Context::versionCuDNN() {
  return detail::getCUDAHooks().versionCuDNN();
}

long Context::versionRuntimeCuDNN() {
  return detail::getCUDAHooks().versionRuntimeCuDNN();
}

long Context::versionCuDNNFrontend() {
  return detail::getCUDAHooks().versionCuDNNFrontend();
}

bool Context::hasCuSOLVER() {
  return detail::getCUDAHooks().hasCuSOLVER();
}

bool Context::hasCuBLASLt() {
  return detail::getCUDAHooks().hasCuBLASLt();
}

bool Context::hasROCM() {
  return detail::getCUDAHooks().hasROCM();
}

bool Context::hasCKSDPA() {
  return detail::getCUDAHooks().hasCKSDPA();
}

bool Context::hasCKGEMM() {
  return detail::getCUDAHooks().hasCKGEMM();
}

bool Context::hasHIP() {
  return detail::getHIPHooks().hasHIP();
}

bool Context::hasMPS() {
  return detail::getMPSHooks().hasMPS();
}

bool Context::hasXLA() {
  return detail::getXLAHooks().hasXLA();
}

bool Context::hasXPU() {
  return detail::getXPUHooks().hasXPU();
}

bool Context::hasHPU() {
  return detail::getHPUHooks().hasHPU();
}

const at::cuda::NVRTC& Context::getNVRTC() {
  return detail::getCUDAHooks().nvrtc();
}

const at::xpu::LevelZero& Context::getLevelZero() {
  return detail::getXPUHooks().level_zero();
}

size_t getNumGPUs() {
  // WARNING: DO NOT ADD LOGIC TO HANDLE OTHER DEVICE TYPES TO THIS
  // FUNCTION.  If you are interested in interrogating the number of
  // devices for a specific device type, add that function to the
  // relevant library (e.g., similar to at::cuda::device_count())
  if (hasCUDA() && hasHIP()) {
    TORCH_CHECK(
        false,
        "Enabling both CUDA and HIP in ATen is not supported, as HIP masquerades "
        "to be CUDA (e.g., when you say CUDA, on a HIP build of ATen, this actually "
        "means HIP.  Rebuild PyTorch with one or the other disabled.");
  } else if (hasCUDA()) {
    return detail::getCUDAHooks().deviceCount();
  } else if (hasHIP()) {
    return detail::getHIPHooks().getNumGPUs();
  } else {
    return 0;
  }
}

// TODO: This could be bad juju if someone calls globalContext() in the
// destructor of an object with static lifetime.
Context& globalContext() {
  static Context globalContext_;
  return globalContext_;
}

// NB: This method is *purely* whether or not a user requested
// that CuDNN was enabled, it doesn't actually say anything about
// whether or not CuDNN is actually usable.
bool Context::userEnabledCuDNN() const {
  return enabled_cudnn;
}

void Context::setUserEnabledCuDNN(bool e) {
  enabled_cudnn = e;
}

bool Context::userEnabledMkldnn() const {
  return enabled_mkldnn;
}

void Context::setUserEnabledMkldnn(bool e) {
  enabled_mkldnn = e;
}

bool Context::deterministicCuDNN() const {
  return deterministic_cudnn;
}

void Context::setDeterministicCuDNN(bool b) {
  deterministic_cudnn = b;
}

bool Context::deterministicMkldnn() const {
  return deterministic_mkldnn;
}

void Context::setDeterministicMkldnn(bool b) {
  deterministic_mkldnn = b;
}

namespace {
thread_local std::optional<DeterministicAlgorithmsSetting>
    deterministic_algorithms_override;
} // namespace

std::optional<DeterministicAlgorithmsSetting>
getDeterministicAlgorithmsOverride() {
  return deterministic_algorithms_override;
}

void setDeterministicAlgorithmsOverride(
    std::optional<DeterministicAlgorithmsSetting> setting) {
  deterministic_algorithms_override = setting;
}

bool Context::deterministicAlgorithms() const {
  if (deterministic_algorithms_override) {
    return deterministic_algorithms_override->enabled;
  }
  return _deterministic_algorithms;
}

bool Context::deterministicAlgorithmsWarnOnly() const {
  if (deterministic_algorithms_override) {
    return deterministic_algorithms_override->warn_only;
  }
  return _deterministic_algorithms_warn_only;
}

bool Context::deterministicAlgorithmsDefault() const {
  return _deterministic_algorithms;
}

bool Context::deterministicAlgorithmsWarnOnlyDefault() const {
  return _deterministic_algorithms_warn_only;
}

void Context::setDeterministicAlgorithms(bool b, bool warn_only = false) {
  _deterministic_algorithms = b;
  _deterministic_algorithms_warn_only = warn_only;
}

bool Context::deterministicFillUninitializedMemory() const {
  return _deterministic_fill_uninitialized_memory;
}

void Context::setDeterministicFillUninitializedMemory(bool b) {
  _deterministic_fill_uninitialized_memory = b;
}

void Context::alertNotDeterministic(std::string_view const& caller) {
  if (globalContext().deterministicAlgorithms()) {
    if (globalContext().deterministicAlgorithmsWarnOnly()) {
      TORCH_WARN(
        caller, " does not have a deterministic implementation, but you set "
        "'torch.use_deterministic_algorithms(True, warn_only=True)'. "
        "You can file an issue at https://github.com/pytorch/pytorch/issues "
        "to help us prioritize adding deterministic support for this operation.");
    } else {
      TORCH_CHECK(false,
        caller, " does not have a deterministic implementation, but you set "
        "'torch.use_deterministic_algorithms(True)'. You can turn off "
        "determinism just for this operation, or you can use the "
        "'warn_only=True' option, if that's acceptable for your application. "
        "You can also file an issue at https://github.com/pytorch/pytorch/issues "
        "to help us prioritize adding deterministic support for this operation.");
    }
  }
}

bool Context::userEnabledNNPACK() const {
  return enabled_nnpack;
}

void Context::setUserEnabledNNPACK(bool e) {
  enabled_nnpack = e;
}

CuDNNDepthwiseKernel Context::cudnnDepthwiseKernel() const {
  return depthwise_kernel_cudnn;
}

void Context::setCuDNNDepthwiseKernel(CuDNNDepthwiseKernel k) {
  depthwise_kernel_cudnn = k;
}

bool Context::allowTF32CuDNN(std::optional<Float32Op> op) const {
  if (!op.has_value()) {
    bool allow_tf32_rnn = float32Precision(Float32Backend::CUDA, Float32Op::RNN) == Float32Precision::TF32;
    bool allow_tf32_conv = float32Precision(Float32Backend::CUDA, Float32Op::CONV) == Float32Precision::TF32;
    TORCH_CHECK(
        allow_tf32_rnn == allow_tf32_conv && allow_tf32_rnn == allow_tf32_cudnn,
        "PyTorch is checking whether allow_tf32 is enabled for cuDNN without a specific operator name,",
        "but the current flag(s) indicate that cuDNN conv and cuDNN RNN have different TF32 flags.",
        "This combination indicates that you have used a mix of the legacy and new APIs to set the TF32 flags. ",
        "We suggest only using the new API to set the TF32 flag(s). See also: ",
        "https://pytorch.org/docs/main/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices");
  } else {
    return float32Precision(Float32Backend::CUDA, op.value()) == Float32Precision::TF32;
  }
  return allow_tf32_cudnn;
}

void Context::setAllowTF32CuDNN(bool b) {
  setFloat32Precision(Float32Backend::CUDA, Float32Op::RNN, b ? Float32Precision::TF32 : Float32Precision::NONE);
  setFloat32Precision(Float32Backend::CUDA, Float32Op::CONV, b ? Float32Precision::TF32 : Float32Precision::NONE);
  allow_tf32_cudnn = b;
}

namespace {
std::array<at::SDPBackend, at::num_sdp_backends> buildSDPPriorityOrder(
    const std::vector<int64_t>& order,
    const std::array<at::SDPBackend, at::num_sdp_backends>& base) {
  TORCH_CHECK(
      order.size() <= base.size(),
      "Invalid SDP priority order (expected at most ",
      base.size(),
      " backends, got ",
      order.size(),
      ").");
  auto result = base;
  auto next = result.begin();
  std::array<bool, at::num_sdp_backends> seen{};
  for (const auto id : order) {
    TORCH_CHECK(
        id >= 0 && id < at::num_sdp_backends,
        "SDP backend ID ",
        id,
        " is out of range [0, ",
        at::num_sdp_backends,
        ").");
    TORCH_CHECK(
        !seen[id], "SDP priority order has a duplicate backend ID ", id, ".");
    seen[id] = true;
    *next++ = static_cast<at::SDPBackend>(id);
  }
  for (const auto backend : base) {
    if (!seen[static_cast<int>(backend)]) {
      *next++ = backend;
    }
  }
  return result;
}
} // namespace

void Context::setSDPPriorityOrder(const std::vector<int64_t>& order) {
  user_sdp_priority_order = buildSDPPriorityOrder(order, sDPPriorityOrder());
}

void Context::setDefaultSDPPriorityOrder(const std::vector<int64_t>& order) {
  default_sdp_priority_order =
      buildSDPPriorityOrder(order, default_sdp_priority_order);
}

void Context::resetSDPPriorityOrder() {
  user_sdp_priority_order = std::nullopt;
}

bool Context::hasUserSetSDPPriorityOrder() const {
  return user_sdp_priority_order.has_value();
}

std::array<at::SDPBackend, at::num_sdp_backends> Context::sDPPriorityOrder() {
  return user_sdp_priority_order.value_or(default_sdp_priority_order);
}

bool Context::allowTF32OneDNN() const {
  return allow_tf32_onednn;
}

  // NOLINTNEXTLINE(clang-diagnostic-unused-parameter)
  void Context::setAllowTF32OneDNN(bool b){
  #ifdef USE_XPU
  allow_tf32_onednn = b;
  #else
  TORCH_WARN("TF32 acceleration on top of oneDNN is available for Intel GPUs. The current Torch version does not have Intel GPU Support.");
  #endif
}

#ifdef USE_ROCM
bool Context::rocmAllowGroupGemmCk() const {
    const auto allow_group_gemm_ck = c10::utils::check_env(rocm_allow_group_gemm_ck) == true;
    return allow_group_gemm_ck;
}
std::optional<bool> Context::rocmAllowGroupGemmCkTile() const {
    return c10::utils::check_env(rocm_allow_group_gemm_ck_tile);
}
#endif

bool Context::userEnabledFlashSDP() const {
  return enabled_flashSDP;
}

void Context::setSDPUseFlash(bool e) {
  enabled_flashSDP = e;
}

bool Context::userEnabledFA3SDP() const {
  return enabled_fa3SDP;
}

void Context::setSDPUseFA3(bool e) {
  enabled_fa3SDP = e;
}

bool Context::userEnabledFA4SDP() const {
  return enabled_fa4SDP;
}

void Context::setSDPUseFA4(bool e) {
  enabled_fa4SDP = e;
}

bool Context::userEnabledMemEfficientSDP() const {
  return enabled_mem_efficientSDP;
}

void Context::setSDPUseMemEfficient(bool e) {
  enabled_mem_efficientSDP = e;
}

bool Context::userEnabledMathSDP() const {
  return enabled_mathSDP;
}

void Context::setSDPUseMath(bool e) {
  enabled_mathSDP = e;
}

bool Context::allowFP16BF16ReductionMathSDP() const {
  return allow_fp16_bf16_reduction_mathSDP;
}

void Context::setAllowFP16BF16ReductionMathSDP(bool e) {
  allow_fp16_bf16_reduction_mathSDP = e;
}

bool Context::userEnabledCuDNNSDP() const {
  return enabled_cudnnSDP;
}

void Context::setSDPUseCuDNN(bool e) {
  enabled_cudnnSDP = e;
}

void Context::setSDPUseOverrideable(bool e) {
  enabled_overrideable = e;
}

bool Context::userEnabledOverrideableSDP() const {
  return enabled_overrideable;
}

bool Context::benchmarkCuDNN() const {
  return benchmark_cudnn;
}

void Context::setBenchmarkCuDNN(bool b) {
  benchmark_cudnn = b;
}

int Context::benchmarkLimitCuDNN() const {
  return benchmark_limit_cudnn;
}

void Context::setBenchmarkLimitCuDNN(int b) {
  benchmark_limit_cudnn = b;
}

bool Context::immediateMiopen() const {
  return immediate_miopen;
}

void Context::setImmediateMiopen(bool b) {
  immediate_miopen = b;
}

bool Context::allowTF32CuBLAS() const {
  bool legacy_allow_tf32 = float32_matmul_precision != at::Float32MatmulPrecision::HIGHEST;
  bool allow_tf32_new = float32Precision(Float32Backend::CUDA, Float32Op::MATMUL) == Float32Precision::TF32;
  TORCH_CHECK(
      legacy_allow_tf32 == allow_tf32_new,
      "PyTorch is checking whether allow_tf32_new is enabled for cuBlas matmul,",
      "Current status indicate that you have used mix of the legacy and new APIs to set the TF32 status for cublas matmul. ",
      "We suggest only using the new API to set the TF32 flag. See also: ",
      "https://pytorch.org/docs/main/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices");
  return allow_tf32_new;
}

void Context::setAllowTF32CuBLAS(bool b) {
  float32_matmul_precision = b ? at::Float32MatmulPrecision::HIGH : at::Float32MatmulPrecision::HIGHEST;
  setFloat32Precision(Float32Backend::CUDA, Float32Op::MATMUL, b ? Float32Precision::TF32 : Float32Precision::IEEE);
}

bool Context::preferCublasltGroupedGemm() const {
  return prefer_cublaslt_grouped_gemm;
}

void Context::setPreferCublasltGroupedGemm(bool b) {
  prefer_cublaslt_grouped_gemm = b;
}

Float32MatmulPrecision Context::float32MatmulPrecision() const {
  bool invalid = float32Precision(Float32Backend::CUDA, Float32Op::MATMUL) == Float32Precision::TF32 &&
      float32_matmul_precision == at::Float32MatmulPrecision::HIGHEST;
  invalid = invalid ||
      (float32Precision(Float32Backend::MKLDNN, Float32Op::MATMUL) == Float32Precision::BF16 &&
       float32_matmul_precision != at::Float32MatmulPrecision::MEDIUM);
  invalid = invalid ||
      (float32Precision(Float32Backend::MKLDNN, Float32Op::MATMUL) == Float32Precision::TF32 &&
       float32_matmul_precision != at::Float32MatmulPrecision::HIGH);
  invalid = invalid ||
      (float32Precision(Float32Backend::CUDA, Float32Op::MATMUL) == Float32Precision::BF16X9 &&
       float32_matmul_precision != at::Float32MatmulPrecision::HIGHEST);
  TORCH_CHECK(
      !invalid,
      "PyTorch is checking the matmul precision without a specific backend name,",
      "Current status indicate that you have used mix of the legacy and new APIs to set the matmul precision. ",
      "We suggest only using the new API for matmul precision. See also: ",
      "https://pytorch.org/docs/main/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices");
  return float32_matmul_precision;
}

Float32Precision Context::float32Precision(Float32Backend backend, Float32Op op) const {
  std::pair<Float32Backend, Float32Op> key{backend, op};
  auto it = fp32_precision.find(key);
  TORCH_CHECK(it != fp32_precision.end(), "Invalid (backend, op) pair: (", backend, ", ", op, ")");

  Float32Precision precision = it->second;

  // DEFAULT means "inherit from parent if set, otherwise use the legacy TF32
  // default". It is only used as the initial state for CUDA conv/rnn.
  if (precision == Float32Precision::DEFAULT) {
    key.second = Float32Op::ALL;
    Float32Precision parent = fp32_precision.find(key)->second;
    if (parent == Float32Precision::NONE || parent == Float32Precision::DEFAULT) {
      key.first = Float32Backend::GENERIC;
      parent = fp32_precision.find(key)->second;
    }
    if (parent != Float32Precision::NONE && parent != Float32Precision::DEFAULT) {
      // A parent explicitly overrides; apply it (cuda does not support bf16).
      return (backend == Float32Backend::CUDA && parent == Float32Precision::BF16)
          ? Float32Precision::NONE
          : parent;
    }
    return Float32Precision::TF32;
  }

  if (precision == Float32Precision::NONE) {
    key.second = Float32Op::ALL;
    precision = fp32_precision.find(key)->second;
  }
  if (precision == Float32Precision::NONE) {
    key.first = Float32Backend::GENERIC;
    precision = fp32_precision.find(key)->second;
  }

  // "cuda" does not support "bf16"
  if (backend == Float32Backend::CUDA && precision == Float32Precision::BF16) {
    return Float32Precision::NONE;
  }
  return precision;
}

Float32Precision Context::rawFloat32Precision(Float32Backend backend, Float32Op op) const {
  auto it = fp32_precision.find(std::make_pair(backend, op));
  TORCH_CHECK(it != fp32_precision.end(), "Invalid (backend, op) pair: (", backend, ", ", op, ")");
  return it->second;
}

void Context::setFloat32MatmulPrecision(const std::string &s) {
  auto match = [this](const std::string & s_) {
    // TODO: consider if CuDNN field needs to also be set for potential future CuDNN ops like multi-headed attention
    if (s_ == "highest") {
      float32_matmul_precision = at::Float32MatmulPrecision::HIGHEST;
      setFloat32Precision(Float32Backend::CUDA, Float32Op::MATMUL, Float32Precision::IEEE);
      setFloat32Precision(Float32Backend::MKLDNN, Float32Op::MATMUL, Float32Precision::IEEE);
      return true;
    } else if (s_ == "high") {
      float32_matmul_precision = at::Float32MatmulPrecision::HIGH;
      setFloat32Precision(Float32Backend::CUDA, Float32Op::MATMUL, Float32Precision::TF32);
      setFloat32Precision(Float32Backend::MKLDNN, Float32Op::MATMUL, Float32Precision::TF32);
      return true;
    } else if (s_ == "medium") {
      float32_matmul_precision = at::Float32MatmulPrecision::MEDIUM;
      setFloat32Precision(Float32Backend::CUDA, Float32Op::MATMUL, Float32Precision::TF32);
      setFloat32Precision(Float32Backend::MKLDNN, Float32Op::MATMUL, Float32Precision::BF16);
      return true;
    }
    return false;
  };
  if (match(s)) { return; }
  std::string sl;
  std::transform(s.begin(), s.end(), sl.begin(),
                 [](unsigned char c) -> unsigned char { return std::tolower(c); });
  if (match(sl)) { return; }
  TORCH_WARN(s, " is not one of 'highest', 'high', or 'medium'; the current"
    "setFloat32MatmulPrecision call has no effect.");
}

void Context::setFloat32Precision(Float32Backend backend, Float32Op op, Float32Precision p) {
  auto it = fp32_precision.find(std::make_pair(backend, op));
  TORCH_CHECK(
      it != fp32_precision.end(),
      "Invalid (backend, op) pair: (", backend, ", ", op, ")");
  TORCH_CHECK(
      !(backend == Float32Backend::CUDA && p == Float32Precision::BF16),
      "backend 'cuda' does not support precision 'bf16'");
  if (p == Float32Precision::BF16X9) {
    TORCH_CHECK(
        backend == Float32Backend::CUDA && op == Float32Op::MATMUL,
        "precision 'bfx9' is only supported for backend 'cuda' and op 'matmul'");
    const auto& cuda_hooks = detail::getCUDAHooks();
    TORCH_CHECK(
        !cuda_hooks.hasROCM(),
        "bfx9 precision is only supported on NVIDIA CUDA");
    TORCH_CHECK(
        cuda_hooks.hasCUDART() && cuda_hooks.versionCUDART() >= 12090,
        "bfx9 precision requires PyTorch to be built with CUDA 12.9 or later");
  }
  // DEFAULT is the initial state of cuda conv/rnn. It is not a public value;
  // it is accepted here so that a saved rawFloat32Precision can be restored.
  TORCH_CHECK(
      p != Float32Precision::DEFAULT ||
          (backend == Float32Backend::CUDA &&
           (op == Float32Op::CONV || op == Float32Op::RNN)),
      "DEFAULT precision is only valid for backend 'cuda' and ops 'conv' and 'rnn'");

  it->second = p;
}

static void _warn_once_magma_deprecation() {
  TORCH_WARN_ONCE(
    "The usage of MAGMA backend for linear algebra operations is deprecated "
    "and will be removed in future releases. cuSOLVER stays as the default backend."
    "If you see any error messages with cuSOLVER but not MAGMA, please, "
    "file an issue on GitHub."
  );
}

at::LinalgBackend Context::linalgPreferredBackend() const {
  if (linalg_preferred_backend == at::LinalgBackend::Magma) {
    _warn_once_magma_deprecation();
  }
  return linalg_preferred_backend;
}

void Context::setLinalgPreferredBackend(at::LinalgBackend b) {
  TORCH_CHECK((b != at::LinalgBackend::Cusolver) || hasCuSOLVER(),
      "Cannot set preferred backend to cuSOLVER if PyTorch has not been compiled with cuSOLVER.");
#ifdef USE_ROCM
  TORCH_CHECK((b != at::LinalgBackend::Magma) || hasMAGMA(),
      "Cannot set preferred backend to MAGMA if PyTorch has not been compiled with MAGMA.");
#endif
  // CUDA builds don't link MAGMA: their linalg ops use cuSOLVER and custom kernels
  // whatever the preferred backend, so MAGMA stays accepted (with the deprecation
  // warning below) for code that still sets it.
  linalg_preferred_backend = b;
  if (b != at::LinalgBackend::Default) {
    TORCH_WARN_ONCE(
      "torch.backends.cuda.preferred_linalg_library is an experimental feature. "
      "If you see any error or unexpected behavior when this flag is set "
      "please file an issue on GitHub."
    );
  }
  if (b == at::LinalgBackend::Magma) {
    _warn_once_magma_deprecation();
  }
}

at::BlasBackend Context::blasDefaultBackend() {
  at::BlasBackend result = at::BlasBackend::Cublas;
#ifdef USE_ROCM
  // AMD Instinct targets prefer hipblaslt
  static const bool hipblaslt_preferred = []() {
    const auto& archs = detail::getCUDAHooks().getHipblasltPreferredArchs();
    for (auto index : c10::irange(detail::getCUDAHooks().deviceCount())) {
      if (!detail::getCUDAHooks().isGPUArch(archs, index)) {
        return false;
      }
    }
    return true;
  }();
  if (hipblaslt_preferred) {
    result = at::BlasBackend::Cublaslt;
  }
#endif
  return result;
}

at::BlasBackend Context::blasPreferredBackend() {
  if (blas_preferred_backend == at::BlasBackend::Default) {
    blas_preferred_backend = blasDefaultBackend();
  }

#ifdef USE_ROCM
  // hipblaslt support for all archs is not as complete as hipblas
  if (blas_preferred_backend == at::BlasBackend::Cublaslt) {
    static const bool hipblaslt_unsupported = []() {
      if(!hasCuBLASLt())
      {
          return true;
      }
      const auto& archs = detail::getCUDAHooks().getHipblasltSupportedArchs();
      for (auto index: c10::irange(detail::getCUDAHooks().deviceCount())) {
        if (!detail::getCUDAHooks().isGPUArch(archs, index)) {
          TORCH_WARN_ONCE(
            "Attempting to use hipBLASLt on an unsupported architecture! "
            "Overriding blas backend to hipblas");
          return true;
        }
      }
      return false;
    }();
    if (hipblaslt_unsupported) blas_preferred_backend = at::BlasBackend::Cublas;
  }
#endif
  return blas_preferred_backend;
}

#ifdef USE_ROCM
namespace {
// Split a comma-separated arch list (from the generated AT_ROCM_CK_SDPA_ARCHS /
// TORCH_CK_GEMM_ARCH_LIST configuration headers) into individual arch strings.
std::vector<std::string> parseArchList(std::string_view archs) {
  std::vector<std::string> result;
  while (!archs.empty()) {
    const auto comma = archs.find(',');
    result.emplace_back(archs.substr(0, comma));
    if (comma == std::string_view::npos) {
      break;
    }
    archs.remove_prefix(comma + 1);
  }
  return result;
}
} // namespace
#endif

bool Context::ckSDPASupported() {
#ifdef USE_ROCM
  // CK SDPA is only built for a subset of architectures to limit compile time.
  // AT_ROCM_CK_SDPA_ARCHS is the set this build was compiled for, so the check
  // stays in step with the build. It is empty when CK SDPA was not built.
  static const std::vector<std::string> supported_archs =
      parseArchList(AT_ROCM_CK_SDPA_ARCHS);
  if (supported_archs.empty()) {
    return false;
  }
  for (auto index : c10::irange(detail::getCUDAHooks().deviceCount())) {
    if (!detail::getCUDAHooks().isGPUArch(supported_archs, index)) {
      TORCH_WARN_ONCE(
          "Attempting to use CK SDPA on an unsupported architecture! Cannot set "
          "SDPA backend to CK");
      return false;
    }
  }
  return true;
#else
  return false;
#endif
}

bool Context::ckGemmSupported() {
#ifdef USE_ROCM
  // TORCH_CK_GEMM_ARCH_LIST is the allowlist this build was compiled for (the
  // same list that drives the ck_gemm build arch filter), so the check stays in
  // step with the build. It is empty if overridden empty. Cached because the
  // CK GEMM dispatch calls this on every GEMM.
  static const bool supported = [] {
    const auto supported_archs = parseArchList(TORCH_CK_GEMM_ARCH_LIST);
    if (supported_archs.empty()) {
      return false;
    }
    for (auto index : c10::irange(detail::getCUDAHooks().deviceCount())) {
      if (!detail::getCUDAHooks().isGPUArch(supported_archs, index)) {
        TORCH_WARN_ONCE(
            "Attempting to use CK GEMM on an unsupported architecture! Cannot "
            "set blas backend to CK");
        return false;
      }
    }
    return true;
  }();
  return supported;
#else
  return false;
#endif
}

void Context::setBlasPreferredBackend(at::BlasBackend b) {
#ifdef _MSC_VER
  TORCH_WARN_ONCE(
    "torch.backends.cuda.preferred_blas_library is an experimental feature. "
    "It is not supported on Windows."
  );
#else
  TORCH_CHECK((b != at::BlasBackend::Cublaslt) || hasCuBLASLt(),
      "Cannot set preferred backend to cuBLASLt if PyTorch has not been compiled with cuBLASLt.");
#ifdef USE_ROCM
  static const bool ckGemmSupportedFlag = ckGemmSupported();
  static const bool hasCKGEMMFlag = hasCKGEMM();
  TORCH_CHECK((b != at::BlasBackend::Ck) || (ckGemmSupportedFlag && hasCKGEMMFlag),
      "Cannot set preferred blas backend to CK since following conditions are not true: ",
      "architecture supported for CK GEMM: ", ckGemmSupportedFlag,
      ", PyTorch built with CK GEMM support: ", hasCKGEMMFlag);
#endif
  if (b != at::BlasBackend::Default && b != at::BlasBackend::Cublas) {
    TORCH_WARN_ONCE(
      "torch.backends.cuda.preferred_blas_library is an experimental feature. "
      "If you see any error or unexpected behavior when this flag is set "
      "please file an issue on GitHub."
    );
  }
  blas_preferred_backend = b;
#endif
}

at::ROCmFABackend Context::getROCmFAPreferredBackend() {
#ifdef USE_ROCM
  // Set potential "Default" value so we don't have to interpret at call sites.
  // We use aotriton backend as the default, for now.
  if(rocm_fa_preferred_backend == at::ROCmFABackend::Default) {
    rocm_fa_preferred_backend = at::ROCmFABackend::AOTriton;
  } else if (rocm_fa_preferred_backend == at::ROCmFABackend::Ck) {
    // This logic sits in the getter because it needs to validate
    // values set via env vars such as TORCH_ROCM_FA_PREFER_CK
    // which initialize the backend without calling the setter
    // Perform validity checking
    static const bool hasCKSDPAFlag = hasCKSDPA();
    static const bool ckSDPASupportedFlag = ckSDPASupported();
    if (!(hasCKSDPAFlag && ckSDPASupportedFlag)) {
      TORCH_WARN_ONCE(
          "Cannot set preferred SDPA backend to CK since following conditions are not true: ",
          "architecture supported for CK SDPA: ", ckSDPASupportedFlag,
          ", PyTorch built with CK SDPA support: ", hasCKSDPAFlag);
      rocm_fa_preferred_backend = at::ROCmFABackend::AOTriton;
    }
  }
#endif

  return rocm_fa_preferred_backend;
}

void Context::setROCmFAPreferredBackend(at::ROCmFABackend b) {
#ifdef USE_ROCM
  static const bool hasCKSDPAFlag = hasCKSDPA();
  static const bool ckSDPASupportedFlag = ckSDPASupported();
  TORCH_CHECK((b != at::ROCmFABackend::Ck) || (hasCKSDPAFlag && ckSDPASupportedFlag),
      "Cannot set preferred SDPA backend to CK since following conditions are not true: ",
      "architecture supported for CK SDPA: ", ckSDPASupportedFlag,
      ", PyTorch built with CK SDPA support: ", hasCKSDPAFlag);
#endif
  rocm_fa_preferred_backend = b;
}

CuBLASReductionOption Context::allowFP16ReductionCuBLAS() const {
  return allow_fp16_reduction_cublas;
}

static CuBLASReductionOption inline get_reduction_option(bool allow_reduced_precision, bool allow_splitk) {
  TORCH_CHECK(
      !(allow_reduced_precision && !allow_splitk),
      "allow_splitk=False is not supported when reduced precision reductions are enabled");
  if (allow_reduced_precision) {
    return CuBLASReductionOption::AllowReducedPrecisionWithSplitK;
  } else if (allow_splitk) {
    return CuBLASReductionOption::DisallowReducedPrecisionAllowSplitK;
  } else {
    return CuBLASReductionOption::DisallowReducedPrecisionDisallowSplitK;
  }
}

void Context::setAllowFP16ReductionCuBLAS(bool allow_reduced_precision, bool allow_splitk) {
  allow_fp16_reduction_cublas = get_reduction_option(allow_reduced_precision, allow_splitk);
}

CuBLASReductionOption Context::allowBF16ReductionCuBLAS() const {
  return allow_bf16_reduction_cublas;
}

void Context::setAllowBF16ReductionCuBLAS(bool allow_reduced_precision, bool allow_splitk) {
  allow_bf16_reduction_cublas = get_reduction_option(allow_reduced_precision, allow_splitk);
}

bool Context::allowFP16AccumulationCuBLAS() const {
  return allow_fp16_accumulation_cublas;
}

void Context::setAllowFP16AccumulationCuBLAS(bool b) {
  allow_fp16_accumulation_cublas = b;
}

std::optional<int32_t> Context::_SMCarveout_EXPERIMENTAL() const {
  return sm_carveout;
}

void Context::_setSMCarveout_EXPERIMENTAL(std::optional<int32_t> c) {
  if (c.has_value()) {
    TORCH_WARN_ONCE(
      "Setting the SM carveout for matmuls is a temporary experimental mitigation for performance issues, "
      "while more robust solutions are developed. It may be removed at any moment without notice.");
  }
  sm_carveout = c;
}

bool Context::hasMKL() {
#if AT_MKL_ENABLED()
  return true;
#else
  return false;
#endif
}

bool Context::hasMKLDNN() {
#if AT_MKLDNN_ENABLED()
  return true;
#else
  return false;
#endif
}

bool Context::hasKleidiAI() {
  return AT_KLEIDIAI_ENABLED();
}

bool Context::hasOpenMP() {
#ifdef _OPENMP
  return true;
#else
  return false;
#endif
}

bool Context::hasLAPACK() {
#if AT_BUILD_WITH_LAPACK()
  return true;
#else
  return false;
#endif
}

bool Context::hasEigenSparse() {
#if AT_USE_EIGEN_SPARSE()
  return true;
#else
  return false;
#endif
}

at::QEngine Context::qEngine() const {
  static auto _quantized_engine = []() {
    at::QEngine qengine = at::kNoQEngine;
#if defined(C10_MOBILE) && defined(USE_PYTORCH_QNNPACK)
    qengine = at::kQNNPACK;
#endif

#if AT_MKLDNN_ENABLED()
    qengine = at::kONEDNN;
#endif

#ifdef USE_FBGEMM
    if (fbgemm::fbgemmSupportedCPU()) {
      /* X86 is enabled if and only if fbgemm is available.
       * It combines goodness of fbgemm and onednn by dispatching.
       * If onednn not available, always dispatch to fbgemm.
       * Make it default qengine for X86 CPU platforms.
      */
      qengine = at::kX86;
    }
#endif
    return qengine;
  }();
  auto qt_engine = quantized_engine.load();
  return qt_engine == at::QEngine::NoQEngine ? _quantized_engine : qt_engine;
}

void Context::setQEngine(at::QEngine e) {
  const auto& qengines = supportedQEngines();
  if (std::find(qengines.begin(), qengines.end(), e) != qengines.end()) {
    quantized_engine.store(e);
    return;
  }
  TORCH_CHECK(false, "quantized engine ", toString(e), " is not supported");
}

const std::vector<at::QEngine>& Context::supportedQEngines() {
  static auto supported_qengines = []() {
    std::vector<at::QEngine> engines = {};
    // Engines are listed in priority order: later one wins
    // By default we prefer FBGEMM if we're running on server side
    // QNNPACK on server side has some issue, so we disable it by default.
#ifdef USE_PYTORCH_QNNPACK
    engines.push_back(at::kQNNPACK);
#endif

#if AT_MKLDNN_ENABLED()
    engines.push_back(at::kONEDNN);
#endif

#ifdef USE_FBGEMM
    if (fbgemm::fbgemmSupportedCPU()) {
      engines.push_back(at::kX86);
      // The X86 qengine is available if and only if FBGEMM is available
      engines.push_back(at::kFBGEMM);
    }
#endif

    return engines;
  }();
  return supported_qengines;
}

bool Context::isXNNPACKAvailable() {
  return xnnpack_backend_available.load(std::memory_order_acquire);
}

void Context::setCheckSparseTensorInvariants(std::optional<bool> e = std::nullopt) {
  enable_sparse_tensor_invariant_checks = e;
}

std::optional<bool> Context::checkSparseTensorInvariants(bool warn_when_uninitialized) const {
  if (warn_when_uninitialized && !enable_sparse_tensor_invariant_checks.has_value()) {
    TORCH_WARN_ONCE(
        "Sparse invariant checks are implicitly disabled. "
        "Memory errors (e.g. SEGFAULT) will occur when "
        "operating on a sparse tensor which violates the "
        "invariants, but checks incur performance overhead. "
        "To silence this warning, explicitly opt in or out. "
        "See `torch.sparse.check_sparse_tensor_invariants.__doc__` "
        "for guidance. ");
  }
  return enable_sparse_tensor_invariant_checks;
}

bool Context::releaseWeightsWhenPrepacking() const {
  return release_original_weights;
}

void Context::setReleaseWeightsWhenPrepacking(bool e) {
  release_original_weights = e;
}

bool Context::setFlushDenormal(bool on) {
  return at::cpu::set_flush_denormal(on);
}

Allocator* getCPUAllocator() {
  return c10::GetCPUAllocator();
}

// True while reduced-precision FP32 matmul modes are force disabled.
thread_local static bool override_fp32_reduced_precision_flag = false;

NoTF32Guard::NoTF32Guard() {
  if (!override_fp32_reduced_precision_flag) {
    changed = true;
    override_fp32_reduced_precision_flag = true;
  }
}

NoTF32Guard::~NoTF32Guard() {
  if (changed) {
    override_fp32_reduced_precision_flag = false;
  }
}

bool NoTF32Guard::should_disable_fp32_reduced_precision() {
  return override_fp32_reduced_precision_flag;
}

bool NoTF32Guard::should_disable_tf32() {
  return should_disable_fp32_reduced_precision();
}

// Ops can query this flag to know they are in the backward pass.
// This information can be used, for example, to select implementations
// with different numerical or performance characteristics.
// See https://pytorch.org/docs/stable/notes/numerical_accuracy.html for details.
thread_local static bool rocm_is_backward_pass;

ROCmBackwardPassGuard::ROCmBackwardPassGuard() {
  rocm_is_backward_pass = true;
}

ROCmBackwardPassGuard::~ROCmBackwardPassGuard() {
  rocm_is_backward_pass = false;
}

bool ROCmBackwardPassGuard::is_backward_pass() {
  return rocm_is_backward_pass;
}

bool Context::areVmapFallbackWarningsEnabled() const {
  return display_vmap_fallback_warnings_;
}

void Context::setDisplayVmapFallbackWarnings(bool enabled) {
  display_vmap_fallback_warnings_ = enabled;
}

bool Context::warnOnAccumulateGradStreamMismatch() const {
  return warn_on_accumulate_grad_stream_mismatch_;
}

void Context::setWarnOnAccumulateGradStreamMismatch(bool enabled) {
  warn_on_accumulate_grad_stream_mismatch_ = enabled;
}

bool Context::overrideStaleCaptureStream() const {
  return override_stale_capture_stream_;
}

void Context::setOverrideStaleCaptureStream(bool enabled) {
  override_stale_capture_stream_ = enabled;
}

bool Context::isDefaultMobileCPUAllocatorSet() {
  return prev_allocator_ptr_ != nullptr;
}

void Context::setDefaultMobileCPUAllocator() {
  TORCH_CHECK(prev_allocator_ptr_ == nullptr,
      "Already within the scope of another non-default cpu allocator."
      "Cannot set another allocator.");
  // Setting the priority high to make sure no other allocator gets used instead of this.
  prev_allocator_ptr_ = c10::GetCPUAllocator();
  c10::SetCPUAllocator(c10::GetDefaultMobileCPUAllocator(), /*priority*/ 100);
}

void Context::unsetDefaultMobileCPUAllocator() {
  TORCH_CHECK(prev_allocator_ptr_ != nullptr,
      "setDefaultMobileCPUAllocator must have been called "
      "before unsetDefaultMobileCPUAllocator.");
  // Setting the priority high to make sure no other allocator gets used instead of this.
  c10::SetCPUAllocator(prev_allocator_ptr_ , /*priority*/ 100);
  prev_allocator_ptr_ = nullptr;
}

bool Context::allowFP16ReductionCPU() const {
  return allow_fp16_reduction_cpu;
}

// Plain bools, like the other user-facing toggles on Context (enabled_cudnn,
// _deterministic_algorithms, ...): set rarely, read per op call, publishing no data.
bool Context::allowNativeAot() const {
  return allow_native_aot;
}

void Context::setAllowNativeAot(bool b) {
  allow_native_aot = b;
}

bool Context::maskUnconditionalNativeAot() const {
  return mask_unconditional_native_aot;
}

void Context::setMaskUnconditionalNativeAot(bool b) {
  mask_unconditional_native_aot = b;
}

void Context::setAllowFP16ReductionCPU(bool b) {
  if ( b && !allow_fp16_reduction_cpu) {
    // Check that CPU supports fp16 reductions
#if defined(__aarch64__) && !defined(C10_MOBILE)
    if (!cpuinfo_initialize() || !cpuinfo_has_arm_fp16_arith())
#else
    // NOLINTNEXTLINE(facebook-hte-MissingBraces)
    if (true)
#endif
      TORCH_CHECK(false, "Float16 arithmetic is not supported by the CPU!");
  }
  allow_fp16_reduction_cpu = b;
}
} // namespace at
