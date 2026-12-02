#include <ATen/native/mps/kernels/FusedOptimizerOps.h>
#include <c10/metal/expm1f.h>
#include <c10/metal/utils.h>
#include <metal_stdlib>

#define kmaxThreadGroups 32
#define kmaxTensors 32
#define chunk_size 65536

constexpr constant uint kParamIdx = 0;
constexpr constant uint kGradIdx = kParamIdx + kmaxTensors;
constexpr constant uint kExpAvgIdx = kGradIdx + kmaxTensors;
constexpr constant uint kMomentumBufferListIdx = kGradIdx + kmaxTensors;
constexpr constant uint kExpAvgSqIdx = kExpAvgIdx + kmaxTensors;
constexpr constant uint kMaxExpAvgSqIdx = kExpAvgSqIdx + kmaxTensors;
constexpr constant uint kStateStepsIdx = kExpAvgSqIdx + kmaxTensors;
constexpr constant uint kStateStepsIdxForAmsgrad =
    kMaxExpAvgSqIdx + kmaxTensors;

template <typename T, typename state_steps_t>
struct AdamArguments {
  metal::array<device T*, kmaxTensors> params [[id(kParamIdx)]];
  metal::array<device T*, kmaxTensors> grads [[id(kGradIdx)]];
  metal::array<device T*, kmaxTensors> exp_avgs [[id(kExpAvgIdx)]];
  metal::array<device T*, kmaxTensors> exp_avg_sqs [[id(kExpAvgSqIdx)]];
  metal::array<device state_steps_t*, kmaxTensors> state_steps
      [[id(kStateStepsIdx)]];
};

template <typename T, typename state_steps_t>
struct AdamAmsgradArguments {
  metal::array<device T*, kmaxTensors> params [[id(kParamIdx)]];
  metal::array<device T*, kmaxTensors> grads [[id(kGradIdx)]];
  metal::array<device T*, kmaxTensors> exp_avgs [[id(kExpAvgIdx)]];
  metal::array<device T*, kmaxTensors> exp_avg_sqs [[id(kExpAvgSqIdx)]];
  metal::array<device T*, kmaxTensors> max_exp_avg_sqs [[id(kMaxExpAvgSqIdx)]];
  metal::array<device state_steps_t*, kmaxTensors> state_steps
      [[id(kStateStepsIdxForAmsgrad)]];
};

template <typename T>
struct SgdArguments {
  metal::array<device T*, kmaxTensors> params [[id(kParamIdx)]];
  metal::array<device T*, kmaxTensors> grads [[id(kGradIdx)]];
};

template <typename T>
struct SgdMomentumArguments {
  metal::array<device T*, kmaxTensors> params [[id(kParamIdx)]];
  metal::array<device T*, kmaxTensors> grads [[id(kGradIdx)]];
  metal::array<device T*, kmaxTensors> momentum_buffer_list
      [[id(kMomentumBufferListIdx)]];
};

struct MetadataArguments {
  ulong numels[kmaxTensors];
  ulong threadgroup_to_tensor[kmaxThreadGroups];
  ulong threadgroup_to_chunk[kmaxThreadGroups];
};

enum ADAM_MODE : uint8_t { ORIGINAL = 0, ADAMW = 1 };

// All math is done in float on values loaded by the caller, which rounds each
// result once on store, like CUDA's fused_adam_utils.cuh. Without
// always_inline this gets outlined (a call per element), which makes the half
// and bfloat Adam kernels 1.5x slower
template <ADAM_MODE adam_mode, bool amsgrad>
inline __attribute__((always_inline)) void adam_math(
    thread float& param,
    float grad,
    thread float& exp_avg,
    thread float& exp_avg_sq,
    thread float& max_exp_avg_sq,
    constant AdamParams& p,
    const float lr,
    const float step_size,
    const float bias_correction2_sqrt) {
  if (p.maximize) {
    grad = -grad;
  }

  // Update param, grad, 1st and 2nd order momentum.
  if (p.weight_decay != 0) {
    switch (adam_mode) {
      case ADAM_MODE::ORIGINAL:
        grad += param * p.weight_decay;
        break;
      case ADAM_MODE::ADAMW:
        param -= lr * p.weight_decay * param;
        break;
    }
  }

  // exp_avg.lerp_(grad, 1 - beta1), formulated like the CPU fused kernel
  const float w = p.exp_avg_grad_coef;
  exp_avg = metal::abs(w) < 0.5 ? exp_avg + w * (grad - exp_avg)
                                : grad - (grad - exp_avg) * (1 - w);
  exp_avg_sq = exp_avg_sq * p.beta2 + p.exp_avg_sq_grad_coef * grad * grad;
  if (amsgrad) {
    max_exp_avg_sq = c10::metal::max(max_exp_avg_sq, exp_avg_sq);
  }
  const auto denom =
      (metal::precise::sqrt(amsgrad ? max_exp_avg_sq : exp_avg_sq) /
       bias_correction2_sqrt) +
      p.eps;
  param -= step_size * exp_avg / denom;
}

template <typename T, typename state_steps_t, ADAM_MODE adam_mode>
kernel void fused_adam_amsgrad(
    device AdamAmsgradArguments<T, state_steps_t>& args [[buffer(0)]],
    constant MetadataArguments& metadata_args [[buffer(1)]],
    constant AdamParams& p [[buffer(2)]],
    device const float* lr_tensor [[buffer(3)]],
    device const float* grad_scale [[buffer(4)]],
    device const float* found_inf [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  if (found_inf && *found_inf == 1) {
    return;
  }
  const uint32_t tensor_loc = metadata_args.threadgroup_to_tensor[tgid];
  const uint32_t chunk_idx = metadata_args.threadgroup_to_chunk[tgid];
  const uint32_t chunk_offset = chunk_idx * chunk_size;
  const uint32_t numel = metadata_args.numels[tensor_loc] - chunk_offset;

  const float lr = lr_tensor ? *lr_tensor : p.lr;
  const float step = static_cast<float>(*args.state_steps[tensor_loc]);
  const float step_size = lr / -c10::metal::expm1f(step * p.log_beta1);
  const float bias_correction2_sqrt =
      metal::precise::sqrt(-c10::metal::expm1f(step * p.log_beta2));

  // each chunk is a threadgroup
  auto param = args.params[tensor_loc] + chunk_offset;
  auto grad = args.grads[tensor_loc] + chunk_offset;
  auto exp_avg = args.exp_avgs[tensor_loc] + chunk_offset;
  auto exp_avg_sq = args.exp_avg_sqs[tensor_loc] + chunk_offset;
  auto max_exp_avg_sq = args.max_exp_avg_sqs[tensor_loc] + chunk_offset;

  for (uint32_t i = tid; i < numel && i < chunk_size; i += tptg) {
    float param_ = param[i];
    float grad_ = grad[i];
    float exp_avg_ = exp_avg[i];
    float exp_avg_sq_ = exp_avg_sq[i];
    float max_exp_avg_sq_ = max_exp_avg_sq[i];
    if (grad_scale) {
      grad_ /= *grad_scale;
      grad[i] = T(grad_);
    }
    adam_math<adam_mode, true>(
        param_,
        grad_,
        exp_avg_,
        exp_avg_sq_,
        max_exp_avg_sq_,
        p,
        lr,
        step_size,
        bias_correction2_sqrt);
    param[i] = T(param_);
    exp_avg[i] = T(exp_avg_);
    exp_avg_sq[i] = T(exp_avg_sq_);
    max_exp_avg_sq[i] = T(max_exp_avg_sq_);
  }
}

template <typename T, typename state_steps_t, ADAM_MODE adam_mode>
kernel void fused_adam(
    device AdamArguments<T, state_steps_t>& args [[buffer(0)]],
    constant MetadataArguments& metadata_args [[buffer(1)]],
    constant AdamParams& p [[buffer(2)]],
    device const float* lr_tensor [[buffer(3)]],
    device const float* grad_scale [[buffer(4)]],
    device const float* found_inf [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  if (found_inf && *found_inf == 1) {
    return;
  }
  const uint32_t tensor_loc = metadata_args.threadgroup_to_tensor[tgid];
  const uint32_t chunk_idx = metadata_args.threadgroup_to_chunk[tgid];
  const uint32_t chunk_offset = chunk_idx * chunk_size;
  const uint32_t numel = metadata_args.numels[tensor_loc] - chunk_offset;

  const float lr = lr_tensor ? *lr_tensor : p.lr;
  const float step = static_cast<float>(*args.state_steps[tensor_loc]);
  const float step_size = lr / -c10::metal::expm1f(step * p.log_beta1);
  const float bias_correction2_sqrt =
      metal::precise::sqrt(-c10::metal::expm1f(step * p.log_beta2));

  // each chunk is a threadgroup
  auto param = args.params[tensor_loc] + chunk_offset;
  auto grad = args.grads[tensor_loc] + chunk_offset;
  auto exp_avg = args.exp_avgs[tensor_loc] + chunk_offset;
  auto exp_avg_sq = args.exp_avg_sqs[tensor_loc] + chunk_offset;

  for (uint32_t i = tid; i < numel && i < chunk_size; i += tptg) {
    float param_ = param[i];
    float grad_ = grad[i];
    float exp_avg_ = exp_avg[i];
    float exp_avg_sq_ = exp_avg_sq[i];
    float max_exp_avg_sq_ = 0;
    if (grad_scale) {
      grad_ /= *grad_scale;
      grad[i] = T(grad_);
    }
    adam_math<adam_mode, false>(
        param_,
        grad_,
        exp_avg_,
        exp_avg_sq_,
        max_exp_avg_sq_,
        p,
        lr,
        step_size,
        bias_correction2_sqrt);
    param[i] = T(param_);
    exp_avg[i] = T(exp_avg_);
    exp_avg_sq[i] = T(exp_avg_sq_);
  }
}

#define REGISTER_FUSED_OP(                                                    \
    DTYPE,                                                                    \
    STATE_STEPS_DTYPE,                                                        \
    ADAM_MODE_DTYPE,                                                          \
    HOST_NAME,                                                                \
    KERNEL_NAME,                                                              \
    ARGUMENTS_STRUCT)                                                         \
  template                                                                    \
      [[host_name(#HOST_NAME "_" #DTYPE "_" #STATE_STEPS_DTYPE)]] kernel void \
      KERNEL_NAME<DTYPE, STATE_STEPS_DTYPE, ADAM_MODE_DTYPE>(                 \
          device ARGUMENTS_STRUCT<DTYPE, STATE_STEPS_DTYPE> &                 \
              args [[buffer(0)]],                                             \
          constant MetadataArguments & metadata_args [[buffer(1)]],           \
          constant AdamParams & p [[buffer(2)]],                              \
          device const float* lr_tensor [[buffer(3)]],                        \
          device const float* grad_scale [[buffer(4)]],                       \
          device const float* found_inf [[buffer(5)]],                        \
          uint tid [[thread_position_in_threadgroup]],                        \
          uint tgid [[threadgroup_position_in_grid]],                         \
          uint tptg [[threads_per_threadgroup]])

#define REGISTER_FUSED_ADAM_OP(D1, D2) \
  REGISTER_FUSED_OP(                   \
      D1, D2, ADAM_MODE::ORIGINAL, fused_adam, fused_adam, AdamArguments)

#define REGISTER_FUSED_ADAMW_OP(D1, D2) \
  REGISTER_FUSED_OP(                    \
      D1, D2, ADAM_MODE::ADAMW, fused_adamw, fused_adam, AdamArguments)

#define REGISTER_FUSED_ADAM_GRAD_OP(D1, D2) \
  REGISTER_FUSED_OP(                        \
      D1,                                   \
      D2,                                   \
      ADAM_MODE::ORIGINAL,                  \
      fused_adam_amsgrad,                   \
      fused_adam_amsgrad,                   \
      AdamAmsgradArguments)

#define REGISTER_FUSED_ADAMW_GRAD_OP(D1, D2) \
  REGISTER_FUSED_OP(                         \
      D1,                                    \
      D2,                                    \
      ADAM_MODE::ADAMW,                      \
      fused_adamw_amsgrad,                   \
      fused_adam_amsgrad,                    \
      AdamAmsgradArguments)

#define REGISTER_ADAM_OPS_QUART(D1, D2) \
  REGISTER_FUSED_ADAM_OP(D1, D2);       \
  REGISTER_FUSED_ADAMW_OP(D1, D2);      \
  REGISTER_FUSED_ADAM_GRAD_OP(D1, D2);  \
  REGISTER_FUSED_ADAMW_GRAD_OP(D1, D2)

REGISTER_ADAM_OPS_QUART(float, float);
REGISTER_ADAM_OPS_QUART(float, half);
REGISTER_ADAM_OPS_QUART(half, float);
REGISTER_ADAM_OPS_QUART(half, half);
REGISTER_ADAM_OPS_QUART(float, bfloat);
REGISTER_ADAM_OPS_QUART(bfloat, bfloat);
REGISTER_ADAM_OPS_QUART(bfloat, float);

template <typename T>
inline void sgd_momentum_math(
    device T& param,
    device T& grad,
    device T& momentum_buffer,
    constant SgdParams& p,
    const float lr,
    device const float* grad_scale) {
  auto grad_ = grad;
  if (grad_scale) {
    grad_ = T(static_cast<float>(grad_) / *grad_scale);
    grad = grad_;
  }
  if (p.maximize) {
    grad_ *= T(-1.0);
  }
  if (p.weight_decay != 0) {
    grad_ += T(p.weight_decay * param);
  }

  momentum_buffer = p.is_first_step
      ? grad_
      : T(p.momentum * momentum_buffer + (1 - p.dampening) * grad_);
  if (p.nesterov) {
    grad_ += T(p.momentum * momentum_buffer);
  } else {
    grad_ = momentum_buffer;
  }

  param -= T(lr * grad_);
}

template <typename T>
inline void sgd_math(
    device T& param,
    device T& grad,
    constant SgdParams& p,
    const float lr,
    device const float* grad_scale) {
  auto grad_ = grad;
  if (grad_scale) {
    grad_ = T(static_cast<float>(grad_) / *grad_scale);
    grad = grad_;
  }
  if (p.maximize) {
    grad_ *= T(-1.0);
  }
  if (p.weight_decay != 0) {
    grad_ += T(p.weight_decay * param);
  }

  param -= T(lr * grad_);
}

template <typename T>
kernel void fused_sgd(
    device SgdArguments<T>& args [[buffer(0)]],
    constant MetadataArguments& metadata_args [[buffer(1)]],
    constant SgdParams& p [[buffer(2)]],
    device const float* lr_tensor [[buffer(3)]],
    device const float* grad_scale [[buffer(4)]],
    device const float* found_inf [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  if (found_inf && *found_inf == 1) {
    return;
  }
  const uint32_t tensor_loc = metadata_args.threadgroup_to_tensor[tgid];
  const uint32_t chunk_idx = metadata_args.threadgroup_to_chunk[tgid];
  const uint32_t chunk_offset = chunk_idx * chunk_size;
  const uint32_t numel = metadata_args.numels[tensor_loc] - chunk_offset;

  // each chunk is a threadgroup
  auto param = args.params[tensor_loc] + chunk_offset;
  auto grad = args.grads[tensor_loc] + chunk_offset;
  const float lr = lr_tensor ? *lr_tensor : p.lr;

  for (uint32_t i_start = tid; i_start < numel && i_start < chunk_size;
       i_start += tptg) {
    sgd_math<T>(*(param + i_start), *(grad + i_start), p, lr, grad_scale);
  }
}

template <typename T>
kernel void fused_sgd(
    device SgdMomentumArguments<T>& args [[buffer(0)]],
    constant MetadataArguments& metadata_args [[buffer(1)]],
    constant SgdParams& p [[buffer(2)]],
    device const float* lr_tensor [[buffer(3)]],
    device const float* grad_scale [[buffer(4)]],
    device const float* found_inf [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]]) {
  if (found_inf && *found_inf == 1) {
    return;
  }
  const uint32_t tensor_loc = metadata_args.threadgroup_to_tensor[tgid];
  const uint32_t chunk_idx = metadata_args.threadgroup_to_chunk[tgid];
  const uint32_t chunk_offset = chunk_idx * chunk_size;
  const uint32_t numel = metadata_args.numels[tensor_loc] - chunk_offset;

  // each chunk is a threadgroup
  auto param = args.params[tensor_loc] + chunk_offset;
  auto grad = args.grads[tensor_loc] + chunk_offset;
  auto momentum_buffer_list =
      args.momentum_buffer_list[tensor_loc] + chunk_offset;
  const float lr = lr_tensor ? *lr_tensor : p.lr;

  for (uint32_t i_start = tid; i_start < numel && i_start < chunk_size;
       i_start += tptg) {
    sgd_momentum_math<T>(
        *(param + i_start),
        *(grad + i_start),
        *(momentum_buffer_list + i_start),
        p,
        lr,
        grad_scale);
  }
}

#define REGISTER_FUSED_SGD_OP(DTYPE)                                        \
  template [[host_name("fused_sgd_" #DTYPE)]] kernel void fused_sgd<DTYPE>( \
      device SgdArguments<DTYPE> & args [[buffer(0)]],                      \
      constant MetadataArguments & metadata_args [[buffer(1)]],             \
      constant SgdParams & p [[buffer(2)]],                                 \
      device const float* lr_tensor [[buffer(3)]],                          \
      device const float* grad_scale [[buffer(4)]],                         \
      device const float* found_inf [[buffer(5)]],                          \
      uint tid [[thread_position_in_threadgroup]],                          \
      uint tgid [[threadgroup_position_in_grid]],                           \
      uint tptg [[threads_per_threadgroup]])

#define REGISTER_FUSED_SGD_MOMENTUM_OP(DTYPE)                      \
  template [[host_name("fused_sgd_momentum_" #DTYPE)]] kernel void \
  fused_sgd<DTYPE>(                                                \
      device SgdMomentumArguments<DTYPE> & args [[buffer(0)]],     \
      constant MetadataArguments & metadata_args [[buffer(1)]],    \
      constant SgdParams & p [[buffer(2)]],                        \
      device const float* lr_tensor [[buffer(3)]],                 \
      device const float* grad_scale [[buffer(4)]],                \
      device const float* found_inf [[buffer(5)]],                 \
      uint tid [[thread_position_in_threadgroup]],                 \
      uint tgid [[threadgroup_position_in_grid]],                  \
      uint tptg [[threads_per_threadgroup]])

REGISTER_FUSED_SGD_OP(float);
REGISTER_FUSED_SGD_OP(half);
REGISTER_FUSED_SGD_MOMENTUM_OP(float);
REGISTER_FUSED_SGD_MOMENTUM_OP(half);
REGISTER_FUSED_SGD_OP(bfloat);
REGISTER_FUSED_SGD_MOMENTUM_OP(bfloat);
