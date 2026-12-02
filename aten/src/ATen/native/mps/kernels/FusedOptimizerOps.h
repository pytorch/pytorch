#pragma once
#include <c10/metal/common.h>

// Scalar hyperparameters of the fused optimizer kernels, bound with setBytes
// to a constant buffer. A tensor lr lives in device memory, so it is passed
// separately as `device const float*` and overrides `lr`.
struct AdamParams {
  float lr;
  float beta1;
  float beta2;
  // 1 - beta1, 1 - beta2, log(beta1) and log(beta2), computed in double
  // precision on the host. The bias corrections are -expm1(step * log(beta)),
  // which unlike 1 - pow(beta, step) does not cancel for beta close to 1.
  float exp_avg_grad_coef;
  float exp_avg_sq_grad_coef;
  float log_beta1;
  float log_beta2;
  float weight_decay;
  float eps;
  bool maximize;
};

struct SgdParams {
  float lr;
  float weight_decay;
  float momentum;
  float dampening;
  bool nesterov;
  bool maximize;
  bool is_first_step;
};
