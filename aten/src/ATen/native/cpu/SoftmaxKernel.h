#pragma once

#include <ATen/native/DispatchStub.h>
#include <cstdint>

namespace at {
class Tensor;

namespace native {

using softmax_lastdim_fn = void (*)(const Tensor&, const Tensor&);
using softmax_backward_lastdim_fn = void(*)(const Tensor &, const Tensor &, const Tensor&);

DECLARE_DISPATCH(softmax_lastdim_fn, softmax_lastdim_kernel)
DECLARE_DISPATCH(softmax_lastdim_fn, log_softmax_lastdim_kernel)
DECLARE_DISPATCH(softmax_backward_lastdim_fn, softmax_backward_lastdim_kernel)
DECLARE_DISPATCH(softmax_backward_lastdim_fn, log_softmax_backward_lastdim_kernel)

using forward_fn_with_dim = void(*)(const Tensor &, const Tensor &, const int64_t);
using backward_fn_with_dim =
    void (*)(const Tensor&, const Tensor&, const Tensor&, const int64_t);

DECLARE_DISPATCH(forward_fn_with_dim, softmax_kernel)
DECLARE_DISPATCH(forward_fn_with_dim, log_softmax_kernel)
DECLARE_DISPATCH(backward_fn_with_dim, softmax_backward_kernel)
DECLARE_DISPATCH(backward_fn_with_dim, log_softmax_backward_kernel)
}
}
