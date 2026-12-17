#include <torch/csrc/stable/c10d.h>
#include <torch/csrc/stable/library.h>

#include <string>

namespace {

using torch::stable::Tensor;

Tensor my_all_reduce_(
    Tensor input,
    const std::string& reduce_op,
    const std::string& group_name) {
  return torch::stable::c10d::all_reduce_(input, reduce_op, group_name);
}

} // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(STABLE_LIB_NAME, m) {
  m.def(
      "my_all_reduce_(Tensor(a!) input, str reduce_op, str group_name) -> Tensor(a!)");
  m.def(
      "my_all_reduce_coalesced_(Tensor(a!)[] inputs, str reduce_op, str group_name) -> Tensor(a!)[]");
  m.def("my_wait_tensor(Tensor(a) input) -> Tensor(a)");
}

STABLE_TORCH_LIBRARY_IMPL(STABLE_LIB_NAME, CompositeExplicitAutograd, m) {
  m.impl("my_all_reduce_", TORCH_BOX(&my_all_reduce_));
  m.impl(
      "my_all_reduce_coalesced_",
      TORCH_BOX(&torch::stable::c10d::all_reduce_coalesced_));
  m.impl("my_wait_tensor", TORCH_BOX(&torch::stable::c10d::wait_tensor));
}
