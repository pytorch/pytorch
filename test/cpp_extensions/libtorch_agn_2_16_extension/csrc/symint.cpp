#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/symint.h>
#include <torch/csrc/stable/tensor.h>

#include <array>
#include <optional>
#include <vector>

namespace {

using torch::stable::SymInt;
using torch::stable::Tensor;
using torch::stable::detail::from;
using torch::stable::detail::to;

Tensor symint_view(Tensor self, const std::vector<SymInt>& sizes) {
  std::array<StableIValue, 2> stack{from(self), from(sizes)};
  STABLE_TORCH_ERROR_CODE_CHECK(torch::stable::call_dispatcher(
      "aten::view", "", stack.data()));
  return to<Tensor>(stack[0]);
}

Tensor symint_slice(
    Tensor self,
    int64_t dim,
    std::optional<SymInt> start,
    std::optional<SymInt> end,
    SymInt step) {
  std::array<StableIValue, 5> stack{
      from(self), from(dim), from(start), from(end), from(step)};
  STABLE_TORCH_ERROR_CODE_CHECK(torch::stable::call_dispatcher(
      "aten::slice", "Tensor", stack.data()));
  return to<Tensor>(stack[0]);
}

SymInt symint_size(Tensor self, int64_t dim) {
  std::array<StableIValue, 2> stack{from(self), from(dim)};
  STABLE_TORCH_ERROR_CODE_CHECK(torch::stable::call_dispatcher(
      "aten::sym_size", "int", stack.data()));
  return to<SymInt>(stack[0]);
}

int64_t symint_guard_int(SymInt value) {
  return value.guard_int(__FILE__, __LINE__);
}

std::optional<int64_t> symint_maybe_as_int(const SymInt& value) {
  return value.maybe_as_int();
}

} // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(STABLE_LIB_NAME, m) {
  m.def("symint_view(Tensor(a) self, SymInt[] sizes) -> Tensor(a)");
  m.def(
      "symint_slice(Tensor(a) self, int dim, SymInt? start, SymInt? end, SymInt step) -> Tensor(a)");
  m.def("symint_size(Tensor self, int dim) -> SymInt");
  m.def("symint_guard_int(SymInt value) -> int");
  m.def("symint_maybe_as_int(SymInt value) -> int?");
}

STABLE_TORCH_LIBRARY_IMPL(STABLE_LIB_NAME, CompositeImplicitAutograd, m) {
  m.impl("symint_view", TORCH_BOX(&symint_view));
  m.impl("symint_slice", TORCH_BOX(&symint_slice));
  m.impl("symint_size", TORCH_BOX(&symint_size));
  m.impl("symint_guard_int", TORCH_BOX(&symint_guard_int));
  m.impl("symint_maybe_as_int", TORCH_BOX(&symint_maybe_as_int));
}
