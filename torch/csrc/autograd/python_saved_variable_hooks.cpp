#include <ATen/SavedTensorHooks.h>
#include <torch/csrc/autograd/python_saved_variable_hooks.h>

#include <c10/core/SafePyObject.h>
#include <torch/csrc/PyInterpreter.h>
#include <torch/csrc/THP.h>

namespace py = pybind11;

namespace torch::autograd {
PySavedVariableHooks::PySavedVariableHooks(
    // NOLINTNEXTLINE(cppcoreguidelines-rvalue-reference-param-not-moved)
    py::function&& pack_hook,
    // NOLINTNEXTLINE(cppcoreguidelines-rvalue-reference-param-not-moved)
    py::function&& unpack_hook)
    : // steals the reference
      pack_hook_(
          std::in_place,
          std::move(pack_hook).release().ptr(),
          getPyInterpreter()),
      unpack_hook_(
          std::in_place,
          std::move(unpack_hook).release().ptr(),
          getPyInterpreter()) {}

// We don't use pybind for call_pack_hook and call_unpack_hook to avoid
// https://github.com/pytorch/pytorch/issues/34172
void PySavedVariableHooks::call_pack_hook(const at::Tensor& tensor) {
  py::gil_scoped_acquire acquire;
  THPObjectPtr obj(THPVariable_Wrap(tensor));
  THPObjectPtr packed(PyObject_CallFunctionObjArgs(
      pack_hook_->ptr(getPyInterpreter()), obj.get(), nullptr));
  TORCH_CHECK_PYTHON(packed);
  data_.emplace(packed.release(), getPyInterpreter());
  // obj is decrefed on exit, packed's reference is stolen by data_
}

at::Tensor PySavedVariableHooks::call_unpack_hook() {
  py::gil_scoped_acquire acquire;
  THPObjectPtr res(PyObject_CallFunctionObjArgs(
      unpack_hook_->ptr(getPyInterpreter()),
      data().ptr(getPyInterpreter()),
      nullptr));
  TORCH_CHECK_PYTHON(res);
  TORCH_CHECK_TYPE(
      THPVariable_Check(res),
      "Output of saved tensor unpack_hook expected to be a Tensor but got result of type ",
      THPUtils_typename(res));
  return THPVariable_Unpack(res);
  // res is decrefed on exit
}

bool PySavedVariableHooks::recomputes_forward_grad() const {
  py::gil_scoped_acquire acquire;
  auto* pack = pack_hook_->ptr(getPyInterpreter());
  // Only checkpoint's forward pack function sets this private marker.
  if (!PyFunction_Check(pack)) {
    return false;
  }
  return py::getattr(
             py::handle(pack), "_checkpoint_recomputes_forward_grad", py::none())
      .is(py::bool_(true));
}

std::optional<std::pair<c10::SafePyObject, c10::SafePyObject>>
PySavedVariableHooks::retrieve_unpack_hook_data() const {
  return std::make_pair(*unpack_hook_, data());
}

std::optional<c10::SafePyObject> PySavedVariableHooks::retrieve_unpack_hook()
    const {
  return unpack_hook_;
}

void PyDefaultSavedVariableHooks::push_hooks(
    py::function& pack_hook,
    py::function& unpack_hook) {
  at::SavedTensorDefaultHooks::lazy_initialize();
  at::SavedTensorDefaultHooks::push_hooks(
      c10::SafePyObject(pack_hook.release().ptr(), getPyInterpreter()),
      c10::SafePyObject(unpack_hook.release().ptr(), getPyInterpreter()));
}

void PyDefaultSavedVariableHooks::pop_hooks() {
  auto [pack_hook, unpack_hook] = at::SavedTensorDefaultHooks::pop_hooks();
  TORCH_INTERNAL_ASSERT(
      pack_hook.ptr(getPyInterpreter()) != nullptr &&
      unpack_hook.ptr(getPyInterpreter()) != nullptr);
}

std::unique_ptr<SavedVariableHooks> PyDefaultSavedVariableHooks::get_hooks() {
  auto out = at::SavedTensorDefaultHooks::get_hooks();
  if (!out.has_value()) {
    return nullptr;
  }
  auto [pack_hook, unpack_hook] = *out;
  py::gil_scoped_acquire gil;
  py::function pack_hook_ =
      py::reinterpret_steal<py::function>(pack_hook.release());
  py::function unpack_hook_ =
      py::reinterpret_steal<py::function>(unpack_hook.release());
  return std::make_unique<PySavedVariableHooks>(
      std::move(pack_hook_), std::move(unpack_hook_));
}

} // namespace torch::autograd
