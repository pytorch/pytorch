#include <torch/csrc/PyObjectConversion.h>

#include <c10/util/Exception.h>

namespace torch::detail {

namespace {

// Error message shared by all no-op entry points.
constexpr const char* kNoImplMsg =
    "Using APIs relating to conversion between a Python object and its "
    "torch::stable equivalent requires libtorch_python to be loaded (e.g. "
    "`import torch` in the running process). This process linked only "
    "libtorch.";

// Default implementation used until libtorch_python registers the real one.
// Mirrors NoopPyInterpreterVTable: calling a method is a hard error rather than
// silent misbehavior.
struct NoopPyObjectConversion final : PyObjectConversionInterface {
  bool is_tensor_pyobject(PyObject* /*obj*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }

#ifdef USE_DISTRIBUTED
  std::shared_ptr<c10d::ProcessGroup> process_group_from_pyobject(
      PyObject* /*obj*/) const override {
    TORCH_CHECK(
        false, "torch_process_group_from_pyobject requires libtorch_python");
  }
#endif
  at::Tensor tensor_from_pyobject(PyObject* /*obj*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  PyObject* tensor_to_pyobject(const at::Tensor& /*t*/, PyObject* /*py_type*/)
      const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  at::ScalarType dtype_from_pyobject(PyObject* /*obj*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  PyObject* dtype_to_pyobject(at::ScalarType /*dtype*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  at::Device device_from_pyobject(PyObject* /*obj*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  PyObject* device_to_pyobject(const at::Device& /*device*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  at::Layout layout_from_pyobject(PyObject* /*obj*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  PyObject* layout_to_pyobject(at::Layout /*layout*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  at::MemoryFormat memory_format_from_pyobject(
      PyObject* /*obj*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  PyObject* memory_format_to_pyobject(
      at::MemoryFormat /*memory_format*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  bool bool_from_pyobject(PyObject* /*obj*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  PyObject* bool_to_pyobject(bool /*value*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  int64_t int64_from_pyobject(PyObject* /*obj*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  PyObject* int64_to_pyobject(int64_t /*value*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  double double_from_pyobject(PyObject* /*obj*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  PyObject* double_to_pyobject(double /*value*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  std::string string_from_pyobject(PyObject* /*obj*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  PyObject* string_to_pyobject(std::string_view /*str*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  bool is_none_pyobject(PyObject* /*obj*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  PyObject* new_none_pyobject() const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  void decref_pyobject(PyObject* /*obj*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  size_t sequence_size_pyobject(PyObject* /*obj*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  PyObject* sequence_get_item_pyobject(PyObject* /*obj*/, size_t /*index*/)
      const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  PyObject* new_list_pyobject(PyObject* const* /*items*/, size_t /*length*/)
      const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  at::Generator generator_from_pyobject(PyObject* /*obj*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
  PyObject* generator_to_pyobject(
      const at::Generator& /*generator*/) const override {
    TORCH_CHECK(false, kNoImplMsg);
  }
};

const NoopPyObjectConversion noop_impl;
const PyObjectConversionInterface* g_impl = &noop_impl;

} // namespace

void setPyObjectConversionImpl(const PyObjectConversionInterface* impl) {
  g_impl = (impl != nullptr) ? impl : &noop_impl;
}

const PyObjectConversionInterface& getPyObjectConversionImpl() {
  return *g_impl;
}

} // namespace torch::detail
