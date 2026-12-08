#include <c10/util/Exception.h>
#include <pybind11/pybind11.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/autograd/python_anomaly_mode.h>
#include <torch/csrc/autograd/python_cpp_function.h>
#include <torch/csrc/python_headers.h>
#include <torch/csrc/utils/object_ptr.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/utils/python_strings.h>

namespace torch::autograd {

void PyAnomalyMetadata::store_stack() {
  pybind11::gil_scoped_acquire gil;
  THPObjectPtr mod(PyImport_ImportModule("torch.fx.traceback"));
  TORCH_CHECK_PYTHON(mod);

  THPObjectPtr list(PyObject_CallMethod(mod.get(), "format_stack", ""));
  TORCH_CHECK_PYTHON(list);

  TORCH_CHECK_PYTHON(
      !PyDict_SetItemString(dict(), ANOMALY_TRACE_KEY, list.get()));
}

void PyAnomalyMetadata::print_stack(
    const std::string& current_node_name,
    bool is_warning) {
  pybind11::gil_scoped_acquire gil;
  if (!PyDict_Check(dict())) {
    TORCH_CHECK(false, "Anomaly metadata is not a python dictionary.");
  }
  PyObject* trace_stack_ptr = nullptr;
  TORCH_CHECK_PYTHON(
      PyDict_GetItemStringRef(dict(), ANOMALY_TRACE_KEY, &trace_stack_ptr) >=
      0);
  THPObjectPtr trace_stack(trace_stack_ptr);
  _print_stack(trace_stack.get(), current_node_name, false, is_warning);
  PyObject* pyparent_ptr = nullptr;
  TORCH_CHECK_PYTHON(
      PyDict_GetItemStringRef(dict(), ANOMALY_PARENT_KEY, &pyparent_ptr) >= 0);
  THPObjectPtr pyparent(pyparent_ptr);

  // if there is no "parent_" in metadata, then it means this metadata's node
  // is the root and stop printing the traceback
  while (pyparent) {
    THPObjectPtr parent_metadata(
        PyObject_GetAttrString(pyparent.get(), "metadata"));
    TORCH_CHECK_PYTHON(parent_metadata);
    THPObjectPtr parent_name_pyobj(
        PyObject_CallMethod(pyparent.get(), "name", ""));
    TORCH_CHECK_PYTHON(parent_name_pyobj);
    const char* parent_name_char = PyUnicode_AsUTF8(parent_name_pyobj.get());
    TORCH_CHECK_PYTHON(parent_name_char);
    const std::string parent_name(parent_name_char);
    PyObject* parent_stack_ptr = nullptr;
    TORCH_CHECK_PYTHON(
        PyDict_GetItemStringRef(
            parent_metadata.get(), ANOMALY_TRACE_KEY, &parent_stack_ptr) >= 0);
    THPObjectPtr parent_stack(parent_stack_ptr);
    _print_stack(parent_stack.get(), parent_name, true, is_warning);
    // get the parent of this node, if this node is a root, pyparent is simply
    // null
    PyObject* next_parent_ptr = nullptr;
    TORCH_CHECK_PYTHON(
        PyDict_GetItemStringRef(
            parent_metadata.get(), ANOMALY_PARENT_KEY, &next_parent_ptr) >= 0);
    pyparent = THPObjectPtr(next_parent_ptr);
  }
}

void PyAnomalyMetadata::assign_parent(
    const c10::intrusive_ptr<Node>& parent_node) {
  // assign the python object of parent_node in metadata["parent_"]
  // if parent_node is nullptr, then do nothing (it can mean that "parent_" key
  // is not in metadata)

  pybind11::gil_scoped_acquire gil;
  if (!parent_node)
    return;

  THPObjectPtr parent_node_(functionToPyObject(parent_node));
  TORCH_CHECK_PYTHON(parent_node_);
  TORCH_CHECK_PYTHON(
      !PyDict_SetItemString(dict(), ANOMALY_PARENT_KEY, parent_node_.get()));
}

void _print_stack(
    PyObject* stack,
    const std::string& current_node_name,
    bool is_parent,
    bool is_warning) {
  if (!stack) {
    TORCH_WARN(
        is_warning ? "Warning detected in " : "Error detected in ",
        current_node_name,
        ". ",
        "No forward pass information available. Enable detect anomaly "
        "during forward pass for more information.");
    return;
  }

  THPObjectPtr empty_string(PyUnicode_FromString(""));
  TORCH_CHECK_PYTHON(empty_string);

  // stack is a list of Python strings ending with newlines. Use join to convert
  // to a single string.
  THPObjectPtr msg(PyUnicode_Join(empty_string, stack));
  TORCH_CHECK_PYTHON(msg);

  if (!is_parent) {
    TORCH_WARN(
        is_warning ? "Warning detected in " : "Error detected in ",
        current_node_name,
        ". ",
        is_warning ? "Traceback of forward call that caused the warning:\n"
                   : "Traceback of forward call that caused the error:\n",
        THPUtils_unpackString(msg.get()));
  } else {
    TORCH_WARN(
        "\n\n",
        "Previous calculation was induced by ",
        current_node_name,
        ". "
        "Traceback of forward call that induced the previous calculation:\n",
        THPUtils_unpackString(msg.get()));
  }
}

} // namespace torch::autograd
