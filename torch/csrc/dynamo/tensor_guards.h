#pragma once

#include <c10/core/SymInt.h>
#include <c10/core/SymIntArrayRef.h>
#include <torch/csrc/python_headers.h>

#include <optional>
#include <string>
#include <vector>

namespace torch::dynamo {

std::string format_tensor_type_mismatch(
    const std::string& tensor_name,
    PyTypeObject* expected_type,
    PyTypeObject* actual_type);

std::vector<std::optional<c10::SymInt>> wrapIntegersInOptional(
    const c10::SymIntArrayRef& intArray);

std::vector<std::optional<c10::SymInt>> pyListToVecOptInt(PyObject* pyList);

// Adds the TensorGuards type, which checks a tuple of tensors at once, to
// `module`. Returns false with a Python error set on failure.
bool add_tensor_guards_type(PyObject* module);

} // namespace torch::dynamo
