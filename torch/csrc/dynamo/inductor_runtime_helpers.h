#pragma once

#include <torch/csrc/python_headers.h>

namespace torch::dynamo {

// Adds the functions that Inductor's generated code calls at runtime (tensor
// allocation, size/stride and alignment checks) to `module`, which is
// torch._C._dynamo.guards. Returns false with a Python error set on failure.
bool add_inductor_runtime_helpers(PyObject* module);

} // namespace torch::dynamo
