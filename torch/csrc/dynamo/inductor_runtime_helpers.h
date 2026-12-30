#pragma once

#include <torch/csrc/python_headers.h>

namespace torch::dynamo {

// Adds what Inductor's generated code uses at runtime to `module`, which is
// torch._C._dynamo.guards: functions (tensor allocation, size/stride and
// alignment checks), and the _torchinductor_* attributes, which are addresses
// of C++ functions as integers, for generated C++ code that can't link to them.
// Returns false with a Python error set on failure.
bool add_inductor_runtime_helpers(PyObject* module);

} // namespace torch::dynamo
