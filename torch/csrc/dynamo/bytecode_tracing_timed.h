#pragma once
#include <torch/csrc/python_headers.h>

namespace torch::dynamo {
// torch._C._dynamo.bytecode_tracing_timed
PyObject* torch_c_dynamo_bytecode_tracing_timed_init();
} // namespace torch::dynamo
