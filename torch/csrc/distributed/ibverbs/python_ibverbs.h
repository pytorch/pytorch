#pragma once

#include <torch/csrc/python_headers.h>

namespace torch::distributed::ibverbs {

PyMethodDef* python_functions();

} // namespace torch::distributed::ibverbs
