#pragma once

#include <torch/csrc/python_headers.h>

namespace torch::distributed::rdma {

PyMethodDef* python_functions();

} // namespace torch::distributed::rdma
