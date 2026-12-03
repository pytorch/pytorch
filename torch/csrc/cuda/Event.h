#ifndef THCP_EVENT_INC
#define THCP_EVENT_INC

#include <ATen/cuda/CUDAEvent.h>
#include <torch/csrc/Event.h>
#include <torch/csrc/python_headers.h>

struct THCPEvent : THPEvent {
  at::cuda::CUDAEvent cuda_event;
};
extern PyObject* THCPEventClass;

void THCPEvent_init(PyObject* module);

inline bool THCPEvent_Check(PyObject* obj) {
  if (!THCPEventClass) {
    return false;
  }
  int result = PyObject_IsInstance(obj, (PyObject*)THCPEventClass);
  TORCH_CHECK_PYTHON(result != -1);
  return result == 1;
}

#endif // THCP_EVENT_INC
