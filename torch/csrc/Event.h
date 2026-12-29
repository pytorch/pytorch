#ifndef THP_EVENT_INC
#define THP_EVENT_INC

#include <c10/core/Event.h>
#include <torch/csrc/Export.h>
#include <torch/csrc/python_headers.h>

struct TORCH_PYTHON_API THPEvent {
  PyObject_HEAD
  c10::Event event;
  PyObject* weakreflist;
};
TORCH_PYTHON_API extern PyTypeObject* THPEventClass;
TORCH_PYTHON_API extern PyTypeObject THPEventType;

TORCH_PYTHON_API void THPEvent_init(PyObject* module);
TORCH_PYTHON_API void THPEvent_dealloc_common(THPEvent* self);
TORCH_PYTHON_API PyObject* THPEvent_new(
    c10::DeviceType device_type,
    c10::EventFlag flag);
inline bool THPEvent_Check(PyObject* obj) {
  return THPEventClass && PyObject_IsInstance(obj, (PyObject*)THPEventClass);
}

// True for torch.Event and its Python subclasses (e.g. torch.mps.Event), whose
// native event is THPEvent::event. False for C++ subclasses like
// torch.cuda.Event, which keep their native event elsewhere.
inline bool THPEvent_CheckBase(PyObject* obj) {
  if (!THPEvent_Check(obj)) {
    return false;
  }
  PyTypeObject* type = Py_TYPE(obj);
  while (type->tp_flags & Py_TPFLAGS_HEAPTYPE) {
    type = type->tp_base;
  }
  return type == THPEventClass;
}

#endif // THP_EVENT_INC
