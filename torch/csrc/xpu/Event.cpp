#include <pybind11/pybind11.h>
#include <torch/csrc/Device.h>
#include <torch/csrc/Stream.h>
#include <torch/csrc/THP.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/utils/pycfunction_helpers.h>
#include <torch/csrc/utils/python_arg_parser.h>
#include <torch/csrc/xpu/Event.h>
#include <torch/csrc/xpu/Module.h>

#include <structmember.h>

PyObject* THXPEventClass = nullptr;

static PyObject* THXPEvent_pynew(
    PyTypeObject* type,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  unsigned char enable_timing = 0;
  unsigned char interprocess = 0;

  // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
  constexpr const char* kwlist[] = {"enable_timing", "interprocess", nullptr};
  if (!PyArg_ParseTupleAndKeywords(
          args,
          kwargs,
          "|bb",
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
          const_cast<char**>(kwlist),
          &enable_timing,
          &interprocess)) {
    return nullptr;
  }

  THPObjectPtr ptr(type->tp_alloc(type, 0));
  if (!ptr) {
    return nullptr;
  }

  THXPEvent* self = (THXPEvent*)ptr.get();

  new (&self->xpu_event) at::xpu::XPUEvent(enable_timing, interprocess);

  return (PyObject*)ptr.release();
  END_HANDLE_TH_ERRORS
}

static void THXPEvent_dealloc(THXPEvent* self) {
  {
    pybind11::gil_scoped_release no_gil{};
    self->xpu_event.~XPUEvent();
  }
  THPEvent_dealloc_common(reinterpret_cast<THPEvent*>(self));
}

static PyObject* THXPEvent_get_sycl_event(THXPEvent* self, void* unused) {
  HANDLE_TH_ERRORS
  return PyLong_FromVoidPtr(&self->xpu_event.event());
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPEvent_get_device(THXPEvent* self, void* unused) {
  HANDLE_TH_ERRORS
  std::optional<at::Device> device = self->xpu_event.device();
  if (!device) {
    Py_RETURN_NONE;
  }
  return THPDevice_New(device.value());
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPEvent_record(PyObject* _self, PyObject* _stream) {
  HANDLE_TH_ERRORS
  auto* self = (THXPEvent*)_self;
  TORCH_CHECK(
      THPStream_Check(_stream),
      "expected stream to be a torch.Stream or torch.xpu.Stream object");
  auto* stream = (THPStream*)_stream;
  c10::xpu::XPUStream xpu_stream = c10::xpu::XPUStream(c10::Stream::unpack3(
      stream->stream_id,
      static_cast<c10::DeviceIndex>(stream->device_index),
      static_cast<c10::DeviceType>(stream->device_type)));
  self->xpu_event.record(xpu_stream);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPEvent_wait(PyObject* _self, PyObject* _stream) {
  HANDLE_TH_ERRORS
  auto* self = (THXPEvent*)_self;
  TORCH_CHECK(
      THPStream_Check(_stream),
      "expected stream to be a torch.Stream or torch.xpu.Stream object");
  auto* stream = (THPStream*)_stream;
  c10::xpu::XPUStream xpu_stream = c10::xpu::XPUStream(c10::Stream::unpack3(
      stream->stream_id,
      static_cast<c10::DeviceIndex>(stream->device_index),
      static_cast<c10::DeviceType>(stream->device_type)));
  self->xpu_event.block(xpu_stream);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPEvent_query(PyObject* _self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  auto* self = (THXPEvent*)_self;
  return PyBool_FromLong(self->xpu_event.query());
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPEvent_elapsed_time(PyObject* _self, PyObject* _other) {
  HANDLE_TH_ERRORS
  auto* self = (THXPEvent*)_self;
  TORCH_CHECK(
      THXPEvent_Check(_other), "expected other to be a torch.xpu.Event object");
  auto* other = (THXPEvent*)_other;
  return PyFloat_FromDouble(self->xpu_event.elapsed_time(other->xpu_event));
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPEvent_synchronize(PyObject* _self, PyObject* noargs) {
  HANDLE_TH_ERRORS {
    pybind11::gil_scoped_release no_gil;
    auto* self = (THXPEvent*)_self;
    self->xpu_event.synchronize();
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPEvent_ipc_handle(PyObject* _self, PyObject* noargs) {
  HANDLE_TH_ERRORS
#if SYCL_COMPILER_VERSION >= 20260200
  auto self = (THXPEvent*)_self;
  sycl::ext::oneapi::experimental::ipc::handle_data_t handle =
      self->xpu_event.ipc_handle();
  return PyBytes_FromStringAndSize(
      reinterpret_cast<const char*>(handle.data()),
      static_cast<Py_ssize_t>(handle.size()));
#else
  TORCH_CHECK(false, "XPU IPC events require SYCL compiler 2026.2 or later.");
#endif
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPEvent_from_ipc_handle(
    PyObject* _type,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
#if SYCL_COMPILER_VERSION >= 20260200
  auto type = (PyTypeObject*)_type;

  static torch::PythonArgParser parser({
      "from_ipc_handle(Device device, std::string ipc_handle)",
  });
  torch::ParsedArgs<2> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);

  at::Device device = r.device(0);
  std::string handle_string = r.string(1);

  TORCH_CHECK(
      device.type() == at::kXPU,
      "Event can only be created on "
      "XPU devices, but got device type ",
      device.type())

  THPObjectPtr ptr(type->tp_alloc(type, 0));
  if (!ptr) {
    return nullptr;
  }

  THXPEvent* self = (THXPEvent*)ptr.get();

  const auto* data = reinterpret_cast<const std::byte*>(handle_string.data());
  sycl::ext::oneapi::experimental::ipc::handle_data_t handle(
      data, data + handle_string.size());
  new (&self->xpu_event) at::xpu::XPUEvent(device.index(), handle);

  return (PyObject*)ptr.release();
#else
  TORCH_CHECK(false, "XPU IPC events require SYCL compiler 2026.2 or later.");
#endif
  END_HANDLE_TH_ERRORS
}

// NOLINTNEXTLINE(*c-arrays*, *global-variables)
static struct PyGetSetDef THXPEvent_properties[] = {
    {.name = "device",
     .get = (getter)THXPEvent_get_device,
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "sycl_event",
     .get = (getter)THXPEvent_get_sycl_event,
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "event_id",
     .get = (getter)THXPEvent_get_sycl_event,
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = nullptr}};

// NOLINTNEXTLINE(*c-arrays*, *global-variables)
static PyMethodDef THXPEvent_methods[] = {
    {.ml_name = (char*)"record",
     .ml_meth = THXPEvent_record,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = (char*)"wait",
     .ml_meth = THXPEvent_wait,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = (char*)"query",
     .ml_meth = THXPEvent_query,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = (char*)"elapsed_time",
     .ml_meth = THXPEvent_elapsed_time,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = (char*)"synchronize",
     .ml_meth = THXPEvent_synchronize,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = (char*)"ipc_handle",
     .ml_meth = THXPEvent_ipc_handle,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = (char*)"from_ipc_handle",
     .ml_meth = castPyCFunctionWithKeywords(THXPEvent_from_ipc_handle),
     .ml_flags = METH_CLASS | METH_VARARGS | METH_KEYWORDS,
     .ml_doc = nullptr},
    {.ml_name = nullptr}};

static PyTypeObject THXPEventType = {
    .ob_base =PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "torch._C._XpuEventBase", /* tp_name */
    .tp_basicsize = sizeof(THXPEvent), /* tp_basicsize */
    .tp_itemsize = 0, /* tp_itemsize */
    .tp_dealloc = (destructor)THXPEvent_dealloc, /* tp_dealloc */
    .tp_vectorcall_offset = 0, /* tp_vectorcall_offset */
    .tp_getattr = nullptr, /* tp_getattr */
    .tp_setattr = nullptr, /* tp_setattr */
    .tp_as_async = nullptr, /* tp_reserved */
    .tp_repr = nullptr, /* tp_repr */
    .tp_as_number = nullptr, /* tp_as_number */
    .tp_as_sequence = nullptr, /* tp_as_sequence */
    .tp_as_mapping = nullptr, /* tp_as_mapping */
    .tp_hash = nullptr, /* tp_hash  */
    .tp_call = nullptr, /* tp_call */
    .tp_str = nullptr, /* tp_str */
    .tp_getattro = nullptr, /* tp_getattro */
    .tp_setattro = nullptr, /* tp_setattro */
    .tp_as_buffer = nullptr, /* tp_as_buffer */
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, /* tp_flags */
    .tp_doc = nullptr, /* tp_doc */
    .tp_traverse = nullptr, /* tp_traverse */
    .tp_clear = nullptr, /* tp_clear */
    .tp_richcompare = nullptr, /* tp_richcompare */
    .tp_weaklistoffset =
        0, /* tp_weaklistoffset (inherited from THPEventType via tp_base) */
    .tp_iter = nullptr, /* tp_iter */
    .tp_iternext = nullptr, /* tp_iternext */
    .tp_methods = THXPEvent_methods, /* tp_methods */
    .tp_members = nullptr, /* tp_members */
    .tp_getset = THXPEvent_properties, /* tp_getset */
    .tp_base = nullptr, /* tp_base */
    .tp_dict = nullptr, /* tp_dict */
    .tp_descr_get = nullptr, /* tp_descr_get */
    .tp_descr_set = nullptr, /* tp_descr_set */
    .tp_dictoffset = 0, /* tp_dictoffset */
    .tp_init = nullptr, /* tp_init */
    .tp_alloc = nullptr, /* tp_alloc */
    .tp_new = THXPEvent_pynew, /* tp_new */
};

void THXPEvent_init(PyObject* module) {
  TORCH_CHECK(THPEventClass, "THPEvent has not been initialized yet.");
  Py_INCREF(THPEventClass);
  THXPEventType.tp_base = THPEventClass;
  THXPEventClass = (PyObject*)&THXPEventType;
  TORCH_CHECK_PYTHON(PyType_Ready(&THXPEventType) >= 0);
  Py_INCREF(&THXPEventType);
  TORCH_CHECK_PYTHON(
      PyModule_AddObject(module, "_XpuEventBase", (PyObject*)&THXPEventType) >=
      0);
}
