#include <pybind11/pybind11.h>
#include <torch/csrc/Device.h>
#include <torch/csrc/Stream.h>
#include <torch/csrc/THP.h>
#include <torch/csrc/cuda/Event.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/utils/pycfunction_helpers.h>
#include <torch/csrc/utils/python_arg_parser.h>

PyObject* THCPEventClass = nullptr;

static PyObject* THCPEvent_pynew(
    PyTypeObject* type,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  unsigned char enable_timing = 0;
  unsigned char blocking = 0;
  unsigned char interprocess = 0;
  unsigned char external = 0;

  // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
  constexpr const char* kwlist[] = {
      "enable_timing", "blocking", "interprocess", "external", nullptr};
  if (!PyArg_ParseTupleAndKeywords(
          args,
          kwargs,
          "|bbbb",
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
          const_cast<char**>(kwlist),
          &enable_timing,
          &blocking,
          &interprocess,
          &external)) {
    return nullptr;
  }

  THPObjectPtr ptr(type->tp_alloc(type, 0));
  if (!ptr) {
    return nullptr;
  }

  THCPEvent* self = (THCPEvent*)ptr.get();
  unsigned int flags = (blocking ? cudaEventBlockingSync : cudaEventDefault) |
      (enable_timing ? cudaEventDefault : cudaEventDisableTiming) |
      (interprocess ? cudaEventInterprocess : cudaEventDefault) |
      (external ? cudaEventExternal : cudaEventDefault);

  new (&self->cuda_event) at::cuda::CUDAEvent(flags);

  return (PyObject*)ptr.release();
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPEvent_from_ipc_handle(
    PyObject* _type,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  auto type = (PyTypeObject*)_type;

  static torch::PythonArgParser parser({
      "from_ipc_handle(Device device, std::string ipc_handle)",
  });
  torch::ParsedArgs<2> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);

  at::Device device = r.device(0);
  std::string handle_string = r.string(1);

  TORCH_CHECK(
      handle_string.size() == sizeof(cudaIpcEventHandle_t),
      "cudaIpcEventHandle_t expects byte-like object of size ",
      sizeof(cudaIpcEventHandle_t),
      ", but got ",
      handle_string.size());
  TORCH_CHECK(
      device.type() == at::kCUDA,
      "Event can only be created on "
      "CUDA devices, but got device type ",
      device.type())

  THPObjectPtr ptr(type->tp_alloc(type, 0));
  if (!ptr) {
    return nullptr;
  }
  THCPEvent* self = (THCPEvent*)ptr.get();

  cudaIpcEventHandle_t handle{};
  std::memcpy(&handle, handle_string.c_str(), handle_string.size());
  new (&self->cuda_event) at::cuda::CUDAEvent(device.index(), &handle);

  return (PyObject*)ptr.release();
  END_HANDLE_TH_ERRORS
}

static void THCPEvent_dealloc(THCPEvent* self) {
  {
    pybind11::gil_scoped_release no_gil{};
    self->cuda_event.~CUDAEvent();
  }
  THPEvent_dealloc_common(reinterpret_cast<THPEvent*>(self));
}

static PyObject* THCPEvent_get_cuda_event(THCPEvent* self, void* /*unused*/) {
  HANDLE_TH_ERRORS
  return PyLong_FromVoidPtr(self->cuda_event.event());
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPEvent_get_device(THCPEvent* self, void* /*unused*/) {
  HANDLE_TH_ERRORS
  std::optional<at::Device> device = self->cuda_event.device();
  if (!device) {
    Py_RETURN_NONE;
  }
  return THPDevice_New(device.value());
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPEvent_record(PyObject* _self, PyObject* _stream) {
  HANDLE_TH_ERRORS {
    auto self = (THCPEvent*)_self;
    TORCH_CHECK(
        THPStream_Check(_stream),
        "expected stream to be a torch.Stream or torch.cuda.Stream object");
    auto stream = (THPStream*)_stream;
    c10::cuda::CUDAStream cuda_stream =
        c10::cuda::CUDAStream(c10::Stream::unpack3(
            stream->stream_id,
            static_cast<c10::DeviceIndex>(stream->device_index),
            static_cast<c10::DeviceType>(stream->device_type)));
    pybind11::gil_scoped_release no_gil{};
    self->cuda_event.record(cuda_stream);
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPEvent_wait(PyObject* _self, PyObject* _stream) {
  HANDLE_TH_ERRORS {
    auto self = (THCPEvent*)_self;
    TORCH_CHECK(
        THPStream_Check(_stream),
        "expected stream to be a torch.Stream or torch.cuda.Stream object");
    auto stream = (THPStream*)_stream;
    c10::cuda::CUDAStream cuda_stream =
        c10::cuda::CUDAStream(c10::Stream::unpack3(
            stream->stream_id,
            static_cast<c10::DeviceIndex>(stream->device_index),
            static_cast<c10::DeviceType>(stream->device_type)));
    pybind11::gil_scoped_release no_gil{};
    self->cuda_event.block(cuda_stream);
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPEvent_query(PyObject* _self, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  auto self = (THCPEvent*)_self;
  return PyBool_FromLong(self->cuda_event.query());
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPEvent_elapsed_time(PyObject* _self, PyObject* _other) {
  HANDLE_TH_ERRORS
  auto self = (THCPEvent*)_self;
  TORCH_CHECK(
      THCPEvent_Check(_other),
      "expected other to be a torch.cuda.Event object");
  auto other = (THCPEvent*)_other;
  return PyFloat_FromDouble(self->cuda_event.elapsed_time(other->cuda_event));
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPEvent_synchronize(PyObject* _self, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS {
    auto self = (THCPEvent*)_self;
    pybind11::gil_scoped_release no_gil{};
    self->cuda_event.synchronize();
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPEvent_ipc_handle(PyObject* _self, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  auto self = (THCPEvent*)_self;
  cudaIpcEventHandle_t handle{};
  self->cuda_event.ipc_handle(&handle);
  return PyBytes_FromStringAndSize((const char*)&handle, sizeof(handle));
  END_HANDLE_TH_ERRORS
}

// NOLINTNEXTLINE(*c-arrays*, *global-variables)
static struct PyGetSetDef THCPEvent_properties[] = {
    {.name = "device",
     .get = (getter)THCPEvent_get_device,
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "cuda_event",
     .get = (getter)THCPEvent_get_cuda_event,
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "event_id",
     .get = (getter)THCPEvent_get_cuda_event,
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = nullptr}};

// NOLINTNEXTLINE(*c-arrays*, *global-variables)
static PyMethodDef THCPEvent_methods[] = {
    {.ml_name = (char*)"from_ipc_handle",
     .ml_meth = castPyCFunctionWithKeywords(THCPEvent_from_ipc_handle),
     .ml_flags = METH_CLASS | METH_VARARGS | METH_KEYWORDS,
     .ml_doc = nullptr},
    {.ml_name = (char*)"record",
     .ml_meth = THCPEvent_record,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = (char*)"wait",
     .ml_meth = THCPEvent_wait,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = (char*)"query",
     .ml_meth = THCPEvent_query,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = (char*)"elapsed_time",
     .ml_meth = THCPEvent_elapsed_time,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = (char*)"synchronize",
     .ml_meth = THCPEvent_synchronize,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = (char*)"ipc_handle",
     .ml_meth = THCPEvent_ipc_handle,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = nullptr}};

PyTypeObject THCPEventType = {
    .ob_base =PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "torch._C._CudaEventBase", /* tp_name */
    .tp_basicsize = sizeof(THCPEvent), /* tp_basicsize */
    .tp_itemsize = 0, /* tp_itemsize */
    .tp_dealloc = (destructor)THCPEvent_dealloc, /* tp_dealloc */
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
    .tp_methods = THCPEvent_methods, /* tp_methods */
    .tp_members = nullptr, /* tp_members */
    .tp_getset = THCPEvent_properties, /* tp_getset */
    .tp_base = nullptr, /* tp_base */
    .tp_dict = nullptr, /* tp_dict */
    .tp_descr_get = nullptr, /* tp_descr_get */
    .tp_descr_set = nullptr, /* tp_descr_set */
    .tp_dictoffset = 0, /* tp_dictoffset */
    .tp_init = nullptr, /* tp_init */
    .tp_alloc = nullptr, /* tp_alloc */
    .tp_new = THCPEvent_pynew, /* tp_new */
};

void THCPEvent_init(PyObject* module) {
  TORCH_CHECK(THPEventClass, "THPEvent has not been initialized yet.");
  Py_INCREF(THPEventClass);
  THCPEventType.tp_base = THPEventClass;
  THCPEventClass = (PyObject*)&THCPEventType;
  TORCH_CHECK_PYTHON(PyType_Ready(&THCPEventType) >= 0);
  Py_INCREF(&THCPEventType);
  TORCH_CHECK_PYTHON(
      PyModule_AddObject(module, "_CudaEventBase", (PyObject*)&THCPEventType) >=
      0);
}
