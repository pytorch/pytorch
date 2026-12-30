#include <pybind11/pybind11.h>
#include <torch/csrc/THP.h>
#include <torch/csrc/cuda/Stream.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/utils/python_numbers.h>

#include <structmember.h>

PyObject* THCPStreamClass = nullptr;

static PyObject* THCPStream_pynew(
    PyTypeObject* type,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS

  const auto current_device = c10::cuda::current_device();

  int priority = 0;
  int64_t stream_id = 0;
  int64_t device_index = 0;
  int64_t device_type = 0;
  // stream_ptr is parsed as a Python object (default Py_None) rather than a
  // raw uint64_t so we can distinguish "kwarg omitted" from "kwarg explicitly
  // set to 0". The legacy "|iLLLK" format collapsed those two cases and
  // caused ExternalStream(0) to land in getStreamFromPool.
  PyObject* stream_ptr_obj = Py_None;

  // NOLINTNEXTLINE(modernize-avoid-c-arrays,cppcoreguidelines-avoid-c-arrays)
  constexpr const char* kwlist[] = {
      "priority",
      "stream_id",
      "device_index",
      "device_type",
      "stream_ptr",
      nullptr};
  if (!PyArg_ParseTupleAndKeywords(
          args,
          kwargs,
          "|iLLLO",
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
          const_cast<char**>(kwlist),
          &priority,
          &stream_id,
          &device_index,
          &device_type,
          &stream_ptr_obj)) {
    return nullptr;
  }

  const bool stream_ptr_provided = (stream_ptr_obj != Py_None);
  uint64_t stream_ptr = 0;
  if (stream_ptr_provided) {
    TORCH_CHECK(
        PyLong_Check(stream_ptr_obj),
        "stream_ptr must be an int or None, got ",
        Py_TYPE(stream_ptr_obj)->tp_name);
    stream_ptr = PyLong_AsUnsignedLongLong(stream_ptr_obj);
    if (PyErr_Occurred()) {
      return nullptr;
    }
  }

  THPObjectPtr ptr(type->tp_alloc(type, 0));
  if (!ptr) {
    return nullptr;
  }

  if (stream_ptr_provided) {
    TORCH_CHECK(
        priority == 0, "Priority was explicitly set for an external stream")
  }
  at::cuda::CUDAStream stream = (stream_id || device_index || device_type)
      ? at::cuda::CUDAStream::unpack3(
            stream_id,
            static_cast<c10::DeviceIndex>(device_index),
            static_cast<c10::DeviceType>(device_type))
      : stream_ptr_provided ? at::cuda::getStreamFromExternal(
                                  // NOLINTNEXTLINE(performance-no-int-to-ptr)
                                  reinterpret_cast<cudaStream_t>(stream_ptr),
                                  current_device)
                            : at::cuda::getStreamFromPool(priority);

  THCPStream* self = (THCPStream*)ptr.get();
  self->stream_id = static_cast<int64_t>(stream.id());
  // NOLINTNEXTLINE(bugprone-signed-char-misuse)
  self->device_index = static_cast<int64_t>(stream.device_index());
  self->device_type = static_cast<int64_t>(stream.device_type());
  new (&self->cuda_stream) at::cuda::CUDAStream(stream);

  return (PyObject*)ptr.release();
  END_HANDLE_TH_ERRORS
}

static void THCPStream_dealloc(THCPStream* self) {
  self->cuda_stream.~CUDAStream();
  THPStream_dealloc_common(reinterpret_cast<THPStream*>(self));
}

static PyObject* THCPStream_get_cuda_stream(
    THCPStream* self,
    void* /*unused*/) {
  HANDLE_TH_ERRORS
  return PyLong_FromVoidPtr(self->cuda_stream.stream());
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPStream_get_priority(THCPStream* self, void* /*unused*/) {
  HANDLE_TH_ERRORS
  return THPUtils_packInt64(self->cuda_stream.priority());
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPStream_priority_range(
    PyObject* /*_unused*/,
    PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  auto [least_priority, greatest_priority] =
      at::cuda::CUDAStream::priority_range();
  return Py_BuildValue("(ii)", least_priority, greatest_priority);
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPStream_query(PyObject* _self, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  auto self = (THCPStream*)_self;
  return PyBool_FromLong(self->cuda_stream.query());
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPStream_synchronize(PyObject* _self, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS {
    pybind11::gil_scoped_release no_gil;
    auto self = (THCPStream*)_self;
    self->cuda_stream.synchronize();
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPStream_eq(PyObject* _self, PyObject* _other) {
  HANDLE_TH_ERRORS
  auto self = (THCPStream*)_self;
  auto other = (THCPStream*)_other;
  return PyBool_FromLong(self->cuda_stream == other->cuda_stream);
  END_HANDLE_TH_ERRORS
}

// NOLINTNEXTLINE(*-c-arrays*, *-global-variables)
static struct PyMemberDef THCPStream_members[] = {{.name = nullptr}};

// NOLINTNEXTLINE(*-c-arrays*, *-global-variables)
static struct PyGetSetDef THCPStream_properties[] = {
    {.name = "cuda_stream",
     .get = (getter)THCPStream_get_cuda_stream,
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "priority",
     .get = (getter)THCPStream_get_priority,
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = nullptr}};

// NOLINTNEXTLINE(*-c-arrays*, *-global-variables)
static PyMethodDef THCPStream_methods[] = {
    {.ml_name = "query",
     .ml_meth = THCPStream_query,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "synchronize",
     .ml_meth = THCPStream_synchronize,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "priority_range",
     .ml_meth = THCPStream_priority_range,
     .ml_flags = METH_STATIC | METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "__eq__",
     .ml_meth = THCPStream_eq,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = nullptr}};

PyTypeObject THCPStreamType = {
    .ob_base =PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "torch._C._CudaStreamBase", /* tp_name */
    .tp_basicsize = sizeof(THCPStream), /* tp_basicsize */
    .tp_itemsize = 0, /* tp_itemsize */
    .tp_dealloc = (destructor)THCPStream_dealloc, /* tp_dealloc */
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
        0, /* tp_weaklistoffset (inherited from THPStreamType via tp_base) */
    .tp_iter = nullptr, /* tp_iter */
    .tp_iternext = nullptr, /* tp_iternext */
    .tp_methods = THCPStream_methods, /* tp_methods */
    .tp_members = THCPStream_members, /* tp_members */
    .tp_getset = THCPStream_properties, /* tp_getset */
    .tp_base = nullptr, /* tp_base */
    .tp_dict = nullptr, /* tp_dict */
    .tp_descr_get = nullptr, /* tp_descr_get */
    .tp_descr_set = nullptr, /* tp_descr_set */
    .tp_dictoffset = 0, /* tp_dictoffset */
    .tp_init = nullptr, /* tp_init */
    .tp_alloc = nullptr, /* tp_alloc */
    .tp_new = THCPStream_pynew, /* tp_new */
};

void THCPStream_init(PyObject* module) {
  Py_INCREF(THPStreamClass);
  THCPStreamType.tp_base = THPStreamClass;
  THCPStreamClass = (PyObject*)&THCPStreamType;
  TORCH_CHECK_PYTHON(PyType_Ready(&THCPStreamType) >= 0);
  Py_INCREF(&THCPStreamType);
  TORCH_CHECK_PYTHON(
      PyModule_AddObject(
          module, "_CudaStreamBase", (PyObject*)&THCPStreamType) >= 0);
}
