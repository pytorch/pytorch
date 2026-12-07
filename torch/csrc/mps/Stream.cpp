#include <torch/csrc/THP.h>
#include <torch/csrc/mps/Stream.h>

#ifdef USE_MPS
#include <ATen/mps/MPSStream.h>
#include <torch/csrc/utils/pybind.h>

#include <structmember.h>

PyObject* THPMPSStreamClass = nullptr;

static PyObject* THPMPSStream_pynew(
    PyTypeObject* type,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS

  int64_t stream_id = -1;

  // NOLINTNEXTLINE(modernize-avoid-c-arrays,cppcoreguidelines-avoid-c-arrays)
  constexpr const char* kwlist[] = {
      "stream_id",
      nullptr,
  };
  if (!PyArg_ParseTupleAndKeywords(
          args,
          kwargs,
          "|L",
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
          const_cast<char**>(kwlist),
          &stream_id)) {
    return nullptr;
  }

  THPObjectPtr ptr(type->tp_alloc(type, 0));
  if (!ptr) {
    return nullptr;
  }

  at::mps::MPSStream* stream = (stream_id == -1)
      ? at::mps::getStreamFromPool()
      : at::mps::getStreamByID(stream_id);
  c10::Stream unwrapped = stream->unwrap();

  THPMPSStream* self = (THPMPSStream*)ptr.get();
  self->stream_id = static_cast<int64_t>(unwrapped.id());
  // NOLINTNEXTLINE(bugprone-signed-char-misuse)
  self->device_index = static_cast<int64_t>(unwrapped.device_index());
  self->device_type = static_cast<int64_t>(unwrapped.device_type());
  self->mps_stream = stream;

  return (PyObject*)ptr.release();
  END_HANDLE_TH_ERRORS
}

static void THPMPSStream_dealloc(THPMPSStream* self) {
  // Only the Python object needs to be deleted, not `self->mps_stream`, the
  // underlying MPSStream, since that is kept alive in the pool.
  THPStream_dealloc_common(reinterpret_cast<THPStream*>(self));
}

static PyObject* THPMPSStream_synchronize(PyObject* _self, PyObject* noargs) {
  HANDLE_TH_ERRORS {
    pybind11::gil_scoped_release no_gil;
    auto self = (THPMPSStream*)_self;
    // Synchronize on the stream's serial queue to avoid racing with other
    // threads that are encoding on it.
    struct Context {
      at::mps::MPSStream* stream;
      std::exception_ptr exception;
    } ctx{self->mps_stream, nullptr};
    dispatch_sync_f(self->mps_stream->queue(), &ctx, [](void* arg) {
      auto ctx = static_cast<Context*>(arg);
      try {
        ctx->stream->synchronize(at::mps::SyncType::COMMIT_AND_WAIT);
      } catch (...) {
        ctx->exception = std::current_exception();
      }
    });
    if (ctx.exception) {
      std::rethrow_exception(ctx.exception);
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THPMPSStream_commit(PyObject* _self, PyObject* noargs) {
  HANDLE_TH_ERRORS {
    pybind11::gil_scoped_release no_gil;
    ((THPMPSStream*)_self)->mps_stream->commit();
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

// NOLINTNEXTLINE(*-c-arrays*, *-global-variables)
static struct PyMemberDef THPMPSStream_members[] = {{nullptr}};

// NOLINTNEXTLINE(*-c-arrays*, *-global-variables)
static struct PyGetSetDef THPMPSStream_properties[] = {{nullptr}};

// NOLINTNEXTLINE(*-c-arrays*, *-global-variables)
static PyMethodDef THPMPSStream_methods[] = {
    {"synchronize", THPMPSStream_synchronize, METH_NOARGS, nullptr},
    {"commit", THPMPSStream_commit, METH_NOARGS, nullptr},
    {nullptr}};

PyTypeObject THPMPSStreamType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "torch._C._MPSStreamBase", /* tp_name */
    sizeof(THPMPSStream), /* tp_basicsize */
    0, /* tp_itemsize */
    (destructor)THPMPSStream_dealloc, /* tp_dealloc */
    0, /* tp_vectorcall_offset */
    nullptr, /* tp_getattr */
    nullptr, /* tp_setattr */
    nullptr, /* tp_reserved */
    nullptr, /* tp_repr */
    nullptr, /* tp_as_number */
    nullptr, /* tp_as_sequence */
    nullptr, /* tp_as_mapping */
    nullptr, /* tp_hash  */
    nullptr, /* tp_call */
    nullptr, /* tp_str */
    nullptr, /* tp_getattro */
    nullptr, /* tp_setattro */
    nullptr, /* tp_as_buffer */
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, /* tp_flags */
    nullptr, /* tp_doc */
    nullptr, /* tp_traverse */
    nullptr, /* tp_clear */
    nullptr, /* tp_richcompare */
    0, /* tp_weaklistoffset (inherited from THPStreamType via tp_base) */
    nullptr, /* tp_iter */
    nullptr, /* tp_iternext */
    THPMPSStream_methods, /* tp_methods */
    THPMPSStream_members, /* tp_members */
    THPMPSStream_properties, /* tp_getset */
    nullptr, /* tp_base */
    nullptr, /* tp_dict */
    nullptr, /* tp_descr_get */
    nullptr, /* tp_descr_set */
    0, /* tp_dictoffset */
    nullptr, /* tp_init */
    nullptr, /* tp_alloc */
    THPMPSStream_pynew, /* tp_new */
};

void THPMPSStream_init(PyObject* module) {
  Py_INCREF(THPStreamClass);
  THPMPSStreamType.tp_base = THPStreamClass;
  THPMPSStreamClass = (PyObject*)&THPMPSStreamType;
  TORCH_CHECK_PYTHON(PyType_Ready(&THPMPSStreamType) >= 0);
  Py_INCREF(&THPMPSStreamType);
  TORCH_CHECK_PYTHON(
      PyModule_AddObject(
          module, "_MPSStreamBase", (PyObject*)&THPMPSStreamType) >= 0);
}

#endif // USE_MPS
