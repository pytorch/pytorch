#include <torch/csrc/Device.h>
#include <torch/csrc/Event.h>
#include <torch/csrc/Stream.h>
#include <torch/csrc/utils/pycfunction_helpers.h>
#include <torch/csrc/utils/python_arg_parser.h>

#include <c10/core/DeviceGuard.h>
#include <c10/core/Stream.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/util/Exception.h>
#include <c10/util/hash.h>
#include <structmember.h>
#include <cstdint>

PyTypeObject* THPStreamClass = nullptr;

static PyObject* THPStream_pynew(
    PyTypeObject* type,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS

  int64_t stream_id = -1;
  c10::DeviceType device_type{};
  c10::DeviceIndex device_index{};
  int64_t priority = 0;

  static torch::PythonArgParser parser({
      "Stream(Device device=None, *, int64_t priority=0)",
      "Stream(int64_t stream_id, int64_t device_index, int64_t device_type, *, int64_t priority=0)",
  });

  torch::ParsedArgs<4> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);

  std::unique_ptr<c10::DeviceGuard> device_guard_ptr;

  if (r.idx == 0) {
    auto default_accelerator = at::getAccelerator(false);
    auto device = r.deviceOptional(0);
    if (device.has_value()) {
      device_type = device->type();
      device_index = device->index();
      // Initialize device guard if device is not None.
      device_guard_ptr = std::make_unique<c10::DeviceGuard>(device.value());
    } else {
      // If device is None, we will use the current accelerator and index.
      // If the current accelerator is not set, we will use the CPU as device
      // type.
      device_type = default_accelerator.value_or(c10::DeviceType::CPU);
      c10::impl::VirtualGuardImpl impl{device_type};
      const auto current_device = impl.getDevice();
      device_index = current_device.index();
    }
    priority = r.toInt64WithDefault(1, 0);
  } else if (r.idx == 1) {
    stream_id = r.toInt64WithDefault(0, -1);
    device_index = static_cast<c10::DeviceIndex>(r.toInt64WithDefault(1, 0));
    device_type = static_cast<c10::DeviceType>(
        r.toInt64WithDefault(2, static_cast<int64_t>(c10::DeviceType::CPU)));
    priority = r.toInt64WithDefault(3, 0);
  } else {
    TORCH_CHECK(
        false,
        "parse stream arg fails please check the usage: ",
        parser.get_signatures());
  }

  THPObjectPtr ptr(type->tp_alloc(type, 0));
  if (!ptr) {
    return nullptr;
  }

  THPStream* self = reinterpret_cast<THPStream*>(ptr.get());

  // If torch.Stream is not created from existing Stream, then create a new one.
  // It requires other device backends override getNewStream method. How the new
  // stream is created is backend specific. Backend should be able to correctly
  // manage the lifetime of streams.
  std::optional<c10::Stream> stream_opt;
  if (r.idx == 0) {
    c10::impl::VirtualGuardImpl impl{device_type};
    stream_opt = impl.getNewStream(
        c10::Device(device_type, device_index), static_cast<int>(priority));
  } else {
    stream_opt = c10::Stream::unpack3(stream_id, device_index, device_type);
  }

  TORCH_CHECK(stream_opt.has_value(), "Failed to create stream");
  self->stream_id = static_cast<int64_t>(stream_opt->id());
  // NOLINTNEXTLINE(bugprone-signed-char-misuse)
  self->device_index = static_cast<int64_t>(stream_opt->device_index());
  self->device_type = static_cast<int64_t>(stream_opt->device_type());
  self->context = nullptr;
  self->weakreflist = nullptr;

  return static_cast<PyObject*>(ptr.release());
  END_HANDLE_TH_ERRORS
}

PyObject* THPStream_Wrap(const c10::Stream& stream) {
  HANDLE_TH_ERRORS
  auto type = THPStreamClass;
  THPObjectPtr ptr(type->tp_alloc(type, 0));
  TORCH_CHECK_PYTHON(ptr);

  THPStream* self = reinterpret_cast<THPStream*>(ptr.get());
  self->stream_id = stream.id();
  // NOLINTNEXTLINE(bugprone-signed-char-misuse)
  self->device_index = static_cast<int64_t>(stream.device_index());
  self->device_type = static_cast<int64_t>(stream.device_type());
  self->context = nullptr;
  self->weakreflist = nullptr;
  return ptr.release();
  END_HANDLE_TH_ERRORS
}

void THPStream_dealloc_common(THPStream* self) {
  PyObject_ClearWeakRefs((PyObject*)self);
  Py_CLEAR(self->context);
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static void THPStream_dealloc(THPStream* self) {
  THPStream_dealloc_common(self);
}

static PyObject* THPStream_get_device(THPStream* self, void* unused) {
  HANDLE_TH_ERRORS
  return THPDevice_New(c10::Device(
      static_cast<c10::DeviceType>(self->device_type),
      static_cast<c10::DeviceIndex>(self->device_index)));
  END_HANDLE_TH_ERRORS
}

static PyObject* THPStream_get_native_handle(THPStream* self, void* unused) {
  HANDLE_TH_ERRORS
  auto stream = c10::Stream::unpack3(
      self->stream_id,
      static_cast<c10::DeviceIndex>(self->device_index),
      static_cast<c10::DeviceType>(self->device_type));
  return PyLong_FromVoidPtr(stream.native_handle());
  END_HANDLE_TH_ERRORS
}

static PyObject* THPStream_query(PyObject* _self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  auto self = reinterpret_cast<THPStream*>(_self);
  bool res = false;
  {
    pybind11::gil_scoped_release no_gil;
    res = c10::Stream::unpack3(
              self->stream_id,
              static_cast<c10::DeviceIndex>(self->device_index),
              static_cast<c10::DeviceType>(self->device_type))
              .query();
  }
  return PyBool_FromLong(res);
  END_HANDLE_TH_ERRORS
}

static PyObject* THPStream_synchronize(PyObject* _self, PyObject* noargs) {
  HANDLE_TH_ERRORS {
    pybind11::gil_scoped_release no_gil;
    auto self = reinterpret_cast<THPStream*>(_self);

    c10::Stream::unpack3(
        self->stream_id,
        static_cast<c10::DeviceIndex>(self->device_index),
        static_cast<c10::DeviceType>(self->device_type))
        .synchronize();
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THPStream_is_capturing(PyObject* _self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  auto self = reinterpret_cast<THPStream*>(_self);

  return PyBool_FromLong(c10::Stream::unpack3(
                             self->stream_id,
                             static_cast<c10::DeviceIndex>(self->device_index),
                             static_cast<c10::DeviceType>(self->device_type))
                             .is_capturing());

  END_HANDLE_TH_ERRORS
}

static PyObject* THPStream_wait_event(PyObject* _self, PyObject* _event) {
  HANDLE_TH_ERRORS {
    auto self = reinterpret_cast<THPStream*>(_self);
    auto event = reinterpret_cast<THPEvent*>(_event);
    c10::Stream::unpack3(
        self->stream_id,
        static_cast<c10::DeviceIndex>(self->device_index),
        static_cast<c10::DeviceType>(self->device_type))
        .wait(event->event);
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THPStream_wait_stream(PyObject* _self, PyObject* _other) {
  HANDLE_TH_ERRORS {
    auto self = reinterpret_cast<THPStream*>(_self);
    auto other_stream = reinterpret_cast<THPStream*>(_other);
    c10::Event new_event(
        static_cast<c10::DeviceType>(other_stream->device_type),
        c10::EventFlag::PYTORCH_DEFAULT);
    new_event.record(c10::Stream::unpack3(
        other_stream->stream_id,
        static_cast<c10::DeviceIndex>(other_stream->device_index),
        static_cast<c10::DeviceType>(other_stream->device_type)));
    c10::Stream::unpack3(
        self->stream_id,
        static_cast<c10::DeviceIndex>(self->device_index),
        static_cast<c10::DeviceType>(self->device_type))
        .wait(new_event);
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THPStream_record_event(
    PyObject* _self,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  auto self = reinterpret_cast<THPStream*>(_self);
  PyObject* _new_event = nullptr;
  PyObject* _event = Py_None;

  // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
  constexpr const char* accepted_args[] = {"event", nullptr};
  if (!PyArg_ParseTupleAndKeywords(
          args,
          kwargs,
          "|O",
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
          const_cast<char**>(accepted_args),
          &_event)) {
    TORCH_CHECK(false, "parse record_event arg fails");
  }
  if (!Py_IsNone(_event)) {
    TORCH_CHECK(
        THPEvent_CheckBase(_event),
        "expected event to be a torch.Event object");
    // Increase the refcount of the event to avoid it being destroyed.
    Py_INCREF(_event);
    _new_event = _event;
  } else {
    _new_event = THPEvent_new(
        static_cast<c10::DeviceType>(self->device_type),
        c10::EventFlag::PYTORCH_DEFAULT);
  }
  auto new_event = reinterpret_cast<THPEvent*>(_new_event);
  TORCH_CHECK(new_event, "event must not be null");
  new_event->event.record(c10::Stream::unpack3(
      self->stream_id,
      static_cast<c10::DeviceIndex>(self->device_index),
      static_cast<c10::DeviceType>(self->device_type)));
  return reinterpret_cast<PyObject*>(new_event);
  END_HANDLE_TH_ERRORS
}

static PyObject* THPStream_repr(THPStream* self) {
  HANDLE_TH_ERRORS
  return THPUtils_packString(
      "torch.Stream device_type=" +
      c10::DeviceTypeName(
          static_cast<c10::DeviceType>(self->device_type), true) +
      ", device_index=" + std::to_string(self->device_index) +
      ", stream_id=" + std::to_string(self->stream_id));
  END_HANDLE_TH_ERRORS
}

static Py_hash_t THPStream_hash(THPStream* self) {
  return static_cast<long>(at::hash_combine(
      self->device_type,
      (at::hash_combine(self->stream_id, self->device_index))));
}

static PyObject* THPStream_eq(THPStream* self, THPStream* other) {
  HANDLE_TH_ERRORS
  return PyBool_FromLong(
      (self->stream_id == other->stream_id) &&
      (self->device_index == other->device_index) &&
      (self->device_type == other->device_type));
  END_HANDLE_TH_ERRORS
}

static PyObject* THPStream_enter(PyObject* _self, PyObject* unused) {
  HANDLE_TH_ERRORS
  auto self = reinterpret_cast<THPStream*>(_self);
  c10::DeviceType stream_device_type =
      static_cast<c10::DeviceType>(self->device_type);

  // No operation is performed if the stream does not belong to an accelerator.
  if (!at::accelerator::isAccelerator(stream_device_type)) [[unlikely]] {
    return Py_NewRef(_self);
  }

  // Note [Reentrant Stream Context Manager]
  //
  // We maintain a stack of context entries to support nested/reentrant
  // stream context managers. Each entry records the previously active
  // stream and device so that they can be restored in __exit__.
  //
  // The stack is stored as a Python list where each entry is either:
  //   - Py_None: no-op enter (stream and its device were already current);
  //   - dict:    {_ctx_stream, _ctx_device_index} saved before switching.
  //
  // self->context is initialized lazily as a PyList on first __enter__.
  if (!self->context) {
    auto list = THPObjectPtr(PyList_New(0));
    TORCH_CHECK_PYTHON(list);
    self->context = list.release();
  }

  c10::DeviceIndex cur_device_idx = at::accelerator::getDeviceIndex();
  c10::DeviceIndex stream_device_idx =
      static_cast<c10::DeviceIndex>(self->device_index);
  c10::Stream cur_stream = at::accelerator::getCurrentStream(stream_device_idx);

  // If the stream is already current on the current device, push None as a
  // no-op sentinel.
  if (cur_stream.id() == self->stream_id &&
      stream_device_idx == cur_device_idx) {
    TORCH_CHECK_PYTHON(PyList_Append(self->context, Py_None) >= 0);
    return Py_NewRef(_self);
  }

  // If the stream is not on the current device, switch the current device to
  // the device of the stream.
  if (stream_device_idx != cur_device_idx) {
    at::accelerator::setDeviceIndex(stream_device_idx);
  }
  at::accelerator::setCurrentStream(c10::Stream::unpack3(
      self->stream_id, stream_device_idx, stream_device_type));

  // Save the current device index and previous stream as a dict on the stack.
  auto ctx_device_index =
      THPObjectPtr(THPUtils_packDeviceIndex(cur_device_idx));
  auto ctx_stream = THPObjectPtr(THPStream_Wrap(cur_stream));
  auto dict = THPObjectPtr(PyDict_New());
  TORCH_CHECK_PYTHON(dict);
  TORCH_CHECK_PYTHON(
      PyDict_SetItemString(
          dict.get(), "_ctx_device_index", ctx_device_index.get()) >= 0);
  TORCH_CHECK_PYTHON(
      PyDict_SetItemString(dict.get(), "_ctx_stream", ctx_stream.get()) >= 0);
  TORCH_CHECK_PYTHON(PyList_Append(self->context, dict.get()) >= 0);
  return Py_NewRef(_self);
  END_HANDLE_TH_ERRORS
}

static PyObject* THPStream_exit(PyObject* _self, PyObject* unused) {
  HANDLE_TH_ERRORS
  auto self = reinterpret_cast<THPStream*>(_self);

  // No operation is performed if the stream does not belong to an accelerator.
  if (!at::accelerator::isAccelerator(
          static_cast<c10::DeviceType>(self->device_type))) [[unlikely]] {
    Py_RETURN_NONE;
  }

  // Read the top entry from the stack.
  Py_ssize_t stack_size = PyList_Size(self->context);
  TORCH_INTERNAL_ASSERT(stack_size > 0, "Stream context stack is empty.");
  PyObject* top = PyList_GET_ITEM(self->context, stack_size - 1);

  // Sentinel: this __enter__ was a no-op, nothing to restore.
  if (Py_IsNone(top)) {
    TORCH_CHECK_PYTHON(
        PyList_SetSlice(self->context, stack_size - 1, stack_size, nullptr) >=
        0);
    Py_RETURN_NONE;
  }

  PyObject* py_stream = nullptr;
  TORCH_CHECK_PYTHON(
      PyDict_GetItemStringRef(top, "_ctx_stream", &py_stream) >= 0);
  auto ctx_stream = THPObjectPtr(py_stream);
  PyObject* py_device_index = nullptr;
  TORCH_CHECK_PYTHON(
      PyDict_GetItemStringRef(top, "_ctx_device_index", &py_device_index) >= 0);
  auto ctx_device_index = THPObjectPtr(py_device_index);
  TORCH_INTERNAL_ASSERT(
      ctx_stream.get(), "ctx_stream should be present on the context dict.");
  auto prev_stream = reinterpret_cast<THPStream*>(ctx_stream.get());
  TORCH_INTERNAL_ASSERT(
      ctx_device_index.get(),
      "ctx_device_index should be present on the context dict.");
  auto prev_device_index = THPUtils_unpackDeviceIndex(ctx_device_index.get());

  at::accelerator::setCurrentStream(c10::Stream::unpack3(
      prev_stream->stream_id,
      static_cast<c10::DeviceIndex>(prev_stream->device_index),
      static_cast<c10::DeviceType>(prev_stream->device_type)));
  TORCH_CHECK_PYTHON(
      PyList_SetSlice(self->context, stack_size - 1, stack_size, nullptr) >= 0);
  // Restore the previous device without initializing an unused context.
  if (static_cast<c10::DeviceIndex>(self->device_index) != prev_device_index) {
    at::accelerator::maybeExchangeDevice(prev_device_index);
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THPStream_ne(THPStream* self, THPStream* other) {
  HANDLE_TH_ERRORS
  return PyBool_FromLong(
      (self->stream_id != other->stream_id) ||
      (self->device_index != other->device_index) ||
      (self->device_type != other->device_type));
  END_HANDLE_TH_ERRORS
}

static PyObject* THPStream_richcompare(
    PyObject* self,
    PyObject* other,
    int op) {
  if (!THPStream_Check(other)) {
    Py_RETURN_NOTIMPLEMENTED;
  }
  switch (op) {
    case Py_EQ:
      return THPStream_eq(
          reinterpret_cast<THPStream*>(self),
          reinterpret_cast<THPStream*>(other));
    case Py_NE:
      return THPStream_ne(
          reinterpret_cast<THPStream*>(self),
          reinterpret_cast<THPStream*>(other));
    default:
      Py_RETURN_NOTIMPLEMENTED;
  }
}

static const std::initializer_list<PyMemberDef> THPStream_members = {
    {.name = "stream_id",
     .type = T_LONGLONG,
     .offset = offsetof(THPStream, stream_id),
     .flags = READONLY,
     .doc = nullptr},
    {.name = "device_index",
     .type = T_LONGLONG,
     .offset = offsetof(THPStream, device_index),
     .flags = READONLY,
     .doc = nullptr},
    {.name = "device_type",
     .type = T_LONGLONG,
     .offset = offsetof(THPStream, device_type),
     .flags = READONLY,
     .doc = nullptr},
    {.name = nullptr}};

static const std::initializer_list<PyGetSetDef> THPStream_properties = {
    {.name = "device",
     .get = reinterpret_cast<getter>(THPStream_get_device),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "native_handle",
     .get = reinterpret_cast<getter>(THPStream_get_native_handle),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = nullptr}};

static const std::initializer_list<PyMethodDef> THPStream_methods = {
    {.ml_name = "query",
     .ml_meth = THPStream_query,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "synchronize",
     .ml_meth = THPStream_synchronize,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "is_capturing",
     .ml_meth = THPStream_is_capturing,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "wait_event",
     .ml_meth = THPStream_wait_event,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "wait_stream",
     .ml_meth = THPStream_wait_stream,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "record_event",
     .ml_meth = castPyCFunctionWithKeywords(THPStream_record_event),
     .ml_flags = METH_VARARGS | METH_KEYWORDS,
     .ml_doc = nullptr},
    {.ml_name = "__eq__",
     .ml_meth = reinterpret_cast<PyCFunction>(THPStream_eq),
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "__enter__",
     .ml_meth = THPStream_enter,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "__exit__",
     .ml_meth = THPStream_exit,
     .ml_flags = METH_VARARGS,
     .ml_doc = nullptr},
    {.ml_name = nullptr}};

static PyTypeObject THPStreamType = {
    .ob_base =PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "torch.Stream", /* tp_name */
    .tp_basicsize = sizeof(THPStream), /* tp_basicsize */
    .tp_itemsize = 0, /* tp_itemsize */
    .tp_dealloc =
        reinterpret_cast<destructor>(THPStream_dealloc), /* tp_dealloc */
    .tp_vectorcall_offset = 0, /* tp_vectorcall_offset */
    .tp_getattr = nullptr, /* tp_getattr */
    .tp_setattr = nullptr, /* tp_setattr */
    .tp_as_async = nullptr, /* tp_reserved */
    .tp_repr = reinterpret_cast<reprfunc>(THPStream_repr), /* tp_repr */
    .tp_as_number = nullptr, /* tp_as_number */
    .tp_as_sequence = nullptr, /* tp_as_sequence */
    .tp_as_mapping = nullptr, /* tp_as_mapping */
    .tp_hash = reinterpret_cast<hashfunc>(THPStream_hash), /* tp_hash  */
    .tp_call = nullptr, /* tp_call */
    .tp_str = nullptr, /* tp_str */
    .tp_getattro = nullptr, /* tp_getattro */
    .tp_setattro = nullptr, /* tp_setattro */
    .tp_as_buffer = nullptr, /* tp_as_buffer */
    // NOLINTNEXTLINE(misc-redundant-expression)
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, /* tp_flags */
    .tp_doc = nullptr, /* tp_doc */
    .tp_traverse = nullptr, /* tp_traverse */
    .tp_clear = nullptr, /* tp_clear */
    .tp_richcompare = THPStream_richcompare, /* tp_richcompare */
    .tp_weaklistoffset =
        offsetof(THPStream, weakreflist), /* tp_weaklistoffset */
    .tp_iter = nullptr, /* tp_iter */
    .tp_iternext = nullptr, /* tp_iternext */
    // NOLINTBEGIN(*const-cast)
    .tp_methods =
        const_cast<PyMethodDef*>(std::data(THPStream_methods)), /* tp_methods */
    .tp_members =
        const_cast<PyMemberDef*>(std::data(THPStream_members)), /* tp_members */
    .tp_getset = const_cast<PyGetSetDef*>(
        std::data(THPStream_properties)), /* tp_getset */
    // NOLINTEND(*const-cast)
    .tp_base = nullptr, /* tp_base */
    .tp_dict = nullptr, /* tp_dict */
    .tp_descr_get = nullptr, /* tp_descr_get */
    .tp_descr_set = nullptr, /* tp_descr_set */
    .tp_dictoffset = 0, /* tp_dictoffset */
    .tp_init = nullptr, /* tp_init */
    .tp_alloc = nullptr, /* tp_alloc */
    .tp_new = THPStream_pynew, /* tp_new */
};

void THPStream_init(PyObject* module) {
  THPStreamClass = &THPStreamType;
  Py_SET_TYPE(&THPStreamType, &PyType_Type);
  TORCH_CHECK_PYTHON(PyModule_AddType(module, &THPStreamType) >= 0);
}
