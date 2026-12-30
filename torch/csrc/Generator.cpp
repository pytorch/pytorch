#include <torch/csrc/Device.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/Generator.h>
#include <torch/csrc/THP.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/utils/pyobject_preservation.h>
#include <torch/csrc/utils/python_arg_parser.h>

#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/detail/XPUHooksInterface.h>

#include <structmember.h>
#include <utility>

using namespace at;
using namespace torch;
using torch::utils::PyObjectPreservation;

PyObject* THPGeneratorClass = nullptr;
static bool generatorMetaclassSet = false;

PyObject* THPGenerator_initDefaultGenerator(const at::Generator& cdata) {
  auto obj = THPGenerator_Wrap(cdata);
  TORCH_CHECK_PYTHON(obj);
  return obj;
}

static void THPGenerator_dealloc(PyObject* _self) {
  auto self = reinterpret_cast<THPGenerator*>(_self);
  if (self->cdata.defined()) {
    auto pyobj_slot = self->cdata.unsafeGetGeneratorImpl()->pyobj_slot();
    // The slot only points elsewhere if this wrapper lost a race in
    // THPGenerator_NewWithVar. Clear it before weakref callbacks run, so that
    // weak_intrusive_ptr::lock() cannot resurrect this object.
    if (pyobj_slot->load_pyobj() == _self) {
      TORCH_INTERNAL_ASSERT(self->cdata.getIntrusivePtr().use_count() == 1);
      pyobj_slot->clear();
    }
  }
  PyObject_ClearWeakRefs(_self);
  self->cdata.~Generator();
  Py_TYPE(_self)->tp_free(_self);
}

static PyObject* THPGenerator_pynew(
    PyTypeObject* type,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      generatorMetaclassSet,
      "torch.Generator() cannot be called before the opaque metaclass is set. "
      "This is a bug — torch._prims.rng_prims must be imported first.");
  static torch::PythonArgParser parser({"Generator(Device device=None)"});
  torch::ParsedArgs<1> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);
  auto device = r.deviceWithDefault(0, at::Device(at::kCPU));

  Generator gen;
  c10::DeviceType device_type = device.type();
  if (device_type == at::kCPU) {
    gen = make_generator<CPUGeneratorImpl>();
  } else {
    gen = globalContext()
              .getAcceleratorHooksInterface(device_type)
              .getNewGenerator(device.index());
  }

  return THPGenerator_NewWithVar(type, std::move(gen));
  END_HANDLE_TH_ERRORS
}

static PyObject* THPGenerator_getState(PyObject* _self, PyObject* /*noargs*/) {
  using namespace torch::autograd;
  HANDLE_TH_ERRORS
  auto& gen = (reinterpret_cast<THPGenerator*>(_self))->cdata;

  at::Tensor state_tensor;
  {
    // See Note [Acquire lock when using random generators]
    std::scoped_lock<std::mutex> lock(gen.mutex());
    state_tensor = gen.get_state();
  }

  return THPVariable_Wrap(state_tensor);
  END_HANDLE_TH_ERRORS
}

static PyObject* THPGenerator_setState(PyObject* _self, PyObject* _new_state) {
  using namespace torch::autograd;

  HANDLE_TH_ERRORS
  if (!THPVariable_Check(_new_state)) {
    TORCH_CHECK_TYPE(
        false,
        fmt::format(
            "expected a torch.ByteTensor, but got {}",
            Py_TYPE(_new_state)->tp_name));
  }
  auto self = reinterpret_cast<THPGenerator*>(_self);
  auto& gen = self->cdata;
  const auto& new_state_tensor = THPVariable_Unpack(_new_state);

  // See Note [Acquire lock when using random generators]
  std::scoped_lock<std::mutex> lock(gen.mutex());
  gen.set_state(new_state_tensor);

  return Py_NewRef(self);
  END_HANDLE_TH_ERRORS
}

static uint64_t unpack_uint64(PyObject* pyobj) {
  uint64_t unsigned_obj = 0;
  try {
    // First try to interpret as unsigned long
    unsigned_obj = THPUtils_unpackUInt64(pyobj);
  } catch (...) {
    if (PyErr_ExceptionMatches(PyExc_OverflowError)) {
      // If an overflow happened, then the pyobj could be negative,
      // so try to interpret it as signed long
      PyErr_Clear();
      int64_t obj = THPUtils_unpackLong(pyobj);
      unsigned_obj = *(reinterpret_cast<uint64_t*>(&obj));
    } else {
      // If any other type of exception happened, rethrow it
      throw;
    }
  }
  return unsigned_obj;
}

static PyObject* THPGenerator_graphSafeGetState(
    PyObject* _self,
    PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  auto& gen = (reinterpret_cast<THPGenerator*>(_self))->cdata;

  Generator state;
  {
    // See Note [Acquire lock when using random generators]
    std::scoped_lock<std::mutex> lock(gen.mutex());
    state = gen.graphsafe_get_state();
  }
  return THPGenerator_Wrap(state);
  END_HANDLE_TH_ERRORS
}

static PyObject* THPGenerator_graphSafeSetState(
    PyObject* _self,
    PyObject* _state) {
  HANDLE_TH_ERRORS
  auto self = reinterpret_cast<THPGenerator*>(_self);
  auto& gen = self->cdata;
  auto state = THPGenerator_Unwrap(_state);

  // See Note [Acquire lock when using random generators]
  std::scoped_lock<std::mutex> lock(gen.mutex());
  gen.graphsafe_set_state(state);

  return Py_NewRef(self);
  END_HANDLE_TH_ERRORS
}

static PyObject* THPGenerator_cloneState(
    PyObject* _self,
    PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  auto& gen = (reinterpret_cast<THPGenerator*>(_self))->cdata;

  Generator clone;
  {
    // See Note [Acquire lock when using random generators]
    std::scoped_lock<std::mutex> lock(gen.mutex());
    clone = gen.clone();
  }
  return THPGenerator_Wrap(clone);
  END_HANDLE_TH_ERRORS
}

static PyObject* THPGenerator_manualSeed(PyObject* _self, PyObject* seed) {
  HANDLE_TH_ERRORS
  auto self = reinterpret_cast<THPGenerator*>(_self);
  auto& generator = self->cdata;
  TORCH_CHECK(
      THPUtils_checkLong(seed),
      "manual_seed expected a long, "
      "but got ",
      THPUtils_typename(seed));
  uint64_t unsigned_seed = unpack_uint64(seed);
  // See Note [Acquire lock when using random generators]
  std::scoped_lock<std::mutex> lock(generator.mutex());
  generator.set_current_seed(unsigned_seed);
  return Py_NewRef(self);
  END_HANDLE_TH_ERRORS
}

static PyObject* THPGenerator_setOffset(PyObject* _self, PyObject* offset) {
  HANDLE_TH_ERRORS
  auto self = reinterpret_cast<THPGenerator*>(_self);
  auto& generator = self->cdata;
  TORCH_CHECK(
      THPUtils_checkLong(offset),
      "manual_offset expected a long, "
      "but got ",
      THPUtils_typename(offset));
  uint64_t unsigned_offset = unpack_uint64(offset);
  // See Note [Acquire lock when using random generators]
  std::scoped_lock<std::mutex> lock(generator.mutex());
  generator.set_offset(unsigned_offset);
  return Py_NewRef(self);
  END_HANDLE_TH_ERRORS
}

static PyObject* THPGenerator_seed(PyObject* _self, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  // See Note [Acquire lock when using random generators]
  auto self = reinterpret_cast<THPGenerator*>(_self);
  std::scoped_lock<std::mutex> lock(self->cdata.mutex());
  uint64_t seed_val = self->cdata.seed();
  return THPUtils_packUInt64(seed_val);
  END_HANDLE_TH_ERRORS
}

static PyObject* THPGenerator_initialSeed(
    PyObject* _self,
    PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  auto self = reinterpret_cast<THPGenerator*>(_self);
  return THPUtils_packUInt64(self->cdata.current_seed());
  END_HANDLE_TH_ERRORS
}

static PyObject* THPGenerator_getOffset(PyObject* _self, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  auto self = reinterpret_cast<THPGenerator*>(_self);
  return THPUtils_packUInt64(self->cdata.get_offset());
  END_HANDLE_TH_ERRORS
}

static PyObject* THPGenerator_philoxState(
    PyObject* _self,
    PyObject* increment) {
  HANDLE_TH_ERRORS
  auto& gen = (reinterpret_cast<THPGenerator*>(_self))->cdata;
  TORCH_CHECK(
      THPUtils_checkLong(increment),
      "philox_state expected an int, but got ",
      THPUtils_typename(increment));
  // Deliberately not unpack_uint64: a negative increment is never
  // meaningful, so let the OverflowError propagate.
  const uint64_t inc = THPUtils_unpackUInt64(increment);

  std::tuple<at::Tensor, at::Tensor, at::Tensor> state;
  {
    // See Note [Acquire lock when using random generators]
    std::scoped_lock<std::mutex> lock(gen.mutex());
    state = gen.philox_state(inc);
  }
  auto& [seed_t, offset_t, intragraph_t] = state;

  auto ret = THPObjectPtr{PyTuple_New(3)};
  TORCH_CHECK_PYTHON(ret);
  PyTuple_SET_ITEM(ret.get(), 0, THPVariable_Wrap(std::move(seed_t)));
  PyTuple_SET_ITEM(ret.get(), 1, THPVariable_Wrap(std::move(offset_t)));
  PyTuple_SET_ITEM(ret.get(), 2, THPVariable_Wrap(std::move(intragraph_t)));
  return ret.release();
  END_HANDLE_TH_ERRORS
}

static PyObject* THPGenerator_get_device(THPGenerator* self, void* unused) {
  HANDLE_TH_ERRORS
  return THPDevice_New(self->cdata.device());
  END_HANDLE_TH_ERRORS
}

static PyObject* THPGenerator_reduce(PyObject* _self, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  auto self = reinterpret_cast<THPGenerator*>(_self);
  auto& gen = self->cdata;

  auto ret = THPObjectPtr{PyTuple_New(3)};
  TORCH_CHECK_PYTHON(ret);

  py::object torch_module = py::module::import("torch");
  py::object torch_generator = torch_module.attr("Generator");
  PyTuple_SET_ITEM(ret.get(), 0, torch_generator.release().ptr());

  auto args = THPObjectPtr{PyTuple_New(1)};
  TORCH_CHECK_PYTHON(args);

  PyTuple_SET_ITEM(args.get(), 0, THPGenerator_get_device(self, nullptr));
  PyTuple_SET_ITEM(ret.get(), 1, args.release());

  auto state = THPObjectPtr{PyTuple_New(3)};
  TORCH_CHECK_PYTHON(state);

  c10::DeviceType device_type = gen.device().type();
  PyTuple_SET_ITEM(state.get(), 0, THPGenerator_initialSeed(_self, nullptr));
  PyTuple_SET_ITEM(
      state.get(),
      1,
      device_type != at::kCPU ? THPGenerator_getOffset(_self, nullptr)
                              : Py_NewRef(Py_None));
  PyTuple_SET_ITEM(state.get(), 2, THPGenerator_getState(_self, nullptr));
  PyTuple_SET_ITEM(ret.get(), 2, state.release());

  return ret.release();
  END_HANDLE_TH_ERRORS
}

static PyObject* THPGenerator_pickleSetState(PyObject* _self, PyObject* state) {
  HANDLE_TH_ERRORS
  THPGenerator_manualSeed(_self, PyTuple_GET_ITEM(state, 0));
  auto& offset = PyTuple_GET_ITEM(state, 1);
  if (!Py_IsNone(offset)) {
    THPGenerator_setOffset(_self, offset);
  }
  THPGenerator_setState(_self, PyTuple_GET_ITEM(state, 2));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

// NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-avoid-non-const-global-variables)
static struct PyGetSetDef THPGenerator_properties[] = {
    {.name = "device",
     .get = reinterpret_cast<getter>(THPGenerator_get_device),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = nullptr}};

// NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-avoid-non-const-global-variables)
static PyMethodDef THPGenerator_methods[] = {
    {.ml_name = "__reduce__",
     .ml_meth = THPGenerator_reduce,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "__setstate__",
     .ml_meth = THPGenerator_pickleSetState,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "get_state",
     .ml_meth = THPGenerator_getState,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "set_state",
     .ml_meth = THPGenerator_setState,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "clone_state",
     .ml_meth = THPGenerator_cloneState,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "graphsafe_get_state",
     .ml_meth = THPGenerator_graphSafeGetState,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "graphsafe_set_state",
     .ml_meth = THPGenerator_graphSafeSetState,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "set_offset",
     .ml_meth = THPGenerator_setOffset,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "manual_seed",
     .ml_meth = THPGenerator_manualSeed,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "seed",
     .ml_meth = THPGenerator_seed,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "initial_seed",
     .ml_meth = THPGenerator_initialSeed,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "get_offset",
     .ml_meth = THPGenerator_getOffset,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "philox_state",
     .ml_meth = THPGenerator_philoxState,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = nullptr}};

// NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-avoid-non-const-global-variables)
static struct PyMemberDef THPGenerator_members[] = {
    {.name = "_cdata",
     .type = T_ULONGLONG,
     .offset = offsetof(THPGenerator, cdata),
     .flags = READONLY,
     .doc = nullptr},
    {.name = nullptr}};

static PyTypeObject THPGeneratorType = {
    .ob_base =PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "torch._C.Generator", /* tp_name */
    .tp_basicsize = sizeof(THPGenerator), /* tp_basicsize */
    .tp_itemsize = 0, /* tp_itemsize */
    .tp_dealloc = THPGenerator_dealloc, /* tp_dealloc */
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
    // NOLINTNEXTLINE(misc-redundant-expression)
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, /* tp_flags */
    .tp_doc = nullptr, /* tp_doc */
    .tp_traverse = nullptr, /* tp_traverse */
    .tp_clear = nullptr, /* tp_clear */
    .tp_richcompare = nullptr, /* tp_richcompare */
    .tp_weaklistoffset =
        offsetof(THPGenerator, weakreflist), /* tp_weaklistoffset */
    .tp_iter = nullptr, /* tp_iter */
    .tp_iternext = nullptr, /* tp_iternext */
    .tp_methods = THPGenerator_methods, /* tp_methods */
    .tp_members = THPGenerator_members, /* tp_members */
    .tp_getset = THPGenerator_properties, /* tp_getset */
    .tp_base = nullptr, /* tp_base */
    .tp_dict = nullptr, /* tp_dict */
    .tp_descr_get = nullptr, /* tp_descr_get */
    .tp_descr_set = nullptr, /* tp_descr_set */
    .tp_dictoffset = 0, /* tp_dictoffset */
    .tp_init = nullptr, /* tp_init */
    .tp_alloc = nullptr, /* tp_alloc */
    .tp_new = THPGenerator_pynew, /* tp_new */
};

static PyObject* THPGenerator_pySetMetaclass(
    PyObject* /* unused */,
    PyObject* metaclass) {
  if (generatorMetaclassSet) {
    Py_RETURN_NONE;
  }
  if (!PyType_Check(metaclass)) {
    PyErr_SetString(PyExc_TypeError, "metaclass must be a type");
    return nullptr;
  }
  Py_INCREF(metaclass);
  Py_SET_TYPE(&THPGeneratorType, (PyTypeObject*)metaclass);
  generatorMetaclassSet = true;
  // Swapping the metaclass changes __module__ (Python resolves it via the
  // metaclass). Reset it so pickle can find the class at torch._C.Generator.
  auto module_name = THPObjectPtr(PyUnicode_FromString("torch._C"));
  if (!module_name)
    return nullptr;
  if (PyDict_SetItemString(
          THPGeneratorType.tp_dict, "__module__", module_name) < 0)
    return nullptr;
  Py_RETURN_NONE;
}

// NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
static PyMethodDef THPGenerator_moduleMethods[] = {
    {.ml_name = "_set_generator_metaclass",
     .ml_meth = THPGenerator_pySetMetaclass,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = nullptr, .ml_meth = nullptr, .ml_flags = 0, .ml_doc = nullptr}};

bool THPGenerator_init(PyObject* module) {
  THPGeneratorClass = reinterpret_cast<PyObject*>(&THPGeneratorType);
  if (PyModule_AddType(module, &THPGeneratorType) < 0)
    return false;
  // Register _set_generator_metaclass on torch._C so Python code can
  // late-bind CustomClassBaseMeta as Generator's metaclass (see rng_prims.py).
  if (PyModule_AddFunctions(module, THPGenerator_moduleMethods) < 0)
    return false;
  return true;
}

PyObject* THPGenerator_Wrap(const Generator& gen) {
  if (!gen.defined()) {
    Py_RETURN_NONE;
  }

  return THPGenerator_NewWithVar(
      reinterpret_cast<PyTypeObject*>(THPGeneratorClass), gen);
}

at::Generator THPGenerator_Unwrap(PyObject* state) {
  if (!Py_IS_TYPE(state, &THPGeneratorType)) {
    TORCH_CHECK_TYPE(
        false,
        fmt::format(
            "expected a Generator, but got {}", Py_TYPE(state)->tp_name));
  }
  return reinterpret_cast<THPGenerator*>(state)->cdata;
}

PyObject* THPGenerator_NewWithVar(PyTypeObject* type, Generator gen) {
  TORCH_CHECK(
      gen.defined(),
      "cannot create a Python wrapper for an undefined generator");
  try {
    // Copy rather than move gen into the wrapper: if another thread publishes a
    // wrapper first, gen must keep the winner alive while ours is discarded.
    THPObjectPtr obj(
        PyObjectPreservation::get_or_init(*gen.unsafeGetGeneratorImpl(), [&]() {
          PyObject* wrapper = type->tp_alloc(type, 0);
          TORCH_CHECK_PYTHON(wrapper);
          new (&reinterpret_cast<THPGenerator*>(wrapper)->cdata) Generator(gen);
          return wrapper;
        }));
    TORCH_CHECK_TYPE(
        PyObject_TypeCheck(obj.get(), type),
        "Creating a new ",
        type->tp_name,
        " but the Generator is already associated to a Python object of type ",
        Py_TYPE(obj.get())->tp_name,
        " which is not a subclass of the requested type");
    return obj.release();
  } catch (const python_error&) {
    // tp_alloc failed. Its Python error is still set; report it by returning
    // nullptr, as this function did before using get_or_init.
    return nullptr;
  }
}
