#include <torch/csrc/dynamo/bytecode_tracing_timed.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

// C implementation of torch._dynamo.utils.bytecode_tracing_timed.
//
// Timed wraps a function and adds the wall time of each call to a timer of
// the Timings object that is active while Dynamo traces bytecode (one per
// OutputGraph, see OutputGraph.mark_bytecode_tracing_start/stop). The Python
// version of this wrapper cost ~360 ns per call; this one costs ~60 ns, most
// of it the two clock reads.
//
// Timer names are mapped to small integers once, when a function is
// decorated, so a timed call only indexes vectors.

namespace torch::dynamo {

namespace {

// name -> index, and index -> name. Grow only; there are a handful of timers.
// On free-threaded builds both are only touched inside a critical section on
// timer_names.
PyObject* timer_index = nullptr; // dict[str, int]
PyObject* timer_names = nullptr; // list[str]

Py_ssize_t timer_key_locked(PyObject* name) {
  PyObject* idx = PyDict_GetItemWithError(timer_index, name); // borrowed
  if (idx != nullptr) {
    return PyLong_AsSsize_t(idx);
  }
  if (PyErr_Occurred()) {
    return -1;
  }
  Py_ssize_t key = PyList_GET_SIZE(timer_names);
  PyObject* pykey = PyLong_FromSsize_t(key);
  if (pykey == nullptr) {
    return -1;
  }
  int err = PyDict_SetItem(timer_index, name, pykey);
  Py_DECREF(pykey);
  if (err < 0 || PyList_Append(timer_names, name) < 0) {
    return -1;
  }
  return key;
}

Py_ssize_t timer_key(PyObject* name) {
  if (!PyUnicode_Check(name)) {
    PyErr_SetString(PyExc_TypeError, "timer names must be str");
    return -1;
  }
  Py_ssize_t key = -1;
#ifdef Py_GIL_DISABLED
  Py_BEGIN_CRITICAL_SECTION(timer_names);
#endif
  key = timer_key_locked(name);
#ifdef Py_GIL_DISABLED
  Py_END_CRITICAL_SECTION();
#endif
  return key;
}

inline int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// ---------------------------------------------------------------------------
// Timings: the totals of one tracing pass.

struct OpenCall {
  Py_ssize_t key;
  int64_t nested_ns; // time spent in timed calls nested directly inside
};

// NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
struct Timings {
  PyObject_HEAD
  std::vector<int64_t> ns; // indexed by timer key
  std::vector<OpenCall> stack; // timed calls in progress, innermost last
};

PyObject* Timings_new(PyTypeObject* type, PyObject* args, PyObject* kwds) {
  // NOLINTNEXTLINE(modernize-avoid-c-arrays,cppcoreguidelines-avoid-c-arrays)
  static const char* kwlist[] = {nullptr};
  if (!PyArg_ParseTupleAndKeywords(
          args,
          kwds,
          ":Timings",
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
          const_cast<char**>(kwlist))) {
    return nullptr;
  }
  auto* self = reinterpret_cast<Timings*>(type->tp_alloc(type, 0));
  if (self == nullptr) {
    return nullptr;
  }
  new (&self->ns) std::vector<int64_t>();
  new (&self->stack) std::vector<OpenCall>();
  return reinterpret_cast<PyObject*>(self);
}

void Timings_dealloc(Timings* self) {
  self->ns.~vector();
  self->stack.~vector();
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

bool flush_locked(Timings* self, PyObject* out) {
  for (size_t key = 0; key < self->ns.size(); key++) {
    if (self->ns[key] == 0) {
      continue;
    }
    PyObject* val = PyLong_FromLongLong(self->ns[key]);
    if (val == nullptr ||
        PyDict_SetItem(
            out,
            PyList_GET_ITEM(timer_names, static_cast<Py_ssize_t>(key)),
            val) < 0) {
      Py_XDECREF(val);
      return false;
    }
    Py_DECREF(val);
    self->ns[key] = 0;
  }
  return true;
}

// flush() -> dict[str, int]: the nonzero totals in ns, then reset them.
PyObject* Timings_flush(Timings* self, PyObject* /*unused*/) {
  PyObject* out = PyDict_New();
  if (out == nullptr) {
    return nullptr;
  }
  bool ok = false;
#ifdef Py_GIL_DISABLED
  Py_BEGIN_CRITICAL_SECTION(timer_names);
#endif
  ok = flush_locked(self, out);
#ifdef Py_GIL_DISABLED
  Py_END_CRITICAL_SECTION();
#endif
  if (!ok) {
    Py_DECREF(out);
    return nullptr;
  }
  return out;
}

// NOLINTNEXTLINE(modernize-avoid-c-arrays,cppcoreguidelines-avoid-c-arrays)
PyMethodDef Timings_methods[] = {
    {.ml_name = "flush",
     .ml_meth = reinterpret_cast<PyCFunction>(Timings_flush),
     .ml_flags = METH_NOARGS,
     .ml_doc =
         "Return {timer name: ns} for the nonzero timers and reset them."},
    {.ml_name = nullptr, .ml_meth = nullptr, .ml_flags = 0, .ml_doc = nullptr},
};

PyTypeObject TimingsType = {
    .ob_base =PyVarObject_HEAD_INIT(nullptr, 0)
};

// The Timings of the tracing pass in progress on this thread, or nullptr.
// Owned reference. Per thread, so that a thread that is not tracing does not
// record into, or race on, another thread's Timings.
thread_local Timings* active = nullptr;

// set_active(timings | None) -> previous timings | None
PyObject* set_active(PyObject* /*module*/, PyObject* timings) {
  if (timings != Py_None && !Py_IS_TYPE(timings, &TimingsType)) {
    PyErr_SetString(PyExc_TypeError, "expected Timings or None");
    return nullptr;
  }
  PyObject* prev = active ? reinterpret_cast<PyObject*>(active) : Py_None;
  active = timings == Py_None ? nullptr
                              : reinterpret_cast<Timings*>(Py_NewRef(timings));
  return prev == Py_None ? Py_NewRef(Py_None) : prev; // steal the old ref
}

PyObject* get_active(PyObject* /*module*/, PyObject* /*unused*/) {
  return Py_NewRef(active ? reinterpret_cast<PyObject*>(active) : Py_None);
}

// ---------------------------------------------------------------------------
// Timed: the function wrapper.

// NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
struct Timed {
  PyObject_HEAD
  PyObject* fn;
  PyObject* dict; // __dict__, filled by functools.update_wrapper
  vectorcallfunc vectorcall;
  Py_ssize_t key;
  bool exclusive;
  // name_inside: when called inside timer .first, record under .second
  std::vector<std::pair<Py_ssize_t, Py_ssize_t>> name_inside;
};

PyObject* Timed_vectorcall(
    PyObject* self_,
    PyObject* const* args,
    size_t nargsf,
    PyObject* kwnames) {
  auto* self = reinterpret_cast<Timed*>(self_);
  Timings* timings = active;
  if (timings == nullptr) {
    return PyObject_Vectorcall(self->fn, args, nargsf, kwnames);
  }
  // The call may switch the active Timings; keep this one alive and use it.
  Py_INCREF(timings);
  auto& stack = timings->stack;

  Py_ssize_t key = self->key;
  if (!self->name_inside.empty()) {
    for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
      for (const auto& [enclosing, renamed] : self->name_inside) {
        if (it->key == enclosing) {
          key = renamed;
          goto found;
        }
      }
    }
  found:;
  }

  size_t depth = stack.size();
  stack.push_back({.key = key, .nested_ns = 0});
  int64_t start = now_ns();
  PyObject* result = PyObject_Vectorcall(self->fn, args, nargsf, kwnames);
  int64_t elapsed = now_ns() - start;

  int64_t nested = stack.size() > depth ? stack[depth].nested_ns : 0;
  stack.resize(depth);
  if (depth > 0) {
    stack[depth - 1].nested_ns += elapsed;
  }
  if (static_cast<size_t>(key) >= timings->ns.size()) {
    timings->ns.resize(key + 1, 0);
  }
  timings->ns[key] += self->exclusive ? elapsed - nested : elapsed;
  Py_DECREF(timings);
  return result;
}

// Timed(fn, name, exclusive=False, name_inside=None)
PyObject* Timed_new(PyTypeObject* type, PyObject* args, PyObject* kwds) {
  // NOLINTNEXTLINE(modernize-avoid-c-arrays,cppcoreguidelines-avoid-c-arrays)
  static const char* kwlist[] = {
      "fn", "name", "exclusive", "name_inside", nullptr};
  PyObject* fn = nullptr;
  PyObject* name = nullptr;
  int exclusive = 0;
  PyObject* name_inside = Py_None;
  if (!PyArg_ParseTupleAndKeywords(
          args,
          kwds,
          "OU|$pO:Timed",
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
          const_cast<char**>(kwlist),
          &fn,
          &name,
          &exclusive,
          &name_inside)) {
    return nullptr;
  }
  if (!PyCallable_Check(fn)) {
    PyErr_SetString(PyExc_TypeError, "fn must be callable");
    return nullptr;
  }
  if (name_inside != Py_None && !PyDict_Check(name_inside)) {
    PyErr_SetString(PyExc_TypeError, "name_inside must be a dict or None");
    return nullptr;
  }
  auto* self = reinterpret_cast<Timed*>(type->tp_alloc(type, 0));
  if (self == nullptr) {
    return nullptr;
  }
  new (&self->name_inside) std::vector<std::pair<Py_ssize_t, Py_ssize_t>>();
  self->fn = Py_NewRef(fn);
  self->vectorcall = Timed_vectorcall;
  self->exclusive = exclusive != 0;
  self->key = timer_key(name);
  if (self->key < 0) {
    Py_DECREF(self);
    return nullptr;
  }
  if (name_inside != Py_None) {
    PyObject* enclosing = nullptr;
    PyObject* renamed = nullptr;
    Py_ssize_t pos = 0;
    while (PyDict_Next(name_inside, &pos, &enclosing, &renamed)) {
      Py_ssize_t e = timer_key(enclosing);
      Py_ssize_t r = e < 0 ? -1 : timer_key(renamed);
      if (r < 0) {
        Py_DECREF(self);
        return nullptr;
      }
      self->name_inside.emplace_back(e, r);
    }
  }
  return reinterpret_cast<PyObject*>(self);
}

int Timed_traverse(Timed* self, visitproc visit, void* arg) {
  Py_VISIT(self->fn);
  Py_VISIT(self->dict);
  return 0;
}

int Timed_clear(Timed* self) {
  Py_CLEAR(self->fn);
  Py_CLEAR(self->dict);
  return 0;
}

void Timed_dealloc(Timed* self) {
  PyObject_GC_UnTrack(self);
  Timed_clear(self);
  self->name_inside.~vector();
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

// Bind to an instance like a plain function does.
PyObject* Timed_descr_get(PyObject* self, PyObject* obj, PyObject* /*type*/) {
  if (obj == nullptr || obj == Py_None) {
    return Py_NewRef(self);
  }
  return PyMethod_New(self, obj);
}

// NOLINTNEXTLINE(modernize-avoid-c-arrays,cppcoreguidelines-avoid-c-arrays)
PyGetSetDef Timed_getset[] = {
    {.name = "__dict__",
     .get = PyObject_GenericGetDict,
     .set = PyObject_GenericSetDict,
     .doc = nullptr,
     .closure = nullptr},
    {.name = nullptr,
     .get = nullptr,
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
};

PyTypeObject TimedType = {
    .ob_base =PyVarObject_HEAD_INIT(nullptr, 0)
};

// NOLINTNEXTLINE(modernize-avoid-c-arrays,cppcoreguidelines-avoid-c-arrays)
PyMethodDef module_methods[] = {
    {.ml_name = "set_active",
     .ml_meth = set_active,
     .ml_flags = METH_O,
     .ml_doc =
         "Make timings (or None) the active Timings; return the previous one."},
    {.ml_name = "get_active",
     .ml_meth = get_active,
     .ml_flags = METH_NOARGS,
     .ml_doc = "Return the active Timings."},
    {.ml_name = nullptr, .ml_meth = nullptr, .ml_flags = 0, .ml_doc = nullptr},
};

PyModuleDef module_def = {
    .m_base = PyModuleDef_HEAD_INIT,
    .m_name = "torch._C._dynamo.bytecode_tracing_timed",
    .m_doc = "C implementation of torch._dynamo.utils.bytecode_tracing_timed.",
    .m_size = -1,
    .m_methods = module_methods};

} // namespace

PyObject* torch_c_dynamo_bytecode_tracing_timed_init() {
  TimingsType.tp_name = "torch._C._dynamo.bytecode_tracing_timed.Timings";
  TimingsType.tp_basicsize = sizeof(Timings);
  TimingsType.tp_flags = Py_TPFLAGS_DEFAULT;
  TimingsType.tp_doc = "Timer totals of one Dynamo bytecode tracing pass.";
  TimingsType.tp_new = Timings_new;
  TimingsType.tp_dealloc = reinterpret_cast<destructor>(Timings_dealloc);
  TimingsType.tp_methods = Timings_methods;
  if (PyType_Ready(&TimingsType) < 0) {
    return nullptr;
  }

  TimedType.tp_name = "torch._C._dynamo.bytecode_tracing_timed.Timed";
  TimedType.tp_basicsize = sizeof(Timed);
  TimedType.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC |
      Py_TPFLAGS_HAVE_VECTORCALL | Py_TPFLAGS_METHOD_DESCRIPTOR;
  TimedType.tp_doc =
      "Timed(fn, name, *, exclusive=False, name_inside=None): call fn and "
      "add its wall time to timer name of the active Timings.";
  TimedType.tp_new = Timed_new;
  TimedType.tp_dealloc = reinterpret_cast<destructor>(Timed_dealloc);
  TimedType.tp_traverse = reinterpret_cast<traverseproc>(Timed_traverse);
  TimedType.tp_clear = reinterpret_cast<inquiry>(Timed_clear);
  TimedType.tp_call = PyVectorcall_Call;
  TimedType.tp_vectorcall_offset = offsetof(Timed, vectorcall);
  TimedType.tp_descr_get = Timed_descr_get;
  TimedType.tp_dictoffset = offsetof(Timed, dict);
  TimedType.tp_getset = Timed_getset;
  if (PyType_Ready(&TimedType) < 0) {
    return nullptr;
  }

  timer_index = PyDict_New();
  timer_names = PyList_New(0);
  if (timer_index == nullptr || timer_names == nullptr) {
    return nullptr;
  }

  PyObject* m = PyModule_Create(&module_def);
  if (m == nullptr) {
    return nullptr;
  }
#ifdef Py_GIL_DISABLED
  PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED);
#endif
  if (PyModule_AddObjectRef(
          m, "Timings", reinterpret_cast<PyObject*>(&TimingsType)) < 0 ||
      PyModule_AddObjectRef(
          m, "Timed", reinterpret_cast<PyObject*>(&TimedType)) < 0) {
    Py_DECREF(m);
    return nullptr;
  }
  return m;
}

} // namespace torch::dynamo
