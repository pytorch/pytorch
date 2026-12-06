// Opcode semantics for the CFG executor (torch/_rust/src/exec), transcribed
// from CPython 3.12's Python/bytecodes.c and Python/ceval.c. Most of the
// helpers there are static, hence the copies.
//
// Conventions: inputs are borrowed (the executor owns its SSA values) and
// outputs are new references. Functions returning int give 0 on success, -1
// with an exception set (the frame gets a traceback entry, like the default
// loop's `error:` label) or -2 with an exception being re-raised (no new
// traceback entry, like `exception_unwind:`).

#include <Python.h>

#undef _PyGC_FINALIZED
#define Py_BUILD_CORE
#define Py_BUILD_CORE_MODULE
#include <internal/pycore_dict.h>
#include <internal/pycore_frame.h>
#include <internal/pycore_interp.h>
#undef Py_BUILD_CORE
#undef Py_BUILD_CORE_MODULE

#include <dlfcn.h>
#include <opcode.h>

#if PY_VERSION_HEX < 0x030C0000 || PY_VERSION_HEX >= 0x030D0000
#error "exec_ops.c supports CPython 3.12 only"
#endif

#define NAME_ERROR_MSG "name '%.200s' is not defined"
#define UNBOUNDLOCAL_ERROR_MSG \
  "cannot access local variable '%s' where it is not associated with a value"
#define UNBOUNDFREE_ERROR_MSG                                                  \
  "cannot access free variable '%s' where it is not associated with a value" \
  " in enclosing scope"
#define CANNOT_CATCH_MSG \
  "catching classes that do not inherit from BaseException is not allowed"
#define CANNOT_EXCEPT_STAR_EG \
  "catching ExceptionGroup with except* is not allowed. Use except instead."

// From frame_shim.c's dependencies (torch/csrc/dynamo/cpython_defs.c).
PyFrameObject* THP_PyFrame_MakeAndSetFrameObject(_PyInterpreterFrame* frame);
PyAPI_FUNC(PyObject*) _PyTraceBack_FromFrame(PyObject* tb_next, PyFrameObject* frame);

// Non-core builds map this name to the _Py_Identifier variant; we want the
// exported PyObject* one (declared in pycore_object.h).
#undef _PyObject_LookupSpecial
PyObject* _PyObject_LookupSpecial(PyObject* self, PyObject* attr);

// Interned identifier, created on first use (the stand-in for _Py_ID).
#define ID(name)                                       \
  ({                                                   \
    static PyObject* id_;                              \
    if (id_ == NULL) {                                 \
      id_ = PyUnicode_InternFromString(#name);         \
    }                                                  \
    id_;                                               \
  })

// THE ENGINE NEVER COMPARES A KEY OF THE PROGRAM'S. A lookup by name in a
// dict compares every key there that has the name's hash, by that key's
// class: for a key of a class of the program's, by its __eq__. So a lookup
// the engine makes for itself (in the namespaces of a class, an object's
// __dict__, a module's dict, a frame's globals or builtins) is made through
// the functions below, which first ask whether every key of the dict is a
// str itself, and do not look where one is not: the caller gets its
// "cannot say" answer, and tr_names_refused counts it (a trace under which
// one was counted is no region, a region's entry a miss: exec/names.rs).
// CPython keeps that fact per dict: the kind of its keys object
// (DK_IS_UNICODE: no key that is not exactly a str was ever put into these
// keys; dictobject.c's insertdict makes them general before it inserts
// one). Its specializer asks the same before it caches a global or a
// module's attribute by the dict's keys (specialize.c: dk_kind !=
// DICT_KEYS_UNICODE fails), and its lookup compares such keys with a str
// by C code alone. The name must be a str itself too (a str subclass has
// its own __hash__ and __eq__). A dict that held another key once stays
// general: not asked.
// What an instruction of the program looks up (LOAD_GLOBAL, LOAD_ATTR,
// IMPORT_NAME, ... below) is the program's own lookup, made as CPython's
// evaluator makes it.
static uint64_t names_refused;

// How often the engine did not look, for the process.
uint64_t tr_names_refused(void) {
  return names_refused;
}

static int dict_of_names(PyObject* d) {
  return d != NULL && PyDict_Check(d) && DK_IS_UNICODE(((PyDictObject*)d)->ma_keys);
}

// Whether every namespace the class tp resolves names in is such a dict.
static int class_of_names(PyTypeObject* tp) {
  PyObject* mro = tp->tp_mro;
  if (mro == NULL || !PyTuple_Check(mro)) {
    return 0;
  }
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(mro); i++) {
    PyObject* base = PyTuple_GET_ITEM(mro, i);
    PyObject* dict = PyType_Check(base) ? PyType_GetDict((PyTypeObject*)base) : NULL;
    int ok = dict_of_names(dict);
    Py_XDECREF(dict);
    if (!ok) {
      return 0;
    }
  }
  return 1;
}

// Whether the engine asks dict d by a name: every key of d is a str itself.
// 0 counts a refusal. Runs no Python code.
int tr_names_asks(PyObject* d) {
  if (dict_of_names(d)) {
    return 1;
  }
  names_refused++;
  return 0;
}

// The same for a class: every namespace along its MRO.
int tr_names_asks_class(PyTypeObject* tp) {
  if (class_of_names(tp)) {
    return 1;
  }
  names_refused++;
  return 0;
}

// Whether the engine looks a name up on obj as a load of an attribute
// does: in the namespaces of its class, in the __dict__ it has (none is
// made for the question: attributes kept in the object itself are under the
// class's shared keys, all str), and, of a class, in that class's
// namespaces.
int tr_names_asks_object(PyObject* obj) {
  PyTypeObject* tp = Py_TYPE(obj);
  PyObject* own = NULL;
  if (tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) {
    // (pycore_object.h of CPython 3.12, _PyObject_DictOrValuesPointer: the
    // word three before the object is its dict, or, with the low bit set,
    // its values.)
    uintptr_t word = (uintptr_t)((PyObject**)obj)[-3];
    own = (word & 1) ? NULL : (PyObject*)word;
  } else {
    PyObject** at = _PyObject_GetDictPtr(obj);
    own = at == NULL ? NULL : *at;
  }
  if (class_of_names(tp) && (own == NULL || dict_of_names(own)) &&
      (!PyType_Check(obj) || class_of_names((PyTypeObject*)obj))) {
    return 1;
  }
  names_refused++;
  return 0;
}

// What dict d has under `name` (borrowed), or NULL: nothing, or the engine
// does not ask (tr_names_asks, or `name` is no str itself). Runs no Python
// code and leaves no exception.
PyObject* tr_names_get(PyObject* d, PyObject* name) {
  if (name == NULL || !PyUnicode_CheckExact(name) || !dict_of_names(d)) {
    names_refused++;
    return NULL;
  }
  PyObject* v = PyDict_GetItemWithError(d, name);
  if (v == NULL) {
    PyErr_Clear();
  }
  return v;
}

// THE ENGINE'S ONE DOOR TO _PyType_Lookup. On a miss of its cache CPython's
// lookup takes an exception that is pending for one of its own: it answers
// "nothing" and clears it (typeobject.c find_name_in_mro, _PyType_Lookup).
// The engine also asks where an exception of the program's is pending (a
// frame that ends by one, a death in an unwind), so that exception is put
// aside for the lookup and put back: the answer is the class's, and what
// was pending still is. Borrowed, or NULL. Runs no Python code.
static PyObject* type_lookup(PyTypeObject* tp, PyObject* name) {
  if (!PyErr_Occurred()) {
    return _PyType_Lookup(tp, name);
  }
  PyObject* pending = PyErr_GetRaisedException();
  PyObject* found = _PyType_Lookup(tp, name);
  PyErr_SetRaisedException(pending);
  return found;
}

// What the class tp, with the classes it resolves names in, has under
// `name` (borrowed), or NULL; *refused where the engine does not ask. Runs
// no Python code.
static PyObject* class_lookup(PyTypeObject* tp, PyObject* name, int* refused) {
  if (name == NULL || !PyUnicode_CheckExact(name) || !class_of_names(tp)) {
    names_refused++;
    *refused = 1;
    return NULL;
  }
  *refused = 0;
  return type_lookup(tp, name);
}

// The same for C code of the engine in another file (calls_slots.c).
PyObject* tr_names_lookup(PyTypeObject* tp, PyObject* name, int* refused) {
  return class_lookup(tp, name, refused);
}

static PyObject* co_name(_PyInterpreterFrame* f, int i) {
  return PyTuple_GET_ITEM(f->f_code->co_names, i);
}

static PyObject* slot_name(_PyInterpreterFrame* f, int slot) {
  return PyTuple_GET_ITEM(f->f_code->co_localsplusnames, slot);
}

static void format_exc_check_arg(PyObject* exc, const char* format_str, PyObject* obj) {
  if (!obj) {
    return;
  }
  const char* obj_str = PyUnicode_AsUTF8(obj);
  if (!obj_str) {
    return;
  }
  PyErr_Format(exc, format_str, obj_str);
  if (exc == PyExc_NameError) {
    // Include the name in the NameError exceptions to offer suggestions later.
    PyObject* raised = PyErr_GetRaisedException();
    if (PyErr_GivenExceptionMatches(raised, PyExc_NameError)) {
      if (((PyNameErrorObject*)raised)->name == NULL) {
        (void)PyObject_SetAttrString(raised, "name", obj);
      }
    }
    PyErr_SetRaisedException(raised);
  }
}

void tr_name_error(PyObject* name) {
  format_exc_check_arg(PyExc_NameError, NAME_ERROR_MSG, name);
}

void tr_unbound_local(_PyInterpreterFrame* f, int slot) {
  format_exc_check_arg(PyExc_UnboundLocalError, UNBOUNDLOCAL_ERROR_MSG, slot_name(f, slot));
}

// format_exc_unbound: for LOAD_DEREF / DELETE_DEREF on an empty cell.
void tr_unbound_deref(_PyInterpreterFrame* f, int slot) {
  if (PyErr_Occurred()) {
    return;
  }
  PyCodeObject* co = f->f_code;
  PyObject* name = slot_name(f, slot);
  if (slot < co->co_nlocalsplus - co->co_nfreevars) {
    format_exc_check_arg(PyExc_UnboundLocalError, UNBOUNDLOCAL_ERROR_MSG, name);
  } else {
    format_exc_check_arg(PyExc_NameError, UNBOUNDFREE_ERROR_MSG, name);
  }
}

static PyObject* load_global(_PyInterpreterFrame* f, PyObject* name) {
  PyObject* globals = f->f_globals;
  PyObject* builtins = f->f_builtins;
  PyObject* v;
  if (PyDict_CheckExact(globals) && PyDict_CheckExact(builtins)) {
    v = PyDict_GetItemWithError(globals, name);
    if (v == NULL && !PyErr_Occurred()) {
      v = PyDict_GetItemWithError(builtins, name);
    }
    if (v == NULL) {
      if (!PyErr_Occurred()) {
        tr_name_error(name);
      }
      return NULL;
    }
    return Py_NewRef(v);
  }
  // Slow path if globals or builtins is not a dict.
  v = PyObject_GetItem(globals, name);
  if (v == NULL) {
    if (!PyErr_ExceptionMatches(PyExc_KeyError)) {
      return NULL;
    }
    PyErr_Clear();
    v = PyObject_GetItem(builtins, name);
    if (v == NULL) {
      if (PyErr_ExceptionMatches(PyExc_KeyError)) {
        tr_name_error(name);
      }
      return NULL;
    }
  }
  return v;
}

// A LOAD_GLOBAL's last result, valid while both dicts keep their versions
// (globally unique, changed by every mutation), as in CPython's
// LOAD_GLOBAL_MODULE/BUILTIN specializations, and like them only for dicts
// whose keys are all str themselves: a key of another class that has the
// name's hash is compared by its __eq__ at every load, and what that
// answers is no change of the dict. `value` is borrowed: an unchanged dict
// still holds it.
typedef struct {
  PyObject* globals;
  uint64_t globals_version;
  PyObject* builtins;
  uint64_t builtins_version;
  PyObject* value;
} tr_global_cache;

PyObject* tr_load_global(_PyInterpreterFrame* f, int namei, tr_global_cache* c) {
  PyObject* globals = f->f_globals;
  PyObject* builtins = f->f_builtins;
  if (c->value != NULL && c->globals == globals && c->builtins == builtins &&
      ((PyDictObject*)globals)->ma_version_tag == c->globals_version &&
      ((PyDictObject*)builtins)->ma_version_tag == c->builtins_version) {
    return Py_NewRef(c->value);
  }
  PyObject* v = load_global(f, co_name(f, namei));
  if (v != NULL && PyDict_CheckExact(globals) && PyDict_CheckExact(builtins) && dict_of_names(globals) &&
      dict_of_names(builtins)) {
    c->globals = globals;
    c->globals_version = ((PyDictObject*)globals)->ma_version_tag;
    c->builtins = builtins;
    c->builtins_version = ((PyDictObject*)builtins)->ma_version_tag;
    c->value = v;
  }
  return v;
}

// Method-form LOAD_ATTR: (owner -- meth|NULL, self|attr).
int tr_load_method(PyObject* name, PyObject* owner, PyObject** out) {
  PyObject* meth = NULL;
  if (_PyObject_GetMethod(owner, name, &meth)) {
    out[0] = meth;
    out[1] = Py_NewRef(owner);
    return 0;
  }
  if (meth == NULL) {
    return -1;
  }
  out[0] = NULL;
  out[1] = meth;
  return 0;
}

// descrobject.c's wrapperobject: a slot wrapper bound to an object.
typedef struct {
  PyObject_HEAD
  PyWrapperDescrObject* descr;
  PyObject* self;
} tr_wrapperobject;

// What a bound method is bound to (its `__self__`), if `callable` is exactly
// one; else NULL. Borrowed: the method holds it. Runs no Python.
PyObject* tr_bound_self(PyObject* callable) {
  return Py_IS_TYPE(callable, &PyMethod_Type) ? PyMethod_GET_SELF(callable) : NULL;
}

// The class of functools.partial, as exec/interp.rs found it (told once,
// where a function goes onto the executor); before that no callable is one.
static PyTypeObject* partial = NULL;

void tr_partial_is(PyObject* type) {
  if (partial == NULL && PyType_Check(type)) {
    partial = (PyTypeObject*)Py_NewRef(type);
  }
}

// _functoolsmodule.c's partialobject, as CPython 3.12 lays it out: what it
// calls is its first field.
typedef struct {
  PyObject_HEAD
  PyObject* fn;
} tr_partialobject;

// The callable a functools.partial calls (its `func`), if `callable` is
// exactly one; else NULL. Borrowed: the partial holds it. Read where the
// object holds it: no name is looked up. Runs no Python.
PyObject* tr_partial_func(PyObject* callable) {
  if (partial == NULL) {
    return NULL;
  }
  if (!Py_IS_TYPE(callable, partial)) {
    return NULL;
  }
  return ((tr_partialobject*)callable)->fn;
}

// CALL: in = [method|NULL, self|callable, args...].
// The function a call to `callable` runs, if it's a bound method, or the
// descriptor of a bound slot wrapper or builtin method. Borrowed.
// The method descriptor of `ml` among the classes tp inherits from, whichever
// of them the name resolves to (`super().m` reaches one a subclass hides).
static PyObject* tr_descr_of(
    PyTypeObject* tp, PyMethodDef* ml, PyTypeObject* kind) {
  PyObject* mro = tp->tp_mro;
  if (mro == NULL || !PyTuple_Check(mro)) {
    return NULL;
  }
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(mro); i++) {
    PyObject* dict = PyType_GetDict((PyTypeObject*)PyTuple_GET_ITEM(mro, i));
    if (dict == NULL) {
      PyErr_Clear();
      continue;
    }
    // (A namespace with a key that is no str is not asked: the callable
    // is then no descriptor's, to every table that knows descriptors.)
    if (!tr_names_asks(dict)) {
      Py_DECREF(dict);
      return NULL;
    }
    PyObject* d = PyDict_GetItemString(dict, ml->ml_name);
    Py_DECREF(dict);
    if (d != NULL && Py_IS_TYPE(d, kind) &&
        ((PyMethodDescrObject*)d)->d_method == ml) {
      return d;
    }
  }
  return NULL;
}

PyObject* tr_bound_function(PyObject* callable) {
  if (Py_IS_TYPE(callable, &_PyMethodWrapper_Type)) {
    return (PyObject*)((tr_wrapperobject*)callable)->descr;
  }
  if (PyCFunction_Check(callable)) {
    // Bound to an object (a method), to a class (a classmethod), or to a
    // class by its own class (`super().__instancecheck__` in a metaclass).
    PyObject* self = PyCFunction_GET_SELF(callable);
    if (self != NULL && !PyModule_Check(self)) {
      PyMethodDef* ml = ((PyCFunctionObject*)callable)->m_ml;
      PyObject* d = NULL;
      if (PyType_Check(self)) {
        d = tr_descr_of((PyTypeObject*)self, ml, &PyClassMethodDescr_Type);
      }
      if (d == NULL) {
        d = tr_descr_of(Py_TYPE(self), ml, &PyMethodDescr_Type);
      }
      if (d != NULL) {
        return d;
      }
    }
    return callable;
  }
  return PyMethod_Check(callable) ? PyMethod_GET_FUNCTION(callable) : callable;
}

// property, classmethod and staticmethod as CPython 3.12 lays them out
// (descrobject.c, funcobject.c): what each holds.
typedef struct {
  PyObject_HEAD
  PyObject* prop_get;
  PyObject* prop_set;
  PyObject* prop_del;
} tr_propertyobject;

typedef struct {
  PyObject_HEAD
  PyObject* cm_callable;
} tr_methodobject;

// What a staticmethod or a classmethod wraps (borrowed); `d` itself for
// anything else, and for one that was not set up.
PyObject* tr_method_wraps(PyObject* d) {
  int method = Py_IS_TYPE(d, &PyClassMethod_Type) || Py_IS_TYPE(d, &PyStaticMethod_Type);
  return method && ((tr_methodobject*)d)->cm_callable != NULL ? ((tr_methodobject*)d)->cm_callable : d;
}

// Whether `func` is, by identity, what the class `tp` has under a name: in
// the namespace of one of the classes it resolves names in, a value, what a
// property, a classmethod or a staticmethod there holds, or what the class
// of a value there, one written in Python, has under __get__ or __set__.
// Never what `tp` has under __del__. The namespaces are read as C
// containers, and the three names are looked up only where every key of
// every namespace asked is a str itself (class_lookup); a class with
// another key names nothing: runs no Python code.
static int type_names(PyTypeObject* tp, PyObject* func) {
  static PyObject* names[3];
  if (names[0] == NULL) {
    PyObject* del = PyUnicode_InternFromString("__del__");
    PyObject* get = PyUnicode_InternFromString("__get__");
    PyObject* set = PyUnicode_InternFromString("__set__");
    if (del == NULL || get == NULL || set == NULL) {
      PyErr_Clear();
      return 0;
    }
    names[1] = get;
    names[2] = set;
    names[0] = del;
  }
  PyObject* mro = tp->tp_mro;
  int refused = 0;
  if (mro == NULL || !PyTuple_Check(mro) || class_lookup(tp, names[0], &refused) == func || refused) {
    return 0;
  }
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(mro); i++) {
    PyObject* dict = PyType_GetDict((PyTypeObject*)PyTuple_GET_ITEM(mro, i));
    if (dict == NULL) {
      PyErr_Clear();
      continue;
    }
    Py_ssize_t pos = 0;
    PyObject* key;
    PyObject* value;
    int found = 0;
    while (!found && PyDict_Next(dict, &pos, &key, &value)) {
      if (value == func) {
        found = 1;
      } else if (PyObject_TypeCheck(value, &PyProperty_Type)) {
        tr_propertyobject* p = (tr_propertyobject*)value;
        found = p->prop_get == func || p->prop_set == func || p->prop_del == func;
      } else if (PyObject_TypeCheck(value, &PyClassMethod_Type) || PyObject_TypeCheck(value, &PyStaticMethod_Type)) {
        found = ((tr_methodobject*)value)->cm_callable == func;
      } else if (PyType_HasFeature(Py_TYPE(value), Py_TPFLAGS_HEAPTYPE)) {
        // (NULL where the class of the value is not asked: no function.)
        found = class_lookup(Py_TYPE(value), names[1], &refused) == func || class_lookup(Py_TYPE(value), names[2], &refused) == func;
      }
    }
    Py_DECREF(dict);
    if (found) {
      return 1;
    }
  }
  return 0;
}

// Whether `code` is `in` or, `depth` levels down at most, among the code
// objects in its constants: a function, a class body, a lambda or a
// comprehension that the source of `in` holds.
static int code_within(PyCodeObject* in, PyObject* code, int depth) {
  if ((PyObject*)in == code) {
    return 1;
  }
  PyObject* consts = in->co_consts;
  for (Py_ssize_t i = 0; depth > 0 && i < PyTuple_GET_SIZE(consts); i++) {
    PyObject* c = PyTuple_GET_ITEM(consts, i);
    if (PyCode_Check(c) && code_within((PyCodeObject*)c, code, depth - 1)) {
      return 1;
    }
  }
  return 0;
}

// What `value` (what a namespace has under a name) holds as a function, for
// `placed`: `value` itself, or what its own dict has under __wrapped__ (as
// functools.wraps and functools.cache leave it), four deep at most. With
// `nested` the function sought is one whose code `code` lies inside the
// code of a function held here that has the same globals; else it is
// `func` itself, by identity.
static int holds_function(PyObject* value, PyObject* func, PyObject* code, int nested) {
  for (int depth = 0; value != NULL && depth < 4; depth++) {
    if (PyFunction_Check(value)) {
      if (!nested) {
        if (value == func) {
          return 1;
        }
      } else if (PyFunction_GET_GLOBALS(value) == PyFunction_GET_GLOBALS(func) &&
                 code_within((PyCodeObject*)PyFunction_GET_CODE(value), code, 8)) {
        return 1;
      }
    }
    PyObject** at = _PyObject_GetDictPtr(value);
    PyObject* dict = at == NULL ? NULL : *at;
    PyObject *k, *v;
    Py_ssize_t pos = 0;
    value = NULL;
    // (Asked by a name: only where every key is a str itself, see the head.)
    while (dict != NULL && PyDict_CheckExact(dict) && tr_names_asks(dict) && PyDict_Next(dict, &pos, &k, &v)) {
      if (PyUnicode_CheckExact(k) && PyUnicode_CompareWithASCIIString(k, "__wrapped__") == 0) {
        value = v;
        break;
      }
    }
  }
  return 0;
}

// What the exact dict `dict` has under the ASCII name `name[0..n)`
// (borrowed), or NULL: nothing, or a dict the engine does not ask by a name
// (tr_names_asks: a key of it is no str itself). Read as a C container.
static PyObject* named(PyObject* dict, const char* name, Py_ssize_t n) {
  PyObject *k, *v;
  Py_ssize_t pos = 0;
  if (!tr_names_asks(dict)) {
    return NULL;
  }
  while (PyDict_Next(dict, &pos, &k, &v)) {
    if (PyUnicode_CheckExact(k) && PyUnicode_IS_ASCII(k) && PyUnicode_GET_LENGTH(k) == n &&
        memcmp(PyUnicode_DATA(k), name, n) == 0) {
      return v;
    }
  }
  return NULL;
}

// Whether `func`, a Python function by exact type, STANDS WHERE THE
// QUALIFIED NAME OF ITS CODE SAYS IT WAS DEFINED, starting at its globals.
// The name only guides the walk; what is compared is an object:
//   - `a`: the globals have `func` itself under `a`, or an object that
//     holds it (holds_function);
//   - `A.b` (and `A.B.c`): the globals have a class under `A`, whose own
//     dict has under `b` the function, an object that holds it, or a
//     property, a classmethod or a staticmethod by exact type that does;
//   - `a.<locals>...` and `A.b.<locals>...`: the function found at `a` or
//     `A.b` has the globals of `func`, and the code of `func` is among the
//     constants of its code, eight levels down at most (a function, a
//     lambda, a comprehension or a method of a class that it defines).
// A CLASS ON THE WAY must be the class that is defined under that path, not
// one that the namespace only names (an import): a class written in Python
// whose own qualified name is the path walked so far; and for the outermost
// one, the module that its own dict names under `__module__` is loaded and
// holds the class itself under its name. That module's name is handed out
// in `home` (borrowed; NULL: no class on the way) for the caller to judge
// as it judges the module of the function.
// Every other shape is not placed: a name that is not ASCII, a module's own
// code, a lambda bound to a name, a function made by exec. 0: not placed;
// 1: `func` itself stands there; 2: a function stands there that defines
// it. The dicts are read as C containers: runs no Python code. Each is a
// namespace asked by a name: one with a key that is no str itself is not
// asked (tr_names_asks, which counts it), and the function is not placed.
int tr_function_placed(PyObject* func, PyObject** home) {
  *home = NULL;
  if (func == NULL || !PyFunction_Check(func)) {
    return 0;
  }
  PyObject* code = PyFunction_GET_CODE(func);
  PyObject* qual = ((PyCodeObject*)code)->co_qualname;
  PyObject* dict = PyFunction_GET_GLOBALS(func);
  if (qual == NULL || !PyUnicode_CheckExact(qual) || !PyUnicode_IS_ASCII(qual) || !PyDict_CheckExact(dict)) {
    return 0;
  }
  const char* text = (const char*)PyUnicode_DATA(qual);
  Py_ssize_t len = PyUnicode_GET_LENGTH(qual);
  // The dict of the class that is being read, counted while it is.
  PyObject* held = NULL;
  int found = 0;
  for (Py_ssize_t at = 0; at < len;) {
    Py_ssize_t end = at;
    while (end < len && text[end] != '.') {
      end++;
    }
    PyObject* value = named(dict, text + at, end - at);
    if (value == NULL) {
      break;
    }
    int nested = len - end >= 10 && memcmp(text + end, ".<locals>.", 10) == 0;
    if (end == len || nested) {
      if (Py_IS_TYPE(value, &PyProperty_Type)) {
        tr_propertyobject* p = (tr_propertyobject*)value;
        found = holds_function(p->prop_get, func, code, nested) || holds_function(p->prop_set, func, code, nested) ||
                holds_function(p->prop_del, func, code, nested);
      } else if (Py_IS_TYPE(value, &PyClassMethod_Type) || Py_IS_TYPE(value, &PyStaticMethod_Type)) {
        found = holds_function(((tr_methodobject*)value)->cm_callable, func, code, nested);
      } else {
        found = holds_function(value, func, code, nested);
      }
      found = found ? 1 + nested : 0;
      break;
    }
    if (!PyType_Check(value) || !PyType_HasFeature((PyTypeObject*)value, Py_TPFLAGS_HEAPTYPE)) {
      break;
    }
    PyObject* own = ((PyHeapTypeObject*)value)->ht_qualname;
    if (own == NULL || !PyUnicode_CheckExact(own) || !PyUnicode_IS_ASCII(own) || PyUnicode_GET_LENGTH(own) != end ||
        memcmp(PyUnicode_DATA(own), text, end) != 0) {
      break;
    }
    dict = PyType_GetDict((PyTypeObject*)value);
    Py_XDECREF(held);
    held = dict;
    if (dict == NULL || !PyDict_CheckExact(dict)) {
      PyErr_Clear();
      break;
    }
    if (at == 0) {
      // Where the outermost class says it was defined.
      PyObject* module = named(dict, "__module__", 10);
      PyObject* loaded = NULL;
      PyObject *k, *m;
      Py_ssize_t pos = 0;
      PyObject* modules = PyImport_GetModuleDict();
      while (module != NULL && PyUnicode_CheckExact(module) && modules != NULL && tr_names_asks(modules) &&
             PyDict_Next(modules, &pos, &k, &m)) {
        if (PyUnicode_CheckExact(k) && PyUnicode_Compare(k, module) == 0) {
          loaded = PyModule_CheckExact(m) ? PyModule_GetDict(m) : NULL;
          break;
        }
      }
      if (loaded == NULL || !PyDict_CheckExact(loaded) || named(loaded, text, end) != value) {
        break;
      }
      *home = module;
    }
    at = end + 1;
  }
  Py_XDECREF(held);
  if (!found) {
    *home = NULL;
  }
  return found;
}

// Whether `o` names the frame that is entered: with `generator`, the frame
// of that generator: `o` is it; else a frame of the Python function `func`:
// `o` is it, a method of it, an object whose class has it under a name
// (type_names), or a class that has. `inner`: `o` is an item of an operand,
// or what an operand is bound to or calls, and is asked no further.
static int operand_names(PyObject* o, PyObject* func, PyObject* generator, int inner) {
  if (o == NULL) {
    return 0;
  }
  if (generator != NULL) {
    if (o == generator) {
      return 1;
    }
  } else if (o == func || (Py_IS_TYPE(o, &PyMethod_Type) && PyMethod_GET_FUNCTION(o) == func) ||
             type_names(Py_TYPE(o), func) || (PyType_Check(o) && type_names((PyTypeObject*)o, func))) {
    return 1;
  }
  if (inner) {
    return 0;
  }
  // The items of an exact list or tuple, each asked as itself (C code
  // that is handed a container compares, orders and adds up its items).
  if (PyList_CheckExact(o) || PyTuple_CheckExact(o)) {
    Py_ssize_t n = PyList_CheckExact(o) ? PyList_GET_SIZE(o) : PyTuple_GET_SIZE(o);
    for (Py_ssize_t i = 0; i < n && i < 256; i++) {
      PyObject* item = PyList_CheckExact(o) ? PyList_GET_ITEM(o, i) : PyTuple_GET_ITEM(o, i);
      if (operand_names(item, func, generator, 1)) {
        return 1;
      }
    }
    return 0;
  }
  // What a bound callable is bound to, and what a partial calls.
  PyObject* held = NULL;
  if (Py_IS_TYPE(o, &PyMethod_Type)) {
    held = PyMethod_GET_SELF(o);
  } else if (PyCFunction_Check(o)) {
    held = PyCFunction_GET_SELF(o);
  } else if (Py_IS_TYPE(o, &_PyMethodWrapper_Type)) {
    held = ((tr_wrapperobject*)o)->self;
  } else {
    held = tr_partial_func(o);
  }
  return operand_names(held, func, generator, 1);
}

// Whether an instruction with these operands names the frame that is
// entered under it: a frame of the function `func`, or, with `generator`,
// that generator's. See exec/foreign.rs. Runs no Python code.
int tr_instr_names(PyObject* const* operands, Py_ssize_t n, PyObject* func, PyObject* generator) {
  for (Py_ssize_t i = 0; i < n; i++) {
    if (operand_names(operands[i], func, generator, 0)) {
      return 1;
    }
  }
  return 0;
}

// What `object` itself has under __getattribute__ (borrowed; NULL: not
// asked), from its own namespace.
static PyObject* object_getattribute(PyObject* name) {
  PyObject* dict = PyType_GetDict(&PyBaseObject_Type);
  PyObject* found = dict == NULL ? NULL : tr_names_get(dict, name);
  Py_XDECREF(dict);
  return found;
}

// The Python function obj's type runs for obj(...) (its __call__) or, with
// getattr, for an attribute the generic lookup misses (its __getattr__), if
// obj's type is a class defined in Python and that's a plain function.
// Borrowed; NULL too where the class is not asked (class_lookup): the
// caller then calls the object, or loads from it, as CPython does. Runs no
// Python code.
PyObject* tr_type_function(PyObject* obj, int getattr) {
  static PyObject* names[2];
  if (names[0] == NULL) {
    names[0] = PyUnicode_InternFromString("__call__");
    names[1] = PyUnicode_InternFromString("__getattr__");
    if (names[0] == NULL || names[1] == NULL) {
      PyErr_Clear();
      return NULL;
    }
  }
  PyTypeObject* tp = Py_TYPE(obj);
  if (!PyType_HasFeature(tp, Py_TPFLAGS_HEAPTYPE)) {
    return NULL;
  }
  int refused;
  PyObject* f = class_lookup(tp, names[getattr ? 1 : 0], &refused);
  return f != NULL && PyFunction_Check(f) ? f : NULL;
}

// Whether obj's class runs f for `name` (looked up on the class only); 0
// where the class is not asked (class_lookup).
int tr_type_attr_is(PyObject* obj, PyObject* name, PyObject* f) {
  int refused;
  return f != NULL && class_lookup(Py_TYPE(obj), name, &refused) == f;
}

// Whether dict d has `name`: 1 or 0, and -2 where the engine does not ask
// (tr_names_asks: d holds a key that is no str itself; or `name` is none).
// Runs no Python code.
static int tr_dict_names(PyObject* d, PyObject* name) {
  if (!PyUnicode_CheckExact(name) || !tr_names_asks(d)) {
    return -2;
  }
  int has = PyDict_Contains(d, name);
  if (has < 0) {
    PyErr_Clear();
    return -2;
  }
  return has;
}

// Whether loading `name` from obj falls back to its class's __getattr__,
// which is f: the class has object's __getattribute__ and no attribute by
// that name, and obj's __dict__ (if any) doesn't have it either. Runs no
// Python code; 0 with no exception set if not (or on error, or where
// obj's class or its __dict__ is one the engine does not ask: class_lookup,
// tr_dict_names).
int tr_getattr_falls_back(PyObject* obj, PyObject* name, PyObject* f) {
  static PyObject *getattr_name, *getattribute_name, *generic;
  if (generic == NULL) {
    getattr_name = PyUnicode_InternFromString("__getattr__");
    getattribute_name = PyUnicode_InternFromString("__getattribute__");
    if (getattr_name == NULL || getattribute_name == NULL) {
      PyErr_Clear();
      return 0;
    }
    generic = object_getattribute(getattribute_name);
  }
  PyTypeObject* tp = Py_TYPE(obj);
  int refused;
  if (f == NULL || generic == NULL || class_lookup(tp, getattr_name, &refused) != f ||
      class_lookup(tp, getattribute_name, &refused) != generic || class_lookup(tp, name, &refused) != NULL) {
    return 0;
  }
  if (tp->tp_dictoffset == 0) {
    return 1;
  }
  PyObject* dict = PyObject_GenericGetDict(obj, NULL);
  if (dict == NULL) {
    PyErr_Clear();
    return 0;
  }
  int has = PyDict_Check(dict) ? tr_dict_names(dict, name) : -2;
  Py_DECREF(dict);
  return has == 0;
}

PyObject* tr_call(PyObject* const* in, int argc, PyObject* kwnames) {
  PyObject* callable = in[0];
  PyObject* const* args = in + 1;
  int total = argc + 1;
  if (callable == NULL) {
    callable = in[1];
    args = in + 2;
    total = argc;
  }
  Py_ssize_t nkw = kwnames ? PyTuple_GET_SIZE(kwnames) : 0;
  return PyObject_Vectorcall(callable, args, total - nkw, kwnames);
}

PyObject* tr_binary_op(int op, PyObject* lhs, PyObject* rhs) {
  switch (op) {
    case NB_ADD: return PyNumber_Add(lhs, rhs);
    case NB_AND: return PyNumber_And(lhs, rhs);
    case NB_FLOOR_DIVIDE: return PyNumber_FloorDivide(lhs, rhs);
    case NB_LSHIFT: return PyNumber_Lshift(lhs, rhs);
    case NB_MATRIX_MULTIPLY: return PyNumber_MatrixMultiply(lhs, rhs);
    case NB_MULTIPLY: return PyNumber_Multiply(lhs, rhs);
    case NB_REMAINDER: return PyNumber_Remainder(lhs, rhs);
    case NB_OR: return PyNumber_Or(lhs, rhs);
    case NB_POWER: return PyNumber_Power(lhs, rhs, Py_None);
    case NB_RSHIFT: return PyNumber_Rshift(lhs, rhs);
    case NB_SUBTRACT: return PyNumber_Subtract(lhs, rhs);
    case NB_TRUE_DIVIDE: return PyNumber_TrueDivide(lhs, rhs);
    case NB_XOR: return PyNumber_Xor(lhs, rhs);
    case NB_INPLACE_ADD: return PyNumber_InPlaceAdd(lhs, rhs);
    case NB_INPLACE_AND: return PyNumber_InPlaceAnd(lhs, rhs);
    case NB_INPLACE_FLOOR_DIVIDE: return PyNumber_InPlaceFloorDivide(lhs, rhs);
    case NB_INPLACE_LSHIFT: return PyNumber_InPlaceLshift(lhs, rhs);
    case NB_INPLACE_MATRIX_MULTIPLY: return PyNumber_InPlaceMatrixMultiply(lhs, rhs);
    case NB_INPLACE_MULTIPLY: return PyNumber_InPlaceMultiply(lhs, rhs);
    case NB_INPLACE_REMAINDER: return PyNumber_InPlaceRemainder(lhs, rhs);
    case NB_INPLACE_OR: return PyNumber_InPlaceOr(lhs, rhs);
    case NB_INPLACE_POWER: return PyNumber_InPlacePower(lhs, rhs, Py_None);
    case NB_INPLACE_RSHIFT: return PyNumber_InPlaceRshift(lhs, rhs);
    case NB_INPLACE_SUBTRACT: return PyNumber_InPlaceSubtract(lhs, rhs);
    case NB_INPLACE_TRUE_DIVIDE: return PyNumber_InPlaceTrueDivide(lhs, rhs);
    case NB_INPLACE_XOR: return PyNumber_InPlaceXor(lhs, rhs);
  }
  PyErr_Format(PyExc_SystemError, "bad BINARY_OP oparg %d", op);
  return NULL;
}

// MAKE_FUNCTION: in = [defaults?, kwdefaults?, annotations?, closure?, code].
// Fields are set directly, as bytecodes.c does: in 3.12 annotations are a flat
// tuple that PyFunction_SetAnnotations would reject.
PyObject* tr_make_function(_PyInterpreterFrame* f, int flags, PyObject* const* in) {
  int n = 0;
  PyObject* defaults = (flags & 0x01) ? in[n++] : NULL;
  PyObject* kwdefaults = (flags & 0x02) ? in[n++] : NULL;
  PyObject* annotations = (flags & 0x04) ? in[n++] : NULL;
  PyObject* closure = (flags & 0x08) ? in[n++] : NULL;
  PyFunctionObject* func = (PyFunctionObject*)PyFunction_New(in[n], f->f_globals);
  if (func == NULL) {
    return NULL;
  }
  Py_XSETREF(func->func_closure, Py_XNewRef(closure));
  Py_XSETREF(func->func_annotations, Py_XNewRef(annotations));
  Py_XSETREF(func->func_kwdefaults, Py_XNewRef(kwdefaults));
  Py_XSETREF(func->func_defaults, Py_XNewRef(defaults));
  return (PyObject*)func;
}

PyObject* tr_load_from_dict_or_deref(_PyInterpreterFrame* f, PyObject* class_dict, int slot) {
  PyObject* name = slot_name(f, slot);
  PyObject* value;
  if (PyDict_CheckExact(class_dict)) {
    value = PyDict_GetItemWithError(class_dict, name);
    if (value != NULL) {
      return Py_NewRef(value);
    }
    if (PyErr_Occurred()) {
      return NULL;
    }
  } else {
    value = PyObject_GetItem(class_dict, name);
    if (value != NULL) {
      return value;
    }
    if (!PyErr_ExceptionMatches(PyExc_KeyError)) {
      return NULL;
    }
    PyErr_Clear();
  }
  value = PyCell_GET(f->localsplus[slot]);
  if (value == NULL) {
    tr_unbound_deref(f, slot);
    return NULL;
  }
  return Py_NewRef(value);
}

// RAISE_VARARGS (do_raise). exc/cause are borrowed and may be NULL.
int tr_do_raise(PyObject* exc, PyObject* cause) {
  PyObject *type = NULL, *value = NULL;
  if (exc == NULL) {
    // Reraise.
    PyObject* handled = PyErr_GetHandledException();
    if (handled == NULL) {
      PyErr_SetString(PyExc_RuntimeError, "No active exception to reraise");
      return -1;
    }
    PyErr_SetRaisedException(handled);
    return -2;
  }
  if (PyExceptionClass_Check(exc)) {
    type = Py_NewRef(exc);
    value = PyObject_CallNoArgs(exc);
    if (value == NULL) {
      goto raise_error;
    }
    if (!PyExceptionInstance_Check(value)) {
      PyErr_Format(
          PyExc_TypeError,
          "calling %R should have returned an instance of BaseException, not %R",
          type, Py_TYPE(value));
      goto raise_error;
    }
  } else if (PyExceptionInstance_Check(exc)) {
    value = Py_NewRef(exc);
    type = Py_NewRef(PyExceptionInstance_Class(exc));
  } else {
    PyErr_SetString(PyExc_TypeError, "exceptions must derive from BaseException");
    goto raise_error;
  }
  if (cause) {
    PyObject* fixed_cause;
    if (PyExceptionClass_Check(cause)) {
      fixed_cause = PyObject_CallNoArgs(cause);
      if (fixed_cause == NULL) {
        goto raise_error;
      }
    } else if (PyExceptionInstance_Check(cause)) {
      fixed_cause = Py_NewRef(cause);
    } else if (Py_IsNone(cause)) {
      fixed_cause = NULL;
    } else {
      PyErr_SetString(PyExc_TypeError, "exception causes must derive from BaseException");
      goto raise_error;
    }
    PyException_SetCause(value, fixed_cause);
  }
  PyErr_SetObject(type, value);
raise_error:
  Py_XDECREF(value);
  Py_XDECREF(type);
  return -1;
}

static int check_except_type_valid(PyObject* right) {
  if (PyTuple_Check(right)) {
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(right); i++) {
      if (!PyExceptionClass_Check(PyTuple_GET_ITEM(right, i))) {
        PyErr_SetString(PyExc_TypeError, CANNOT_CATCH_MSG);
        return -1;
      }
    }
  } else if (!PyExceptionClass_Check(right)) {
    PyErr_SetString(PyExc_TypeError, CANNOT_CATCH_MSG);
    return -1;
  }
  return 0;
}

static int check_except_star_type_valid(PyObject* right) {
  if (check_except_type_valid(right) < 0) {
    return -1;
  }
  int is_subclass = 0;
  if (PyTuple_Check(right)) {
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(right); i++) {
      is_subclass = PyObject_IsSubclass(PyTuple_GET_ITEM(right, i), PyExc_BaseExceptionGroup);
      if (is_subclass < 0) {
        return -1;
      }
      if (is_subclass) {
        break;
      }
    }
  } else {
    is_subclass = PyObject_IsSubclass(right, PyExc_BaseExceptionGroup);
    if (is_subclass < 0) {
      return -1;
    }
  }
  if (is_subclass) {
    PyErr_SetString(PyExc_TypeError, CANNOT_EXCEPT_STAR_EG);
    return -1;
  }
  return 0;
}

static int exception_group_match(
    _PyInterpreterFrame* f,
    PyObject* exc_value,
    PyObject* match_type,
    PyObject** match,
    PyObject** rest) {
  if (Py_IsNone(exc_value)) {
    *match = Py_NewRef(Py_None);
    *rest = Py_NewRef(Py_None);
    return 0;
  }
  if (PyErr_GivenExceptionMatches(exc_value, match_type)) {
    // Full match of exc itself.
    if (PyObject_TypeCheck(exc_value, (PyTypeObject*)PyExc_BaseExceptionGroup)) {
      *match = Py_NewRef(exc_value);
    } else {
      // Naked exception: wrap it (_PyExc_CreateExceptionGroup).
      PyObject* wrapped = PyObject_CallFunction(PyExc_BaseExceptionGroup, "s(O)", "", exc_value);
      if (wrapped == NULL) {
        return -1;
      }
      PyFrameObject* frame_obj = f->frame_obj ? f->frame_obj : THP_PyFrame_MakeAndSetFrameObject(f);
      if (frame_obj != NULL) {
        PyObject* tb = _PyTraceBack_FromFrame(NULL, frame_obj);
        if (tb == NULL) {
          Py_DECREF(wrapped);
          return -1;
        }
        PyException_SetTraceback(wrapped, tb);
        Py_DECREF(tb);
      }
      *match = wrapped;
    }
    *rest = Py_NewRef(Py_None);
    return 0;
  }
  // Check for a partial match if it's an exception group.
  if (PyObject_TypeCheck(exc_value, (PyTypeObject*)PyExc_BaseExceptionGroup)) {
    PyObject* pair = PyObject_CallMethod(exc_value, "split", "(O)", match_type);
    if (pair == NULL) {
      return -1;
    }
    if (!PyTuple_CheckExact(pair)) {
      PyErr_Format(
          PyExc_TypeError, "%.200s.split must return a tuple, not %.200s",
          Py_TYPE(exc_value)->tp_name, Py_TYPE(pair)->tp_name);
      Py_DECREF(pair);
      return -1;
    }
    // Tuples longer than 2 are allowed for backwards compatibility.
    if (PyTuple_GET_SIZE(pair) < 2) {
      PyErr_Format(
          PyExc_TypeError, "%.200s.split must return a 2-tuple, got tuple of size %zd",
          Py_TYPE(exc_value)->tp_name, PyTuple_GET_SIZE(pair));
      Py_DECREF(pair);
      return -1;
    }
    *match = Py_NewRef(PyTuple_GET_ITEM(pair, 0));
    *rest = Py_NewRef(PyTuple_GET_ITEM(pair, 1));
    Py_DECREF(pair);
    return 0;
  }
  *match = Py_NewRef(Py_None);
  *rest = Py_NewRef(exc_value);
  return 0;
}

// Writes the unpacked values to out[0..] in Python order (first item first).
static int unpack_iterable(PyObject* v, int argcnt, int argcntafter, PyObject** out) {
  int i = 0;
  PyObject* it = PyObject_GetIter(v);
  if (it == NULL) {
    if (PyErr_ExceptionMatches(PyExc_TypeError) && Py_TYPE(v)->tp_iter == NULL &&
        !PySequence_Check(v)) {
      PyErr_Format(
          PyExc_TypeError, "cannot unpack non-iterable %.200s object", Py_TYPE(v)->tp_name);
    }
    return -1;
  }
  for (; i < argcnt; i++) {
    PyObject* w = PyIter_Next(it);
    if (w == NULL) {
      if (!PyErr_Occurred()) {
        if (argcntafter == -1) {
          PyErr_Format(
              PyExc_ValueError,
              "not enough values to unpack (expected %d, got %d)", argcnt, i);
        } else {
          PyErr_Format(
              PyExc_ValueError,
              "not enough values to unpack (expected at least %d, got %d)",
              argcnt + argcntafter, i);
        }
      }
      goto error;
    }
    out[i] = w;
  }
  if (argcntafter == -1) {
    PyObject* w = PyIter_Next(it);
    if (w == NULL) {
      if (PyErr_Occurred()) {
        goto error;
      }
      Py_DECREF(it);
      return 0;
    }
    Py_DECREF(w);
    PyErr_Format(PyExc_ValueError, "too many values to unpack (expected %d)", argcnt);
    goto error;
  }
  PyObject* l = PySequence_List(it);
  if (l == NULL) {
    goto error;
  }
  out[i++] = l;
  Py_ssize_t ll = PyList_GET_SIZE(l);
  if (ll < argcntafter) {
    PyErr_Format(
        PyExc_ValueError,
        "not enough values to unpack (expected at least %d, got %zd)",
        argcnt + argcntafter, argcnt + ll);
    goto error;
  }
  for (int j = 0; j < argcntafter; j++) {
    out[i++] = Py_NewRef(PyList_GET_ITEM(l, ll - argcntafter + j));
  }
  if (PyList_SetSlice(l, ll - argcntafter, ll, NULL) < 0) {
    goto error;
  }
  Py_DECREF(it);
  return 0;
error:
  for (int j = 0; j < i; j++) {
    Py_CLEAR(out[j]);
  }
  Py_XDECREF(it);
  return -1;
}

static PyObject* import_name(
    _PyInterpreterFrame* f,
    PyObject* name,
    PyObject* fromlist,
    PyObject* level) {
  PyObject* import_func = PyObject_GetItem(f->f_builtins, ID(__import__));
  if (import_func == NULL) {
    if (PyErr_ExceptionMatches(PyExc_KeyError)) {
      PyErr_SetString(PyExc_ImportError, "__import__ not found");
    }
    return NULL;
  }
  // CPython calls PyImport_ImportModuleLevelObject directly when this is the
  // default __import__, which is what that function does anyway.
  PyObject* locals = f->f_locals;
  PyObject* stack[5] = {name, f->f_globals, locals == NULL ? Py_None : locals, fromlist, level};
  PyObject* res = PyObject_Vectorcall(import_func, stack, 5, NULL);
  Py_DECREF(import_func);
  return res;
}

static PyObject* import_from(PyObject* v, PyObject* name) {
  PyObject *x, *fullmodname, *pkgname, *pkgpath, *pkgname_or_unknown, *errmsg;
  if (_PyObject_LookupAttr(v, name, &x) != 0) {
    return x;
  }
  // Issue #17636: in case this failed because of a circular relative import,
  // try to fall back on reading the module directly from sys.modules.
  pkgname = PyObject_GetAttr(v, ID(__name__));
  if (pkgname == NULL) {
    goto error;
  }
  if (!PyUnicode_Check(pkgname)) {
    Py_CLEAR(pkgname);
    goto error;
  }
  fullmodname = PyUnicode_FromFormat("%U.%U", pkgname, name);
  if (fullmodname == NULL) {
    Py_DECREF(pkgname);
    return NULL;
  }
  x = PyImport_GetModule(fullmodname);
  Py_DECREF(fullmodname);
  if (x == NULL && !PyErr_Occurred()) {
    goto error;
  }
  Py_DECREF(pkgname);
  return x;
error:
  pkgpath = PyModule_GetFilenameObject(v);
  if (pkgname == NULL) {
    pkgname_or_unknown = PyUnicode_FromString("<unknown module name>");
    if (pkgname_or_unknown == NULL) {
      Py_XDECREF(pkgpath);
      return NULL;
    }
  } else {
    pkgname_or_unknown = pkgname;
  }
  PyObject* path_for_error = NULL;
  if (pkgpath == NULL || !PyUnicode_Check(pkgpath)) {
    PyErr_Clear();
    errmsg = PyUnicode_FromFormat(
        "cannot import name %R from %R (unknown location)", name, pkgname_or_unknown);
  } else {
    PyObject* spec = PyObject_GetAttr(v, ID(__spec__));
    int initializing = 0;
    if (spec == NULL) {
      PyErr_Clear();
    } else {
      PyObject* value;
      if (_PyObject_LookupAttr(spec, ID(_initializing), &value) < 0) {
        PyErr_Clear();
      } else if (value != NULL) {
        initializing = PyObject_IsTrue(value);
        Py_DECREF(value);
        if (initializing < 0) {
          PyErr_Clear();
          initializing = 0;
        }
      }
      Py_DECREF(spec);
    }
    const char* fmt = initializing
        ? "cannot import name %R from partially initialized module %R "
          "(most likely due to a circular import) (%S)"
        : "cannot import name %R from %R (%S)";
    errmsg = PyUnicode_FromFormat(fmt, name, pkgname_or_unknown, pkgpath);
    path_for_error = pkgpath;
  }
  if (errmsg != NULL) {
    // _PyErr_SetImportErrorWithNameFrom.
    PyErr_SetImportError(errmsg, pkgname, path_for_error);
    PyObject* exc = PyErr_GetRaisedException();
    if (PyErr_GivenExceptionMatches(exc, PyExc_ImportError)) {
      (void)PyObject_SetAttrString(exc, "name_from", name);
    }
    PyErr_SetRaisedException(exc);
  }
  Py_XDECREF(errmsg);
  Py_XDECREF(pkgname_or_unknown);
  Py_XDECREF(pkgpath);
  return NULL;
}

static int import_all_from(PyObject* locals, PyObject* v) {
  PyObject *all, *dict, *name, *value;
  int skip_leading_underscores = 0;
  int pos, err;
  if (_PyObject_LookupAttr(v, ID(__all__), &all) < 0) {
    return -1;
  }
  if (all == NULL) {
    if (_PyObject_LookupAttr(v, ID(__dict__), &dict) < 0) {
      return -1;
    }
    if (dict == NULL) {
      PyErr_SetString(PyExc_ImportError, "from-import-* object has no __dict__ and no __all__");
      return -1;
    }
    all = PyMapping_Keys(dict);
    Py_DECREF(dict);
    if (all == NULL) {
      return -1;
    }
    skip_leading_underscores = 1;
  }
  for (pos = 0, err = 0;; pos++) {
    name = PySequence_GetItem(all, pos);
    if (name == NULL) {
      if (!PyErr_ExceptionMatches(PyExc_IndexError)) {
        err = -1;
      } else {
        PyErr_Clear();
      }
      break;
    }
    if (!PyUnicode_Check(name)) {
      PyObject* modname = PyObject_GetAttr(v, ID(__name__));
      if (modname == NULL) {
        Py_DECREF(name);
        err = -1;
        break;
      }
      if (!PyUnicode_Check(modname)) {
        PyErr_Format(
            PyExc_TypeError, "module __name__ must be a string, not %.100s",
            Py_TYPE(modname)->tp_name);
      } else {
        PyErr_Format(
            PyExc_TypeError, "%s in %U.%s must be str, not %.100s",
            skip_leading_underscores ? "Key" : "Item", modname,
            skip_leading_underscores ? "__dict__" : "__all__", Py_TYPE(name)->tp_name);
      }
      Py_DECREF(modname);
      Py_DECREF(name);
      err = -1;
      break;
    }
    if (skip_leading_underscores && PyUnicode_GET_LENGTH(name) > 0 &&
        PyUnicode_READ_CHAR(name, 0) == '_') {
      Py_DECREF(name);
      continue;
    }
    value = PyObject_GetAttr(v, name);
    if (value == NULL) {
      err = -1;
    } else if (PyDict_CheckExact(locals)) {
      err = PyDict_SetItem(locals, name, value);
    } else {
      err = PyObject_SetItem(locals, name, value);
    }
    Py_DECREF(name);
    Py_XDECREF(value);
    if (err < 0) {
      break;
    }
  }
  Py_DECREF(all);
  return err;
}

static PyObject* match_keys(PyObject* map, PyObject* keys) {
  Py_ssize_t nkeys = PyTuple_GET_SIZE(keys);
  if (!nkeys) {
    return PyTuple_New(0);
  }
  PyObject* seen = NULL;
  PyObject* dummy = NULL;
  PyObject* values = NULL;
  PyObject* get = NULL;
  // map.get(key, default): atomically check and get without triggering
  // __missing__ (e.g. collections.defaultdict).
  int meth_found = _PyObject_GetMethod(map, ID(get), &get);
  if (get == NULL) {
    goto fail;
  }
  seen = PySet_New(NULL);
  if (seen == NULL) {
    goto fail;
  }
  dummy = PyObject_CallNoArgs((PyObject*)&PyBaseObject_Type);
  if (dummy == NULL) {
    goto fail;
  }
  values = PyTuple_New(nkeys);
  if (values == NULL) {
    goto fail;
  }
  for (Py_ssize_t i = 0; i < nkeys; i++) {
    PyObject* key = PyTuple_GET_ITEM(keys, i);
    if (PySet_Contains(seen, key) || PySet_Add(seen, key)) {
      if (!PyErr_Occurred()) {
        PyErr_Format(PyExc_ValueError, "mapping pattern checks duplicate key (%R)", key);
      }
      goto fail;
    }
    PyObject* args[] = {map, key, dummy};
    PyObject* value = meth_found ? PyObject_Vectorcall(get, args, 3, NULL)
                                 : PyObject_Vectorcall(get, &args[1], 2, NULL);
    if (value == NULL) {
      goto fail;
    }
    if (value == dummy) {
      // Key not in map: the result is None.
      Py_DECREF(value);
      Py_DECREF(values);
      values = Py_NewRef(Py_None);
      goto done;
    }
    PyTuple_SET_ITEM(values, i, value);
  }
done:
  Py_DECREF(get);
  Py_DECREF(seen);
  Py_DECREF(dummy);
  return values;
fail:
  Py_XDECREF(get);
  Py_XDECREF(seen);
  Py_XDECREF(dummy);
  Py_XDECREF(values);
  return NULL;
}

static PyObject* match_class_attr(PyObject* subject, PyObject* type, PyObject* name, PyObject* seen) {
  if (PySet_Contains(seen, name) || PySet_Add(seen, name)) {
    if (!PyErr_Occurred()) {
      PyErr_Format(
          PyExc_TypeError, "%s() got multiple sub-patterns for attribute %R",
          ((PyTypeObject*)type)->tp_name, name);
    }
    return NULL;
  }
  PyObject* attr;
  (void)_PyObject_LookupAttr(subject, name, &attr);
  return attr;
}

// On a match, a tuple of extracted attributes; otherwise NULL (check
// PyErr_Occurred to tell a failed match from an error).
static PyObject* match_class(PyObject* subject, PyObject* type, Py_ssize_t nargs, PyObject* kwargs) {
  if (!PyType_Check(type)) {
    PyErr_SetString(PyExc_TypeError, "called match pattern must be a class");
    return NULL;
  }
  if (PyObject_IsInstance(subject, type) <= 0) {
    return NULL;
  }
  PyObject* seen = PySet_New(NULL);
  if (seen == NULL) {
    return NULL;
  }
  PyObject* attrs = PyList_New(0);
  if (attrs == NULL) {
    Py_DECREF(seen);
    return NULL;
  }
  PyObject* match_args = NULL;
  if (nargs) {
    int match_self = 0;
    match_args = PyObject_GetAttrString(type, "__match_args__");
    if (match_args) {
      if (!PyTuple_CheckExact(match_args)) {
        PyErr_Format(
            PyExc_TypeError, "%s.__match_args__ must be a tuple (got %s)",
            ((PyTypeObject*)type)->tp_name, Py_TYPE(match_args)->tp_name);
        goto fail;
      }
    } else if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
      PyErr_Clear();
      // _Py_TPFLAGS_MATCH_SELF only counts if the type doesn't define
      // __match_args__.
      match_args = PyTuple_New(0);
      match_self = PyType_HasFeature((PyTypeObject*)type, _Py_TPFLAGS_MATCH_SELF);
    } else {
      goto fail;
    }
    Py_ssize_t allowed = match_self ? 1 : PyTuple_GET_SIZE(match_args);
    if (allowed < nargs) {
      const char* plural = (allowed == 1) ? "" : "s";
      PyErr_Format(
          PyExc_TypeError, "%s() accepts %d positional sub-pattern%s (%d given)",
          ((PyTypeObject*)type)->tp_name, allowed, plural, nargs);
      goto fail;
    }
    if (match_self) {
      if (PyList_Append(attrs, subject) < 0) {
        goto fail;
      }
    } else {
      for (Py_ssize_t i = 0; i < nargs; i++) {
        PyObject* name = PyTuple_GET_ITEM(match_args, i);
        if (!PyUnicode_CheckExact(name)) {
          PyErr_Format(
              PyExc_TypeError, "__match_args__ elements must be strings (got %s)",
              Py_TYPE(name)->tp_name);
          goto fail;
        }
        PyObject* attr = match_class_attr(subject, type, name, seen);
        if (attr == NULL) {
          goto fail;
        }
        if (PyList_Append(attrs, attr) < 0) {
          Py_DECREF(attr);
          goto fail;
        }
        Py_DECREF(attr);
      }
    }
    Py_CLEAR(match_args);
  }
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(kwargs); i++) {
    PyObject* name = PyTuple_GET_ITEM(kwargs, i);
    PyObject* attr = match_class_attr(subject, type, name, seen);
    if (attr == NULL) {
      goto fail;
    }
    if (PyList_Append(attrs, attr) < 0) {
      Py_DECREF(attr);
      goto fail;
    }
    Py_DECREF(attr);
  }
  Py_SETREF(attrs, PyList_AsTuple(attrs));
  Py_DECREF(seen);
  return attrs;
fail:
  Py_XDECREF(match_args);
  Py_DECREF(seen);
  Py_DECREF(attrs);
  return NULL;
}

static int check_args_iterable(PyObject* func, PyObject* args) {
  if (Py_TYPE(args)->tp_iter == NULL && !PySequence_Check(args)) {
    PyObject* funcstr = _PyObject_FunctionStr(func);
    if (funcstr != NULL) {
      PyErr_Format(
          PyExc_TypeError, "%U argument after * must be an iterable, not %.200s",
          funcstr, Py_TYPE(args)->tp_name);
      Py_DECREF(funcstr);
    }
    return -1;
  }
  return 0;
}

static void format_kwargs_error(PyObject* func, PyObject* kwargs) {
  // _PyDict_MergeEx raises AttributeError (percolated from getting 'keys')
  // instead of TypeError if its second argument is not a mapping.
  if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
    PyErr_Clear();
    PyObject* funcstr = _PyObject_FunctionStr(func);
    if (funcstr != NULL) {
      PyErr_Format(
          PyExc_TypeError, "%U argument after ** must be a mapping, not %.200s",
          funcstr, Py_TYPE(kwargs)->tp_name);
      Py_DECREF(funcstr);
    }
  } else if (PyErr_ExceptionMatches(PyExc_KeyError)) {
    PyObject* exc = PyErr_GetRaisedException();
    PyObject* args = ((PyBaseExceptionObject*)exc)->args;
    if (exc && PyTuple_Check(args) && PyTuple_GET_SIZE(args) == 1) {
      PyObject* funcstr = _PyObject_FunctionStr(func);
      if (funcstr != NULL) {
        PyObject* key = PyTuple_GET_ITEM(args, 0);
        PyErr_Format(
            PyExc_TypeError, "%U got multiple values for keyword argument '%S'",
            funcstr, key);
        Py_DECREF(funcstr);
      }
      Py_XDECREF(exc);
    } else {
      PyErr_SetRaisedException(exc);
    }
  }
}


// --- Generators and coroutines ---

static int gen_is_coroutine(PyObject* o) {
  if (PyGen_CheckExact(o)) {
    _PyInterpreterFrame* frame = (_PyInterpreterFrame*)((PyGenObject*)o)->gi_iframe;
    if (frame->f_code->co_flags & CO_ITERABLE_COROUTINE) {
      return 1;
    }
  }
  return 0;
}

// _PyCoro_GetAwaitableIter.
static PyObject* coro_get_awaitable_iter(PyObject* o) {
  if (PyCoro_CheckExact(o) || gen_is_coroutine(o)) {
    return Py_NewRef(o);
  }
  PyTypeObject* ot = Py_TYPE(o);
  unaryfunc getter = ot->tp_as_async != NULL ? ot->tp_as_async->am_await : NULL;
  if (getter != NULL) {
    PyObject* res = (*getter)(o);
    if (res != NULL) {
      if (PyCoro_CheckExact(res) || gen_is_coroutine(res)) {
        // __await__ must return an *iterator*, not a coroutine or another
        // awaitable (see PEP 492).
        PyErr_SetString(PyExc_TypeError, "__await__() returned a coroutine");
        Py_CLEAR(res);
      } else if (!PyIter_Check(res)) {
        PyErr_Format(
            PyExc_TypeError, "__await__() returned non-iterator of type '%.100s'",
            Py_TYPE(res)->tp_name);
        Py_CLEAR(res);
      }
    }
    return res;
  }
  PyErr_Format(PyExc_TypeError, "object %.100s can't be used in 'await' expression", ot->tp_name);
  return NULL;
}

// _PyGen_yf: what a suspended generator is delegating to via yield from /
// await (the receiver on top of its value stack), or NULL.
static PyObject* gen_yf(PyGenObject* gen) {
  if (gen->gi_frame_state < FRAME_CLEARED) {
    _PyInterpreterFrame* frame = (_PyInterpreterFrame*)gen->gi_iframe;
    if (gen->gi_frame_state == FRAME_CREATED) {
      return NULL;
    }
    _Py_CODEUNIT next = frame->prev_instr[1];
    if ((next.op.code != RESUME && next.op.code != INSTRUMENTED_RESUME) || next.op.arg < 2) {
      return NULL;
    }
    return Py_NewRef(frame->localsplus[frame->stacktop - 1]);
  }
  return NULL;
}

static void format_awaitable_error(PyTypeObject* type, int oparg) {
  if (type->tp_as_async == NULL || type->tp_as_async->am_await == NULL) {
    if (oparg == 1) {
      PyErr_Format(
          PyExc_TypeError,
          "'async with' received an object from __aenter__ that does not implement "
          "__await__: %.100s",
          type->tp_name);
    } else if (oparg == 2) {
      PyErr_Format(
          PyExc_TypeError,
          "'async with' received an object from __aexit__ that does not implement "
          "__await__: %.100s",
          type->tp_name);
    }
  }
}

static PyObject* stopiteration_error(_PyInterpreterFrame* f, PyObject* exc) {
  int flags = f->f_code->co_flags;
  const char* msg = NULL;
  if (PyErr_GivenExceptionMatches(exc, PyExc_StopIteration)) {
    msg = "generator raised StopIteration";
    if (flags & CO_ASYNC_GENERATOR) {
      msg = "async generator raised StopIteration";
    } else if (flags & CO_COROUTINE) {
      msg = "coroutine raised StopIteration";
    }
  } else if ((flags & CO_ASYNC_GENERATOR) &&
             PyErr_GivenExceptionMatches(exc, PyExc_StopAsyncIteration)) {
    msg = "async generator raised StopAsyncIteration";
  }
  if (msg != NULL) {
    PyObject* message = PyUnicode_FromString(msg);
    if (message == NULL) {
      return NULL;
    }
    PyObject* error = PyObject_CallOneArg(PyExc_RuntimeError, message);
    Py_DECREF(message);
    if (error == NULL) {
      return NULL;
    }
    PyException_SetCause(error, Py_NewRef(exc));
    PyException_SetContext(error, Py_NewRef(exc));
    return error;
  }
  return Py_NewRef(exc);
}

// SEND: 0 if the receiver yielded *out, 1 if it returned *out, -1 on error.
int tr_send(PyObject* receiver, PyObject* v, PyObject** out) {
  PyObject* retval;
  if (Py_IsNone(v) && PyIter_Check(receiver)) {
    retval = Py_TYPE(receiver)->tp_iternext(receiver);
  } else {
    retval = PyObject_CallMethodOneArg(receiver, ID(send), v);
  }
  if (retval == NULL) {
    if (_PyGen_FetchStopIterationValue(&retval) == 0) {
      *out = retval;
      return 1;
    }
    return -1;
  }
  *out = retval;
  return 0;
}

// genobject.c's _PyAsyncGenWrappedValue.
typedef struct {
  PyObject_HEAD
  PyObject* agw_val;
} AsyncGenWrappedValue;

static PyObject* call_intrinsic_1(_PyInterpreterFrame* f, int oparg, PyObject* value) {
  switch (oparg) {
    case 0:
      PyErr_SetString(PyExc_SystemError, "invalid intrinsic function");
      return NULL;
    case 1: {  // INTRINSIC_PRINT
      PyObject* hook = PySys_GetObject("displayhook");
      if (hook == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "lost sys.displayhook");
        return NULL;
      }
      Py_INCREF(hook);
      PyObject* res = PyObject_CallOneArg(hook, value);
      Py_DECREF(hook);
      return res;
    }
    case 2: {  // INTRINSIC_IMPORT_STAR (module and class scope only)
      if (f->f_locals == NULL) {
        PyErr_SetString(PyExc_SystemError, "no locals found during 'import *'");
        return NULL;
      }
      if (import_all_from(f->f_locals, value) < 0) {
        return NULL;
      }
      Py_RETURN_NONE;
    }
    case 3:  // INTRINSIC_STOPITERATION_ERROR
      return stopiteration_error(f, value);
    case 4: {  // INTRINSIC_ASYNC_GEN_WRAP (_PyAsyncGenValueWrapperNew)
      AsyncGenWrappedValue* o = PyObject_GC_New(AsyncGenWrappedValue, &_PyAsyncGenWrappedValue_Type);
      if (o == NULL) {
        return NULL;
      }
      o->agw_val = Py_NewRef(value);
      PyObject_GC_Track((PyObject*)o);
      return (PyObject*)o;
    }
    case 5:  // INTRINSIC_UNARY_POSITIVE
      return PyNumber_Positive(value);
    case 6:  // INTRINSIC_LIST_TO_TUPLE
      return PyList_AsTuple(value);
  }
  PyErr_Format(
      PyExc_NotImplementedError, "CFG executor: CALL_INTRINSIC_1 %d is not supported", oparg);
  return NULL;
}

int tr_generic(_PyInterpreterFrame* f, int opcode, int oparg, PyObject* const* in, PyObject** out) {
  switch (opcode) {
    case UNARY_NEGATIVE:
      out[0] = PyNumber_Negative(in[0]);
      return out[0] ? 0 : -1;
    case UNARY_INVERT:
      out[0] = PyNumber_Invert(in[0]);
      return out[0] ? 0 : -1;
    case UNARY_NOT: {
      int err = PyObject_IsTrue(in[0]);
      if (err < 0) {
        return -1;
      }
      out[0] = Py_NewRef(err == 0 ? Py_True : Py_False);
      return 0;
    }
    case BINARY_SUBSCR:
      out[0] = PyObject_GetItem(in[0], in[1]);
      return out[0] ? 0 : -1;
    case BINARY_SLICE: {
      PyObject* slice = PySlice_New(in[1], in[2], NULL);
      if (slice == NULL) {
        return -1;
      }
      out[0] = PyObject_GetItem(in[0], slice);
      Py_DECREF(slice);
      return out[0] ? 0 : -1;
    }
    case STORE_SLICE: {
      // (v, container, start, stop -- )
      PyObject* slice = PySlice_New(in[2], in[3], NULL);
      if (slice == NULL) {
        return -1;
      }
      int err = PyObject_SetItem(in[1], slice, in[0]);
      Py_DECREF(slice);
      return err ? -1 : 0;
    }
    case STORE_SUBSCR:
      // (v, container, sub -- )
      return PyObject_SetItem(in[1], in[2], in[0]) ? -1 : 0;
    case DELETE_SUBSCR:
      return PyObject_DelItem(in[0], in[1]) ? -1 : 0;
    case GET_LEN: {
      Py_ssize_t len = PyObject_Length(in[0]);
      if (len < 0) {
        return -1;
      }
      out[0] = PyLong_FromSsize_t(len);
      return out[0] ? 0 : -1;
    }
    case MATCH_MAPPING:
      out[0] = Py_NewRef(Py_TYPE(in[0])->tp_flags & Py_TPFLAGS_MAPPING ? Py_True : Py_False);
      return 0;
    case MATCH_SEQUENCE:
      out[0] = Py_NewRef(Py_TYPE(in[0])->tp_flags & Py_TPFLAGS_SEQUENCE ? Py_True : Py_False);
      return 0;
    case MATCH_KEYS:
      out[0] = match_keys(in[0], in[1]);
      return out[0] ? 0 : -1;
    case MATCH_CLASS: {
      // (subject, type, names -- attrs|None)
      PyObject* attrs = match_class(in[0], in[1], oparg, in[2]);
      if (attrs == NULL) {
        if (PyErr_Occurred()) {
          return -1;
        }
        attrs = Py_NewRef(Py_None);
      }
      out[0] = attrs;
      return 0;
    }
    case PUSH_EXC_INFO: {
      // (new_exc -- prev_exc, new_exc). Only the current exc_info item, not
      // the topmost handled exception (PyErr_GetHandledException walks the
      // chain, e.g. out of a generator into its caller).
      _PyErr_StackItem* exc_info = PyThreadState_GET()->exc_info;
      out[0] = exc_info->exc_value != NULL ? exc_info->exc_value : Py_NewRef(Py_None);
      exc_info->exc_value = Py_NewRef(in[0]);
      return 0;
    }
    case POP_EXCEPT: {
      _PyErr_StackItem* exc_info = PyThreadState_GET()->exc_info;
      Py_XSETREF(exc_info->exc_value, Py_NewRef(in[0]));
      return 0;
    }
    case CHECK_EXC_MATCH: {
      // (left, right -- left, b)
      if (check_except_type_valid(in[1]) < 0) {
        return -1;
      }
      out[0] = Py_NewRef(PyErr_GivenExceptionMatches(in[0], in[1]) ? Py_True : Py_False);
      return 0;
    }
    case CHECK_EG_MATCH: {
      // (exc_value, match_type -- rest, match)
      if (check_except_star_type_valid(in[1]) < 0) {
        return -1;
      }
      PyObject *match = NULL, *rest = NULL;
      if (exception_group_match(f, in[0], in[1], &match, &rest) < 0) {
        return -1;
      }
      if (!Py_IsNone(match)) {
        PyErr_SetHandledException(match);
      }
      out[0] = rest;
      out[1] = match;
      return 0;
    }
    case WITH_EXCEPT_START: {
      // Inputs used: exit_func (stack[-4]) and val (TOS).
      PyObject* exit_func = in[0];
      PyObject* val = in[1];
      PyObject* exc = PyExceptionInstance_Class(val);
      PyObject* tb = PyException_GetTraceback(val);
      PyObject* stack[3] = {exc, val, tb ? tb : Py_None};
      out[0] = PyObject_Vectorcall(exit_func, stack, 3, NULL);
      Py_XDECREF(tb);
      return out[0] ? 0 : -1;
    }
    case BEFORE_WITH: {
      // (mgr -- exit, res)
      PyObject* mgr = in[0];
      PyObject* enter = _PyObject_LookupSpecial(mgr, ID(__enter__));
      if (enter == NULL) {
        if (!PyErr_Occurred()) {
          PyErr_Format(
              PyExc_TypeError,
              "'%.200s' object does not support the context manager protocol",
              Py_TYPE(mgr)->tp_name);
        }
        return -1;
      }
      PyObject* exit = _PyObject_LookupSpecial(mgr, ID(__exit__));
      if (exit == NULL) {
        if (!PyErr_Occurred()) {
          PyErr_Format(
              PyExc_TypeError,
              "'%.200s' object does not support the context manager protocol "
              "(missed __exit__ method)",
              Py_TYPE(mgr)->tp_name);
        }
        Py_DECREF(enter);
        return -1;
      }
      PyObject* res = PyObject_CallNoArgs(enter);
      Py_DECREF(enter);
      if (res == NULL) {
        Py_DECREF(exit);
        return -1;
      }
      out[0] = exit;
      out[1] = res;
      return 0;
    }
    case LOAD_BUILD_CLASS: {
      PyObject* bc;
      if (PyDict_CheckExact(f->f_builtins)) {
        bc = PyDict_GetItemWithError(f->f_builtins, ID(__build_class__));
        if (bc == NULL) {
          if (!PyErr_Occurred()) {
            PyErr_SetString(PyExc_NameError, "__build_class__ not found");
          }
          return -1;
        }
        Py_INCREF(bc);
      } else {
        bc = PyObject_GetItem(f->f_builtins, ID(__build_class__));
        if (bc == NULL) {
          if (PyErr_ExceptionMatches(PyExc_KeyError)) {
            PyErr_SetString(PyExc_NameError, "__build_class__ not found");
          }
          return -1;
        }
      }
      out[0] = bc;
      return 0;
    }
    case LOAD_ASSERTION_ERROR:
      out[0] = Py_NewRef(PyExc_AssertionError);
      return 0;
    case SETUP_ANNOTATIONS: {
      PyObject* locals = f->f_locals;
      if (locals == NULL) {
        PyErr_Format(PyExc_SystemError, "no locals found when setting up annotations");
        return -1;
      }
      PyObject* ann_dict;
      if (PyDict_CheckExact(locals)) {
        ann_dict = PyDict_GetItemWithError(locals, ID(__annotations__));
        if (ann_dict == NULL) {
          if (PyErr_Occurred()) {
            return -1;
          }
          ann_dict = PyDict_New();
          if (ann_dict == NULL) {
            return -1;
          }
          int err = PyDict_SetItem(locals, ID(__annotations__), ann_dict);
          Py_DECREF(ann_dict);
          return err ? -1 : 0;
        }
        return 0;
      }
      ann_dict = PyObject_GetItem(locals, ID(__annotations__));
      if (ann_dict == NULL) {
        if (!PyErr_ExceptionMatches(PyExc_KeyError)) {
          return -1;
        }
        PyErr_Clear();
        ann_dict = PyDict_New();
        if (ann_dict == NULL) {
          return -1;
        }
        int err = PyObject_SetItem(locals, ID(__annotations__), ann_dict);
        Py_DECREF(ann_dict);
        return err ? -1 : 0;
      }
      Py_DECREF(ann_dict);
      return 0;
    }
    case LOAD_LOCALS:
      if (f->f_locals == NULL) {
        PyErr_SetString(PyExc_SystemError, "no locals found");
        return -1;
      }
      out[0] = Py_NewRef(f->f_locals);
      return 0;
    case STORE_NAME: {
      PyObject* name = co_name(f, oparg);
      PyObject* ns = f->f_locals;
      if (ns == NULL) {
        PyErr_Format(PyExc_SystemError, "no locals found when storing %R", name);
        return -1;
      }
      int err = PyDict_CheckExact(ns) ? PyDict_SetItem(ns, name, in[0])
                                      : PyObject_SetItem(ns, name, in[0]);
      return err ? -1 : 0;
    }
    case DELETE_NAME: {
      PyObject* name = co_name(f, oparg);
      PyObject* ns = f->f_locals;
      if (ns == NULL) {
        PyErr_Format(PyExc_SystemError, "no locals when deleting %R", name);
        return -1;
      }
      if (PyObject_DelItem(ns, name) != 0) {
        format_exc_check_arg(PyExc_NameError, NAME_ERROR_MSG, name);
        return -1;
      }
      return 0;
    }
    case LOAD_FROM_DICT_OR_GLOBALS: {
      PyObject* name = co_name(f, oparg);
      PyObject* ns = in[0];
      PyObject* v;
      if (PyDict_CheckExact(ns)) {
        v = PyDict_GetItemWithError(ns, name);
        if (v != NULL) {
          Py_INCREF(v);
        } else if (PyErr_Occurred()) {
          return -1;
        }
      } else {
        v = PyObject_GetItem(ns, name);
        if (v == NULL) {
          if (!PyErr_ExceptionMatches(PyExc_KeyError)) {
            return -1;
          }
          PyErr_Clear();
        }
      }
      out[0] = v != NULL ? v : load_global(f, name);
      return out[0] ? 0 : -1;
    }
    case LOAD_NAME: {
      PyObject* name = co_name(f, oparg);
      PyObject* ns = f->f_locals;
      if (ns == NULL) {
        PyErr_SetString(PyExc_SystemError, "no locals found");
        return -1;
      }
      PyObject* v;
      if (PyDict_CheckExact(ns)) {
        v = PyDict_GetItemWithError(ns, name);
        if (v != NULL) {
          Py_INCREF(v);
        } else if (PyErr_Occurred()) {
          return -1;
        }
      } else {
        v = PyObject_GetItem(ns, name);
        if (v == NULL) {
          if (!PyErr_ExceptionMatches(PyExc_KeyError)) {
            return -1;
          }
          PyErr_Clear();
        }
      }
      if (v == NULL) {
        v = PyDict_GetItemWithError(f->f_globals, name);
        if (v != NULL) {
          Py_INCREF(v);
        } else if (PyErr_Occurred()) {
          return -1;
        } else if (PyDict_CheckExact(f->f_builtins)) {
          v = PyDict_GetItemWithError(f->f_builtins, name);
          if (v == NULL) {
            if (!PyErr_Occurred()) {
              format_exc_check_arg(PyExc_NameError, NAME_ERROR_MSG, name);
            }
            return -1;
          }
          Py_INCREF(v);
        } else {
          v = PyObject_GetItem(f->f_builtins, name);
          if (v == NULL) {
            if (PyErr_ExceptionMatches(PyExc_KeyError)) {
              format_exc_check_arg(PyExc_NameError, NAME_ERROR_MSG, name);
            }
            return -1;
          }
        }
      }
      out[0] = v;
      return 0;
    }
    case STORE_GLOBAL:
      return PyDict_SetItem(f->f_globals, co_name(f, oparg), in[0]) ? -1 : 0;
    case DELETE_GLOBAL: {
      PyObject* name = co_name(f, oparg);
      if (PyDict_DelItem(f->f_globals, name) != 0) {
        if (PyErr_ExceptionMatches(PyExc_KeyError)) {
          PyErr_Clear();
          format_exc_check_arg(PyExc_NameError, NAME_ERROR_MSG, name);
        }
        return -1;
      }
      return 0;
    }
    case DELETE_ATTR:
      return PyObject_DelAttr(in[0], co_name(f, oparg)) ? -1 : 0;
    case UNPACK_SEQUENCE: {
      // Outputs bottom first, i.e. the last item first.
      PyObject* items[oparg > 0 ? oparg : 1];
      if (unpack_iterable(in[0], oparg, -1, items) < 0) {
        return -1;
      }
      for (int i = 0; i < oparg; i++) {
        out[i] = items[oparg - 1 - i];
      }
      return 0;
    }
    case UNPACK_EX: {
      int before = oparg & 0xFF, after = oparg >> 8, n = before + 1 + after;
      PyObject* items[n];
      if (unpack_iterable(in[0], before, after, items) < 0) {
        return -1;
      }
      for (int i = 0; i < n; i++) {
        out[i] = items[n - 1 - i];
      }
      return 0;
    }
    case BUILD_LIST: {
      PyObject* list = PyList_New(oparg);
      if (list == NULL) {
        return -1;
      }
      for (int i = 0; i < oparg; i++) {
        PyList_SET_ITEM(list, i, Py_NewRef(in[i]));
      }
      out[0] = list;
      return 0;
    }
    case BUILD_SET: {
      PyObject* set = PySet_New(NULL);
      if (set == NULL) {
        return -1;
      }
      for (int i = 0; i < oparg; i++) {
        if (PySet_Add(set, in[i]) < 0) {
          Py_DECREF(set);
          return -1;
        }
      }
      out[0] = set;
      return 0;
    }
    case BUILD_MAP: {
      PyObject* map = PyDict_New();
      if (map == NULL) {
        return -1;
      }
      for (int i = 0; i < oparg; i++) {
        if (PyDict_SetItem(map, in[2 * i], in[2 * i + 1]) < 0) {
          // CPython's instruction raises with its operands on the stack.
          Py_DECREF(map);
          return -3;
        }
      }
      out[0] = map;
      return 0;
    }
    case BUILD_CONST_KEY_MAP: {
      PyObject* keys = in[oparg];
      if (!PyTuple_CheckExact(keys) || PyTuple_GET_SIZE(keys) != (Py_ssize_t)oparg) {
        PyErr_SetString(PyExc_SystemError, "bad BUILD_CONST_KEY_MAP keys argument");
        return -1;
      }
      PyObject* map = PyDict_New();
      if (map == NULL) {
        return -1;
      }
      for (int i = 0; i < oparg; i++) {
        if (PyDict_SetItem(map, PyTuple_GET_ITEM(keys, i), in[i]) < 0) {
          Py_DECREF(map);
          return -1;
        }
      }
      out[0] = map;
      return 0;
    }
    case BUILD_SLICE:
      out[0] = PySlice_New(in[0], in[1], oparg == 3 ? in[2] : NULL);
      return out[0] ? 0 : -1;
    case BUILD_STRING: {
      PyObject* empty = PyUnicode_FromString("");
      if (empty == NULL) {
        return -1;
      }
      PyObject* pieces = PyTuple_New(oparg);
      if (pieces == NULL) {
        Py_DECREF(empty);
        return -1;
      }
      for (int i = 0; i < oparg; i++) {
        PyTuple_SET_ITEM(pieces, i, Py_NewRef(in[i]));
      }
      out[0] = PyUnicode_Join(empty, pieces);
      Py_DECREF(empty);
      Py_DECREF(pieces);
      return out[0] ? 0 : -1;
    }
    case LIST_APPEND:
      return PyList_Append(in[0], in[1]) ? -1 : 0;
    case SET_ADD:
      return PySet_Add(in[0], in[1]) ? -1 : 0;
    case MAP_ADD:
      return PyDict_SetItem(in[0], in[1], in[2]) ? -1 : 0;
    case LIST_EXTEND: {
      PyObject* none_val = _PyList_Extend((PyListObject*)in[0], in[1]);
      if (none_val == NULL) {
        if (PyErr_ExceptionMatches(PyExc_TypeError) && Py_TYPE(in[1])->tp_iter == NULL &&
            !PySequence_Check(in[1])) {
          PyErr_Clear();
          PyErr_Format(
              PyExc_TypeError, "Value after * must be an iterable, not %.200s",
              Py_TYPE(in[1])->tp_name);
        }
        return -1;
      }
      Py_DECREF(none_val);
      return 0;
    }
    case SET_UPDATE:
      return _PySet_Update(in[0], in[1]) < 0 ? -1 : 0;
    case DICT_UPDATE:
      if (PyDict_Update(in[0], in[1]) < 0) {
        if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
          PyErr_Format(
              PyExc_TypeError, "'%.200s' object is not a mapping", Py_TYPE(in[1])->tp_name);
        }
        return -1;
      }
      return 0;
    case DICT_MERGE:
      // (func, unused, dict, unused[oparg-1], update): see opcodes.rs.
      if (_PyDict_MergeEx(in[1], in[2], 2) < 0) {
        format_kwargs_error(in[0], in[2]);
        return -1;
      }
      return 0;
    case IMPORT_NAME:
#ifdef EAGER_IMPORT_NAME
    // Meta's lazy-imports CPython: the decoder maps both to the eager import.
    case EAGER_IMPORT_NAME:
#endif
      // (level, fromlist -- res)
      out[0] = import_name(f, co_name(f, oparg), in[1], in[0]);
      return out[0] ? 0 : -1;
    case IMPORT_FROM:
      out[0] = import_from(in[0], co_name(f, oparg));
      return out[0] ? 0 : -1;
    case IS_OP:
      out[0] = Py_NewRef((Py_Is(in[0], in[1]) ^ oparg) ? Py_True : Py_False);
      return 0;
    case CONTAINS_OP: {
      int res = PySequence_Contains(in[1], in[0]);
      if (res < 0) {
        return -1;
      }
      out[0] = Py_NewRef((res ^ oparg) ? Py_True : Py_False);
      return 0;
    }
    case FORMAT_VALUE: {
      PyObject* value = in[0];
      PyObject* fmt_spec = (oparg & 0x04) ? in[1] : NULL;
      PyObject* converted = NULL;
      switch (oparg & 0x03) {
        case 1: converted = PyObject_Str(value); break;
        case 2: converted = PyObject_Repr(value); break;
        case 3: converted = PyObject_ASCII(value); break;
      }
      if ((oparg & 0x03) != 0) {
        if (converted == NULL) {
          return -1;
        }
        value = converted;
      }
      if (PyUnicode_CheckExact(value) && fmt_spec == NULL) {
        out[0] = Py_NewRef(value);
      } else {
        out[0] = PyObject_Format(value, fmt_spec);
      }
      Py_XDECREF(converted);
      return out[0] ? 0 : -1;
    }
    case CALL_FUNCTION_EX: {
      // (unused, func, callargs, kwargs?)
      PyObject* func = in[0];
      PyObject* callargs = in[1];
      PyObject* kwargs = (oparg & 1) ? in[2] : NULL;
      PyObject* tuple;
      if (PyTuple_CheckExact(callargs)) {
        tuple = Py_NewRef(callargs);
      } else {
        if (check_args_iterable(func, callargs) < 0) {
          return -1;
        }
        tuple = PySequence_Tuple(callargs);
        if (tuple == NULL) {
          return -1;
        }
      }
      out[0] = PyObject_Call(func, tuple, kwargs);
      Py_DECREF(tuple);
      return out[0] ? 0 : -1;
    }
    case CALL_INTRINSIC_1:
      out[0] = call_intrinsic_1(f, oparg, in[0]);
      return out[0] ? 0 : -1;
    case CALL_INTRINSIC_2:
      if (oparg == 1) {  // INTRINSIC_PREP_RERAISE_STAR
        out[0] = PyUnstable_Exc_PrepReraiseStar(in[0], in[1]);
        return out[0] ? 0 : -1;
      }
      if (oparg == 4) {  // INTRINSIC_SET_FUNCTION_TYPE_PARAMS
        PyFunctionObject* func = (PyFunctionObject*)in[0];
        Py_XSETREF(func->func_typeparams, Py_NewRef(in[1]));
        out[0] = Py_NewRef(in[0]);
        return 0;
      }
      PyErr_Format(
          PyExc_NotImplementedError, "CFG executor: CALL_INTRINSIC_2 %d is not supported", oparg);
      return -1;
    case GET_YIELD_FROM_ITER: {
      PyObject* iterable = in[0];
      if (PyCoro_CheckExact(iterable)) {
        if (!(f->f_code->co_flags & (CO_COROUTINE | CO_ITERABLE_COROUTINE))) {
          PyErr_SetString(
              PyExc_TypeError,
              "cannot 'yield from' a coroutine object in a non-coroutine generator");
          return -1;
        }
        out[0] = Py_NewRef(iterable);
      } else if (PyGen_CheckExact(iterable)) {
        out[0] = Py_NewRef(iterable);
      } else {
        out[0] = PyObject_GetIter(iterable);
      }
      return out[0] ? 0 : -1;
    }
    case GET_AWAITABLE: {
      PyObject* iter = coro_get_awaitable_iter(in[0]);
      if (iter == NULL) {
        format_awaitable_error(Py_TYPE(in[0]), oparg);
      }
      if (iter != NULL && PyCoro_CheckExact(iter)) {
        PyObject* yf = gen_yf((PyGenObject*)iter);
        if (yf != NULL) {
          Py_DECREF(yf);
          Py_CLEAR(iter);
          PyErr_SetString(PyExc_RuntimeError, "coroutine is being awaited already");
        }
      }
      out[0] = iter;
      return iter ? 0 : -1;
    }
    case GET_AITER: {
      PyTypeObject* type = Py_TYPE(in[0]);
      unaryfunc getter = type->tp_as_async != NULL ? type->tp_as_async->am_aiter : NULL;
      if (getter == NULL) {
        PyErr_Format(
            PyExc_TypeError, "'async for' requires an object with __aiter__ method, got %.100s",
            type->tp_name);
        return -1;
      }
      PyObject* iter = (*getter)(in[0]);
      if (iter == NULL) {
        return -1;
      }
      if (Py_TYPE(iter)->tp_as_async == NULL || Py_TYPE(iter)->tp_as_async->am_anext == NULL) {
        PyErr_Format(
            PyExc_TypeError,
            "'async for' received an object from __aiter__ that does not implement "
            "__anext__: %.100s",
            Py_TYPE(iter)->tp_name);
        Py_DECREF(iter);
        return -1;
      }
      out[0] = iter;
      return 0;
    }
    case GET_ANEXT: {
      // (aiter -- aiter, awaitable)
      PyObject* aiter = in[0];
      PyTypeObject* type = Py_TYPE(aiter);
      if (PyAsyncGen_CheckExact(aiter)) {
        out[0] = type->tp_as_async->am_anext(aiter);
        return out[0] ? 0 : -1;
      }
      unaryfunc getter = type->tp_as_async != NULL ? type->tp_as_async->am_anext : NULL;
      if (getter == NULL) {
        PyErr_Format(
            PyExc_TypeError, "'async for' requires an iterator with __anext__ method, got %.100s",
            type->tp_name);
        return -1;
      }
      PyObject* next_iter = (*getter)(aiter);
      if (next_iter == NULL) {
        return -1;
      }
      PyObject* awaitable = coro_get_awaitable_iter(next_iter);
      if (awaitable == NULL) {
        _PyErr_FormatFromCause(
            PyExc_TypeError, "'async for' received an invalid object from __anext__: %.100s",
            Py_TYPE(next_iter)->tp_name);
      }
      Py_DECREF(next_iter);
      out[0] = awaitable;
      return awaitable ? 0 : -1;
    }
    case END_ASYNC_FOR:
      // (awaitable, exc -- )
      if (PyErr_GivenExceptionMatches(in[1], PyExc_StopAsyncIteration)) {
        return 0;
      }
      PyErr_SetRaisedException(Py_NewRef(in[1]));
      return -2;
    case BEFORE_ASYNC_WITH: {
      PyObject* mgr = in[0];
      PyObject* enter = _PyObject_LookupSpecial(mgr, ID(__aenter__));
      if (enter == NULL) {
        if (!PyErr_Occurred()) {
          PyErr_Format(
              PyExc_TypeError,
              "'%.200s' object does not support the asynchronous context manager protocol",
              Py_TYPE(mgr)->tp_name);
        }
        return -1;
      }
      PyObject* exit = _PyObject_LookupSpecial(mgr, ID(__aexit__));
      if (exit == NULL) {
        if (!PyErr_Occurred()) {
          PyErr_Format(
              PyExc_TypeError,
              "'%.200s' object does not support the asynchronous context manager protocol "
              "(missed __aexit__ method)",
              Py_TYPE(mgr)->tp_name);
        }
        Py_DECREF(enter);
        return -1;
      }
      PyObject* res = PyObject_CallNoArgs(enter);
      Py_DECREF(enter);
      if (res == NULL) {
        Py_DECREF(exit);
        return -1;
      }
      out[0] = exit;
      out[1] = res;
      return 0;
    }
    case CLEANUP_THROW:
      // (sub_iter, last_sent_val, exc_value -- none, value); last_sent_val
      // may be NULL (see Op::Yield's handler args).
      if (PyErr_GivenExceptionMatches(in[2], PyExc_StopIteration)) {
        out[0] = Py_NewRef(Py_None);
        out[1] = Py_NewRef(((PyStopIterationObject*)in[2])->value);
        return 0;
      }
      PyErr_SetRaisedException(Py_NewRef(in[2]));
      return -2;
    case LOAD_SUPER_ATTR: {
      // (global_super, class, self -- NULL?, res)
      PyObject* name = co_name(f, oparg >> 2);
      PyObject* stack[2] = {in[1], in[2]};
      PyObject* super = PyObject_Vectorcall(in[0], stack, oparg & 2, NULL);
      if (super == NULL) {
        return -1;
      }
      PyObject* res = PyObject_GetAttr(super, name);
      Py_DECREF(super);
      if (res == NULL) {
        return -1;
      }
      if (oparg & 1) {
        out[0] = NULL;
        out[1] = res;
      } else {
        out[0] = res;
      }
      return 0;
    }
  }
  PyErr_Format(
      PyExc_NotImplementedError, "CFG executor: opcode %d is not supported", opcode);
  return -1;
}

// The instructions whose operands are references of the instruction's own,
// as those of CPython's instruction are the stack's (order.rs `owns`): each
// lets go of them as the instruction of CPython 3.12 does, in its order and
// at its moment. Returns 0 with *out; -1 when it raised after it let go of
// every operand; -3 when it raised before it took any (they are the
// caller's still, as they are still on CPython's stack).
int tr_generic_owned(int opcode, int oparg, PyObject** in, PyObject** out) {
  switch (opcode) {
    case BUILD_SET: {
      PyObject* set = PySet_New(NULL);
      if (set == NULL) {
        return -3;
      }
      // An item that is not added dies here, one that was added with the
      // set.
      int err = 0;
      for (int i = 0; i < oparg; i++) {
        PyObject* item = in[i];
        if (err == 0) {
          err = PySet_Add(set, item);
        }
        Py_DECREF(item);
      }
      if (err != 0) {
        Py_DECREF(set);
        return -1;
      }
      *out = set;
      return 0;
    }
    case CALL_FUNCTION_EX: {
      // (unused, func, callargs, kwargs?)
      PyObject* func = in[0];
      PyObject* callargs = in[1];
      PyObject* kwargs = (oparg & 1) ? in[2] : NULL;
      if (!PyTuple_CheckExact(callargs)) {
        if (check_args_iterable(func, callargs) < 0) {
          return -3;
        }
        PyObject* tuple = PySequence_Tuple(callargs);
        if (tuple == NULL) {
          return -3;
        }
        // The iterable goes before the call.
        Py_SETREF(callargs, tuple);
      }
      *out = PyObject_Call(func, callargs, kwargs);
      Py_DECREF(func);
      Py_DECREF(callargs);
      Py_XDECREF(kwargs);
      return *out ? 0 : -1;
    }
  }
  PyErr_Format(PyExc_SystemError, "CFG executor: opcode %d does not own its operands", opcode);
  return -3;
}

// What a traced region read (torch/_rust/src/exec/reads.rs). None of these
// runs Python code.

// How a load of `name` from obj is guarded:
//   -2 it can't be: a namespace of obj's class, or obj's __dict__, holds a
//      key that is no str itself, and what a lookup of `name` finds there
//      is for that key's class to say (class_lookup, tr_dict_names); or
//      `name` is no str itself
//   -1 it can't be: obj's class resolves attributes its own way (unless
//      `direct`: the load is object.__getattribute__'s own, whatever the
//      class does with other loads)
//    0 nothing to guard: obj's type can't change and obj has no __dict__
//    1 by obj's class alone (a method, a class attribute, the __getattr__ it
//      falls back to), and by `name` not being in *dict (if obj has one)
//    2 by *dict, obj's __dict__, which has it
//    3 by a data descriptor of obj's class (a slot, a getset, a property)
//    4 by *dict, the module obj's namespace
//    5 obj is a class: by that class
// *dict is a new reference.
int tr_attr_home(PyObject* obj, PyObject* name, PyObject** dict, int direct) {
  static PyObject *getattribute_name, *generic;
  *dict = NULL;
  if (generic == NULL) {
    getattribute_name = PyUnicode_InternFromString("__getattribute__");
    if (getattribute_name == NULL) {
      PyErr_Clear();
      return -1;
    }
    generic = object_getattribute(getattribute_name);
  }
  if (PyType_Check(obj)) {
    return 5;
  }
  if (PyModule_Check(obj)) {
    PyObject* d = PyModule_GetDict(obj);
    if (d == NULL) {
      PyErr_Clear();
      return -1;
    }
    if (!PyUnicode_CheckExact(name) || !tr_names_asks(d)) {
      return -2;
    }
    *dict = Py_NewRef(d);
    return 4;
  }
  PyTypeObject* tp = Py_TYPE(obj);
  int refused;
  if (!direct && tp->tp_getattro != PyObject_GenericGetAttr) {
    // A class with a __getattr__ has a slot of its own that still starts
    // with the generic lookup unless __getattribute__ is overridden too.
    PyObject* g = class_lookup(tp, getattribute_name, &refused);
    if (refused) {
      return -2;
    }
    if (g != generic &&
        !(g != NULL && Py_IS_TYPE(g, &PyWrapperDescr_Type) &&
          ((PyWrapperDescrObject*)g)->d_wrapped == (void*)PyObject_GenericGetAttr)) {
      return -1;
    }
  }
  PyObject* descr = class_lookup(tp, name, &refused);
  if (refused) {
    return -2;
  }
  if (descr != NULL && Py_TYPE(descr)->tp_descr_set != NULL) {
    return 3;
  }
  if (tp->tp_dictoffset == 0) {
    return PyType_HasFeature(tp, Py_TPFLAGS_IMMUTABLETYPE) ? 0 : 1;
  }
  PyObject* d = PyObject_GenericGetDict(obj, NULL);
  if (d == NULL || !PyDict_Check(d)) {
    PyErr_Clear();
    Py_XDECREF(d);
    return -1;
  }
  int has = tr_dict_names(d, name);
  if (has < 0) {
    Py_DECREF(d);
    return -2;
  }
  *dict = d;
  return has ? 2 : 1;
}

// Whether tp's version tag says that no class tp resolves names in was
// changed. CPython takes a class's tag away when that class or a base of
// it is changed (typeobject.c PyType_Modified, down tp_subclasses), and
// from no other class. A class whose metaclass has its own mro() can
// resolve names in a class that is no base of it, and so can a class
// whose MRO was put together from such a class's; CPython 3.12 gives them
// a tag all the same (assign_version_tag, at the next lookup), which a
// change of the foreign class never takes. So: the metaclass's `mro` is
// type's own, and every class of the MRO behind tp is a base of a class in
// front of it (which a metaclass that lost its mro(), a class given
// another metaclass, and a class given such a class as a base are not
// told by the first). Runs no Python code.
static int class_of_bases(PyTypeObject* tp) {
  PyObject* mro = tp->tp_mro;
  if (mro == NULL || !PyTuple_Check(mro) || PyTuple_GET_SIZE(mro) == 0 || PyTuple_GET_ITEM(mro, 0) != (PyObject*)tp) {
    return 0;
  }
  for (Py_ssize_t i = 1; i < PyTuple_GET_SIZE(mro); i++) {
    int found = 0;
    for (Py_ssize_t j = i - 1; j >= 0 && !found; j--) {
      PyObject* front = PyTuple_GET_ITEM(mro, j);
      PyObject* bases = PyType_Check(front) ? ((PyTypeObject*)front)->tp_bases : NULL;
      for (Py_ssize_t k = 0; bases != NULL && PyTuple_Check(bases) && k < PyTuple_GET_SIZE(bases) && !found; k++) {
        found = PyTuple_GET_ITEM(bases, k) == PyTuple_GET_ITEM(mro, i);
      }
    }
    if (!found) {
      return 0;
    }
  }
  PyTypeObject* meta = Py_TYPE(tp);
  if (meta == &PyType_Type) {
    return 1;
  }
  PyObject* name = ID(mro);
  if (name == NULL) {
    PyErr_Clear();
    return 0;
  }
  // type's own `mro`, through class_lookup: where a namespace of type holds
  // a key that is no str, no key is compared, and tp has no tag to go by.
  int refused;
  PyObject* own = class_lookup(&PyType_Type, name, &refused);
  // The metaclass's `mro`: class_of_names(meta) stands in front of the lookup
  // in the one expression, and where it does not hold tp has no tag either.
  return own != NULL && class_of_names(meta) && type_lookup(meta, name) == own;
}

// tp's version tag, which CPython changes when tp or one of its bases is
// modified; 0 if tp can't have one, or has one that does not say so
// (class_of_bases): whoever goes by a remembered tag asks such a class
// the long way every time. An immutable type's never changes.
unsigned int tr_type_version(PyTypeObject* tp) {
  return class_of_bases(tp) && PyUnstable_Type_AssignVersionTag(tp) ? tp->tp_version_tag : 0;
}

int tr_type_version_is(PyTypeObject* tp, unsigned int tag) {
  return PyType_HasFeature(tp, Py_TPFLAGS_VALID_VERSION_TAG) && tp->tp_version_tag == tag;
}

// What class tp (with its bases) has under `name` (borrowed), or NULL:
// nothing, or the class is not asked (class_lookup; counted: a caller for
// which "nothing" is the answer that lets more through asks
// tr_names_asks_class first).
PyObject* tr_type_lookup(PyTypeObject* tp, PyObject* name) {
  int refused;
  return class_lookup(tp, name, &refused);
}

int tr_type_heap(PyTypeObject* tp) {
  return PyType_HasFeature(tp, Py_TPFLAGS_HEAPTYPE);
}

// What the class tp ITSELF has under `name`, in its own namespace and in
// that of no base (borrowed), or NULL: nothing, or the engine does not ask
// (tr_names_get; counted). What super() finds is that of the first class
// behind the method's that has the name, and what type's own descriptors
// read (`__doc__`, `__module__`, `__abstractmethods__`) is that of the
// class asked. Runs no Python code.
PyObject* tr_own_lookup(PyTypeObject* tp, PyObject* name) {
  PyObject* dict = PyType_GetDict(tp);
  PyObject* found = tr_names_get(dict, name);
  Py_XDECREF(dict);
  return found;
}

// Where the version tag of that namespace is (see tr_dict_version), never
// NULL. Asked for a class that is not immutable only (no entry is made for
// one that is): tp_dict is its namespace, the same dict from when the class
// is made to its end.
uint64_t* tr_own_version(PyTypeObject* tp) {
  static uint64_t none;
  PyObject* dict = tp->tp_dict;
  return dict != NULL && PyDict_Check(dict) ? &((PyDictObject*)dict)->ma_version_tag : &none;
}

// Where type's own descriptor under `name` reads what it gives for `obj`,
// if that is a field of a class that can change: its `__name__`,
// `__qualname__`, `__bases__`, `__mro__` or `__base__` (what is there is
// borrowed). NULL: obj is no such class, or `name` is none of them. Runs no
// Python code and asks no namespace. (A name that is interned is one of them
// by which object it is; another str, as getattr may be handed, by its
// text.)
PyObject** tr_type_field(PyObject* obj, PyObject* name) {
  if (!PyType_Check(obj) || !PyType_HasFeature((PyTypeObject*)obj, Py_TPFLAGS_HEAPTYPE) || !PyUnicode_CheckExact(name)) {
    return NULL;
  }
  PyTypeObject* tp = (PyTypeObject*)obj;
  PyHeapTypeObject* heap = (PyHeapTypeObject*)obj;
  PyObject* names[] = {ID(__name__), ID(__qualname__), ID(__bases__), ID(__mro__), ID(__base__)};
  PyObject** fields[] = {&heap->ht_name, &heap->ht_qualname, &tp->tp_bases, &tp->tp_mro, (PyObject**)&tp->tp_base};
  for (int i = 0; i < 5; i++) {
    if (names[i] != NULL && (name == names[i] || (!PyUnicode_CHECK_INTERNED(name) && PyUnicode_Compare(name, names[i]) == 0))) {
      return fields[i];
    }
  }
  return NULL;
}

int tr_type_immutable(PyTypeObject* tp) {
  return PyType_HasFeature(tp, Py_TPFLAGS_IMMUTABLETYPE);
}

// A dict's version tag: another one after every change to the dict.
uint64_t tr_dict_version(PyObject* d) {
  return ((PyDictObject*)d)->ma_version_tag;
}

// obj's __dict__ (borrowed), or NULL if it has none and keeps no attribute
// in itself. An object that keeps its attributes in itself (CPython 3.12:
// one made by object.__new__ whose __dict__ nobody asked for yet) is GIVEN
// a dict here, with those attributes: _PyObject_GetDictPtr makes it. No
// code of obj's class runs.
PyObject* tr_instance_dict(PyObject* obj) {
  PyObject** at = _PyObject_GetDictPtr(obj);
  return at == NULL ? NULL : *at;
}

// The dict object obj has (borrowed), or NULL: it has none, and none is
// made. (An object whose attributes are kept in itself has none either.
// A dict made for the question stays: every load of an attribute of the
// object looks into it from then on, and CPython's own loads of its
// attributes take the slower way. The word: see tr_names_asks_object.)
PyObject* tr_instance_dict_if_any(PyObject* obj) {
  if (Py_TYPE(obj)->tp_flags & Py_TPFLAGS_MANAGED_DICT) {
    uintptr_t word = (uintptr_t)((PyObject**)obj)[-3];
    return (word & 1) ? NULL : (PyObject*)word;
  }
  // (Where the dict is not beside the object, _PyObject_GetDictPtr only
  // says where it is.)
  return tr_instance_dict(obj);
}

// A READ OF obj.__dict__ BY THE CLASS'S OWN DESCRIPTOR, ASKED AGAIN CHEAPLY.
// A region's entry asks every `obj.__dict__` its trace read through a C
// descriptor again (src/exec/reads.rs `Read::holds`; nn.Module.__getattr__
// reads one for every parameter and submodule a forward names, hundreds per
// entry of a model), each by PyObject_GenericGetAttr. For an object of a
// class whose `__dict__` is the getset CPython gives a class that a class
// statement makes, and none of whose bases is a class of C with a dict of
// its own, that lookup is PyObject_GenericGetDict: the dict the object has
// in memory. The functions below answer for such a class without the
// lookup, and say "ask the long way" for every other.

// How often a read of an object's `__dict__` was answered where the dict
// is (tr_dict_slot_now), for the process: for tests.
static uint64_t dict_slots_plain;

uint64_t tr_dict_slots_plain(void) {
  return dict_slots_plain;
}

// The getter of the getset the class tp has under `__dict__` (as a load of
// the attribute finds it: the first along the MRO), or NULL: something else
// is there, or nothing. Runs no Python code.
void* tr_dict_getter(PyTypeObject* tp) {
  // Not asked here: the caller in this file asks class_of_names(tp) in front
  // of the call; the crate's hands a class it made, which has the name itself.
  PyObject* descr = type_lookup(tp, ID(__dict__));
  if (descr == NULL || !Py_IS_TYPE(descr, &PyGetSetDescr_Type)) {
    return NULL;
  }
  return (void*)((PyGetSetDescrObject*)descr)->d_getset->get;
}

// Whether reading `name` of an object of class tp by PyObject_GenericGetAttr
// is, for as long as tp keeps its version tag, reading the dict the object
// has (see above): `name` is the str "__dict__" itself, every namespace of
// tp is asked by name (class_of_names), what tp has under it is the getset
// whose getter is `plain` (the one of a class made by a call of `type`:
// interp.rs made_by_type; NULL: no class is plain), and no base of tp that
// is no heap class has a dict (typeobject.c get_builtin_base_with_dict,
// which that getter would hand the read to). In *tag the tag the answer,
// yes or no, was found under: it stands for as long as tp has that tag
// (0: tp has none to go by, the answer is no, and is to be asked for
// again). Runs no Python code.
int tr_dict_slot_plain(PyTypeObject* tp, PyObject* name, void* plain, unsigned int* tag) {
#if PY_VERSION_HEX >= 0x030D0000
  // (Where the dict is beside the object is CPython 3.12's.)
  *tag = 0;
  return 0;
#else
  *tag = tr_type_version(tp);
  if (*tag == 0 || plain == NULL || name != ID(__dict__) || !class_of_names(tp) || tr_dict_getter(tp) != plain) {
    return 0;
  }
  for (PyTypeObject* t = tp; t->tp_base != NULL; t = t->tp_base) {
    if (t->tp_dictoffset != 0 && !(t->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
      return 0;
    }
  }
  return 1;
#endif
}

// For a class tr_dict_slot_plain said yes to under `tag`: 1 and in *dict
// (borrowed) what `obj.__dict__` gives now, if obj is of that very class,
// the class still has that tag (no class it resolves names in was changed
// since: tr_type_version gives a tag only where the tag says so),
// and obj has a dict in memory whose keys are all str (what the long way
// asks before it looks: tr_names_asks_object). 0: ask the long way (another
// class, a class changed since, an object whose attributes are kept in the
// object or that has no dict yet: the long way makes one). Makes nothing
// and runs no Python code.
int tr_dict_slot_now(PyObject* obj, PyTypeObject* tp, unsigned int tag, PyObject** dict) {
  if (Py_TYPE(obj) != tp || !tr_type_version_is(tp, tag)) {
    return 0;
  }
  PyObject* own = NULL;
  if (tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) {
    // (As in tr_names_asks_object: the dict, or with the low bit set the
    // values kept in the object.)
    uintptr_t word = (uintptr_t)((PyObject**)obj)[-3];
    own = (word & 1) ? NULL : (PyObject*)word;
  } else {
    PyObject** at = _PyObject_GetDictPtr(obj);
    own = at == NULL ? NULL : *at;
  }
  if (own == NULL || !dict_of_names(own)) {
    return 0;
  }
  dict_slots_plain++;
  *dict = own;
  return 1;
}

// THE HOLDERS' WATCHER. A region's entry asks thousands of dicts for their
// version tag (the hook tables and parameter tables of every module of a
// model), and almost never has one changed. CPython tells a dict watcher
// (cpython/dictobject.h) before every change of a watched dict that takes
// a new tag, and before the dict is freed (dictobject.c: every place that
// gives a dict a new version goes through _PyDict_NotifyEvent, which calls
// the watchers of a watched dict; dict_dealloc tells them too). The dicts
// tr_holder_watch is handed are given to one watcher of the process. While
// tr_holders_told() is what it was when a walk last found every watched
// dict of a region alive and under its row's tag, none of them was changed
// or freed since, so each still lives under that tag, and the walk passes
// them without reading them (tr_holders_tagged, `quiet`). The count is the
// process's: a change of ANY watched dict makes every region's next walk
// read all its rows.
//
// TOLD IS NOT CHANGED. CPython tells a dict's watchers BEFORE it makes
// the change, in the order of their ids, and it writes the dict's new tag
// with the watchers' bits it read before it called them. A watcher whose
// callback runs code of the program's (Python, or anything that lets
// another thread have the interpreter) opens a window between the telling
// and the change in which a region can be entered (its walk finds the
// dict as it still is, and the change lands behind it, told to nobody
// again), a dict can be given to this watcher (its bit is then lost when
// the change lands) or a dying dict can be stored into. With watchers
// whose callbacks are C code that calls nothing of the kind, nothing
// runs in that window. So:
//   THE SKIP IS ON ONLY WHILE EVERY DICT WATCHER OF THE INTERPRETER IS ONE
//   THE ENGINE KNOWS TO CALL NOTHING (holders_known). A callback is known
//   BY ITS ADDRESS, and four are, each read:
//     the engine's own two: holders_event (below), at its own id, and
//       first_seen.rs `told` (it writes down what it is told and calls
//       nothing of CPython), which tr_holders_own is handed;
//     PyTorch's two, torch/csrc/dynamo/guards.cpp
//       dict_version_watch_callback (a map under a C++ lock) and
//       dict_recursive_tag_watch_callback (lists under a C++ lock,
//       PyDict_Unwatch of its own id, a flag): they are static there, so
//       they are taken as the callbacks found in the slots at the
//       engine's FIRST look (when it adds its first watcher) that lie in
//       PyTorch's library. A callback that comes into a slot later is
//       not known, wherever it lies.
//   A walk passes no row unread, and notes nothing, while any other
//   callback is in a watcher's slot or the engine's id does not hold the
//   engine's callback; a dict is given to the watcher only while that
//   holds and only if it carries no bit of a watcher the engine does not
//   know, set or gone (tr_holder_watch); and a change of a watched dict
//   that is told of while that dict carries the bit of such a watcher
//   that is set (its callback runs in this window, and may take itself
//   away there) turns the skip off for the rest of the process
//   (holders_wild): the engine cannot know when that window closed.
// If PyTorch registers another dict watcher before the engine's first
// look, it is taken as known by where it lies: READ THE NEW CALLBACK
// BEFORE TRUSTING IT. The test that lists a fresh process's watchers
// (known, known, known, own) fails then, and says so.
//
// LIMITS. A program that calls PyDict_Unwatch with this watcher's id on a
// dict (no API hands the id out) is told of nothing about that dict, and
// a walk that passes it unread does not see its change. Nothing is ever
// unwatched: a dict once given keeps the watcher's bit, and a store into
// it calls holders_event (some nanoseconds) for as long as it lives. One
// interpreter (a watcher belongs to the interpreter that added it; the
// id is this file's, like its other statics).
static uint64_t holders_told = 1;
// The watcher's id; -1: not asked for yet; -2: CPython had none left.
static int holders_watcher = -1;

#if PY_VERSION_HEX >= 0x030C0000 && PY_VERSION_HEX < 0x030D0000
// The watchers' bits of a version tag.
#define HOLDERS_BITS ((uint64_t)DICT_VERSION_MASK)
// A watched dict was told of while it carried the bit of a watcher that
// was set and that the engine does not know.
static int holders_wild = 0;
// The interpreter's watchers as they were when last judged; the bits of
// the ids whose callback is known (the engine's own among them) and of
// those whose callback is not; and whether every one that is set is
// known and the engine's is in its place (-1: not judged yet).
static PyDict_WatchCallback holders_judged[DICT_MAX_WATCHERS];
static uint64_t holders_known_bits = 0;
static uint64_t holders_other_bits = 0;
static int holders_all_known = -1;
// The known callbacks beside holders_event: the engine's other one, and
// PyTorch's as the first look found them (-1: not looked yet).
static PyDict_WatchCallback holders_engine = NULL;
static PyDict_WatchCallback holders_pytorch[DICT_MAX_WATCHERS];
static int holders_pytorch_n = -1;

static int holders_event(PyDict_WatchEvent event, PyObject* dict, PyObject* key, PyObject* value);

// The library the code at `at` lies in, by where it is loaded (NULL: none
// that the loader knows).
static const void* holders_library(void* at) {
  Dl_info info;
  return dladdr(at, &info) != 0 ? info.dli_fbase : NULL;
}

// THE FIRST LOOK: PyTorch's watchers are the callbacks in the slots now
// that lie in PyTorch's library. Once.
static void holders_look(void) {
  if (holders_pytorch_n >= 0) {
    return;
  }
  PyDict_WatchCallback* now = PyInterpreterState_Get()->dict_state.watchers;
  const void* pytorch = holders_library((void*)THP_PyFrame_MakeAndSetFrameObject);
  holders_pytorch_n = 0;
  for (int i = 0; i < DICT_MAX_WATCHERS; i++) {
    if (now[i] != NULL && now[i] != holders_event && now[i] != holders_engine && pytorch != NULL && holders_library((void*)now[i]) == pytorch) {
      holders_pytorch[holders_pytorch_n++] = now[i];
    }
  }
}

// Whether `at` is one of the callbacks the engine knows to call nothing.
static int holders_knows(PyDict_WatchCallback at) {
  if (at == holders_event || (holders_engine != NULL && at == holders_engine)) {
    return 1;
  }
  for (int i = 0; i < holders_pytorch_n; i++) {
    if (holders_pytorch[i] == at) {
      return 1;
    }
  }
  return 0;
}

// Whether every dict watcher of the interpreter is one the engine knows
// to call nothing (see TOLD IS NOT CHANGED). Judged anew only when a slot
// has another callback than at the last look. Runs no Python code.
static int holders_known(void) {
  holders_look();
  PyDict_WatchCallback* now = PyInterpreterState_Get()->dict_state.watchers;
  if (holders_all_known >= 0 && memcmp(now, holders_judged, sizeof(holders_judged)) == 0) {
    return holders_all_known;
  }
  int all = holders_watcher >= 0 && now[holders_watcher] == holders_event;
  uint64_t known = 0, other = 0;
  for (int i = 0; i < DICT_MAX_WATCHERS; i++) {
    if (now[i] == NULL) {
      continue;
    }
    if (holders_knows(now[i])) {
      known |= (uint64_t)1 << i;
    } else {
      other |= (uint64_t)1 << i;
      all = 0;
    }
  }
  memcpy(holders_judged, now, sizeof(holders_judged));
  holders_known_bits = known;
  holders_other_bits = other;
  holders_all_known = all;
  return all;
}

// Called by CPython before a watched dict changes or is freed, under the
// GIL, also with an exception pending: it counts, looks whether a watcher
// it does not know is told of this dict too, and calls nothing.
static int holders_event(PyDict_WatchEvent event, PyObject* dict, PyObject* key, PyObject* value) {
  (void)event;
  (void)key;
  (void)value;
  holders_told++;
  holders_known();
  // (The callbacks CPython calls for this change are those of the bits
  // the dict has now; one whose slot is empty is not called.)
  if ((((PyDictObject*)dict)->ma_version_tag & holders_other_bits) != 0) {
    holders_wild = 1;
  }
  return 0;
}
#endif

// The engine's other dict watcher (first_seen.rs `told`), handed over
// before it is added: known by its address from then on. The engine's
// first look at the interpreter's watchers is made here.
void tr_holders_own(void* callback) {
#if PY_VERSION_HEX >= 0x030C0000 && PY_VERSION_HEX < 0x030D0000
  holders_engine = (PyDict_WatchCallback)callback;
  holders_look();
#else
  (void)callback;
#endif
}

// How many changes of watched dicts CPython has told of so far, plus one
// (never 0).
uint64_t tr_holders_told(void) {
  return holders_told;
}

// Whether a walk may pass the watched dicts unread, and note the count
// (see TOLD IS NOT CHANGED): every dict watcher of the interpreter is one
// the engine knows, and no watched dict was ever told of under another.
// Runs no Python code.
int tr_holders_calm(void) {
#if PY_VERSION_HEX >= 0x030C0000 && PY_VERSION_HEX < 0x030D0000
  return !holders_wild && holders_known();
#else
  return 0;
#endif
}

// For tests: the interpreter's eight dict watchers, each 0 (none), 1 (the
// engine's own, at its id), 2 (another the engine knows to call nothing)
// or 3 (any other), and whether a watched dict was told of under one the
// engine does not know.
int tr_holders_slots(int* out) {
#if PY_VERSION_HEX >= 0x030C0000 && PY_VERSION_HEX < 0x030D0000
  holders_known();
  for (int i = 0; i < DICT_MAX_WATCHERS; i++) {
    PyDict_WatchCallback at = holders_judged[i];
    out[i] = at == NULL ? 0 : (i == holders_watcher && at == holders_event) ? 1 : ((holders_known_bits >> i) & 1) ? 2 : 3;
  }
  return holders_wild;
#else
  for (int i = 0; i < 8; i++) {
    out[i] = 0;
  }
  return 0;
#endif
}

// Gives the dict d to the holders' watcher: 1 if CPython tells of its
// changes from now on, 0 if not (no dict, no watcher left in the process,
// or a CPython whose tags and watchers this file does not vouch for: the
// walk then reads the row as before). Giving a dict a second time changes
// nothing. Runs no Python code.
int tr_holder_watch(PyObject* d) {
#if PY_VERSION_HEX >= 0x030C0000 && PY_VERSION_HEX < 0x030D0000
  if (holders_watcher == -1) {
    holders_watcher = PyDict_AddWatcher(holders_event);
    if (holders_watcher < 0) {
      PyErr_Clear();
      holders_watcher = -2;
    }
  }
  if (holders_watcher < 0 || d == NULL || !PyDict_Check(d)) {
    return 0;
  }
  // Only among watchers the engine knows, and no dict that another
  // watcher was given (also one that is gone: see TOLD IS NOT CHANGED).
  if (!holders_known() || (((PyDictObject*)d)->ma_version_tag & HOLDERS_BITS & ~holders_known_bits) != 0) {
    return 0;
  }
  if (PyDict_Watch(holders_watcher, d) < 0) {
    PyErr_Clear();
    return 0;
  }
  return 1;
#else
  (void)d;
  return 0;
#endif
}

// One holder of what a region's trace read, as the region's entry walks
// them (src/exec/reads.rs `Reads::rows`, which says what each field is
// made from): a dict that passes while it has its version tag, or (how 4)
// something the caller asks about by itself.
typedef struct {
  // how 0: the dict; 1: a weak reference to it; 2 and 3: a weak reference
  // to the object whose __dict__ it is.
  PyObject* ref;
  // how 3: the address of the dict that object had.
  uintptr_t address;
  // The dict's version tag when what was read from it last held (0: never).
  uint64_t tag;
  uint32_t how;
  // Bit 0: read whole (an OrderedDict's order changes under one tag).
  // Bit 1: the dict (how 0 or 1) is given to the holders' watcher.
  uint32_t whole;
} tr_holder;

// The place of the first of rows[from..n] that is not a dict that lives,
// is the one its row says and has its row's tag (n: there is none): the
// caller asks that one by itself and goes on behind it. `quiet`: no watched
// dict was changed or freed since every watched row of these was last found
// to be that (see the holders' watcher): those rows are that still, and are
// not read. No code of the program runs, and nothing is counted or released.
Py_ssize_t tr_holders_tagged(const tr_holder* rows, Py_ssize_t from, Py_ssize_t n, int quiet) {
  for (Py_ssize_t i = from; i < n; i++) {
    const tr_holder* h = &rows[i];
    if (quiet && (h->whole & 2)) {
      continue;
    }
    PyObject* d = h->ref;
    if (h->how > 3) {
      return i;
    }
    if (h->how != 0) {
      // (As pin.rs reads a weak reference: None, or an object on its way
      // out, is no object.)
      PyObject* o = ((PyWeakReference*)d)->wr_object;
      if (o == Py_None || Py_REFCNT(o) <= 0) {
        return i;
      }
      d = o;
      if (h->how != 1) {
        PyObject** at = _PyObject_GetDictPtr(o);
        d = at == NULL ? NULL : *at;
        if (d == NULL || (h->how == 3 && (uintptr_t)d != h->address)) {
          return i;
        }
      }
    }
    if (!PyDict_Check(d)) {
      return i;
    }
    uint64_t tag = ((PyDictObject*)d)->ma_version_tag;
    if (tag == 0 || tag != h->tag || ((h->whole & 1) && PyODict_Check(d))) {
      return i;
    }
  }
  return n;
}

// The dict a view (keys, values, items) is of (borrowed), or NULL.
PyObject* tr_view_dict(PyObject* o) {
  if (PyDictViewSet_Check(o) || PyDictValues_Check(o)) {
    return (PyObject*)((_PyDictViewObject*)o)->dv_dict;
  }
  return NULL;
}

// Whether o is an OrderedDict: a dict that keeps an order of its own, which
// is not the order of the dict's table (move_to_end changes only the former).
int tr_ordered(PyObject* o) {
  return PyODict_Check(o);
}

// A new iterator over the keys of an OrderedDict in its order: the type's
// own, so that no __iter__ of a subclass runs.
PyObject* tr_ordered_keys(PyObject* o) {
  return PyODict_Type.tp_iter(o);
}

// descrobject.c's mappingproxyobject.
typedef struct {
  PyObject_HEAD
  PyObject* mapping;
} tr_mappingproxyobject;

// The dict a mappingproxy (a class's __dict__) shows (borrowed), or NULL.
PyObject* tr_proxy_dict(PyObject* o) {
  if (Py_IS_TYPE(o, &PyDictProxy_Type)) {
    PyObject* m = ((tr_mappingproxyobject*)o)->mapping;
    return PyDict_Check(m) ? m : NULL;
  }
  return NULL;
}

// Whether descriptor d is a slot a class declares in `__slots__`: a member
// holding an object, which reads as an AttributeError while unset.
static int tr_is_slot(PyObject* d) {
  return Py_IS_TYPE(d, &PyMemberDescr_Type) &&
      ((PyMemberDescrObject*)d)->d_member->type == Py_T_OBJECT_EX &&
      !(((PyMemberDescrObject*)d)->d_member->flags & Py_READONLY);
}

// How `obj.name = value` or `del obj.name` (`del_`) is carried out. 1: the
// plain store into the instance's dict by the generic rule (the class has no
// __setattr__ of its own and no data descriptor under the name, and the
// object has a dict); with `generic`, the call is object.__setattr__ itself,
// whatever the class defines. 3: the generic store into a slot of the class
// (`__slots__`). 0: Python code of the class runs (its __setattr__, a
// property), whose own stores are what happens. 2: C code other than these
// (and the deletion of a slot; and a class that is not asked: class_lookup).
// Runs no Python code.
int tr_store_attr_kind(PyTypeObject* tp, PyObject* name, int generic, int del_) {
  int refused = 0;
  if (!generic) {
    PyObject* special = PyUnicode_InternFromString(del_ ? "__delattr__" : "__setattr__");
    PyObject* f = special == NULL ? NULL : class_lookup(tp, special, &refused);
    Py_XDECREF(special);
    if (f == NULL) {
      PyErr_Clear();
      return 2;
    }
    if (PyFunction_Check(f)) {
      return 0;
    }
    if (tp->tp_setattro != PyObject_GenericSetAttr) {
      return 2;
    }
  }
  PyObject* d = class_lookup(tp, name, &refused);
  if (refused) {
    return 2;
  }
  if (d != NULL && tr_is_slot(d)) {
    return del_ ? 2 : 3;
  }
  if (d != NULL && Py_TYPE(d)->tp_descr_set != NULL) {
    return !generic && Py_IS_TYPE(d, &PyProperty_Type) ? 0 : 2;
  }
  return tp->tp_dictoffset != 0 || PyType_HasFeature(tp, Py_TPFLAGS_MANAGED_DICT) ? 1 : 2;
}

// What the slot `name` of obj's class holds for obj (a new reference), or
// NULL: nothing, or `name` is no slot. Runs no Python code.
PyObject* tr_slot_get(PyObject* obj, PyObject* name) {
  int refused;
  PyObject* d = class_lookup(Py_TYPE(obj), name, &refused);
  if (d == NULL || !tr_is_slot(d)) {
    return NULL;
  }
  PyObject* x = Py_TYPE(d)->tp_descr_get(d, obj, (PyObject*)Py_TYPE(obj));
  if (x == NULL) {
    PyErr_Clear();
  }
  return x;
}

// Who answers a load that goes by `d`, what a class has under the name. 0:
// C code that runs none of the program's (a getset, a member, the field of
// a namedtuple, one with no __get__, a property with no getter). 1: a
// function of Python's, the getter of a property or the __get__ of d's
// class: its frame is the first code to run. 2: other C code (a property
// over operator.attrgetter or len), which looks up what no frame reads
// before it answers or comes to one. *by: what a property calls (borrowed),
// or NULL. Runs no Python code.
int tr_descr_answers(PyObject* d, PyObject** by) {
  PyTypeObject* tp = Py_TYPE(d);
  *by = NULL;
  // (The class of a namedtuple's fields is in no header: an immutable
  // class, which no class statement makes, by the name C code gave it.)
  if (tp->tp_descr_get == NULL || tp == &PyGetSetDescr_Type || tp == &PyMemberDescr_Type ||
      (PyType_HasFeature(tp, Py_TPFLAGS_IMMUTABLETYPE) && strcmp(tp->tp_name, "collections._tuplegetter") == 0)) {
    return 0;
  }
  if (tp->tp_descr_get == PyProperty_Type.tp_descr_get) {
    *by = ((tr_propertyobject*)d)->prop_get;
    return *by == NULL ? 0 : PyFunction_Check(*by) ? 1 : 2;
  }
  int refused = 0;
  PyObject* get = PyType_HasFeature(tp, Py_TPFLAGS_HEAPTYPE) ? class_lookup(tp, ID(__get__), &refused) : NULL;
  return get != NULL && PyFunction_Check(get) ? 1 : 2;
}

// Whether subscript stores into (and deletions from) an instance of tp run
// Python code of the class (its __setitem__ / __delitem__), or may: a
// class that is not asked (class_lookup) is taken for one that does.
int tr_python_setitem(PyTypeObject* tp, int del_) {
  int refused = 0;
  PyObject* special = PyUnicode_InternFromString(del_ ? "__delitem__" : "__setitem__");
  PyObject* f = special == NULL ? NULL : class_lookup(tp, special, &refused);
  Py_XDECREF(special);
  if (refused) {
    return 1;
  }
  if (f == NULL) {
    PyErr_Clear();
    return 0;
  }
  return PyFunction_Check(f);
}

// The name of a method or slot wrapper descriptor (borrowed).
PyObject* tr_descr_name(PyObject* descr) {
  return ((PyDescrObject*)descr)->d_name;
}

// The object a builtin method is bound to (borrowed), or NULL.
PyObject* tr_builtin_self(PyObject* callable) {
  if (Py_IS_TYPE(callable, &_PyMethodWrapper_Type)) {
    return ((tr_wrapperobject*)callable)->self;
  }
  if (PyCFunction_Check(callable)) {
    PyObject* self = PyCFunction_GET_SELF(callable);
    return self != NULL && !PyModule_Check(self) ? self : NULL;
  }
  return NULL;
}

// Whether `callable` is C code that may read what it is handed: a builtin
// function or method, a slot wrapper, or a type that isn't a Python class. A
// Python function, a method of one, a Python class and an instance called
// through its class's __call__ hand their arguments to a frame instead.
int tr_calls_builtin(PyObject* callable) {
  if (PyType_Check(callable)) {
    return !PyType_HasFeature((PyTypeObject*)callable, Py_TPFLAGS_HEAPTYPE);
  }
  return PyCFunction_Check(callable) || Py_IS_TYPE(callable, &PyMethodDescr_Type) ||
      Py_IS_TYPE(callable, &PyClassMethodDescr_Type) || Py_IS_TYPE(callable, &PyWrapperDescr_Type) ||
      Py_IS_TYPE(callable, &_PyMethodWrapper_Type);
}

// cudaGraphLaunch(exec, stream) of the CUDA runtime the process has loaded,
// for a region whose run is started ahead of its entry checks (region.rs,
// THE RUN AHEAD): what torch.cuda.CUDAGraph.replay comes to for a graph that
// draws no numbers, made here because that method lets other threads have
// the interpreter while it launches. 0: launched. -1: the process has no
// such runtime (nothing was launched); else the runtime's error (nothing
// was launched, and the error the runtime keeps for its next caller is
// taken off again: a refused launch is not an error of the program's next
// CUDA call). The handles are the caller's word. Runs no Python code and
// releases nothing.
int tr_cuda_graph_launch(void* exec, void* stream) {
  static int (*launch)(void*, void*) = NULL;
  static int (*last)(void) = NULL;
  if (launch == NULL) {
    launch = (int (*)(void*, void*))dlsym(RTLD_DEFAULT, "cudaGraphLaunch");
    last = (int (*)(void))dlsym(RTLD_DEFAULT, "cudaGetLastError");
    if (launch == NULL) {
      return -1;
    }
  }
  int e = launch(exec, stream);
  if (e != 0 && last != NULL) {
    last();
  }
  return e;
}

// cudaStreamSynchronize(stream), then cudaMemcpy of n bytes of device memory
// at src to dst, by the CUDA runtime the process has loaded: for the proof
// of a take-back (region.rs, _cuda_peek). 0: read. -1: the process has no
// such runtime; else the runtime's error. The addresses are the caller's
// word. Runs no Python code and releases nothing.
int tr_cuda_peek(void* stream, void* dst, const void* src, size_t n) {
  static int (*synchronize)(void*) = NULL;
  static int (*copy)(void*, const void*, size_t, int) = NULL;
  if (synchronize == NULL || copy == NULL) {
    synchronize = (int (*)(void*))dlsym(RTLD_DEFAULT, "cudaStreamSynchronize");
    copy = (int (*)(void*, const void*, size_t, int))dlsym(RTLD_DEFAULT, "cudaMemcpy");
    if (synchronize == NULL || copy == NULL) {
      return -1;
    }
  }
  int e = synchronize(stream);
  // (2: cudaMemcpyDeviceToHost.)
  return e != 0 ? e : copy(dst, src, n, 2);
}
