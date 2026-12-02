// CPython 3.12 internals used by the CFG executor (torch/_rust/src/exec). The
// eval-frame hook runs a frame instead of _PyEval_EvalFrameDefault, so it has
// to do the default loop's frame bookkeeping itself.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <Python.h>

#include <pthread.h>
#include <stdint.h>

// see https://github.com/python/cpython/issues/105268
#undef _PyGC_FINALIZED
#define Py_BUILD_CORE
#define Py_BUILD_CORE_MODULE
#include <internal/pycore_atomic.h>
#include <internal/pycore_ceval.h>
#include <internal/pycore_frame.h>
#include <internal/pycore_interp.h>
#include <internal/pycore_pystate.h>
#undef Py_BUILD_CORE
#undef Py_BUILD_CORE_MODULE

#if PY_VERSION_HEX < 0x030C0000 || PY_VERSION_HEX >= 0x030D0000
#error "frame_shim.c supports CPython 3.12 only"
#endif

// ceval.c
#define PY_EVAL_C_STACK_UNITS 2

// Exported from libtorch_python (torch/csrc/dynamo/cpython_defs.c): copies of
// CPython's static _PyFrame_ClearExceptCode / _PyThreadState_PopFrame.
void THP_PyFrame_Clear(_PyInterpreterFrame* frame);
void THP_PyThreadState_PopFrame(PyThreadState* tstate, _PyInterpreterFrame* frame);
PyFrameObject* THP_PyFrame_MakeAndSetFrameObject(_PyInterpreterFrame* frame);

PyCodeObject* tr_frame_code(_PyInterpreterFrame* f) {
  return f->f_code;
}

PyObject* tr_frame_qualname(_PyInterpreterFrame* f) {
  return f->f_code->co_qualname;
}

PyObject** tr_frame_localsplus(_PyInterpreterFrame* f) {
  return f->localsplus;
}

PyObject* tr_frame_globals(_PyInterpreterFrame* f) {
  return f->f_globals;
}

PyObject* tr_frame_builtins(_PyInterpreterFrame* f) {
  return f->f_builtins;
}

// The namespace of the builtins module as the interpreter itself holds it
// (borrowed): not what a frame, sys.modules or a module's globals name so.
PyObject* tr_interp_builtins(void) {
  return _PyInterpreterState_GET()->builtins;
}

// The class the interpreter itself holds as typing.Generic (borrowed; C code
// makes it where the interpreter starts): not what the typing module's
// namespace names so.
PyObject* tr_interp_generic(void) {
  return (PyObject*)_PyInterpreterState_GET()->cached_objects.generic_type;
}

// May be NULL (function frames have no locals dict).
PyObject* tr_frame_locals(_PyInterpreterFrame* f) {
  return f->f_locals;
}

// Whether `func` is one of the hooks the interpreter calls for the events it
// reports (those registered through `sys`): Python code that runs from
// wherever such an event happens.
int tr_event_hook(PyObject* func) {
  PyObject* hooks = _PyInterpreterState_GET()->audit_hooks;
  if (hooks == NULL || !PyList_CheckExact(hooks)) {
    return 0;
  }
  for (Py_ssize_t i = 0; i < PyList_GET_SIZE(hooks); i++) {
    if (PyList_GET_ITEM(hooks, i) == func) {
      return 1;
    }
  }
  return 0;
}

PyObject* tr_frame_func(_PyInterpreterFrame* f) {
  return f->f_funcobj;
}

int tr_frame_owned_by_generator(_PyInterpreterFrame* f) {
  return f->owner == FRAME_OWNED_BY_GENERATOR;
}

// Whether nothing of the frame's body has run: a generator's frame as
// RETURN_GENERATOR left it, before its first resume. (The test of
// _PyFrame_IsIncomplete, which answers no for every generator's frame.)
int tr_frame_unstarted(_PyInterpreterFrame* f) {
  return f->prev_instr < _PyCode_CODE(f->f_code) + f->f_code->_co_firsttraceable;
}

// The executor points the frame at code unit `unit`, as if that instruction
// is executing, by storing code_units + unit to prev_instr: tracebacks,
// f_lineno and f_lasti read it.
_Py_CODEUNIT** tr_frame_prev_instr_slot(_PyInterpreterFrame* f) {
  return &f->prev_instr;
}

_Py_CODEUNIT* tr_frame_code_units(_PyInterpreterFrame* f) {
  return _PyCode_CODE(f->f_code);
}

int tr_frame_get_instr(_PyInterpreterFrame* f) {
  return (int)(f->prev_instr - _PyCode_CODE(f->f_code));
}

int tr_frame_nlocalsplus(_PyInterpreterFrame* f) {
  return f->f_code->co_nlocalsplus;
}

// The executor recurses natively for every Python call (and every nested
// generator resumption, since CPython inlines those only without an eval-frame
// hook), so the recursion counters alone don't bound its C stack. Like
// CPython 3.14, refuse to go deeper when little native stack is left.
#define STACK_MARGIN (256 * 1024)
static __thread uintptr_t stack_floor;

static int native_stack_low(void) {
  char here;
  if (stack_floor == 0) {
    pthread_attr_t attr;
    void* base;
    size_t size;
    if (pthread_getattr_np(pthread_self(), &attr) != 0) {
      return 0;
    }
    pthread_attr_getstack(&attr, &base, &size);
    pthread_attr_destroy(&attr);
    stack_floor = (uintptr_t)base + STACK_MARGIN;
  }
  return (uintptr_t)&here < stack_floor;
}

// Makes the frame the thread's current frame (what sys._getframe() and
// tracebacks see) and charges the recursion limits, like the start of
// _PyEval_EvalFrameDefault. Every executor frame is a C-level eval entry (the
// executor recurses natively), hence the C-stack charge. Returns -1 with
// RecursionError set if a limit is hit; either way, leave with tr_frame_exit,
// tr_gen_exit or tr_gen_suspend.
int tr_frame_enter(PyThreadState* tstate, _PyInterpreterFrame* f) {
  f->previous = tstate->cframe->current_frame;
  tstate->cframe->current_frame = f;
  tstate->c_recursion_remaining -= (PY_EVAL_C_STACK_UNITS - 1);
  if (tstate->c_recursion_remaining-- <= 0 && _Py_CheckRecursiveCall(tstate, "")) {
    tstate->c_recursion_remaining--;
    tstate->py_recursion_remaining--;
    return -1;
  }
  // _Py_EnterRecursivePy / _Py_CheckRecursiveCallPy, which aren't exported.
  tstate->py_recursion_remaining--;
  if (native_stack_low()) {
    PyErr_SetString(PyExc_RecursionError, "maximum recursion depth exceeded");
    return -1;
  }
  if (tstate->py_recursion_remaining + 1 <= 0) {
    if (tstate->recursion_headroom) {
      if (tstate->py_recursion_remaining < -50) {
        Py_FatalError("Cannot recover from Python stack overflow.");
      }
    } else {
      tstate->recursion_headroom++;
      PyErr_SetString(PyExc_RecursionError, "maximum recursion depth exceeded");
      tstate->recursion_headroom--;
      return -1;
    }
  }
  return 0;
}

// Returns the recursion charges taken by tr_frame_enter and unlinks the frame.
static void frame_leave(PyThreadState* tstate, _PyInterpreterFrame* f) {
  tstate->cframe->current_frame = f->previous;
  tstate->py_recursion_remaining++;
  tstate->c_recursion_remaining += PY_EVAL_C_STACK_UNITS;
}

// For a thread-owned frame that was never entered.
void tr_frame_clear_and_pop(PyThreadState* tstate, _PyInterpreterFrame* f) {
  THP_PyFrame_Clear(f);
  THP_PyThreadState_PopFrame(tstate, f);
}

// Undoes tr_frame_enter, then clears and pops a thread-owned frame (the
// default loop's _PyEvalFrameClearAndPop).
void tr_frame_exit(PyThreadState* tstate, _PyInterpreterFrame* f) {
  frame_leave(tstate, f);
  tr_frame_clear_and_pop(tstate, f);
}

// Adds the frame to the pending exception's traceback (the default loop's
// `error:` label). Returns -1 if that fails.
// The innermost complete frame of the thread, or NULL.
_PyInterpreterFrame* tr_current_frame(PyThreadState* tstate) {
  _PyInterpreterFrame* f = tstate->cframe->current_frame;
  while (f != NULL && _PyFrame_IsIncomplete(f)) {
    f = f->previous;
  }
  return f;
}

int tr_traceback_here(_PyInterpreterFrame* f) {
  if (_PyFrame_IsIncomplete(f)) {
    return 0;
  }
  PyFrameObject* frame_obj = f->frame_obj;
  if (frame_obj == NULL) {
    frame_obj = THP_PyFrame_MakeAndSetFrameObject(f);
    if (frame_obj == NULL) {
      return -1;
    }
  }
  return PyTraceBack_Here(frame_obj);
}

// sys.settrace / sys.setprofile / sys.monitoring: whether a tool is to be
// told of what frame `f` does on this thread. The executor emits no events,
// so such a frame is CPython's.
//   - A trace or profile function is a thread's own: this thread has one.
//     (Setting one turns on the interpreter's events for the two tool ids
//     sys.settrace and sys.setprofile use, for every thread, and a thread
//     that ends with its function set leaves them on for good: those two
//     ids say nothing about this thread, so they are not asked.)
//   - Another tool of sys.monitoring has events set for the interpreter, or
//     for the frame's code object (sys.monitoring.set_local_events).
#define TR_OTHER_TOOLS \
  ((uint8_t)~((1 << PY_MONITORING_SYS_PROFILE_ID) | (1 << PY_MONITORING_SYS_TRACE_ID)))
int tr_tracing_active(PyThreadState* tstate, _PyInterpreterFrame* f) {
  if (tstate->c_tracefunc != NULL || tstate->c_profilefunc != NULL) {
    return 1;
  }
  _Py_GlobalMonitors* m = &tstate->interp->monitors;
  for (int i = 0; i < _PY_MONITORING_UNGROUPED_EVENTS; i++) {
    if (m->tools[i] & TR_OTHER_TOOLS) {
      return 1;
    }
  }
  _PyCoMonitoringData* local = f->f_code->_co_monitoring;
  if (local != NULL) {
    for (int i = 0; i < _PY_MONITORING_LOCAL_EVENTS; i++) {
      if (local->local_monitors.tools[i] & TR_OTHER_TOOLS) {
        return 1;
      }
    }
  }
  return 0;
}

// --- Generator frames ---
//
// A suspended frame keeps its value stack in localsplus[nlocalsplus:stacktop],
// exactly like CPython's YIELD_VALUE, so either engine can resume it.

static PyGenObject* frame_gen(_PyInterpreterFrame* f) {
  return _PyFrame_GetGenerator(f);
}

// The generator (or coroutine) whose frame `f` is; `f` is owned by one.
// Borrowed.
PyObject* tr_frame_generator(_PyInterpreterFrame* f) {
  return (PyObject*)frame_gen(f);
}

// Pushes `obj` (stolen) onto the frame's value stack.
void tr_frame_push(_PyInterpreterFrame* f, PyObject* obj) {
  f->localsplus[f->stacktop++] = obj;
}

// Pops and returns (as a new reference) the top of the frame's value stack.
PyObject* tr_frame_pop(_PyInterpreterFrame* f) {
  return f->localsplus[--f->stacktop];
}

int tr_frame_stack_depth(_PyInterpreterFrame* f) {
  return f->stacktop - f->f_code->co_nlocalsplus;
}

// YIELD_VALUE's bookkeeping, after the stack has been saved: the generator is
// suspended at instruction `unit` and the frame is unlinked.
void tr_gen_suspend(PyThreadState* tstate, _PyInterpreterFrame* f, int unit) {
  PyGenObject* gen = frame_gen(f);
  gen->gi_frame_state = FRAME_SUSPENDED;
  f->prev_instr = _PyCode_CODE(f->f_code) + unit;
  tstate->exc_info = gen->gi_exc_state.previous_item;
  gen->gi_exc_state.previous_item = NULL;
  frame_leave(tstate, f);
  f->previous = NULL;
}

// Undoes tr_frame_enter for a generator frame that returned or raised
// (clear_gen_frame in ceval.c).
void tr_gen_exit(PyThreadState* tstate, _PyInterpreterFrame* f) {
  frame_leave(tstate, f);
  PyGenObject* gen = frame_gen(f);
  gen->gi_frame_state = FRAME_CLEARED;
  tstate->exc_info = gen->gi_exc_state.previous_item;
  gen->gi_exc_state.previous_item = NULL;
  // THP_PyFrame_Clear consumes a code reference (dropping it, or handing it to
  // a frame object that outlives the frame). A generator frame's reference
  // belongs to the generator, so give it one of its own. (CPython's
  // _PyFrame_ClearExceptCode isn't exported.)
  Py_INCREF(f->f_code);
  THP_PyFrame_Clear(f);
  f->previous = NULL;
}

// co_localsplusnames: the slot names in frame order. Unlike co_varnames (and
// co_cellvars/co_freevars), reading it doesn't cache new tuples on the code
// object, which would be visible to gc.get_objects().
PyObject* tr_code_localsplusnames(PyCodeObject* code) {
  return code->co_localsplusnames;
}

// The code object named `name` among the constants of the code of `func`, a
// Python function by exact type: the code of a function `func` defines.
// NULL where `func` is no such function, or where none or several of its
// constants are so named.
PyObject* tr_function_inner_code(PyObject* func, const char* name) {
  if (func == NULL || !PyFunction_Check(func)) {
    return NULL;
  }
  PyObject* consts = ((PyCodeObject*)PyFunction_GET_CODE(func))->co_consts;
  PyObject* found = NULL;
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(consts); i++) {
    PyObject* c = PyTuple_GET_ITEM(consts, i);
    if (PyCode_Check(c) &&
        PyUnicode_CompareWithASCIIString(((PyCodeObject*)c)->co_name, name) ==
            0) {
      if (found != NULL) {
        return NULL;
      }
      found = c;
    }
  }
  return found;
}

// What `func`, a Python function by exact type, closes over under the free
// variable `name`: what that cell holds (borrowed). NULL where `func` is no
// such function, has no such free variable, or the cell is empty.
PyObject* tr_function_free(PyObject* func, const char* name) {
  if (func == NULL || !PyFunction_Check(func)) {
    return NULL;
  }
  PyCodeObject* code = (PyCodeObject*)PyFunction_GET_CODE(func);
  PyObject* closure = PyFunction_GET_CLOSURE(func);
  if (closure == NULL || !PyTuple_CheckExact(closure) ||
      PyTuple_GET_SIZE(closure) != code->co_nfreevars) {
    return NULL;
  }
  // The free variables are the last of the code's names.
  Py_ssize_t first = code->co_nlocalsplus - code->co_nfreevars;
  for (Py_ssize_t i = 0; i < code->co_nfreevars; i++) {
    PyObject* cell = PyTuple_GET_ITEM(closure, i);
    if (PyCell_Check(cell) &&
        PyUnicode_CompareWithASCIIString(
            PyTuple_GET_ITEM(code->co_localsplusnames, first + i), name) == 0) {
      return PyCell_GET(cell);
    }
  }
  return NULL;
}

// Whether the engine asks dict d by a name (exec_ops.c: every key of d is a
// str itself; 0 counts a refusal).
int tr_names_asks(PyObject* d);

// The Python function behind `obj` (borrowed): `obj` itself where it is one
// by exact type, else what the dict of `obj` has under `__wrapped__` where
// that is one (what functools.wraps and functools.cache leave there). NULL
// for everything else, and where that dict is not asked by a name
// (tr_names_asks). Looks nothing up through a class.
PyObject* tr_function_behind(PyObject* obj) {
  if (obj == NULL || PyFunction_Check(obj)) {
    return obj;
  }
  PyObject** at = _PyObject_GetDictPtr(obj);
  PyObject* dict = at == NULL ? NULL : *at;
  PyObject *k, *v;
  Py_ssize_t pos = 0;
  while (dict != NULL && PyDict_CheckExact(dict) && tr_names_asks(dict) &&
         PyDict_Next(dict, &pos, &k, &v)) {
    if (PyUnicode_CheckExact(k) &&
        PyUnicode_CompareWithASCIIString(k, "__wrapped__") == 0) {
      return PyFunction_Check(v) ? v : NULL;
    }
  }
  return NULL;
}

// What the globals of `func`, a Python function by exact type, have under
// the name of its code (borrowed), or NULL: the object its module binds
// where the function was defined; nothing, where the globals are not asked
// by a name (tr_names_asks).
PyObject* tr_function_home(PyObject* func) {
  PyObject* name = ((PyCodeObject*)PyFunction_GET_CODE(func))->co_name;
  PyObject* globals = PyFunction_GET_GLOBALS(func);
  PyObject *k, *v;
  Py_ssize_t pos = 0;
  while (PyDict_CheckExact(globals) && tr_names_asks(globals) &&
         PyDict_Next(globals, &pos, &k, &v)) {
    if (PyUnicode_CheckExact(k) && PyUnicode_Compare(k, name) == 0) {
      return v;
    }
  }
  return NULL;
}

// What the local `name` of a frame that is being entered holds (borrowed),
// or NULL: an argument as the call bound it, a keyword-only one from the
// function's defaults where the call gave none.
PyObject* tr_frame_argument(_PyInterpreterFrame* f, const char* name) {
  PyObject* names = f->f_code->co_localsplusnames;
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(names); i++) {
    if (PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(names, i), name) ==
        0) {
      return f->localsplus[i];
    }
  }
  return NULL;
}

// Whether CPython's eval breaker is set: a signal, pending call, scheduled
// GC, GIL drop request or async exception is waiting.
// The interpreter's eval-breaker flag (an _Py_atomic_int), read relaxed.
int* tr_eval_breaker_flag(PyThreadState* tstate) {
  return (int*)&tstate->interp->ceval.eval_breaker;
}

// A thread that CPython ends while the interpreter is finalizing (see
// exec/mod.rs ThreadEnds). CPython 3.12 ends it with pthread_exit, which
// unwinds the thread's stack frame by frame; frames of Rust and of C++
// cannot be unwound that way (their cleanups would let go of references
// without the GIL, and an unwind that leaves one of them ends the process).
// With glibc, pthread_exit's unwind first runs the thread's cleanup records
// whose frame it has left, and a record that lives outside the stack counts
// as left at the very first step: its routine runs before any frame is
// unwound, and parks the thread for good, as CPython does itself from 3.14
// on. The record is pushed where a thread enters the outermost frame of a
// hook of this extension and popped where it leaves it.
#if defined(__GLIBC__)
#include <stdlib.h>
#include <unistd.h>

extern void _pthread_cleanup_push(struct _pthread_cleanup_buffer*, void (*)(void*), void*);
extern void _pthread_cleanup_pop(struct _pthread_cleanup_buffer*, int);

static void tr_thread_ends(void* arg) {
  // Another exit of the thread (C code that calls pthread_exit itself, a
  // cancellation) goes on as it would.
  while (_Py_IsFinalizing()) {
    pause();
  }
}

void* tr_ends_push(void) {
  struct _pthread_cleanup_buffer* record = malloc(sizeof *record);
  if (record != NULL) {
    _pthread_cleanup_push(record, tr_thread_ends, NULL);
  }
  return record;
}

void tr_ends_pop(void* record) {
  if (record != NULL) {
    _pthread_cleanup_pop(record, 0);
    free(record);
  }
}
#else
void* tr_ends_push(void) {
  return NULL;
}

void tr_ends_pop(void* record) {}
#endif
