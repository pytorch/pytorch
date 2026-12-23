#pragma once
#include <stdbool.h>
#include <stdint.h>

#include <torch/csrc/dynamo/extra_state.h>
#include <torch/csrc/utils/python_compat.h>
#ifdef __cplusplus

extern "C" {

PyObject* torch_c_dynamo_eval_frame_init(void);

#endif

// https://docs.python.org/3/c-api/init.html#c._PyFrameEvalFunction
#define THP_EVAL_API_FRAME_OBJECT _PyInterpreterFrame

// We need to be able to return the _PyInterpreterFrame to python so create
// a python binding for it

typedef struct THPPyInterpreterFrame {
  PyObject_HEAD
  THP_EVAL_API_FRAME_OBJECT* frame; // Borrowed reference
  PyObject* locals;
} THPPyInterpreterFrame;

THPPyInterpreterFrame* THPPyInterpreterFrame_New(
    THP_EVAL_API_FRAME_OBJECT* frame);

// Per-thread state describing the Dynamo region the calling thread is in.
bool get_skip_guard_eval_unsafe(void);
int get_fullgraph_compiled_frame_count(void);
void bump_fullgraph_compiled_frame_count(void);
bool get_fullgraph_error_on_nested_compile(void);

#if IS_PYTHON_3_13_PLUS
#define clear_old_frame_if_python_312_plus _PyEval_FrameClearAndPop
#else
void clear_old_frame_if_python_312_plus(
    PyThreadState* tstate,
    THP_EVAL_API_FRAME_OBJECT* frame);
#endif

PyObject* eval_frame_callback_get(void);
void eval_frame_callback_set(PyObject* obj);
PyObject* dynamo_set_eval_frame(PyObject* callback, PyObject* module);

// Between these calls, this thread doesn't need the eval frame hook. It is
// removed if no other thread needs it either.
void dynamo_suspend_eval_frame(void);
void dynamo_resume_eval_frame(void);

int64_t get_current_isolate_recompiles_id(void);

const char* get_frame_name(THP_EVAL_API_FRAME_OBJECT* frame);

PyObject* dynamo_eval_frame_default(
    PyThreadState* tstate,
    THP_EVAL_API_FRAME_OBJECT* frame,
    int throw_flag);

PyObject* dynamo_eval_custom_code(
    PyThreadState* tstate,
    THP_EVAL_API_FRAME_OBJECT* frame,
    PyCodeObject* code,
    const char* trace_annotation,
    int throw_flag);

#ifdef __cplusplus

} // extern "C"

#endif
