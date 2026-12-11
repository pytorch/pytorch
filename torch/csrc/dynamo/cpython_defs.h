#pragma once

#include <torch/csrc/utils/python_compat.h>

// Functions that need to be copied from the CPython source
// should go in cpython_defs.c. Copying is required when, e.g.,
// we need to call internal CPython functions that are not exposed.

typedef struct _PyInterpreterFrame _PyInterpreterFrame;

PyFunctionObject* _PyFunction_CopyWithNewCode(
    PyFunctionObject* o,
    PyCodeObject* code);

#if !IS_PYTHON_3_13_PLUS
void THP_PyFrame_Clear(_PyInterpreterFrame* frame);
#endif

#if IS_PYTHON_3_15_PLUS
#define THP_PyThreadState_BumpFramePointerSlow \
  _PyThreadState_PushFrame // renamed and publicly exported in 3.15
#else
_PyInterpreterFrame* THP_PyThreadState_BumpFramePointerSlow(
    PyThreadState* tstate,
    size_t size);
#endif

#if !IS_PYTHON_3_13_PLUS
void THP_PyThreadState_PopFrame(
    PyThreadState* tstate,
    _PyInterpreterFrame* frame);
#endif

// pointers to _PyOpcode_Caches for C++
#ifdef __cplusplus
extern "C" {
#endif

int THP_PyDict_NextKeyMatches(
    PyObject* obj,
    Py_ssize_t* pos,
    PyObject* key,
    Py_hash_t hash);
PyObject* THP_PyDict_HasUnicodeKeyTable(PyObject* self, PyObject* obj);
PyObject* THP_PyDict_LookupLayout(PyObject* self, PyObject* obj);
// New reference to a non-audited member descriptor, or NULL on a miss.
PyObject* THP_PyObject_LookupMember(PyObject* obj, PyObject* name);

extern const uint8_t* THP_PyOpcode_Caches;
extern int THP_PyOpcode_Caches_size;
void init_THPCaches();
PyObject* THP_PyDict_SplitKeys(PyObject* self, PyObject* obj);

#ifdef __cplusplus
} // extern "C"
#endif
