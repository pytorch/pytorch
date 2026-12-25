#pragma once

// Include this instead of <Python.h>.
//
// MSVC Debug builds (/MDd) define _DEBUG, which makes CPython's pyconfig.h
// define Py_DEBUG (debug ABI) and auto-link pythonXY_d.lib. The CPython flavor
// must follow the interpreter instead: CMake defines Py_DEBUG when building
// for a debug interpreter, otherwise hide _DEBUG while including Python.h.
// This mirrors pybind11/conduit/wrap_include_python_h.h.
#if defined(_MSC_VER) && defined(_DEBUG) && !defined(Py_DEBUG)
#ifdef __cplusplus
// Let the MSVC STL see _DEBUG before Python.h pulls in CRT headers, see
// https://github.com/pybind/pybind11/pull/3497
#include <yvals.h>
#endif
#include <crtdefs.h>
#pragma push_macro("_DEBUG")
#undef _DEBUG
#include <Python.h>
#pragma pop_macro("_DEBUG")
#else
#include <Python.h>
#endif
