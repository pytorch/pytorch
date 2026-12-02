// What the engine takes of the interpreter, and the one place it is taken:
// a builtin function, a class of the interpreter's or a member of one, a
// module that is loaded, and the namespace its own Python source runs in.
//
// Nothing here asks a namespace by hash or by a method of a key, calls
// `__import__`, or reads the globals or builtins of a frame or of
// `__main__`: a program that binds `list` at the top level of its script,
// replaces `builtins.len`, sets its own `builtins.__import__` or runs with
// globals whose `__builtins__` lack a name changes nothing of what these
// functions answer, and none of its code runs here.
//
//   item      a dict is walked by PyDict_Next and a key is taken where it is
//             an exact str with the name's text: no hash, no `__eq__`.
//   builtin   from the dict the interpreter holds as its builtins
//             (frame_shim.c tr_interp_builtins), and only if what is there
//             is the C function the builtins module was made with under
//             that name (exact type, the name of its definition, its
//             owner): a replacement is an error, never the builtin.
//   class     by one of four rules, the first that names it (class()):
//             (1) a class of the interpreter's by the type object C code
//             defines for it (PyLong_Type for int, PyCell_Type for
//             types.CellType): no namespace is read; None, Ellipsis and
//             NotImplemented give theirs;
//             (2) a class the interpreter holds itself: typing.Generic
//             (frame_shim.c tr_interp_generic), and types.UnionType as the
//             class of what C code makes of `int | str`;
//             (3) a class that C code of a module makes (functools.partial,
//             itertools.chain, re.Pattern, torch.dtype, numpy.number):
//             from that module's namespace, and only if it is immutable (no
//             class statement and no call of `type` makes such a class,
//             and its name cannot be stored) and has the C name;
//             (4) abc.ABCMeta, which Python code makes, as abc's namespace
//             has it (a subclass of type named ABCMeta: no C fact tells it
//             from another such class).
//   member    from the class's own namespace, and only if it is the
//             descriptor C code made for that class and name.
//   function  a C function of a module: from the module's namespace, and
//             only if it is the function the C module's definition was made
//             with under that name (exact type, the name of its definition,
//             its owner).
//   record    the class of the record a function of torch's C++ code is
//             bound to: of what the C function `_dispatch_has_kernel` of
//             torch._C holds as the object it is bound to.
//   made_by_type  the functions CPython gives every class that a class
//             statement makes: read from a class made here by a call of
//             `type` with operands of the engine's own; no source.
//   module    the entry of the interpreter's table of loaded modules. The
//             modules the engine names are imported by import statements
//             of the Python package (torch/vm/_loaded.py) where a function
//             is put on the VM. Entered without that (a door of the crate
//             used directly), a name that is not loaded is imported by the
//             interpreter's own import function, the C function behind the
//             builtin `__import__`: never by what `builtins.__import__` or
//             a frame's builtins name so.
//   run, load the engine's own source, in a dict of the engine's with the
//             modules it names bound and with builtins of its own: of the
//             interpreter's builtins the entries that are still what C code
//             put there (originals), a function made from the builtins
//             module's own C definition where its name was given to
//             something else, and no `__import__` (an import statement in
//             such source is an error). `builtins` in such source is
//             originals(), a dict: what a table knows by address is the
//             object C code made, or nothing.
//   at        the spelling the tables of asked.rs, reads.rs and writes.rs
//             use (`list.__dict__['append']`, `__import__('abc').ABCMeta`,
//             `type(None)`): cut into a head and steps here, each answered
//             by one of the functions above. Nothing is evaluated.
//
// The default for what nobody listed is an error: a path at() has no rule
// for, a name that is neither in class() nor a C function, a class or a
// function that is not what C code made, a member that is no C descriptor
// of its class, a module that cannot be loaded (an ImportError, which a
// caller may take for "there is no such module": numpy). The caller's
// table is then not made.

use std::ffi::{CStr, CString};

use pyo3::exceptions::PyRuntimeError;
use pyo3::ffi::{self, PyObject, PyTypeObject};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule, PyString, PyTuple};

use super::ffi::{tr_interp_builtins, tr_interp_generic, tr_names_asks, PyCell_Type, PyODict_Type, _PyMethodWrapper_Type, _PyNamespace_Type};

fn no(what: String) -> PyErr {
    PyRuntimeError::new_err(format!("torch.vm: {what}"))
}

fn c(name: &str) -> PyResult<CString> {
    CString::new(name).map_err(|_| no(format!("{name:?} is no name")))
}

// What dict `d` has under the str `name`, borrowed, or null.
pub unsafe fn item(d: *mut PyObject, name: &CStr) -> *mut PyObject {
    let (mut pos, mut k, mut v) = (0, std::ptr::null_mut(), std::ptr::null_mut());
    while !d.is_null() && ffi::PyDict_Check(d) != 0 && ffi::PyDict_Next(d, &mut pos, &mut k, &mut v) != 0 {
        if ffi::PyUnicode_CheckExact(k) != 0 && ffi::PyUnicode_CompareWithASCIIString(k, name.as_ptr()) == 0 {
            return v;
        }
    }
    std::ptr::null_mut()
}

// Whether `f` is the function a C module named `module` was made with
// under `name`.
unsafe fn c_function(f: *mut PyObject, name: &CStr, module: &CStr) -> bool {
    if f.is_null() || ffi::Py_TYPE(f) != &raw mut ffi::PyCFunction_Type {
        return false;
    }
    let f = f as *mut ffi::PyCFunctionObject;
    let owner = (*f).m_self;
    if CStr::from_ptr((*(*f).m_ml).ml_name) != name || owner.is_null() || ffi::Py_TYPE(owner) != &raw mut ffi::PyModule_Type {
        return false;
    }
    let def = ffi::PyModule_GetDef(owner);
    !def.is_null() && CStr::from_ptr((*def).m_name) == module
}

// The module loaded under `name` (loaded here if it is not: see the head).
pub fn module<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyModule>> {
    unsafe {
        let mut m = item(ffi::PyImport_GetModuleDict(), &c(name)?);
        // (An entry None says that the import is to fail: the import
        // function raises what an import statement would.)
        if m.is_null() || m == ffi::Py_None() {
            let top = ffi::PyImport_ImportModuleLevelObject(PyString::new(py, name).as_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), 0);
            if top.is_null() {
                return Err(PyErr::fetch(py));
            }
            ffi::Py_DECREF(top);
            m = item(ffi::PyImport_GetModuleDict(), &c(name)?);
        }
        if m.is_null() || ffi::PyModule_Check(m) == 0 {
            return Err(no(format!("the module {name} is not loaded")));
        }
        Ok(Bound::from_borrowed_ptr(py, m).cast_into_unchecked())
    }
}

// What the module loaded under `module`, a module itself, has under `name`
// in its namespace (borrowed), or null. Nothing is imported and no code of
// the program runs (both dicts are walked, see item): for the hook that
// enters frames, where an import would run the program's finders.
pub unsafe fn loaded_item(module: &CStr, name: &CStr) -> *mut PyObject {
    item(loaded_namespace(module, false), name)
}

// The namespace of the module loaded under `module`, a module itself
// (borrowed), or null: as loaded_item finds it. With `asks` (the lookup is
// one the engine makes by a name in the program's stead, names.rs): null
// too where a key of the table of loaded modules is no str itself, which
// is counted.
pub unsafe fn loaded_namespace(module: &CStr, asks: bool) -> *mut PyObject {
    let table = ffi::PyImport_GetModuleDict();
    if asks && tr_names_asks(table) == 0 {
        return std::ptr::null_mut();
    }
    let m = item(table, module);
    if m.is_null() || ffi::Py_TYPE(m) != &raw mut ffi::PyModule_Type {
        return std::ptr::null_mut();
    }
    ffi::PyModule_GetDict(m)
}

// The builtin function `name` for the engine to call now: the interpreter's
// own where the builtins still have it, else one made from the same C
// definition (the same code; an object no program holds, see builtins).
pub fn builtin_made<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(f) = builtin(py, name) {
        return Ok(f);
    }
    let own = builtins(py)?;
    unsafe {
        let f = item(own.as_ptr(), &c(name)?);
        if f.is_null() {
            return Err(no(format!("the interpreter has no builtin function {name}")));
        }
        Ok(Bound::from_borrowed_ptr(py, f))
    }
}

// The builtin function `name`.
pub fn builtin<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    unsafe {
        let f = item(tr_interp_builtins(), &c(name)?);
        if !c_function(f, &c(name)?, c"builtins") {
            return Err(no(format!("the builtins do not have the interpreter's own {name}")));
        }
        Ok(Bound::from_borrowed_ptr(py, f))
    }
}

// The class `name` of the builtins, or of the module `of`, by the rule that
// names it (see the head), or None: no rule names it a class.
fn class(py: Python<'_>, of: Option<&str>, name: &str) -> PyResult<Option<*mut PyTypeObject>> {
    // (3) A class that C code of `module` made under one of the names `full`.
    let made = |module: &str, full: &[&CStr]| unsafe {
        let found = item(ffi::PyModule_GetDict(module_ptr(py, module)?), &c(name)?) as *mut PyTypeObject;
        if found.is_null() || ffi::PyType_Check(found as *mut PyObject) == 0 || ffi::PyType_HasFeature(found, ffi::Py_TPFLAGS_IMMUTABLETYPE) == 0 || !full.contains(&CStr::from_ptr((*found).tp_name)) {
            return Err(no(format!("{module} does not have the class {name} it was made with")));
        }
        Ok(found)
    };
    unsafe {
        // (1) The type object C code defines.
        let defined: *mut PyTypeObject = match (of, name) {
            (None, "object") => &raw mut ffi::PyBaseObject_Type,
            (None, "type") => &raw mut ffi::PyType_Type,
            (None, "int") => &raw mut ffi::PyLong_Type,
            (None, "bool") => &raw mut ffi::PyBool_Type,
            (None, "float") => &raw mut ffi::PyFloat_Type,
            (None, "complex") => &raw mut ffi::PyComplex_Type,
            (None, "str") => &raw mut ffi::PyUnicode_Type,
            (None, "bytes") => &raw mut ffi::PyBytes_Type,
            (None, "tuple") => &raw mut ffi::PyTuple_Type,
            (None, "list") => &raw mut ffi::PyList_Type,
            (None, "dict") => &raw mut ffi::PyDict_Type,
            (None, "set") => &raw mut ffi::PySet_Type,
            (None, "frozenset") => &raw mut ffi::PyFrozenSet_Type,
            (None, "range") => &raw mut ffi::PyRange_Type,
            (None, "map") => &raw mut ffi::PyMap_Type,
            (None, "zip") => &raw mut ffi::PyZip_Type,
            (None, "enumerate") => &raw mut ffi::PyEnum_Type,
            (None, "reversed") => &raw mut ffi::PyReversed_Type,
            (Some("types"), "ModuleType") => &raw mut ffi::PyModule_Type,
            (Some("types"), "CodeType") => &raw mut ffi::PyCode_Type,
            (Some("types"), "CellType") => &raw mut PyCell_Type,
            (Some("types"), "BuiltinFunctionType") => &raw mut ffi::PyCFunction_Type,
            (Some("types"), "MethodDescriptorType") => &raw mut ffi::PyMethodDescr_Type,
            (Some("types"), "WrapperDescriptorType") => &raw mut ffi::PyWrapperDescr_Type,
            (Some("types"), "MethodWrapperType") => &raw mut _PyMethodWrapper_Type,
            (Some("types"), "ClassMethodDescriptorType") => &raw mut ffi::PyClassMethodDescr_Type,
            (Some("types"), "GetSetDescriptorType") => &raw mut ffi::PyGetSetDescr_Type,
            (Some("types"), "MemberDescriptorType") => &raw mut ffi::PyMemberDescr_Type,
            (Some("types"), "SimpleNamespace") => &raw mut _PyNamespace_Type,
            (Some("collections"), "OrderedDict") => &raw mut PyODict_Type,
            _ => std::ptr::null_mut(),
        };
        if !defined.is_null() {
            return Ok(Some(defined));
        }
        let full = |module: &str| c(&format!("{module}.{name}"));
        Ok(Some(match (of, name) {
            // (2) What the interpreter holds or makes itself.
            (Some("typing"), "Generic") => {
                let generic = tr_interp_generic();
                if generic.is_null() || ffi::PyType_Check(generic) == 0 {
                    return Err(no("the interpreter holds no class as typing.Generic".into()));
                }
                generic as *mut PyTypeObject
            }
            (Some("types"), "UnionType") => {
                // The class of `int | str`: type.__or__ of two classes of
                // the interpreter's is C code.
                let union = ffi::PyNumber_Or((&raw mut ffi::PyLong_Type).cast(), (&raw mut ffi::PyUnicode_Type).cast());
                if union.is_null() {
                    return Err(PyErr::fetch(py));
                }
                let class = ffi::Py_TYPE(union);
                ffi::Py_DECREF(union);
                class
            }
            // (3) What C code of a module makes.
            (Some(m @ "functools"), "partial") => made(m, &[&full(m)?])?,
            (Some(m @ "collections"), "defaultdict") => made(m, &[&full(m)?])?,
            (Some(m @ "itertools"), "chain" | "islice" | "zip_longest") => made(m, &[&full(m)?])?,
            (Some(m @ "re"), "Pattern") => made(m, &[&full(m)?])?,
            (Some(m @ "torch"), "dtype" | "device" | "layout" | "memory_format") => made(m, &[&full(m)?])?,
            (Some("torch"), "Generator") => made("torch", &[c"torch._C.Generator"])?,
            (Some(m @ "numpy"), "number") => made(m, &[&full(m)?])?,
            // (numpy 2 names the class numpy.bool.)
            (Some("numpy"), "bool_") => made("numpy", &[c"numpy.bool", c"numpy.bool_"])?,
            // (4) What Python code makes.
            (Some("abc"), "ABCMeta") => {
                let found = item(ffi::PyModule_GetDict(module_ptr(py, "abc")?), c"ABCMeta") as *mut PyTypeObject;
                if found.is_null() || ffi::PyType_Check(found as *mut PyObject) == 0 || ffi::PyType_IsSubtype(found, &raw mut ffi::PyType_Type) == 0 || CStr::from_ptr((*found).tp_name) != c"ABCMeta" {
                    return Err(no("abc has no ABCMeta".into()));
                }
                found
            }
            _ => return Ok(None),
        }))
    }
}

fn module_ptr(py: Python<'_>, name: &str) -> PyResult<*mut PyObject> {
    module(py, name).map(|m| m.as_ptr())
}

// What the class `tp` has itself under `name`: the descriptor C code made.
unsafe fn member(tp: *mut PyTypeObject, name: &str) -> PyResult<*mut PyObject> {
    let space = ffi::PyType_GetDict(tp);
    let found = item(space, &c(name)?);
    ffi::Py_XDECREF(space);
    let kinds = [&raw mut ffi::PyMethodDescr_Type, &raw mut ffi::PyWrapperDescr_Type, &raw mut ffi::PyGetSetDescr_Type, &raw mut ffi::PyMemberDescr_Type, &raw mut ffi::PyClassMethodDescr_Type];
    if !found.is_null() && kinds.contains(&ffi::Py_TYPE(found)) {
        let d = found as *mut ffi::PyDescrObject;
        if (*d).d_type == tp && ffi::PyUnicode_CheckExact((*d).d_name) != 0 && ffi::PyUnicode_CompareWithASCIIString((*d).d_name, c(name)?.as_ptr()) == 0 {
            return Ok(found);
        }
    }
    Err(no(format!("{} does not have the {name} it was made with", CStr::from_ptr((*tp).tp_name).to_string_lossy())))
}

// The C function `name` of the builtins, or of the module `of`: what the
// namespace has under the name, and only if it is the function the C
// module's definition was made with under that name (functools has its
// reduce from the C module _functools).
unsafe fn function(py: Python<'_>, of: Option<&str>, name: &str) -> PyResult<*mut PyObject> {
    let Some(module) = of else {
        return Ok(builtin(py, name)?.as_ptr());
    };
    let owner = if (module, name) == ("functools", "reduce") { "_functools" } else { module };
    let f = item(ffi::PyModule_GetDict(module_ptr(py, module)?), &c(name)?);
    if !c_function(f, &c(name)?, &c(owner)?) {
        return Err(no(format!("{module} does not have the {name} it was made with")));
    }
    Ok(f)
}

// The class of the record that a function of torch's C++ code is bound to
// (pybind11's): of what `_dispatch_has_kernel`, as C code made it for
// torch._C (exact type, the name of its definition), holds as the object it
// is bound to. That class has the record's name, or is the capsule's (an
// older pybind11).
unsafe fn record(py: Python<'_>) -> PyResult<*mut PyTypeObject> {
    let f = item(ffi::PyModule_GetDict(module_ptr(py, "torch._C")?), c"_dispatch_has_kernel");
    if !f.is_null() && ffi::Py_TYPE(f) == &raw mut ffi::PyCFunction_Type {
        let f = f as *mut ffi::PyCFunctionObject;
        let bound = (*f).m_self;
        if CStr::from_ptr((*(*f).m_ml).ml_name) == c"_dispatch_has_kernel" && !bound.is_null() {
            let class = ffi::Py_TYPE(bound);
            if class == &raw mut ffi::PyCapsule_Type || CStr::from_ptr((*class).tp_name).to_string_lossy().contains("pybind11_detail_function_record") {
                return Ok(class);
            }
        }
    }
    Err(no("torch._C does not have the _dispatch_has_kernel it was made with".into()))
}

// What CPython gives every class that a class statement makes with a
// `__new__` and an `__init__` that are not C code's: the functions that
// make, set up and let go of an object of it (tp_new, tp_init, tp_dealloc;
// 0: none), and the getter of the getset it has under `__dict__` (0: none),
// for reads.rs (frames, dealloc, dict_getter). Read from a class made here
// and let go of at once: the functions are the interpreter's. `type` is
// called with a namespace of the engine's: `__module__` (so that no
// frame's globals are asked for their name) and None under `__new__` and
// `__init__`, which is no slot of C, so the class gets the functions that
// look the name up and call what is there, as for a function of Python. No
// source is evaluated, no code of a program runs (type's own, on a str and
// None), and the class is in no namespace.
pub fn made_by_type(py: Python<'_>) -> PyResult<[usize; 4]> {
    let space = PyDict::new(py);
    space.set_item("__module__", "torch.vm")?;
    space.set_item("__new__", py.None())?;
    space.set_item("__init__", py.None())?;
    let args = PyTuple::new(py, [PyString::new(py, "made_by_type").into_any(), PyTuple::empty(py).into_any(), space.into_any()])?;
    unsafe {
        let class = Bound::from_owned_ptr_or_err(py, ffi::PyObject_Call((&raw mut ffi::PyType_Type).cast(), args.as_ptr(), std::ptr::null_mut()))?;
        let tp = class.as_ptr() as *mut PyTypeObject;
        Ok([(*tp).tp_new.map_or(0, |f| f as usize), (*tp).tp_init.map_or(0, |f| f as usize), (*tp).tp_dealloc.map_or(0, |f| f as usize), super::ffi::tr_dict_getter(tp) as usize])
    }
}

// The object a path of the tables' spelling names:
//   path = 'TEXT' | type(None) | type(...) | type(NotImplemented)
//        | type(__import__('torch')._C._dispatch_has_kernel.__self__)
//        | [__import__('MODULE').] NAME [step]
//   step = .NAME | .__dict__['NAME']
// 'TEXT' is the interned str. NAME is a class of class() or else a C
// function: of MODULE, or a builtin. A step is a member of the class.
pub fn at<'py>(py: Python<'py>, path: &CStr) -> PyResult<Bound<'py, PyAny>> {
    let text = path.to_str().map_err(|_| no("a path that is no text".into()))?;
    let bad = || no(format!("no rule reads the path {text}"));
    if let Some(s) = text.strip_prefix('\'') {
        return Ok(PyString::intern(py, s.strip_suffix('\'').ok_or_else(bad)?).into_any());
    }
    let whole = unsafe {
        match text {
            "type(None)" => ffi::Py_TYPE(ffi::Py_None()),
            "type(...)" => ffi::Py_TYPE(ffi::Py_Ellipsis()),
            "type(NotImplemented)" => ffi::Py_TYPE(ffi::Py_NotImplemented()),
            "type(__import__('torch')._C._dispatch_has_kernel.__self__)" => record(py)?,
            _ => std::ptr::null_mut(),
        }
    };
    if !whole.is_null() {
        return Ok(unsafe { Bound::from_borrowed_ptr(py, whole.cast()) });
    }
    let (of, rest) = match text.strip_prefix("__import__('") {
        Some(t) => t.split_once("').").map(|(m, rest)| (Some(m), rest)).ok_or_else(bad)?,
        None => (None, text),
    };
    let (name, step) = match rest.split_once(".__dict__['") {
        Some((name, t)) => (name, Some(t.strip_suffix("']").ok_or_else(bad)?)),
        None => rest.split_once('.').map_or((rest, None), |(name, t)| (name, Some(t))),
    };
    let word = |w: &str| !w.is_empty() && w.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    if !word(name) || !step.is_none_or(word) || !of.is_none_or(|m| m.split('.').all(word)) {
        return Err(bad());
    }
    let found = unsafe {
        match (class(py, of, name)?, step) {
            (Some(class), Some(step)) => member(class, step)?,
            (Some(class), None) => class as *mut PyObject,
            (None, None) => function(py, of, name)?,
            (None, Some(_)) => return Err(bad()),
        }
    };
    Ok(unsafe { Bound::from_borrowed_ptr(py, found) })
}

/// What the executor takes for `path`, a path of its tables' spelling (see
/// `at`); an error where no rule gives it. For tests.
#[pyfunction]
pub fn _interp_at<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyAny>> {
    at(py, &c(path)?)
}

// Of the interpreter's builtins, by name, what is still what C code put
// there: a C function of the builtins module under its name, an immutable
// class under its name, a constant. (ExceptionGroup, which C code makes as
// an ordinary class: a class of that name whose base is the interpreter's
// BaseExceptionGroup.)
pub fn originals(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let own = PyDict::new(py);
    unsafe {
        let (mut pos, mut k, mut v) = (0, std::ptr::null_mut(), std::ptr::null_mut());
        let all = tr_interp_builtins();
        while !all.is_null() && ffi::PyDict_Check(all) != 0 && ffi::PyDict_Next(all, &mut pos, &mut k, &mut v) != 0 {
            if ffi::PyUnicode_CheckExact(k) == 0 {
                continue;
            }
            let name = ffi::PyUnicode_AsUTF8(k);
            if name.is_null() {
                ffi::PyErr_Clear();
                continue;
            }
            let name = CStr::from_ptr(name);
            let class = ffi::PyType_Check(v) != 0 && ffi::PyType_HasFeature(v as *mut PyTypeObject, ffi::Py_TPFLAGS_IMMUTABLETYPE) != 0 && CStr::from_ptr((*(v as *mut PyTypeObject)).tp_name) == name;
            let group = name == c"ExceptionGroup" && ffi::PyType_Check(v) != 0 && (*(v as *mut PyTypeObject)).tp_base as *mut PyObject == ffi::PyExc_BaseExceptionGroup && CStr::from_ptr((*(v as *mut PyTypeObject)).tp_name) == name;
            let constant = [ffi::Py_None(), ffi::Py_True(), ffi::Py_False(), ffi::Py_Ellipsis(), ffi::Py_NotImplemented()].contains(&v);
            if (class || group || constant || c_function(v, name, c"builtins")) && ffi::PyDict_SetItem(own.as_ptr(), k, v) < 0 {
                return Err(PyErr::fetch(py));
            }
        }
    }
    Ok(own)
}

// The builtins the engine's own source runs with: originals(), and for a
// function of the builtins module that is no longer there under its name a
// function made from the same C definition (the same code; an object no
// program holds). Without `__import__`.
fn builtins(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let own = originals(py)?;
    unsafe {
        let module = module_ptr(py, "builtins")?;
        let def = if ffi::Py_TYPE(module) == &raw mut ffi::PyModule_Type { ffi::PyModule_GetDef(module) } else { std::ptr::null_mut() };
        if def.is_null() || CStr::from_ptr((*def).m_name) != c"builtins" {
            return Err(no("the module loaded as builtins is not the interpreter's".into()));
        }
        let mut method = (*def).m_methods;
        while !method.is_null() && !(*method).ml_name.is_null() {
            if item(own.as_ptr(), CStr::from_ptr((*method).ml_name)).is_null() {
                let made = ffi::PyCFunction_NewEx(method, module, std::ptr::null_mut());
                if made.is_null() || ffi::PyDict_SetItemString(own.as_ptr(), (*method).ml_name, made) < 0 {
                    ffi::Py_XDECREF(made);
                    return Err(PyErr::fetch(py));
                }
                ffi::Py_DECREF(made);
            }
            method = method.add(1);
        }
        if ffi::PyDict_DelItemString(own.as_ptr(), c"__import__".as_ptr()) < 0 {
            return Err(PyErr::fetch(py));
        }
    }
    Ok(own)
}

// Runs `code`, source of the engine's own, in `globals`, a dict of the
// engine's own making, with the top package of each of `modules` bound as
// an import statement would bind it (each must be loaded).
pub fn run(py: Python<'_>, code: &CStr, modules: &[&str], globals: &Bound<'_, PyDict>) -> PyResult<()> {
    for name in modules {
        if *name == "builtins" {
            globals.set_item("builtins", originals(py)?)?;
            continue;
        }
        module(py, name)?;
        let top = name.split('.').next().unwrap_or(name);
        globals.set_item(top, module(py, top)?)?;
    }
    globals.set_item("__builtins__", builtins(py)?)?;
    unsafe {
        let compiled = ffi::Py_CompileString(code.as_ptr(), c"<torch.vm>".as_ptr(), ffi::Py_file_input);
        if compiled.is_null() {
            return Err(PyErr::fetch(py));
        }
        let ran = ffi::PyEval_EvalCode(compiled, globals.as_ptr(), globals.as_ptr());
        ffi::Py_DECREF(compiled);
        if ran.is_null() {
            return Err(PyErr::fetch(py));
        }
        ffi::Py_DECREF(ran);
    }
    Ok(())
}

// A module `name` of the engine's own source `code`, run as run() runs it.
// It is in no table of modules: the engine holds it.
pub fn load<'py>(py: Python<'py>, code: &CStr, modules: &[&str], name: &str) -> PyResult<Bound<'py, PyModule>> {
    let made = PyModule::new(py, name)?;
    run(py, code, modules, &made.dict())?;
    Ok(made)
}
