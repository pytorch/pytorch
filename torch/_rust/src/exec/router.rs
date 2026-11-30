// The kernel that PyTorch itself writes in Python for an operator.
//
// The registry of torch._native (torch/_native/registry.py) puts, at a
// backend key of the dispatcher, a closure in the place of an operator's
// kernel: `eager_router`, made by `_register_overrides_from_graph`. It asks
// each override registered for the operator whether it takes the call, runs
// the first that does (an operator `_native::<id>` whose kernel is the
// override's Python function) and else calls the kernel that was there
// before. The dispatcher enters the closure's frame from inside the
// operator. No instruction of the program calls it or names it, and what it
// returns is the operator's result, as what a kernel written in C++ returns
// is. Where all the Python that runs there is PyTorch's own, it is no code
// of the program's: it is the operator.
//
// TWO RULES say where that is, and both must hold.
// (A) AT THE ROUTER'S FRAME (`begins`): the frame runs the registry's
//     router, and every callable the router holds to ask or run is
//     PyTorch's own. This is the only judgment of a callable that makes no
//     frame (a builtin bound to an object of the program's).
//     THE ROUTER is known by its code object and its globals, never by a
//     name: its code is the one code object named `eager_router` among the
//     constants of the code of the function that the loaded module
//     torch._native.registry has under `_register_overrides_from_graph` (a
//     Python function by exact type whose globals are that module's
//     namespace), and its globals are that namespace. Both are found once
//     per process, by walks in C that run nothing (interp.rs loaded_item),
//     and held for good, so that an address names them. Where the registry
//     is not loaded when the first frame asks, or has no such function, no
//     frame is the router's for the life of the process.
//     WHAT IT HOLDS is read off the frame and its function: the list
//     `cond_impl` that its `_dispatch` closes over (the registry's own
//     `_dispatch`, by its code object), one entry per override: the
//     predicate, the hook that initializes a runtime or None, and the name
//     of the operator `_native::<id>` that carries the implementation,
//     which the registry's `_graphs` holds beside that id in exactly one
//     node; and the frame's own argument `_fallback`, the kernel that was
//     there before. Predicate, hook and implementation must each be
//     PYTORCH'S OWN CALLABLE (`own`): a Python function by exact type, or
//     an object whose own dict has one under `__wrapped__`, (1) whose
//     globals are, by identity, the namespace of the module that the
//     interpreter's table of loaded modules has under the name those
//     globals give themselves, (2) that name `torch` or one that begins
//     with `torch.`, and (3) that namespace holds the object itself under
//     the function's name. The fallback must be, by exact type, a kernel
//     that torch.library.get_kernel hands out, and one the dispatcher runs
//     as compiled code (csrc/op_hook.h kernel_compiled): a kernel that a
//     program registered in Python with torch.library is none.
// (B) AT EVERY FRAME ENTERED WHILE SUCH A ROUTER'S FRAME RUNS
//     (`frame_own`): the frame's function is PyTorch's own: a Python
//     function by exact type for which (1) and (2) hold and that (3')
//     stands where the qualified name of its code says it was defined,
//     starting at its globals (csrc/exec_ops.c tr_function_placed: a
//     function under a name; a function in the dict of a class under a
//     name, also inside a property, a classmethod, a staticmethod or under
//     `__wrapped__`; a code constant of such a function's code, for a
//     function that one defines). The name only guides the walk: what is
//     compared is the function object, or for a nested function its code
//     object. A frame of the router itself is asked (A) again.
//     THE FIRST FRAME THAT IS NOT PYTORCH'S OWN ENDS IT (`ended`), until
//     the router's frame returns: whatever was called to get there (a
//     method the program put into a tensor's own dict, a builtin it
//     replaced, a function it registered somewhere PyTorch's code calls,
//     the finalizer of an object that died there, a signal's handler), the
//     frame is one of the program's, and the operator did more than
//     compute. From there the hook judges every frame as if this module
//     did not exist.
//
// What this module is given
//   - by the eval-frame hook (mod.rs enter, who_runs): the frames it asks
//     about, with an executor active on the thread. `begins` is asked of a
//     frame entered inside an instruction in flight of a traced body whose
//     window is open, which that instruction does not name (foreign.rs
//     `in_flight`, `called`), and, while no body is traced, of every frame
//     the executor would run; `frame_own` of every frame entered while
//     `in_flight()`.
// What it guarantees
//   - a frame that passes runs on CPython and is told to no recorder: not
//     to the trace's reads and writes, not to the executor's record of
//     what an instruction does, and it flags no record of the operator log
//     (oplog::Kernel). A call of C code is told to none either. The
//     executor stays active on the thread meanwhile, so the hook is asked
//     about every frame entered under it;
//   - INSIDE A TRACE the first frame that does not pass abandons the
//     window before it runs, with the reason every frame gets that the
//     instruction in flight does not name (foreign::uncalled, which names
//     that frame). So a region holds an operator of this kind only where
//     the traced call ran nothing but PyTorch's own Python under it, and
//     the region then calls the operator itself, through the dispatcher,
//     which asks the router again on every run: an override that was
//     deregistered, or that does not take a later call, is not run then,
//     as in the program's own run;
//   - OUTSIDE A TRACE the first frame that does not pass is the
//     executor's, as every frame under an instruction is: it runs on its
//     plan, its blocks are places, and what it does is recorded for the
//     instruction that called the operator;
//   - THE DEFAULT is refusal: every `false` below (a null, another type, a
//     missing name, two nodes of one id, a name that is not torch's, a
//     function that does not stand where its name says) leaves the frame
//     to the judgment it has without this module.
// What it does not see, and may not assume
//   - that an override computes what the kernel it stands for computes.
//     That is the registry's contract; a pass that lowers a region's graph
//     to kernels of its own rests on it as it rests on PyTorch's kernels;
//   - C code that PyTorch's own frames call on an object of the program's
//     (a builtin the program bound under a name PyTorch's code calls on a
//     tensor): no frame is entered. Under an instruction of the body such a
//     call is judged by the rule table; here nobody judges it;
//   - what a program builds INSIDE PyTorch's own namespaces or objects: a
//     function bound under a name in a module or a class of torch's, the
//     code of one of torch's functions replaced (`f.__code__ = ...`), a
//     function made of one of torch's code objects on torch's globals
//     (types.FunctionType), a module of its own put into the table of
//     loaded modules under a name of torch's, a node of its own under an
//     id the registry gave to one of PyTorch's. Each is taken for
//     PyTorch's;
//   - the calls behind the traced one: a region is made of what ran under
//     the operator when it was traced. An override or a kernel that a
//     program registers afterwards is run by the region's operator, unseen,
//     until an entry check of the region misses on what it wrote;
//   - a function that was found PyTorch's own is remembered as that for
//     the life of the thread (`KNOWN`), by the object, which is held.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

use pyo3::ffi::{self, PyObject};

use super::ffi::*;
use super::interp;
use super::oplog;
use crate::bindings::ffi::op_hook::kernel_compiled;

// Whether the registry was asked for its router; the router's code, the
// code of the registry's `_dispatch` and the registry's namespace (null:
// there is none).
static ASKED: AtomicBool = AtomicBool::new(false);
static CODE: AtomicPtr<PyObject> = AtomicPtr::new(std::ptr::null_mut());
static DISPATCH: AtomicPtr<PyObject> = AtomicPtr::new(std::ptr::null_mut());
static NAMESPACE: AtomicPtr<PyObject> = AtomicPtr::new(std::ptr::null_mut());

// What a router's frame on this thread's stack came to.
#[derive(Clone, Copy, PartialEq)]
enum Flight {
    // No router's frame runs as its operator's own.
    None,
    // One does, and every frame under it so far was PyTorch's own.
    Own,
    // One does, and a frame that was not PyTorch's own was entered under it.
    Ended,
}

thread_local! {
    static FLIGHT: Cell<Flight> = const { Cell::new(Flight::None) };
    // The functions found PyTorch's own: a function's address under 0, and,
    // for a function that another defines, its code's address under the
    // address of its globals. Each key is counted, so that no other object
    // takes its address.
    static KNOWN: RefCell<HashMap<usize, usize>> = RefCell::new(HashMap::new());
}

// Holds the GIL (the hook that enters frames calls it). Runs no code of the
// program: two walks of dicts and the fields of a function and of its code.
unsafe fn ask() {
    ASKED.store(true, Ordering::Relaxed);
    let module = c"torch._native.registry";
    let namespace = interp::loaded_namespace(module);
    let maker = interp::loaded_item(module, c"_register_overrides_from_graph");
    let code = tr_function_inner_code(maker, c"eager_router".as_ptr());
    let dispatch = tr_function_inner_code(maker, c"_dispatch".as_ptr());
    if code.is_null() || dispatch.is_null() || ffi::PyFunction_GetGlobals(maker) != namespace {
        return;
    }
    ffi::Py_INCREF(code);
    ffi::Py_INCREF(dispatch);
    ffi::Py_INCREF(namespace);
    NAMESPACE.store(namespace, Ordering::Relaxed);
    DISPATCH.store(dispatch, Ordering::Relaxed);
    CODE.store(code, Ordering::Relaxed);
}

// Whether `globals` are the namespace of a loaded module of torch's: (1)
// and (2) of the head. Runs nothing.
unsafe fn torchs(globals: *mut PyObject) -> bool {
    let name = interp::item(globals, c"__name__");
    if name.is_null() || ffi::PyUnicode_CheckExact(name) == 0 {
        return false;
    }
    let text = ffi::PyUnicode_AsUTF8(name);
    if text.is_null() {
        ffi::PyErr_Clear();
        return false;
    }
    let text = CStr::from_ptr(text);
    (text.to_bytes() == b"torch" || text.to_bytes().starts_with(b"torch.")) && interp::loaded_namespace(text) == globals
}

// Whether the callable `o` is PyTorch's own (rule A of the head).
unsafe fn own(o: *mut PyObject) -> bool {
    let f = tr_function_behind(o);
    !f.is_null() && torchs(ffi::PyFunction_GetGlobals(f)) && tr_function_home(f) == o
}

// The implementation that the registry's `_graphs` holds beside the id
// `name` (an exact str), or null: none, or more than one node of that id.
unsafe fn implementation(namespace: *mut PyObject, name: *mut PyObject) -> *mut PyObject {
    let graphs = interp::item(namespace, c"_graphs");
    let class = interp::item(namespace, c"_OverrideNode");
    let mut found: *mut PyObject = std::ptr::null_mut();
    let (mut pos, mut k, mut nodes) = (0, std::ptr::null_mut(), std::ptr::null_mut());
    while !graphs.is_null() && ffi::PyDict_CheckExact(graphs) != 0 && ffi::PyDict_Next(graphs, &mut pos, &mut k, &mut nodes) != 0 {
        if ffi::PyList_CheckExact(nodes) == 0 {
            return std::ptr::null_mut();
        }
        for i in 0..ffi::PyList_GET_SIZE(nodes) {
            let node = ffi::PyList_GET_ITEM(nodes, i);
            if class.is_null() || ffi::Py_TYPE(node) as *mut PyObject != class {
                return std::ptr::null_mut();
            }
            let fields = tr_instance_dict(node);
            let id = interp::item(fields, c"node_id");
            if !id.is_null() && ffi::PyUnicode_CheckExact(id) != 0 && ffi::PyUnicode_Compare(id, name) == 0 {
                if !found.is_null() {
                    return std::ptr::null_mut();
                }
                found = interp::item(fields, c"impl_fn");
                if found.is_null() {
                    return std::ptr::null_mut();
                }
            }
        }
    }
    found
}

// Whether every callable that the router's frame `frame` holds to ask or
// run is PyTorch's own: rule A, read off the frame and its function.
unsafe fn holds_its_own(frame: *mut Frame, namespace: *mut PyObject) -> bool {
    let dispatch = tr_function_free(tr_frame_func(frame), c"_dispatch".as_ptr());
    if dispatch.is_null() || ffi::Py_TYPE(dispatch) != &raw mut ffi::PyFunction_Type || ffi::PyFunction_GetCode(dispatch) != DISPATCH.load(Ordering::Relaxed) {
        return false;
    }
    let overrides = tr_function_free(dispatch, c"cond_impl".as_ptr());
    if overrides.is_null() || ffi::PyList_CheckExact(overrides) == 0 {
        return false;
    }
    for i in 0..ffi::PyList_GET_SIZE(overrides) {
        let entry = ffi::PyList_GET_ITEM(overrides, i);
        if ffi::PyTuple_CheckExact(entry) == 0 || ffi::PyTuple_GET_SIZE(entry) != 3 {
            return false;
        }
        let (predicate, id, hook) = (ffi::PyTuple_GET_ITEM(entry, 0), ffi::PyTuple_GET_ITEM(entry, 1), ffi::PyTuple_GET_ITEM(entry, 2));
        if ffi::PyUnicode_CheckExact(id) == 0 || !own(predicate) || !(hook == ffi::Py_None() || own(hook)) || !own(implementation(namespace, id)) {
            return false;
        }
    }
    kernel_compiled(tr_frame_argument(frame, c"_fallback".as_ptr()) as usize)
}

// Whether `frame` runs the registry's router and the router holds nothing
// to ask or run but PyTorch's own: rule A of the head.
#[inline]
pub unsafe fn begins(frame: *mut Frame) -> bool {
    if !ASKED.load(Ordering::Relaxed) {
        ask();
    }
    let code = CODE.load(Ordering::Relaxed);
    let namespace = NAMESPACE.load(Ordering::Relaxed);
    !code.is_null() && tr_frame_code(frame) == code && tr_frame_globals(frame) == namespace && holds_its_own(frame, namespace)
}

// Whether `frame` is such a router that the dispatcher runs as the kernel of
// an operator of the open window's log.
#[inline]
pub unsafe fn of_logged_operator(frame: *mut Frame) -> bool {
    begins(frame) && oplog::under()
}

// Whether a frame entered now on this thread is asked `frame_own`: a
// router's frame runs as its operator's own, and nothing but PyTorch's own
// was entered under it so far.
#[inline]
pub fn in_flight() -> bool {
    FLIGHT.get() == Flight::Own
}

// Whether the function of `frame`, entered while `in_flight`, is PyTorch's
// own: rule B of the head. Runs nothing.
pub unsafe fn frame_own(frame: *mut Frame) -> bool {
    let code = tr_frame_code(frame);
    if code == CODE.load(Ordering::Relaxed) {
        return begins(frame);
    }
    let (func, globals) = (tr_frame_func(frame), tr_frame_globals(frame));
    if func.is_null() || ffi::Py_TYPE(func) != &raw mut ffi::PyFunction_Type || ffi::PyFunction_GetGlobals(func) != globals {
        return false;
    }
    if KNOWN.with_borrow(|k| k.contains_key(&(func as usize)) || k.get(&(code as usize)) == Some(&(globals as usize))) {
        return true;
    }
    if !torchs(globals) {
        return false;
    }
    // A function that another defines is made anew by every call of that
    // one: it is known by its code and its globals.
    let (key, under) = match tr_function_placed(func) {
        1 => (func, std::ptr::null_mut()),
        2 => (code, globals),
        _ => return false,
    };
    ffi::Py_INCREF(key);
    ffi::Py_XINCREF(under);
    KNOWN.with_borrow_mut(|k| k.insert(key as usize, under as usize));
    true
}

// A frame that is not PyTorch's own was entered while `in_flight`: no frame
// is asked `frame_own` again until the outermost router's frame returns.
pub fn ended() {
    FLIGHT.set(Flight::Ended);
}

// Lives while a router's frame that `begins` runs as its operator's own; a
// value of the scope that runs the frame. `logged`: the dispatcher runs it
// for an operator of the open window's log, and the frame entered last is
// that router's.
pub struct Kernel {
    before: Flight,
    _log: Option<oplog::Kernel>,
}

pub fn kernel(logged: bool) -> Kernel {
    Kernel { before: FLIGHT.replace(Flight::Own), _log: logged.then(oplog::kernel) }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        FLIGHT.set(self.before);
    }
}
