// Declarations for csrc/frame_shim.c, csrc/exec_ops.c and the CPython APIs
// pyo3::ffi doesn't cover.

use std::os::raw::{c_int, c_void};

use pyo3::ffi::{PyObject, PyThreadState};

#[repr(C)]
pub struct Frame {
    _private: [u8; 0],
}

pub type EvalFrameFn = unsafe extern "C" fn(*mut PyThreadState, *mut Frame, c_int) -> *mut PyObject;

unsafe extern "C" {
    // frame_shim.c
    pub fn tr_frame_code(f: *mut Frame) -> *mut PyObject;
    pub fn tr_frame_qualname(f: *mut Frame) -> *mut PyObject;
    pub fn tr_frame_localsplus(f: *mut Frame) -> *mut *mut PyObject;
    pub fn tr_frame_func(f: *mut Frame) -> *mut PyObject;
    pub fn tr_event_hook(func: *mut PyObject) -> c_int;
    pub fn tr_frame_owned_by_generator(f: *mut Frame) -> c_int;
    pub fn tr_frame_generator(f: *mut Frame) -> *mut PyObject;
    pub fn tr_frame_unstarted(f: *mut Frame) -> c_int;
    pub fn tr_frame_prev_instr_slot(f: *mut Frame) -> *mut *mut u16;
    pub fn tr_frame_code_units(f: *mut Frame) -> *mut u16;
    pub fn tr_frame_get_instr(f: *mut Frame) -> c_int;
    pub fn tr_frame_nlocalsplus(f: *mut Frame) -> c_int;
    pub fn tr_frame_enter(t: *mut PyThreadState, f: *mut Frame) -> c_int;
    pub fn tr_frame_exit(t: *mut PyThreadState, f: *mut Frame);
    pub fn tr_frame_clear_and_pop(t: *mut PyThreadState, f: *mut Frame);
    pub fn tr_traceback_here(f: *mut Frame) -> c_int;
    pub fn tr_current_frame(t: *mut PyThreadState) -> *mut Frame;
    pub fn tr_tracing_active(t: *mut PyThreadState, f: *mut Frame) -> c_int;
    pub fn tr_ends_push() -> *mut c_void;
    pub fn tr_ends_pop(record: *mut c_void);
    pub fn tr_frame_push(f: *mut Frame, obj: *mut PyObject);
    pub fn tr_frame_globals(f: *mut Frame) -> *mut PyObject;
    pub fn tr_frame_builtins(f: *mut Frame) -> *mut PyObject;
    pub fn tr_interp_builtins() -> *mut PyObject;
    pub fn tr_interp_generic() -> *mut PyObject;
    pub fn tr_frame_pop(f: *mut Frame) -> *mut PyObject;
    pub fn tr_frame_stack_depth(f: *mut Frame) -> c_int;
    pub fn tr_gen_suspend(t: *mut PyThreadState, f: *mut Frame, unit: c_int);
    pub fn tr_gen_exit(t: *mut PyThreadState, f: *mut Frame);
    pub fn tr_code_localsplusnames(code: *mut PyObject) -> *mut PyObject;
    pub fn tr_function_inner_code(func: *mut PyObject, name: *const std::os::raw::c_char) -> *mut PyObject;
    pub fn tr_function_free(func: *mut PyObject, name: *const std::os::raw::c_char) -> *mut PyObject;
    pub fn tr_function_behind(obj: *mut PyObject) -> *mut PyObject;
    pub fn tr_function_home(func: *mut PyObject) -> *mut PyObject;
    pub fn tr_frame_argument(f: *mut Frame, name: *const std::os::raw::c_char) -> *mut PyObject;
    pub fn tr_eval_breaker_flag(t: *mut PyThreadState) -> *mut c_int;

    // exec_ops.c
    pub fn tr_unbound_local(f: *mut Frame, slot: c_int);
    pub fn tr_unbound_deref(f: *mut Frame, slot: c_int);
    pub fn tr_load_global(f: *mut Frame, namei: c_int, cache: *mut GlobalCache) -> *mut PyObject;
    pub fn tr_load_method(name: *mut PyObject, owner: *mut PyObject, out: *mut *mut PyObject) -> c_int;
    pub fn tr_bound_function(callable: *mut PyObject) -> *mut PyObject;
    pub fn tr_method_wraps(d: *mut PyObject) -> *mut PyObject;
    pub fn tr_bound_self(callable: *mut PyObject) -> *mut PyObject;
    pub fn tr_partial_is(class: *mut PyObject);
    pub fn tr_partial_func(callable: *mut PyObject) -> *mut PyObject;
    pub fn tr_type_function(obj: *mut PyObject, getattr: c_int) -> *mut PyObject;
    pub fn tr_instr_names(operands: *const *mut PyObject, n: isize, func: *mut PyObject, generator: *mut PyObject) -> c_int;
    pub fn tr_function_placed(func: *mut PyObject, home: *mut *mut PyObject) -> c_int;
    pub static mut PyMethod_Type: pyo3::ffi::PyTypeObject;
    // What a class of an extension has as a method (pybind11): C code that
    // is handed the object, as a method descriptor is.
    pub static mut PyInstanceMethod_Type: pyo3::ffi::PyTypeObject;
    // The classes of cells, of a slot wrapper bound to an object, of
    // namespaces and of ordered dicts: type objects of the interpreter's.
    pub static mut PyCell_Type: pyo3::ffi::PyTypeObject;
    pub static mut _PyMethodWrapper_Type: pyo3::ffi::PyTypeObject;
    pub static mut _PyNamespace_Type: pyo3::ffi::PyTypeObject;
    pub static mut PyODict_Type: pyo3::ffi::PyTypeObject;
    // The engine's own lookups by name (exec/names.rs).
    pub fn tr_names_refused() -> u64;
    pub fn tr_names_asks(d: *mut PyObject) -> c_int;
    pub fn tr_names_asks_class(tp: *mut pyo3::ffi::PyTypeObject) -> c_int;
    pub fn tr_names_asks_object(obj: *mut PyObject) -> c_int;
    pub fn tr_names_get(d: *mut PyObject, name: *mut PyObject) -> *mut PyObject;
    pub fn tr_type_attr_is(obj: *mut PyObject, name: *mut PyObject, f: *mut PyObject) -> c_int;
    pub fn tr_getattr_falls_back(obj: *mut PyObject, name: *mut PyObject, f: *mut PyObject) -> c_int;
    pub fn tr_call(args: *const *mut PyObject, argc: c_int, kwnames: *mut PyObject) -> *mut PyObject;
    pub fn tr_binary_op(op: c_int, lhs: *mut PyObject, rhs: *mut PyObject) -> *mut PyObject;
    pub fn tr_make_function(f: *mut Frame, flags: c_int, args: *const *mut PyObject) -> *mut PyObject;
    pub fn tr_load_from_dict_or_deref(f: *mut Frame, class_dict: *mut PyObject, slot: c_int) -> *mut PyObject;
    pub fn tr_do_raise(exc: *mut PyObject, cause: *mut PyObject) -> c_int;
    pub fn tr_send(receiver: *mut PyObject, v: *mut PyObject, out: *mut *mut PyObject) -> c_int;
    pub fn tr_generic(
        f: *mut Frame,
        opcode: c_int,
        oparg: c_int,
        args: *const *mut PyObject,
        out: *mut *mut PyObject,
    ) -> c_int;

    pub fn tr_generic_owned(opcode: c_int, oparg: c_int, args: *mut *mut PyObject, out: *mut *mut PyObject) -> c_int;

    pub fn tr_attr_home(obj: *mut PyObject, name: *mut PyObject, dict: *mut *mut PyObject, generic: c_int) -> c_int;
    pub fn tr_type_version(tp: *mut pyo3::ffi::PyTypeObject) -> u32;
    pub fn tr_type_version_is(tp: *mut pyo3::ffi::PyTypeObject, tag: u32) -> c_int;
    pub fn tr_type_immutable(tp: *mut pyo3::ffi::PyTypeObject) -> c_int;
    pub fn tr_type_lookup(tp: *mut pyo3::ffi::PyTypeObject, name: *mut PyObject) -> *mut PyObject;
    pub fn tr_type_heap(tp: *mut pyo3::ffi::PyTypeObject) -> c_int;
    pub fn tr_own_lookup(tp: *mut pyo3::ffi::PyTypeObject, name: *mut PyObject) -> *mut PyObject;
    pub fn tr_own_version(tp: *mut pyo3::ffi::PyTypeObject) -> *mut u64;
    pub fn tr_type_field(obj: *mut PyObject, name: *mut PyObject) -> *mut *mut PyObject;
    pub fn tr_dict_version(d: *mut PyObject) -> u64;
    // CPython's dict watchers (cpython/dictobject.h): first_seen.rs.
    pub fn PyDict_AddWatcher(callback: unsafe extern "C" fn(c_int, *mut PyObject, *mut PyObject, *mut PyObject) -> c_int) -> c_int;
    pub fn PyDict_Watch(watcher: c_int, dict: *mut PyObject) -> c_int;
    pub fn tr_instance_dict(obj: *mut PyObject) -> *mut PyObject;
    pub fn tr_instance_dict_if_any(obj: *mut PyObject) -> *mut PyObject;
    pub fn tr_dict_slots_plain() -> u64;
    pub fn tr_names_remembered() -> u64;
    pub fn tr_dict_getter(tp: *mut pyo3::ffi::PyTypeObject) -> *mut std::ffi::c_void;
    pub fn tr_dict_slot_plain(tp: *mut pyo3::ffi::PyTypeObject, name: *mut PyObject, plain: *mut std::ffi::c_void, tag: *mut std::ffi::c_uint) -> c_int;
    pub fn tr_dict_slot_now(obj: *mut PyObject, tp: *mut pyo3::ffi::PyTypeObject, tag: std::ffi::c_uint, dict: *mut *mut PyObject) -> c_int;
    pub fn tr_holders_tagged(rows: *const HolderRow, from: isize, n: isize, quiet: c_int) -> isize;
    pub fn tr_holders_told() -> u64;
    pub fn tr_holders_calm() -> c_int;
    pub fn tr_holders_own(callback: *const std::ffi::c_void);
    pub fn tr_holders_slots(out: *mut c_int) -> c_int;
    pub fn tr_holder_watch(d: *mut PyObject) -> c_int;
    pub fn tr_view_dict(o: *mut PyObject) -> *mut PyObject;
    pub fn tr_proxy_dict(o: *mut PyObject) -> *mut PyObject;
    pub fn tr_ordered(o: *mut PyObject) -> c_int;
    pub fn tr_ordered_keys(o: *mut PyObject) -> *mut PyObject;
    pub fn tr_builtin_self(callable: *mut PyObject) -> *mut PyObject;
    pub fn tr_descr_name(descr: *mut PyObject) -> *mut PyObject;
    pub fn tr_store_attr_kind(tp: *mut pyo3::ffi::PyTypeObject, name: *mut PyObject, generic: c_int, del: c_int) -> c_int;
    pub fn tr_python_setitem(tp: *mut pyo3::ffi::PyTypeObject, del: c_int) -> c_int;
    pub fn tr_slot_get(obj: *mut PyObject, name: *mut PyObject) -> *mut PyObject;
    pub fn tr_descr_answers(d: *mut PyObject, by: *mut *mut PyObject) -> c_int;
    pub fn tr_calls_builtin(callable: *mut PyObject) -> c_int;
    pub fn tr_cuda_graph_launch(exec: *mut c_void, stream: *mut c_void) -> c_int;
    pub fn tr_cuda_peek(stream: *mut c_void, dst: *mut c_void, src: *const c_void, n: usize) -> c_int;

    // CPython
    pub fn _PySet_NextEntry(set: *mut PyObject, pos: *mut pyo3::ffi::Py_ssize_t, key: *mut *mut PyObject, hash: *mut pyo3::ffi::Py_hash_t) -> c_int;
    pub fn _PyInterpreterState_GetEvalFrameFunc(interp: *mut pyo3::ffi::PyInterpreterState) -> EvalFrameFn;
    // The thread state of the thread if it holds the GIL, else NULL (locks.rs).
    pub fn _PyThreadState_UncheckedGet() -> *mut PyThreadState;
    pub fn _PyInterpreterState_SetEvalFrameFunc(interp: *mut pyo3::ffi::PyInterpreterState, f: EvalFrameFn);
    pub fn PyUnstable_Eval_RequestCodeExtraIndex(free: unsafe extern "C" fn(*mut c_void)) -> isize;
    pub fn PyUnstable_Code_GetExtra(code: *mut PyObject, index: isize, extra: *mut *mut c_void) -> c_int;
    pub fn PyUnstable_Code_SetExtra(code: *mut PyObject, index: isize, extra: *mut c_void) -> c_int;
    pub fn PyFunction_GetClosure(func: *mut PyObject) -> *mut PyObject;
    pub fn PyCell_New(obj: *mut PyObject) -> *mut PyObject;
    pub fn PyCell_Get(cell: *mut PyObject) -> *mut PyObject;
    pub fn PyCell_Set(cell: *mut PyObject, value: *mut PyObject) -> c_int;
    pub fn PyCode_Addr2Line(code: *mut PyObject, byte_offset: c_int) -> c_int;
}

// tr_global_cache in exec_ops.c.
#[repr(C)]
pub struct GlobalCache {
    globals: *mut PyObject,
    globals_version: u64,
    builtins: *mut PyObject,
    builtins_version: u64,
    value: *mut PyObject,
}

impl Default for GlobalCache {
    fn default() -> Self {
        GlobalCache {
            globals: std::ptr::null_mut(),
            globals_version: 0,
            builtins: std::ptr::null_mut(),
            builtins_version: 0,
            value: std::ptr::null_mut(),
        }
    }
}

// Per-Cfg executor state written while running, which only happens with the
// GIL held, so a shared Prepared may hand out mutable access.
pub struct GilCell<T>(std::cell::UnsafeCell<T>);

// csrc/exec_ops.c's tr_holder: one holder of a region's reads, as
// tr_holders_tagged walks them (see reads.rs `Reads::rows`).
#[repr(C)]
pub struct HolderRow {
    pub held: *mut PyObject,
    pub address: usize,
    pub tag: u64,
    pub how: u32,
    pub whole: u32,
}

unsafe impl<T> Sync for GilCell<T> {}
unsafe impl<T> Send for GilCell<T> {}

impl<T> GilCell<T> {
    pub const fn new(t: T) -> Self {
        GilCell(std::cell::UnsafeCell::new(t))
    }

    pub fn get(&self) -> *mut T {
        self.0.get()
    }
}
