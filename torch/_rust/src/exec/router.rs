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
//     THE OPERANDS are the program's objects, and PyTorch's own code calls
//     their methods: a builtin that the program put into a tensor's own
//     dict, or bound in a subclass, under a name that is called there
//     enters no frame for rule B to judge. So each operand the frame was
//     handed (`plain`: a member of `args`, a value of `kwargs`, and what
//     exact lists, tuples and dicts among them hold) is a tensor of the
//     class torch.Tensor or nn.Parameter itself, as the engine first saw
//     the two (mod.rs plain_tensor_class), or an object of a class written
//     in C; and has NOTHING in a dict of its own. No list of names: what
//     PyTorch's code calls on an operand is not this module's to know.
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
//     object; a class on the way must be the class defined there, in a
//     module of torch's, not one a torch module only names. A frame of
//     the router itself is asked (A) again.
//     ONE FUNCTION OF TORCHGEN is the operator's too, by the closed list
//     (`LISTED`): torchgen.native_aot_decl.decl_id_for_op, by its module's
//     name and its code's qualified name, itself standing there. A
//     router's first frame for an operator in a process asks the
//     registry's coverage of embedded kernels
//     (torch/_native/aot_manifest.py), which names the operator's
//     declaration with it: it reads its argument, a str the coverage
//     holds, and returns `str.replace` of it, so that it enters no frame
//     and writes nothing. No other function of that module is of the list,
//     and no other module that is named `torchgen` or `torchgen.*`: a name
//     under PyTorch's other package says nothing of whose the code is (a
//     program's file found on torchgen's path has one). Only the first
//     frame: a program that calls the operator before the engine does
//     never shows it. THE DECLARATION'S OWN FUNCTION IS NOT of the list:
//     where the library of embedded kernels has no predicate in C++ for
//     the operator and serves the device, the coverage calls the
//     declaration's `covered_axes`, a function of a file that the registry
//     loads by its path under a name that is none of torch's and that is in
//     no table of loaded modules. Nothing tells it from a file a program
//     loads so: the operator is in no region there.
//     THE LAUNCH OF A KERNEL. PyTorch's own implementations launch their
//     kernels through Triton, whose launcher is Python. Its frames, and no
//     others, are the operator's too, by a closed list: a function of a
//     module `triton` or `triton.*`, by the same test (the globals of the
//     loaded module of that name; it stands where the qualified name of
//     its code says); of the standard library exactly its functions of
//     `LISTED` (what an import of a module that is loaded and
//     functools.wraps enter), each itself standing there; and Triton's
//     binder, a function it makes with exec for each kernel, which has no
//     module (`binder`): the object that the frame calling it, Triton's
//     own `JITFunction.run`, keeps last in an exact tuple of five among
//     the values of its `self.device_caches` (Triton 3.8). Everything else
//     ends the exemption: a kernel that Triton compiles or loads from its
//     cache (the frame of `JITFunction._do_compile` is not of the list, and
//     hundreds of frames of other modules follow it), a Triton that keeps
//     its binder elsewhere.
//     THE DOORS OF THE LAUNCH. Triton calls, on a launch, what a program
//     handed it through Triton's own interface, and a builtin among that
//     enters no frame. Where something was handed over, the launch is not
//     the operator's, WHATEVER it is: the door is asked, not the callable.
//     At every frame of `JITFunction.run` (`launch`):
//       - `self` is of Triton's class JITFunction itself (the class in
//         whose dict the walk found the function), not of a subclass, and
//         its own dict has an empty list by exact type under
//         `pre_run_hooks` (JITFunction.add_pre_run_hook);
//       - the object `runtime` of the module the frame's globals have
//         under `knobs` is of the class `runtime_knobs` of that module
//         itself, and its own dict holds nothing but bools, ints and strs
//         by exact type and None: a hook that was assigned there
//         (`add_stages_inspection_hook`, a builtin in the place of a chain
//         of launch or load hooks) is none of those;
//       - the driver that is active is the one Triton made itself: the own
//         dict of the object the frame's globals have under `driver` has
//         one object under `_active` and `_default` (driver.set_active
//         hands over a bag of callables);
//       - what a kernel that needs scratch memory would ask for it
//         (`_allocator` in the thread's context, and the profile
//         allocator's) is Triton's own null allocator, which raises, or a
//         Python function by exact type, whose frame is judged when it is
//         called (Inductor sets one of PyTorch's on every launch of its
//         own kernels, so "not the default" would close every launch
//         behind one).
//     At every frame of `HookChain.__call__` of triton.knobs (`chain`):
//     `self` is of that class itself and its own dict has an empty list by
//     exact type under `calls` (the chains of launch, load and unload
//     hooks; HookChain.add).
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
//     to the judgment it has without this module;
//   - NO KEY OF THE PROGRAM'S IS COMPARED, and none is passed over: every
//     lookup by a name here and in the walks in C (`named`, `loaded`;
//     tr_function_placed, tr_function_home, tr_function_behind) asks first
//     whether every key of the namespace is a str itself, as every lookup of
//     the engine's by a name does (names.rs). Where one is not, the lookup
//     is not made and is counted, and the answer is the refusal: what such
//     a namespace has under a name is for that key's class to say.
// What it does not see, and may not assume
//   - that an override computes what the kernel it stands for computes.
//     That is the registry's contract; a pass that lowers a region's graph
//     to kernels of its own rests on it as it rests on PyTorch's kernels;
//   - C code that PyTorch's own frames call on an object of the program's
//     that is no operand of the operator: no frame is entered. Under an
//     instruction of the body such a call is judged by the rule table;
//     here nobody judges it (the operands are asked: rule A);
//   - THE BOUNDARY: code that a program makes on the namespace of a torch
//     or Triton module (or of a listed function's module: those of the
//     standard library and torchgen.native_aot_decl), or by changing those
//     modules' objects, is taken for the library's. A function made with
//     types.FunctionType on such a namespace and put where a walk of rule B
//     ends (bound under its name there; under `__wrapped__` in the dict of
//     whatever object the namespace has under the last name of the code's
//     qualified name, a class or a module of the standard library that the
//     module only names too); the code of one of the library's functions
//     replaced (`f.__code__ = ...`); a module of the program's put into the
//     table of loaded modules under a name of the library's; a node of its
//     own under an id the registry gave to one of PyTorch's; a function put
//     in the binder's place in a kernel of PyTorch's; a hook bound in a
//     class of Triton's knobs. The walks are not extended against these.
//     Of a listed function's module only the listed name is the library's:
//     what a program binds there under another name, and every function of
//     another module named under `torchgen`, is the program's;
//   - the calls behind the traced one: a region is made of what ran under
//     the operator when it was traced. An override or a kernel that a
//     program registers afterwards, or a hook it gives Triton afterwards,
//     is run by the region's operator, unseen, until an entry check of the
//     region misses on what it wrote;
//   - what the interpreter calls for the whole process and that enters no
//     frame: a builtin as a signal's handler, as the callback of a weak
//     reference, as an entry of gc.callbacks or as a hook installed with
//     sys.addaudithook;
//   - a function or a callable that was found PyTorch's own (or of the
//     launch) is remembered as that for the life of the thread (`KNOWN`,
//     `CALLABLES`), by the object, which is held: its namespaces are not
//     asked again, whatever keys they get later. The binder, the operands
//     and the doors of the launch are asked every time.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

use pyo3::ffi::{self, PyObject};

use super::cells::{Borrows, ThreadCell};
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

// What a function that was found PyTorch's own, or of the launch, is
// remembered as.
#[derive(Clone, Copy, PartialEq)]
enum Known {
    // A function, under its own address.
    Function,
    // A function that another defines, under its code's address: the
    // address of its globals.
    Nested(usize),
    // Triton's `JITFunction.run` and the `HookChain.__call__` of its knobs,
    // under the function's address: a door of the launch, asked at every
    // frame (`launch`, `chain`).
    Run,
    Chain,
}

// The namespace of the module of Triton's allocators, held once it is
// found loaded (null: not yet).
static SCRATCH: AtomicPtr<PyObject> = AtomicPtr::new(std::ptr::null_mut());

thread_local! {
    static FLIGHT: Cell<Flight> = const { Cell::new(Flight::None) };
    // The functions found PyTorch's own or of the launch. Each key is
    // counted, so that no other object takes its address.
    static KNOWN: ThreadCell<HashMap<usize, Known>> = ThreadCell::new(HashMap::new());
    // The callables found PyTorch's own by rule A, by address, each counted.
    static CALLABLES: ThreadCell<HashSet<usize>> = ThreadCell::new(HashSet::new());
}

// What the dict `d` has under `name` (borrowed), and the namespace of the
// module loaded under `module`: the lookups by a name that this module
// makes in a namespace (a module's, an object's own dict, the table of
// loaded modules). Each asks first, as every lookup of the engine's by a
// name does (names.rs): null where a key of the dict asked is no str
// itself, which is counted, and the caller has its "no". Walks; runs
// nothing.
unsafe fn named(d: *mut PyObject, name: &CStr) -> *mut PyObject {
    if d.is_null() || tr_names_asks(d) == 0 {
        return std::ptr::null_mut();
    }
    interp::item(d, name)
}

unsafe fn loaded(module: &CStr) -> *mut PyObject {
    interp::loaded_namespace(module, true)
}

// Holds the GIL (the hook that enters frames calls it). Runs no code of the
// program: two walks of dicts and the fields of a function and of its code.
// Asked once: where a namespace is not asked then (`named`, `loaded`), no
// frame is the router's for the life of the process, as where the registry
// is not loaded.
unsafe fn ask() {
    ASKED.store(true, Ordering::Relaxed);
    let module = c"torch._native.registry";
    let namespace = loaded(module);
    let maker = named(namespace, c"_register_overrides_from_graph");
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

// The name `globals` give themselves, where they are, by identity, the
// namespace of the module that is loaded under it. Runs nothing.
unsafe fn loaded_as<'a>(globals: *mut PyObject) -> Option<&'a [u8]> {
    let name = named(globals, c"__name__");
    if name.is_null() || ffi::PyUnicode_CheckExact(name) == 0 {
        return None;
    }
    let text = ffi::PyUnicode_AsUTF8(name);
    if text.is_null() {
        ffi::PyErr_Clear();
        return None;
    }
    let text = CStr::from_ptr(text);
    (loaded(text) == globals).then(|| text.to_bytes())
}

// Whether the module name `name` is `package` or of it.
fn of(name: &[u8], package: &[u8]) -> bool {
    name == package || (name.len() > package.len() && name.starts_with(package) && name[package.len()] == b'.')
}

// Whether `globals` are the namespace of a loaded module of torch's: (1)
// and (2) of the head.
unsafe fn torchs(globals: *mut PyObject) -> bool {
    loaded_as(globals).is_some_and(|name| of(name, b"torch"))
}

// The functions of no module of torch's or Triton's that are the operator's
// under PyTorch's own router, by the module's name and the qualified name
// of the code: each must be the function that stands there. Of the
// standard library, what a warm launch of a Triton kernel enters under
// PyTorch's own implementation (the import of a module that is loaded;
// functools.wraps); of torchgen, the one function the registry's coverage
// names an operator's declaration with (rule B of the head: it reads its
// argument only). A module's name alone lists nothing.
const LISTED: [(&[u8], &[u8]); 5] = [
    (b"importlib._bootstrap", b"ModuleSpec.parent"),
    (b"importlib._bootstrap", b"_handle_fromlist"),
    (b"functools", b"wraps"),
    (b"functools", b"update_wrapper"),
    (b"torchgen.native_aot_decl", b"decl_id_for_op"),
];

// The qualified name of the code of `frame`, or nothing where it is not
// read.
unsafe fn qualified<'a>(frame: *mut Frame) -> &'a [u8] {
    let text = ffi::PyUnicode_AsUTF8(tr_frame_qualname(frame));
    if text.is_null() {
        ffi::PyErr_Clear();
        return b"";
    }
    CStr::from_ptr(text).to_bytes()
}

// The `self` of `frame`, a frame of Triton's `JITFunction.run`, where it is
// an object of Triton's class JITFunction itself: the class the frame's
// globals have under that name, in whose dict the function was found.
// Null: an object of another class, a subclass of the program's too.
unsafe fn kernel_of(frame: *mut Frame) -> *mut PyObject {
    let this = tr_frame_argument(frame, c"self".as_ptr());
    if this.is_null() || ffi::Py_TYPE(this) as *mut PyObject != named(tr_frame_globals(frame), c"JITFunction") {
        return std::ptr::null_mut();
    }
    this
}

// Whether `o` is a list by exact type that holds nothing.
unsafe fn empty(o: *mut PyObject) -> bool {
    !o.is_null() && ffi::PyList_CheckExact(o) != 0 && ffi::PyList_GET_SIZE(o) == 0
}

// Whether `o` is `null`, Triton's own allocator that raises, or a Python
// function by exact type: what enters a frame when it is called.
unsafe fn framed(o: *mut PyObject, null: *mut PyObject) -> bool {
    !o.is_null() && (o == null || ffi::Py_TYPE(o) == &raw mut ffi::PyFunction_Type)
}

// Whether the launch that `frame`, a frame of Triton's `JITFunction.run`,
// begins runs nothing that a program handed to Triton: THE DOORS OF THE
// LAUNCH of the head. Runs nothing.
unsafe fn launch(frame: *mut Frame) -> bool {
    let globals = tr_frame_globals(frame);
    let this = kernel_of(frame);
    if this.is_null() || !empty(named(tr_instance_dict(this), c"pre_run_hooks")) {
        return false;
    }
    let knobs = named(globals, c"knobs");
    if knobs.is_null() || ffi::Py_TYPE(knobs) != &raw mut ffi::PyModule_Type {
        return false;
    }
    let knobs = ffi::PyModule_GetDict(knobs);
    let runtime = named(knobs, c"runtime");
    if runtime.is_null() || ffi::Py_TYPE(runtime) as *mut PyObject != named(knobs, c"runtime_knobs") {
        return false;
    }
    let set = tr_instance_dict(runtime);
    let (mut pos, mut k, mut v) = (0, std::ptr::null_mut(), std::ptr::null_mut());
    while !set.is_null() && ffi::PyDict_Check(set) != 0 && ffi::PyDict_Next(set, &mut pos, &mut k, &mut v) != 0 {
        if !(v == ffi::Py_None() || ffi::PyBool_Check(v) != 0 || ffi::PyLong_CheckExact(v) != 0 || ffi::PyUnicode_CheckExact(v) != 0) {
            return false;
        }
    }
    let driver = named(globals, c"driver");
    if driver.is_null() {
        return false;
    }
    let drivers = tr_instance_dict(driver);
    let active = named(drivers, c"_active");
    if active.is_null() || active == ffi::Py_None() || active != named(drivers, c"_default") {
        return false;
    }
    let mut scratch = SCRATCH.load(Ordering::Relaxed);
    if scratch.is_null() {
        scratch = loaded(c"triton.runtime._allocation");
        if scratch.is_null() {
            return false;
        }
        ffi::Py_INCREF(scratch);
        SCRATCH.store(scratch, Ordering::Relaxed);
    }
    let null = named(scratch, c"_NULL_ALLOCATOR");
    let var = named(scratch, c"_allocator");
    if null.is_null() || var.is_null() || ffi::PyContextVar_CheckExact(var) == 0 {
        return false;
    }
    // What the variable holds in the thread's context, or its default.
    let mut asked: *mut PyObject = std::ptr::null_mut();
    if ffi::PyContextVar_Get(var, std::ptr::null_mut(), &mut asked) != 0 {
        ffi::PyErr_Clear();
        return false;
    }
    // (The context, or the variable, holds it too.)
    let own = framed(asked, null);
    ffi::Py_XDECREF(asked);
    let profile = named(scratch, c"_profile_allocator");
    own && !profile.is_null() && framed(named(tr_instance_dict(profile), c"_allocator"), null)
}

// Whether the chain of hooks whose `__call__` `frame` runs has nothing to
// call: an object of the class `HookChain` of the frame's globals itself,
// whose own dict has an empty list by exact type under `calls`.
unsafe fn chain(frame: *mut Frame) -> bool {
    let this = tr_frame_argument(frame, c"self".as_ptr());
    !this.is_null() && ffi::Py_TYPE(this) as *mut PyObject == named(tr_frame_globals(frame), c"HookChain") && empty(named(tr_instance_dict(this), c"calls"))
}

// Whether a frame of a function that is known as `kind` passes: a door of
// the launch is asked, every other function has passed.
unsafe fn door(kind: Known, frame: *mut Frame) -> bool {
    match kind {
        Known::Run => launch(frame),
        Known::Chain => chain(frame),
        Known::Function | Known::Nested(_) => true,
    }
}

// Whether `func`, a function whose globals are no module's, is the binder
// that Triton makes with exec for one of its kernels: the frame that calls
// it runs Triton's own `JITFunction.run` (a function this thread has found
// to be that one), the `self` of that frame is of Triton's class
// JITFunction itself, and its own dict has, under `device_caches`, a dict
// one of whose values is an exact tuple of five that holds `func` itself
// last (where Triton 3.8 keeps a kernel's binder per device). Asked at
// every frame.
unsafe fn binder(func: *mut PyObject) -> bool {
    // The frame being entered is not linked yet: the thread's current
    // frame is the one that calls it.
    let caller = tr_current_frame(ffi::PyThreadState_Get());
    if caller.is_null() {
        return false;
    }
    let by = tr_frame_func(caller);
    if by.is_null() || !KNOWN.read(|k| k.get(&(by as usize)) == Some(&Known::Run)).unwrap_or(false) || ffi::PyFunction_GetGlobals(by) != tr_frame_globals(caller) {
        return false;
    }
    let this = kernel_of(caller);
    if this.is_null() {
        return false;
    }
    let caches = named(tr_instance_dict(this), c"device_caches");
    let (mut pos, mut k, mut v) = (0, std::ptr::null_mut(), std::ptr::null_mut());
    while !caches.is_null() && ffi::PyDict_Check(caches) != 0 && ffi::PyDict_Next(caches, &mut pos, &mut k, &mut v) != 0 {
        if ffi::PyTuple_CheckExact(v) != 0 && ffi::PyTuple_GET_SIZE(v) == 5 && ffi::PyTuple_GET_ITEM(v, 4) == func {
            return true;
        }
    }
    false
}

// Whether the callable `o` is PyTorch's own (rule A of the head). One that
// was found so is remembered for the life of the thread, by its address,
// and counted: the router's list is read again at every frame, the walks
// for each of its callables are made once.
unsafe fn own(o: *mut PyObject) -> bool {
    // (A cell that refuses, here and below: not known to be, so no.)
    match CALLABLES.read(|known| known.contains(&(o as usize))) {
        Some(true) => return true,
        Some(false) => {}
        None => return false,
    }
    let f = tr_function_behind(o);
    if f.is_null() || !torchs(ffi::PyFunction_GetGlobals(f)) || tr_function_home(f) != o {
        return false;
    }
    match CALLABLES.write(|known| known.insert(o as usize)) {
        Some(newly) => {
            if newly {
                ffi::Py_INCREF(o);
            }
            true
        }
        None => false,
    }
}

// The implementation that the registry's `_graphs` holds beside the id
// `name` (an exact str), or null: none, or more than one node of that id.
unsafe fn implementation(namespace: *mut PyObject, name: *mut PyObject) -> *mut PyObject {
    let graphs = named(namespace, c"_graphs");
    let class = named(namespace, c"_OverrideNode");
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
            let id = named(fields, c"node_id");
            if !id.is_null() && ffi::PyUnicode_CheckExact(id) != 0 && ffi::PyUnicode_Compare(id, name) == 0 {
                if !found.is_null() {
                    return std::ptr::null_mut();
                }
                found = named(fields, c"impl_fn");
                if found.is_null() {
                    return std::ptr::null_mut();
                }
            }
        }
    }
    found
}

// Whether the operand `o` of an operator is one through which no code of
// the program's runs unseen (THE OPERANDS of the head): nothing in a dict
// of its own, and a tensor of the class torch.Tensor or nn.Parameter
// itself or an object of a class written in C; for an exact tuple, list or
// dict, each member or value, `depth` levels down at most.
unsafe fn plain(o: *mut PyObject, depth: u8) -> bool {
    if o.is_null() {
        return false;
    }
    if ffi::PyTuple_CheckExact(o) != 0 {
        return depth > 0 && (0..ffi::PyTuple_GET_SIZE(o)).all(|i| plain(ffi::PyTuple_GET_ITEM(o, i), depth - 1));
    }
    if ffi::PyList_CheckExact(o) != 0 {
        return depth > 0 && (0..ffi::PyList_GET_SIZE(o)).all(|i| plain(ffi::PyList_GET_ITEM(o, i), depth - 1));
    }
    if ffi::PyDict_CheckExact(o) != 0 {
        let (mut pos, mut k, mut v) = (0, std::ptr::null_mut(), std::ptr::null_mut());
        while ffi::PyDict_Next(o, &mut pos, &mut k, &mut v) != 0 {
            if depth == 0 || !plain(v, depth - 1) {
                return false;
            }
        }
        return true;
    }
    let class = ffi::Py_TYPE(o);
    let own = tr_instance_dict(o);
    (tr_type_heap(class) == 0 || super::plain_tensor_class(class).is_some()) && (own.is_null() || ffi::PyDict_Size(own) == 0)
}

// Whether every callable that the router's frame `frame` holds to ask or
// run is PyTorch's own, and every operand it was handed is plain: rule A,
// read off the frame and its function.
unsafe fn holds_its_own(frame: *mut Frame, namespace: *mut PyObject) -> bool {
    if !plain(tr_frame_argument(frame, c"args".as_ptr()), 3) || !plain(tr_frame_argument(frame, c"kwargs".as_ptr()), 3) {
        return false;
    }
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
    let Some(known) = KNOWN.read(|k| k.get(&(func as usize)).copied().or_else(|| k.get(&(code as usize)).copied().filter(|under| *under == Known::Nested(globals as usize)))) else {
        return false;
    };
    if let Some(kind) = known {
        return door(kind, frame);
    }
    let Some(name) = loaded_as(globals) else {
        return binder(func);
    };
    let qual = qualified(frame);
    let listed = LISTED.iter().any(|(module, q)| name == *module && qual == *q);
    if !(of(name, b"torch") || of(name, b"triton") || listed) {
        return false;
    }
    // A launch that compiles is not the warm launch of the list, whatever
    // the compile goes on to enter.
    if name == b"triton.runtime.jit" && qual == b"JITFunction._do_compile" {
        return false;
    }
    // A class on the way to the function is of the list as well: the module
    // it names as its own is one of torch's or of Triton's, or the listed
    // function's own (tr_function_placed has found that module to hold the
    // class itself).
    let mut home: *mut PyObject = std::ptr::null_mut();
    let placed = tr_function_placed(func, &mut home);
    if !home.is_null() {
        let at = ffi::PyUnicode_AsUTF8(home);
        if at.is_null() {
            ffi::PyErr_Clear();
            return false;
        }
        // (A class of the frozen importlib names the module as it was
        // called when the class was made.)
        let at = CStr::from_ptr(at).to_bytes();
        if !(of(at, b"torch") || of(at, b"triton") || (listed && (at == name || at == b"_frozen_importlib"))) {
            return false;
        }
    }
    // A function that another defines is made anew by every call of that
    // one: it is known by its code and its globals.
    let (key, kind) = match placed {
        1 if name == b"triton.runtime.jit" && qual == b"JITFunction.run" => (func, Known::Run),
        1 if name == b"triton.knobs" && qual == b"HookChain.__call__" => (func, Known::Chain),
        1 => (func, Known::Function),
        2 if !listed => (code, Known::Nested(globals as usize)),
        _ => return false,
    };
    if KNOWN.write(|k| k.insert(key as usize, kind)).is_none() {
        return false;
    }
    ffi::Py_INCREF(key);
    if kind == Known::Nested(globals as usize) {
        ffi::Py_INCREF(globals);
    }
    door(kind, frame)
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
