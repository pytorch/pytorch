//! What a builtin builds at a traced call that no torch op stands for.
//!
//! A region is the torch ops of one traced run, made again. A call of C
//! code can hand out a new tensor with more to it than the ops that ran:
//!   - a leaf that requires grad (`torch.zeros(2, requires_grad=True)`, any
//!     factory with the keyword, `torch.tensor(data, requires_grad=True)`):
//!     the binding sets the flag on its result after the operator. The
//!     region's graph makes the tensor without it;
//!   - a tensor filled from Python data that holds tensors
//!     (`torch.tensor([a, b])`, torch.as_tensor, torch.asarray,
//!     Tensor.new_tensor, Tensor.new and the tensor classes called with a
//!     list): C++ reads the value of each tensor in the data with every
//!     mode off, so the trace sees no read, and the result is a constant
//!     of the graph;
//!   - a tensor filled from Python NUMBERS (`torch.tensor([1, 2])`,
//!     `torch.tensor((ny, nx), dtype=torch.float)`): C++ makes an empty
//!     tensor, stores the numbers with no operator, and hands the tensor on
//!     through `to`, `lift_fresh` and `detach_`. The operator log of the
//!     run shows a tensor that no operator filled, which is no graph.
//!
//! THE ONE FORM OF THE LAST THAT A REGION MAKES AGAIN (a LICENSED call):
//! the callee is the object `torch.tensor` itself, called by a plain call
//! (no star) with ONE operand of data, positional or `data=`, and besides
//! it at most `dtype=` a torch.dtype and `device=` a torch.device (each of
//! exactly that class); the data is an exact list or tuple that holds
//! nothing but exact ints, exact bools, exact floats, and such lists and
//! tuples, DEPTH deep and NUMBERS numbers at most. Then the call runs no
//! code of the program and reads nothing but those numbers, and what it
//! made is a function of them, of the dtype and device it was handed, and
//! of the default dtype. `before` copies the numbers (tuples of the same
//! number objects: none of them has a finalizer or takes a weak reference)
//! and `refusal`, behind the call, keeps the copy with the records the
//! call left in the operator log (`fills`). The tracer makes an equal
//! tensor of its own from the copy and the graph CLONES it (build.py): a
//! new tensor on every run, as the call makes one.
//! The tensor is a constant of the graph, so THE NUMBERS ARE TO BE THE
//! TRACE'S ON EVERY CALL THE REGION TAKES, by value: an int or a bool is
//! an argument the entry compares, a value the recorded reads lead to, or
//! computed from those. So is a float, but for one that the table of the
//! body's floats (floats.rs) has an entry for: such an argument is checked
//! by its type alone while the body only computes with it. `before`
//! therefore TOUCHES every entry the data holds (floats::came), which
//! keeps the value check of every argument it was computed from. Nothing
//! goes by which object a float is. The default dtype is in the word.
//! EVERYTHING ELSE is as it was: `requires_grad=`, `pin_memory=`, `names=`,
//! a number of another class, data that is a tensor, an array or a number
//! itself, another callee: no licence, and the log is no graph where an
//! operator reads the tensor.
//!
//! Where the optimizer takes a call of `torch.tensor` as one that only
//! computes (mod.rs pure_instr: its `detach_` is of the tensor it made),
//! it does not know the operands. A frame under a traced body that makes
//! such a call in a form without a licence is refused before the call
//! runs, its instruction is kept (UNLICENSED, by code and code unit) and
//! the body's code is planned again: from then on that instruction is no
//! call that only computes (`licensed`), as before this rule was.
//! THE BOUND: the code that runs a trace is planned again for an
//! instruction once (value_reads::plan_again keeps the pairs); a trace it
//! runs that meets the same instruction again is refused and nothing
//! else, and its place is left as any refused place is.
//! UNLICENSED holds the newest REMEMBERED instructions (mod.rs). One that
//! went is a call that only computes again for the next plan of its code:
//! the next trace that comes to it is refused as the first was, and the
//! instruction is kept again.
//!
//! Interface. `refusal(callee, handed, result)` is asked by reads.rs of
//! each call the traced run makes that the executor does not run itself (a
//! builtin, a class, a functools.partial), once it returned (`handed`: the
//! positional arguments, then the keyword values; `spread` gives them for
//! a starred call; NULL: it raised): Some(why) refuses the trace. `init()`
//! is called where a trace starts. `before` is asked by covered.rs of each
//! instruction of a traced body or of a frame under it, before it runs:
//! Some(why) where a frame under the body is to make an unlicensed call.
//! `licensed` is asked by the optimizer. `_built_fills` hands the tracer
//! the licensed calls of the trace that just ended on this thread.
//! What it may not assume: that the calls observed at the instruction were
//! handed the same kinds of data or made the same kind of tensor (an
//! observed read of a tensor's value ends a region where it is, see
//! value_reads.rs: this is for the call that is the first to make one);
//! that a tensor with one reference was made by the call (one taken out of
//! a container has one too: that errs towards a refusal, and such a call
//! is a write).

use crate::exec::cells::{Borrows, ThreadCell};

use pyo3::ffi;
use pyo3::ffi::PyObject;
use pyo3::prelude::*;

use super::ffi::tr_bound_function;
use super::locks::{Mutex, Table};
use super::{oplog, Compiled};
use crate::bindings::ffi as tffi;
use crate::cfg::ir::{Instr, Op};

// How deep the data of a licensed call nests, and how many numbers it holds.
const DEPTH: u8 = 16;
const NUMBERS: usize = 1 << 15;
// The records a licensed call leaves in the operator log: empty, to,
// lift_fresh, detach_.
const RECORDS: usize = 4;

// torch.Tensor's C base class, then the callables that fill a new tensor
// from the numbers of Python data: by address (a method by its descriptor).
// FILLERS[1] is `torch.tensor`. Then the classes of a dtype and a device.
static FILLERS: Table<(Vec<usize>, usize, usize)> = Table::new(|py| {
    let torch = crate::exec::interp::module(py, "torch")?;
    let base = torch.getattr("_C")?.getattr("TensorBase")?;
    let methods = base.getattr("__dict__")?;
    let mut out = vec![base.as_ptr() as usize];
    for name in ["tensor", "as_tensor", "asarray"] {
        out.push(torch.getattr(name)?.as_ptr() as usize);
    }
    for name in ["new_tensor", "new"] {
        out.push(methods.get_item(name)?.as_ptr() as usize);
    }
    for class in torch.getattr("_tensor_classes")?.try_iter()? {
        out.push(class?.as_ptr() as usize);
    }
    Ok((out, torch.getattr("dtype")?.as_ptr() as usize, torch.getattr("device")?.as_ptr() as usize))
});

// The instructions, by (code, code unit), at which a frame under a traced
// body was about to call `torch.tensor` without a licence.
static UNLICENSED: Mutex<Vec<(usize, u32)>> = Mutex::new(Vec::new());

// A licensed call that is about to run: its data, how many records the
// thread's window held and how many frames were entered in front of it,
// and the copy of its numbers.
struct Told {
    data: usize,
    first: usize,
    frames: u64,
    numbers: Py<PyAny>,
}

thread_local! {
    static TOLD: ThreadCell<Option<Told>> = const { ThreadCell::new(None) };
    // The licensed calls of the trace on this thread: the records of each
    // (from, to) and its numbers.
    static FILLS: ThreadCell<Vec<(usize, usize, Py<PyAny>)>> = const { ThreadCell::new(Vec::new()) };
}

// Looks the callables up: where a function goes onto the executor.
pub fn ready(py: Python<'_>) -> PyResult<()> {
    FILLERS.ready(py)
}

// ... and where a trace starts, outside the executor (not a read of the
// body's): they are there by then.
pub(super) fn init() {
    FILLERS.get_or_make();
    drop(TOLD.out());
    drop(FILLS.out());
}

unsafe fn fills(callee: *mut PyObject) -> bool {
    let Some((known, _, _)) = FILLERS.made() else { return false };
    let Some(base) = known.first() else { return false };
    known[1..].contains(&(callee as usize))
        || known[1..].contains(&(tr_bound_function(callee) as usize))
        || (ffi::PyType_Check(callee) != 0 && ffi::PyType_IsSubtype(callee as *mut ffi::PyTypeObject, *base as *mut ffi::PyTypeObject) != 0)
}

// Whether `o`, or what a list or a tuple in it holds, is a tensor.
unsafe fn holds_tensor(o: *mut PyObject, depth: u8) -> bool {
    if o.is_null() || depth > 16 {
        return false;
    }
    let items = |n: isize, at: unsafe fn(*mut PyObject, isize) -> *mut PyObject| (0..n).any(|i| holds_tensor(at(o, i), depth + 1));
    if ffi::PyList_Check(o) != 0 {
        items(ffi::PyList_GET_SIZE(o), ffi::PyList_GET_ITEM)
    } else if ffi::PyTuple_Check(o) != 0 {
        items(ffi::PyTuple_GET_SIZE(o), ffi::PyTuple_GET_ITEM)
    } else {
        !tffi::tensor_by_type(o as usize).is_null()
    }
}

// The arguments of a starred call (borrowed): the items of `args` (a tuple
// or a list), then the values of `kwargs` (a dict or NULL).
pub(super) unsafe fn spread(args: *mut PyObject, kwargs: *mut PyObject) -> Vec<*mut PyObject> {
    let mut out = vec![];
    if ffi::PyTuple_Check(args) != 0 {
        out.extend((0..ffi::PyTuple_GET_SIZE(args)).map(|i| ffi::PyTuple_GET_ITEM(args, i)));
    } else if ffi::PyList_Check(args) != 0 {
        out.extend((0..ffi::PyList_GET_SIZE(args)).map(|i| ffi::PyList_GET_ITEM(args, i)));
    }
    if !kwargs.is_null() && ffi::PyDict_Check(kwargs) != 0 {
        let (mut pos, mut key, mut value) = (0, std::ptr::null_mut(), std::ptr::null_mut());
        while ffi::PyDict_Next(kwargs, &mut pos, &mut key, &mut value) != 0 {
            out.push(value);
        }
    }
    out
}

// Whether `callee` is the object `torch.tensor`.
fn tensor_ctor(callee: *mut PyObject) -> bool {
    FILLERS.made().is_some_and(|(known, _, _)| known.get(1) == Some(&(callee as usize)))
}

// The numbers of `o` as the data of a licensed call has them (see the
// head), copied: tuples of the same number objects (a new reference). NULL:
// `o` is no such data.
unsafe fn numbers(o: *mut PyObject, depth: u8, left: &mut usize) -> *mut PyObject {
    let list = ffi::PyList_CheckExact(o) != 0;
    if depth > DEPTH || !(list || ffi::PyTuple_CheckExact(o) != 0) {
        return std::ptr::null_mut();
    }
    let n = if list { ffi::PyList_GET_SIZE(o) } else { ffi::PyTuple_GET_SIZE(o) };
    let copy = ffi::PyTuple_New(n);
    if copy.is_null() {
        ffi::PyErr_Clear();
        return copy;
    }
    for i in 0..n {
        let item = if list { ffi::PyList_GET_ITEM(o, i) } else { ffi::PyTuple_GET_ITEM(o, i) };
        let number = ffi::PyLong_CheckExact(item) != 0 || ffi::PyBool_Check(item) != 0 || ffi::PyFloat_CheckExact(item) != 0;
        let member = if number && *left > 0 {
            *left -= 1;
            ffi::Py_INCREF(item);
            item
        } else if number {
            std::ptr::null_mut()
        } else {
            numbers(item, depth + 1, left)
        };
        if member.is_null() {
            // (The members not set yet are NULL, which a tuple lets go of.)
            ffi::Py_DECREF(copy);
            return member;
        }
        ffi::PyTuple_SET_ITEM(copy, i, member);
    }
    copy
}

// The data operand of a call of `torch.tensor` in the licensed form (see
// the head), with `given` its operands behind the callable and `kwnames`
// the tuple of its keywords' names or NULL. None: another form.
unsafe fn data_of(given: &[*mut PyObject], kwnames: *mut PyObject) -> Option<*mut PyObject> {
    let (_, dtype, device) = FILLERS.made()?;
    let named = if kwnames.is_null() { 0 } else { ffi::PyTuple_GET_SIZE(kwnames) as usize };
    let positional = given.len().checked_sub(named)?;
    let mut data = match positional {
        0 => None,
        1 => Some(given[0]),
        _ => return None,
    };
    for k in 0..named {
        let name = ffi::PyTuple_GET_ITEM(kwnames, k as isize);
        let value = given[positional + k];
        let is = |text: &std::ffi::CStr| ffi::PyUnicode_Check(name) != 0 && ffi::PyUnicode_CompareWithASCIIString(name, text.as_ptr()) == 0;
        if is(c"data") && data.is_none() {
            data = Some(value);
        } else if !(is(c"dtype") && ffi::Py_TYPE(value) as usize == *dtype) && !(is(c"device") && ffi::Py_TYPE(value) as usize == *device) {
            return None;
        }
    }
    data.filter(|o| !o.is_null())
}

// Before instruction `ins` of a traced body, or of a frame under it, runs:
// `c` the code it is of, `callee` what it calls if it is a call, `operands`
// and `kwnames` as rules::Site has them. A licensed call (see the head) is
// kept for `refusal`. `refuses`: the instruction is of a frame under the
// body and no call taken at another's word runs; then a call of
// `torch.tensor` without a licence is Some(why), and its instruction is no
// call that only computes from now on (`licensed`).
pub(super) unsafe fn before(c: Option<&Compiled>, refuses: bool, ins: &Instr, callee: Option<*mut PyObject>, operands: &[*mut PyObject], kwnames: *mut PyObject) -> Option<String> {
    drop(TOLD.out());
    let callee = callee.filter(|f| tensor_ctor(*f))?;
    // CPython's shape of a call of a function: NULL, the callable, then
    // what it is handed.
    let plain = matches!(ins.op, Op::Call { .. }) && operands.len() >= 2 && operands[0].is_null() && operands[1] == callee;
    let data = if plain { data_of(&operands[2..], kwnames) } else { None };
    let mut left = NUMBERS;
    let copy = data.map_or(std::ptr::null_mut(), |o| numbers(o, 0, &mut left));
    if let (Some(data), false) = (data, copy.is_null()) {
        // The tensor will hold the trace's numbers: a float among them
        // that the body's table has is known by value from here on.
        super::floats::came(data);
        let numbers = Py::from_owned_ptr(Python::assume_attached(), copy);
        TOLD.put(Some(Told { data: data as usize, first: oplog::count(), frames: super::reads::frames(), numbers }));
        return None;
    }
    if !refuses {
        return None;
    }
    let at = c.map_or(String::new(), |c| {
        let site = (c.code, ins.origin);
        UNLICENSED.locked(|sites| super::remember(sites, site));
        // (Once per body and instruction: see the head.)
        super::value_reads::plan_again(site);
        format!(" at line {} of {}", c.line(ins.origin), c.qualname)
    });
    Some(format!(
        "it calls torch.tensor{at} on what no region makes a tensor of again (that is: ints, bools and floats in lists and tuples, with at most dtype= and device=): the call is no part of a region from now on"
    ))
}

// Whether a call of `callee` at code unit `unit` of the code at `code` may
// be taken as `torch.tensor` on Python numbers by its callee alone: what
// it is handed is asked when a trace runs it (`before`).
pub(super) fn licensed(callee: *mut PyObject, code: usize, unit: u32) -> bool {
    tensor_ctor(callee) && !UNLICENSED.locked(|sites| sites.contains(&(code, unit)))
}

// How many instructions UNLICENSED holds.
pub(super) fn remembered() -> usize {
    UNLICENSED.locked(|sites| sites.len())
}

// `callee` was handed `handed` and just returned `result` (NULL: it raised)
// to the traced run.
pub(super) unsafe fn refusal(callee: *mut PyObject, handed: &[*mut PyObject], result: *mut PyObject) -> Option<String> {
    let told = TOLD.out();
    if result.is_null() {
        return None;
    }
    let t = tffi::tensor_by_type(result as usize).as_ref()?;
    // The executor's reference is the only one: the call made the tensor.
    let made = ffi::Py_REFCNT(result) == 1;
    if made && t.requires_grad() && t.is_leaf() {
        return Some("it makes a tensor that requires grad, which a region makes without".into());
    }
    // The licensed call that `before` was told of: it ran no frame and left
    // the records of one fill, behind those the window held.
    if let Some(told) = told
        && tensor_ctor(callee)
        && handed.contains(&(told.data as *mut PyObject))
        && made
        && !t.requires_grad()
        && super::reads::frames() == told.frames
        && oplog::count() == told.first + RECORDS
    {
        FILLS.write(|fills| fills.push((told.first, told.first + RECORDS, told.numbers)));
        return None;
    }
    // A tensor that is the data itself is copied by operators.
    let inside = |o: &*mut PyObject| (ffi::PyList_Check(*o) != 0 || ffi::PyTuple_Check(*o) != 0) && holds_tensor(*o, 0);
    (fills(callee) && handed.iter().any(inside)).then(|| "it makes a tensor from the values of the tensors in a list, which no operator reads".into())
}

/// The calls of `torch.tensor` on Python numbers that the trace which just
/// ended on this thread made in the licensed form (exec/built.rs), each
/// (from, to, numbers): its records in the operator log, and a copy of its
/// data as tuples of the numbers. Asked once: they are let go of.
#[pyfunction]
pub fn _built_fills() -> Vec<(usize, usize, Py<PyAny>)> {
    FILLS.out()
}
