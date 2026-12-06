// What the operator log cannot see: asked under TORCH_RUST_TRACE=log before
// an instruction of a traced body, or of a frame under it, runs (run.rs
// `guarded`, behind covered::step's Ok). Some(why): the window is abandoned
// (trace_switch::abandon) and the instruction runs.
//
// The window's log (oplog.rs) holds the operators the dispatcher ran. A
// tensor's values handed to Python, its memory handed out or written, or
// what a tensor is changed, by C code that runs no operator, is in no
// record: a graph built from the log would keep the traced call's value as
// a constant, or leave the write out.
//
// What it is given: the instruction's op, the callable it calls if it is a
// call, its operands (the receiver first), the names of its frame's code.
// What it answers, by identity and by exact names only (nothing of the
// program is called, hashed or compared): Some for what the ONE table below
// lists (UNLOGGED: each entry with how it is reached and why the log does
// not see it):
//   - a call of a listed C function (a method of torch.Tensor's C base, a
//     function of torch._C, the `apply` of torch.autograd.Function), whether
//     the callable is the method descriptor, a bound builtin or a
//     functools.partial of either;
//   - a load of a listed attribute of a tensor (`t.data`: a second tensor
//     on the same memory that no operator returned).
// THE TABLE IS HELD TO BEING WHOLE by a test that calls every C member of
// torch.Tensor and of its C base under an open window: one that hands out
// values or memory, or changes its tensor, with no record in the log and
// that is not listed here fails it (test_vm_gate.py
// TestVmLogTraceUnlogged; `_unlogged` hands it the table).
// What it does not see, and what stands behind it
//   - a value read THROUGH an operator (`t.item()`, `float(t)`, `bool(t)`,
//     `int(t)`, `seq[t]`, `x in t`, torch.equal): it is a record of the log,
//     and build.py refuses that log (reads-value);
//   - a store to an attribute C code of the tensor's class takes
//     (`t.requires_grad = True`, `t.grad = g`, `t.data = u`): writes.rs
//     cannot record it and abandons there;
//   - the same members reached with no instruction of their own
//     (`getattr(t, "data")`, a C callback): what comes of them is a tensor
//     no record returned (build.py: unknown-tensor) or a tensor that is not
//     as the log last saw it (changed-without-operator); a VALUE read that
//     way is seen by nothing;
//   - Python functions that do one of these (`Tensor.__array__`,
//     `Tensor.storage`, `Tensor.__dlpack__`, `Tensor.__reduce_ex__`,
//     `Tensor.share_memory_`): their frames run on the executor under the
//     trace, and the instruction of theirs that calls a listed function is
//     asked here. A frame left to CPython refuses the trace's reads
//     (mod.rs who_runs).

use pyo3::ffi;
use pyo3::ffi::PyObject;
use pyo3::prelude::*;

use super::ffi::{tr_bound_function, tr_partial_func};
use super::locks::Table;
use crate::bindings::ffi as tffi;
use crate::cfg::ir::Op;

// How an entry of the table is reached.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum How {
    // A method of torch.Tensor's C base, torch._C.TensorBase.
    Method,
    // A function of torch._C.
    Function,
    // An attribute of a tensor that C code answers.
    Load,
}

// What the operator log cannot see: how it is reached, its name there, and
// what it does with no operator.
pub const UNLOGGED: [(How, &str, &str); 25] = [
    (How::Method, "tolist", "hands the tensor's values to Python as a list"),
    (How::Method, "numpy", "hands out the tensor's memory as an array that is read and written with no operator"),
    (How::Method, "untyped_storage", "hands out the tensor's storage: its memory, to read and to write"),
    (How::Method, "data_ptr", "hands out the address of the tensor's memory"),
    (How::Method, "const_data_ptr", "hands out the address of the tensor's memory"),
    (How::Method, "as_subclass", "makes a second tensor on the same memory, of another class"),
    (How::Method, "_lazy_clone", "makes a second tensor on the same memory, copied when one of them is written"),
    (How::Method, "_fix_weakref", "changes which Python object holds the tensor"),
    (How::Method, "requires_grad_", "changes whether the tensor requires grad"),
    (How::Method, "retain_grad", "changes what a backward keeps for the tensor"),
    (How::Method, "record_stream", "ties the tensor's memory to a stream"),
    (How::Method, "apply_", "hands every value to a Python function and writes what it returns"),
    (How::Method, "map_", "hands every value to a Python function and writes what it returns"),
    (How::Method, "map2_", "hands every value to a Python function and writes what it returns"),
    (How::Function, "_to_dlpack", "hands the tensor's memory to another library"),
    (How::Function, "_to_dlpack_versioned", "hands the tensor's memory to another library"),
    (How::Function, "_from_dlpack", "makes a tensor on memory another library handed over"),
    (How::Function, "_data_address", "hands out the address of the tensor's memory"),
    (How::Function, "_storage_address", "hands out the address of the tensor's storage"),
    (How::Function, "_storage_id", "hands out the address of the tensor's storage"),
    (How::Function, "_pickle_save", "hands the tensor's values to Python as bytes"),
    (How::Function, "_set_storage_access_error_msg", "changes what a read of the tensor's storage does"),
    (How::Load, "data", "a second tensor on the same memory that no operator returned"),
    (How::Load, "_base", "the tensor this one is a view of: memory that no operator returned"),
    (How::Load, "_cdata", "the address of the tensor's C object"),
];

// The listed C functions that this torch has, by rules::torch::key, each
// with its name; and the `apply` of torch.autograd.Function's C base (its
// forward runs under another grad mode and its results are given a node of
// Python's with no operator).
fn calls(py: Python<'_>) -> PyResult<Vec<(usize, &'static str)>> {
    let key = |f: Bound<'_, PyAny>| unsafe { super::rules::torch::key(f.as_ptr()) };
    let c = super::interp::module(py, "torch._C")?;
    let base = c.getattr("TensorBase")?.getattr("__dict__")?;
    let mut found: Vec<(usize, &'static str)> = vec![];
    for (how, name, _) in UNLOGGED {
        let f = match how {
            How::Method => base.get_item(name),
            How::Function => c.getattr(name),
            How::Load => continue,
        };
        if let Ok(f) = f {
            found.push((key(f), name));
        }
    }
    found.push((key(c.getattr("_FunctionBase")?.getattr("__dict__")?.get_item("apply")?), "the apply of a torch.autograd.Function"));
    Ok(found)
}

// The listed C functions, by rules::torch::key, each with its name.
static CALLS: Table<Vec<(usize, &'static str)>> = Table::new(calls);

// Makes the table: where a function goes onto the executor.
pub fn ready(py: pyo3::Python<'_>) -> pyo3::PyResult<()> {
    CALLS.ready(py)
}

// See the head. `names`: the frame's code's names (run.rs).
pub unsafe fn asked(op: &Op, callee: Option<*mut PyObject>, operands: &[*mut PyObject], names: *const *mut PyObject) -> Option<String> {
    if let Some(f) = callee.filter(|f| !f.is_null()) {
        let partial = tr_partial_func(f);
        let called = tr_bound_function(if partial.is_null() { f } else { partial });
        let key = super::rules::torch::key(called);
        let found = CALLS.made().and_then(|calls| calls.iter().find(|(k, _)| *k == key));
        return found.map(|(_, name)| format!("it calls {name}, which the operator log of its run cannot see: no operator runs for it"));
    }
    let (Op::LoadAttr(n) | Op::LoadMethod(n)) = op else { return None };
    let receiver = operands.first().copied().filter(|o| !o.is_null())?;
    if tffi::tensor_by_type(receiver as usize).is_null() {
        return None;
    }
    let name = *names.add(*n as usize);
    if name.is_null() || ffi::PyUnicode_CheckExact(name) == 0 {
        return None;
    }
    let mut size: ffi::Py_ssize_t = 0;
    let text = ffi::PyUnicode_AsUTF8AndSize(name, &mut size);
    if text.is_null() {
        ffi::PyErr_Clear();
        return None;
    }
    let text = std::slice::from_raw_parts(text.cast::<u8>(), size as usize);
    UNLOGGED
        .iter()
        .filter(|(how, _, _)| *how == How::Load)
        .find(|(_, load, _)| load.as_bytes() == text)
        .map(|(_, load, _)| format!("it reads .{load} of a tensor, which the operator log of its run cannot see: no operator runs for it"))
}

/// The table of what the operator log cannot see, as (how, name, why): how
/// is "method" (of torch._C.TensorBase), "function" (of torch._C) or "load"
/// (an attribute of a tensor).
#[pyfunction]
pub fn _unlogged() -> Vec<(&'static str, &'static str, &'static str)> {
    let how = |h: How| match h {
        How::Method => "method",
        How::Function => "function",
        How::Load => "load",
    };
    UNLOGGED.iter().map(|(h, name, why)| (how(*h), *name, *why)).collect()
}
