//! The state around a call that is no argument of it: what a region is
//! traced under and entered under.
//!
//! Two parts. The WORD (region_word of csrc/tensor_ffi.h) is state a
//! region is for: autocast, the default dtype, the determinism and backend
//! flags, the float32 precision of every backend and operator, the flags
//! of autograd's thread state (grad mode, inference mode and the four
//! others), the current CUDA device. A region is
//! entered only under the word of its trace: every variant holds one, and
//! region.rs's `Variant::enter`, the one place a region runs from, compares
//! it.
//!
//! Everything else must be NEUTRAL, at the start of a trace, at its end
//! and at every entry. Neutral is a positive statement (region_not_neutral
//! of csrc/tensor_ffi.cpp): the thread's state, as torch itself records it
//! (at::ThreadLocalState, member by member), is what a thread starts with,
//! or what the word says it is. The dispatcher's local key sets are
//! compared whole against the default ones as the word moves them, so a
//! key nobody listed, one added next year too, is not neutral; so are a
//! dispatch mode, a torch function mode or disabled overrides, a functorch
//! transform, a fake tensor mode, the Python dispatcher, a profiler or any
//! other callback on operators, saved-tensor hooks, node-creation hooks;
//! and, kept elsewhere, a forward-AD level, JIT and fx tracing, anomaly
//! mode.
//! Under any of them the program's own calls are to be seen, wrapped or
//! recorded one by one, which a region's replay is not: no trace starts and
//! no region is entered, and the code runs as written.
//!
//! A REGION (region.rs) is traced and entered under one thing more, which
//! is no state of the thread: the two classes of plain tensors are as they
//! were when the engine first looked (exec/mod.rs plain_tensor_class). What
//! a tensor's class has under a name decides every operator, method and
//! getter a region's graph stands for, on the tensors it is given and on
//! those it makes, and no check of a region names a class's content.
//! `region_state()` is `state()` with that; a call list checks the classes
//! its own entries were resolved on, by version (calls/check.rs), and asks
//! `state()`.
//!
//! ONE SETTER of the word may sit in a region: a call of
//! `torch._C._set_grad_enabled(v)` that sets the grad mode to what the
//! thread has. It changes nothing, and a region with it is entered under
//! the word of its trace, which has that mode: the call is left out. The
//! decorator `@torch.no_grad()` on a function that is called with
//! gradients off makes two such calls. The optimizer takes a call of that
//! callee with one bool (`form`) for such a call; before a trace runs it,
//! `sets_another` says whether it is one: exactly one positional operand,
//! exactly `True` or `False`, the mode of the thread at that moment. Any
//! other call (a mode that differs, a keyword, an operand of another
//! class) is none: the trace is refused before the call runs, the
//! instruction is kept as a store is (dropped.rs `found`: by the code
//! whose place was traced) and that code is planned again, with the call
//! where a region ends as before this rule. A region whose graph runs
//! under another mode than the thread has at its entry is not built here.
//! The rule goes by what the call does (this callee, this operand, the
//! thread's mode at that moment) and by what the object it is made on is
//! (one the run made and drops: dropped.rs), not by a name: a context
//! manager that somebody else wrote and that does no more is held as
//! torch's own is, and one that does more is cut by what it does.
//!
//! Given: the thread's state, read under the GIL. No Python code runs.
//!
//! Guarantees: `state()` gives a word only if all of the above holds. It
//! makes no allowance for the engine's own tracer: no region is entered
//! and none is traced on a thread while a trace runs on it (region.rs's
//! `tracing()`), and the tracer asks before it starts and after it ended.
//!
//! May not assume: that state named in neither part cannot change a result
//! (the number of threads does, bit for bit: a kernel reads it when it
//! runs, under the region as under eager). What cannot be asked and is not
//! looked at: the Python objects torch keeps per thread under names
//! (at::impl::ThreadLocalPythonObjects), the current CUDA stream.

use pyo3::ffi;
use pyo3::ffi::PyObject;
use pyo3::prelude::*;

use super::types::Kind;
use super::{shown, Prepared};
use crate::bindings::ffi as tffi;
use crate::cfg::ir::{Instr, Op, ValueId};

// Whether call `v` of `prep`'s Cfg, of torch._C._set_grad_enabled, has the
// form the optimizer takes for a call that sets the mode to what it is (see
// the module): a plain call with one operand, which every observed call
// found a bool.
pub(super) fn form(prep: &Prepared, v: ValueId) -> bool {
    let types = unsafe { &*prep.types.get() };
    let bools = |x: &ValueId| types.get(x.idx()).and_then(|t| t.ty.as_ref()).and_then(|ty| ty.kinds()).is_some_and(|ks| !ks.is_empty() && ks.iter().all(|k| matches!(k, Kind::Bool(_))));
    matches!(prep.cfg[v].op, Op::Call { argc: 1, kw_names: None }) && matches!(shown::handed(prep, v), [x] if bools(x))
}

// Why the call `ins` of torch._C._set_grad_enabled (`callee`), about to
// run with `operands` and the keyword names `kwnames` (see rules::Site), is
// not one that sets the grad mode to what the thread has. None: it is.
pub(super) unsafe fn sets_another(ins: &Instr, callee: *mut PyObject, operands: &[*mut PyObject], kwnames: *mut PyObject) -> Option<&'static str> {
    let plain = matches!(ins.op, Op::Call { argc: 1, kw_names: None }) && kwnames.is_null() && operands.len() == 3 && operands[0].is_null() && operands[1] == callee;
    if !plain || !(operands[2] == ffi::Py_True() || operands[2] == ffi::Py_False()) {
        return Some("in another form than with one bool");
    }
    (tffi::grad_mode_enabled() != (operands[2] == ffi::Py_True())).then_some("with another mode than the thread has")
}

// The word of the thread now. None: some of it cannot be read, or has a
// value the word has no room for; under that no trace starts and no region
// is entered.
pub fn word() -> Option<tffi::Word> {
    let mut w = tffi::Word::default();
    tffi::region_word(&mut w).then_some(w)
}

// The state of the thread, asked once: its word if it is neutral, else
// what is not neutral.
pub fn state() -> Result<tffi::Word, &'static str> {
    let Some(word) = word() else { return Err("the state of the thread cannot be read") };
    Err(match tffi::region_not_neutral() {
        0 => return Ok(word),
        1 => "a dispatch mode is on",
        2 => "a torch function mode is on",
        3 => "a functorch transform is on",
        4 => "a forward-AD level is open",
        5 => "saved-tensor hooks are on or disabled",
        6 => "the JIT is tracing",
        7 => "torch.fx is tracing",
        8 => "anomaly mode is on",
        9 => "autocast is on for another device type",
        10 => "a profiler or another callback on operators is on",
        11 => "the dispatcher's keys of the thread are not the default ones",
        12 => "torch function overrides are disabled",
        13 => "a fake tensor mode is on",
        14 => "the Python dispatcher is on",
        15 => "node-creation hooks or a graph-execution group are on",
        16 => "a flag of functionalization or DTensor is not at its default",
        // 255, and whatever the C++ side comes to name: not neutral.
        _ => "the state of the thread cannot be asked",
    })
}

// What a region is traced and entered under (see the module): the state
// of the thread, asked once, where both classes of plain tensors are as
// they were at the first look; else which class is not.
pub fn region_state() -> Result<tffi::Word, &'static str> {
    super::plain_tensors_changed().map_or_else(state, Err)
}

// Why no region is traced or entered now, if anything says so.
pub fn not_neutral() -> Option<&'static str> {
    region_state().err()
}

/// The ambient word of the thread, as two ints (see the module), or None if
/// it cannot be read: equal words are one state to every region.
#[pyfunction]
pub fn _ambient_word() -> Option<(u64, u64)> {
    word().map(|w| (w.a, w.b))
}

/// What keeps a region from being traced or entered now, or None: what of
/// the thread's state is not neutral, or which class of plain tensors was
/// assigned to since the engine first looked (see the module).
#[pyfunction]
pub fn _not_neutral() -> Option<&'static str> {
    not_neutral()
}
