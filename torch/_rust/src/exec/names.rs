//! The engine never compares a key of the program's.
//!
//! WHAT IT IS FOR. A lookup by name in a dict compares every key there that
//! has the name's hash by that key's class: a key of a class of the
//! program's by its `__eq__`. A lookup the engine makes for itself (a
//! class's namespaces along its MRO, an object's `__dict__`, a module's
//! dict, a frame's globals and builtins) would run that code where the
//! eager run does not, or more often, and what it changed would be in the
//! program's values.
//!
//! THE RULE, and where it is kept. Every such lookup goes through the
//! functions at the head of csrc/exec_ops.c (`tr_names_asks`,
//! `tr_names_asks_class`, `tr_names_get`, `tr_type_lookup` and the questions
//! made of them): they look only where every key of every dict asked is a
//! str itself, which CPython keeps per dict as the kind of its keys object
//! (what its specializer asks before it caches a global), and count each
//! lookup they did not make. The caller gets its "cannot say" answer, and
//!   - a trace under which one was counted is no region, by `WHY`
//!     (`begin`, and `refused` at the trace's one gate, foreign.rs);
//!   - a region's entry under whose checks one was counted is a miss
//!     (region.rs `Variant::enter`);
//!   - the frame hook never asks under itself: a frame entered while the
//!     hook decides who runs another runs on CPython with all it enters
//!     (`Deciding`, mod.rs `enter`), whatever the first was asking.
//! No answer is cached: a key that is no str, put into a namespace later,
//! is found by the next question (and the dict has another version tag, so
//! every read of it that a region holds is asked again).
//!
//! MAY NOT ASSUME: that a dict whose keys are all str is asked. One that
//! held another key once keeps general keys, as does one that C code made
//! with general keys; both are refused.

use std::cell::Cell;

use pyo3::prelude::*;

use super::ffi::{tr_names_refused, tr_type_lookup};

// As a refusal says it: of a lookup the engine did not make, and of code
// that ran under a question of the frame hook's.
pub const WHY_HOOK: &str = "code ran while the frame hook decided who runs a frame: what it did is in no record of the trace";
pub const WHY: &str = "a namespace with a key that is no str: what a lookup of a name finds there is for that key's class to say, and the engine does not look";

thread_local! {
    // The count when the thread's last trace began.
    static BEGAN: Cell<u64> = const { Cell::new(0) };
    // How many `Deciding` live on this thread.
    static DECIDING: Cell<u32> = const { Cell::new(0) };
    // A frame was entered under one since the thread's last trace began.
    static ENTERED: Cell<bool> = const { Cell::new(false) };
}

// How often the engine did not look, for the process.
#[inline]
pub fn count() -> u64 {
    unsafe { tr_names_refused() }
}

// A trace begins on this thread.
pub fn begin() {
    BEGAN.set(count());
    ENTERED.set(false);
}

// Why the trace that began last on this thread is no region, if the engine
// did not look somewhere since (on any thread: the count is the process's).
pub fn refused() -> Option<String> {
    if ENTERED.get() {
        return Some(WHY_HOOK.to_string());
    }
    (count() != BEGAN.get()).then(|| WHY.to_string())
}

// Lives while the frame hook decides who runs a frame.
pub struct Deciding(());

impl Deciding {
    #[inline]
    pub fn start() -> Deciding {
        DECIDING.set(DECIDING.get() + 1);
        Deciding(())
    }
}

impl Drop for Deciding {
    #[inline]
    fn drop(&mut self) {
        DECIDING.set(DECIDING.get() - 1);
    }
}

// Whether the hook is deciding about a frame on this thread: asked by the
// hook for the frame that is entered now.
#[inline]
pub fn deciding() -> bool {
    DECIDING.get() > 0
}

// A frame is entered while the hook decides about another: the trace in
// flight gives up where it stands, and is no region at its gate.
pub fn entered() {
    ENTERED.set(true);
    if super::region::tracing() {
        super::trace_switch::abandon(WHY_HOOK, false);
    }
}

/// For the tests of the hook's rule (exec/names.rs): calls ``probe`` as the
/// frame hook would run code if one of its own questions did, while it
/// decides who runs a frame. The one place that does so on purpose: every
/// frame entered under the call runs on CPython, and the trace in flight
/// gives up.
#[pyfunction]
pub fn _names_deciding(py: Python<'_>, probe: Py<PyAny>) -> PyResult<()> {
    let _deciding = Deciding::start();
    probe.call0(py).map(drop)
}

/// For the tests of the engine's lookup in a class (csrc/exec_ops.c
/// type_lookup): what ``cls`` has under ``name`` where the lookup is made
/// with ``pending`` raised and not handled, as where a frame ends by an
/// exception; and whether ``pending`` was still the raised exception
/// behind it. (None: nothing, or a class the engine does not ask.)
#[pyfunction]
pub fn _names_lookup_under(py: Python<'_>, cls: Bound<'_, pyo3::types::PyType>, name: Bound<'_, pyo3::types::PyString>, pending: Bound<'_, pyo3::exceptions::PyBaseException>) -> (Option<Py<PyAny>>, bool) {
    unsafe {
        pyo3::ffi::PyErr_SetRaisedException(pending.clone().into_ptr());
        let found = tr_type_lookup(cls.as_ptr().cast(), name.as_ptr());
        let found = (!found.is_null()).then(|| Py::from_borrowed_ptr(py, found));
        let raised = pyo3::ffi::PyErr_GetRaisedException();
        let kept = raised == pending.as_ptr();
        pyo3::ffi::Py_XDECREF(raised);
        (found, kept)
    }
}
