// How a region's graph is made: the traced call is an ordinary run of the
// executor under a window of the operator log (oplog.rs), and the graph is
// built afterwards from the window's log (region.rs `trace_log`,
// torch/_rust_inductor/logtrace.py). A trace that cannot go on is ABANDONED
// (`abandon`): its log is dropped, the instruction in flight runs, the same
// frame goes on, and the place gets no region from this trace. Nothing is
// raised into the program, nothing is undone, nothing runs twice.
// TORCH_RUST_TRACE selects nothing: there is no other way.

use std::cell::Cell;
use crate::exec::cells::{Borrows, ThreadCell};

use pyo3::prelude::*;

use super::oplog;

thread_local! {
    // Why the trace of this thread was abandoned, and whether
    // its place is left open for another trace (covered::pending). Kept
    // until the next trace begins.
    static GONE: ThreadCell<Option<(String, bool)>> = const { ThreadCell::new(None) };
    static IS_GONE: Cell<bool> = const { Cell::new(false) };
    // A row of the rule table said that a call of the traced
    // run writes an operand or draws (rules/torch/writes.rs hand_over).
    static WROTE: Cell<bool> = const { Cell::new(false) };
    // The tracer's own code was left by an exception that is
    // no Exception (a KeyboardInterrupt a signal's handler raised there).
    static INTERRUPTED: Cell<bool> = const { Cell::new(false) };
}

// A trace begins on this thread.
pub fn begin() {
    GONE.put(None);
    IS_GONE.set(false);
    WROTE.set(false);
    INTERRUPTED.set(false);
}

// The tracer's code, before or behind the body, was left by an exception of
// the program's that is no error of the trace (a KeyboardInterrupt, a
// SystemExit: what a handler of the program raises wherever it runs). The
// exception is set when the trace is over, and whoever ran the trace raises
// it in the program, behind what the body did.
pub fn interrupt() {
    INTERRUPTED.set(true);
}

pub fn interrupted() -> bool {
    INTERRUPTED.get()
}

// A call of the run traced on this thread writes an operand or draws, by
// its row: a region of this run is not one whose code can run again in its
// place when its graph raises. A write no schema declares is in no record
// of the log.
pub fn wrote() {
    WROTE.set(true);
}

pub fn has_written() -> bool {
    WROTE.get()
}

// The trace running on this thread cannot go on, for `why` ("it
// ...", as a refusal says it). The window's records go at once (oplog.rs);
// the caller runs what it was about to run. The first reason is kept.
pub fn abandon(why: &str, later: bool) {
    oplog::abandon(why);
    if !IS_GONE.replace(true) {
        GONE.put(Some((why.to_string(), later)));
    }
}

// Whether the trace that runs (or the last that ran) on this thread was
// abandoned.
#[inline]
pub fn gone() -> bool {
    IS_GONE.get()
}

// Why, and whether its place is left open.
pub fn why() -> Option<(String, bool)> {
    // (Whether it was is IS_GONE's to say: the cell holds the words.)
    gone().then(|| GONE.read(|g| g.clone()).flatten().unwrap_or_else(|| (super::cells::WHY.to_string(), false)))
}

/// "log": the one way a region is traced (see the top of
/// exec/trace_switch.rs).
#[pyfunction]
pub fn _trace_mode() -> &'static str {
    "log"
}
