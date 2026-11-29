// TORCH_RUST_TRACE: how a region's graph is made. Read once per process.
//   fx    the trace that runs the block under make_fx.
//   both  the trace of `fx`, and beside it a window of the operator log
//         (oplog.rs) over the body's run: the tracer then builds a second
//         graph from the log and reports how it compares
//         (torch/_rust_inductor/shadow.py). A measurement: no region is
//         made of the second graph.
//   log   (the default: the variable unset, or a value that is none of
//         these) the traced call is an ordinary run of the executor under a
//         window, and the graph is built afterwards from the window's log
//         (region.rs `trace_log`, torch/_rust_inductor/logtrace.py). A
//         trace that cannot go on is ABANDONED (`abandon`): its log is
//         dropped, the instruction in flight runs, the same frame goes on,
//         and the place gets no region from this trace. Nothing is raised
//         into the program, nothing is undone, nothing runs twice.
//
// `Shadow` is the one thing region.rs is given: a value that lives while the
// traced body runs. Under `both` it holds the window; when it is dropped
// (the body returned or failed) the window is closed and its log kept for
// the thread, until `_region_oplog` takes it or the next trace replaces it.
// The log holds nothing of the program (oplog.rs), so keeping it moves no
// death; the plain data `_region_oplog` makes of it does hold the tensors
// that are alive then, for as long as its caller keeps that data.

use std::cell::{Cell, RefCell};

use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::locks::Once;
use super::oplog::{self, Log, Window};
use super::oplog_door;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Fx,
    Both,
    Log,
}

static MODE: Once<Mode> = Once::plain();

pub fn mode() -> Mode {
    *MODE.get_or_init(|| match std::env::var("TORCH_RUST_TRACE").as_deref() {
        Ok("both") => Mode::Both,
        Ok("fx") => Mode::Fx,
        _ => Mode::Log,
    })
}

#[inline]
pub fn log() -> bool {
    mode() == Mode::Log
}

thread_local! {
    // The log of the last traced body of this thread, under `both`.
    static KEPT: RefCell<Option<Log>> = const { RefCell::new(None) };
    // Under `log`: why the trace of this thread was abandoned, and whether
    // its place is left open for another trace (covered::pending). Kept
    // until the next trace begins.
    static GONE: RefCell<Option<(String, bool)>> = const { RefCell::new(None) };
    static IS_GONE: Cell<bool> = const { Cell::new(false) };
    // Under `log`: a row of the rule table said that a call of the traced
    // run writes an operand or draws (rules/torch/writes.rs hand_over).
    static WROTE: Cell<bool> = const { Cell::new(false) };
    // Under `log`: the tracer's own code was left by an exception that is
    // no Exception (a KeyboardInterrupt a signal's handler raised there).
    static INTERRUPTED: Cell<bool> = const { Cell::new(false) };
}

// A trace begins on this thread under `log`.
pub fn begin() {
    GONE.set(None);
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
// place when its graph raises (what today's trace learns from its record
// of writes). A write no schema declares is in no record of the log.
pub fn wrote() {
    WROTE.set(true);
}

pub fn has_written() -> bool {
    WROTE.get()
}

// The trace running on this thread under `log` cannot go on, for `why` ("it
// ...", as a refusal says it). The window's records go at once (oplog.rs);
// the caller runs what it was about to run. The first reason is kept.
pub fn abandon(why: &str, later: bool) {
    oplog::abandon(why);
    if !IS_GONE.replace(true) {
        GONE.set(Some((why.to_string(), later)));
    }
}

// Whether the trace that runs (or the last that ran) on this thread under
// `log` was abandoned.
#[inline]
pub fn gone() -> bool {
    IS_GONE.get()
}

// Why, and whether its place is left open.
pub fn why() -> Option<(String, bool)> {
    GONE.with_borrow(|g| g.clone())
}

pub struct Shadow {
    window: Option<Window>,
}

impl Shadow {
    // In front of a traced body's run. A window that is refused (one is
    // open already on this thread) is no window: the trace goes on alone.
    pub fn begin() -> Shadow {
        Shadow { window: if mode() == Mode::Both { oplog::open().ok() } else { None } }
    }
}

impl Drop for Shadow {
    fn drop(&mut self) {
        if let Some(window) = self.window.take() {
            let log = window.close();
            // The log it replaces gives back its counts outside the borrow.
            let before = KEPT.with_borrow_mut(|kept| kept.replace(log));
            drop(before);
        }
    }
}

/// The operator log of the body this thread traced last under
/// TORCH_RUST_TRACE=both, as plain data (exec/oplog_door.rs), once; None
/// where there is none.
#[pyfunction]
pub fn _region_oplog(py: Python<'_>) -> PyResult<Option<Bound<'_, PyDict>>> {
    let log = KEPT.with_borrow_mut(|kept| kept.take());
    log.map(|log| oplog_door::plain(py, &log)).transpose()
}

/// "fx", "both" or "log": what TORCH_RUST_TRACE said when it was first asked.
#[pyfunction]
pub fn _trace_mode() -> &'static str {
    match mode() {
        Mode::Fx => "fx",
        Mode::Both => "both",
        Mode::Log => "log",
    }
}
