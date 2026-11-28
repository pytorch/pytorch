// TORCH_RUST_TRACE: how a region's graph is made. Read once per process.
//   fx    (the default; also for a value that is none of these) today's
//         trace: the block runs under make_fx.
//   both  today's trace, and beside it a window of the operator log
//         (oplog.rs) over the body's run: the tracer then builds a second
//         graph from the log and reports how it compares
//         (torch/_rust_inductor/shadow.py). A measurement: no region is
//         made of the second graph.
//   log   reserved for the trace that is an ordinary run under a window;
//         nothing reads it yet, and it is today's trace.
//
// `Shadow` is the one thing region.rs is given: a value that lives while the
// traced body runs. Under `both` it holds the window; when it is dropped
// (the body returned or failed) the window is closed and its log kept for
// the thread, until `_region_oplog` takes it or the next trace replaces it.
// The log holds nothing of the program (oplog.rs), so keeping it moves no
// death; the plain data `_region_oplog` makes of it does hold the tensors
// that are alive then, for as long as its caller keeps that data.

use std::cell::RefCell;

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
        Ok("log") => Mode::Log,
        _ => Mode::Fx,
    })
}

thread_local! {
    // The log of the last traced body of this thread, under `both`.
    static KEPT: RefCell<Option<Log>> = const { RefCell::new(None) };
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
