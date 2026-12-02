//! Every cell a thread of the crate keeps for itself that is borrowed: the
//! one place a borrow of the engine's own state is taken.
//!
//! WHAT IT IS FOR. The engine's records of a thread (what a trace read and
//! wrote, what it parked, its tables) are `RefCell`s of the thread. A
//! `RefCell` that is borrowed twice panics, and a panic under the frame
//! hook cannot unwind: it ends the process. Two borrows of one cell meet
//! when code of the program runs under the first: the engine asks an
//! object something while it holds its record (a dict for a name, where a
//! key of a class of the program's is compared by that class's `__eq__`;
//! a class for a name, the same in the class's namespace), or it lets go
//! of an object there (a `__del__`, the callback of a weak reference), and
//! the code that runs enters the engine again.
//!
//! THE RULES, and where each is kept.
//! 1. No borrow can panic. A cell is a `ThreadCell`, whose `RefCell` nobody else
//!    can name: the ways to it are `read`, `write`, `put` and `out` (`Borrows`),
//!    which try. One that finds the cell borrowed in a way that excludes it
//!    gets None (`put`: drops what it was to put; `out`: the default), and
//!    the place says what None is. test/test_vm_gate.py
//!    (TestVmOwnCells) holds that no `RefCell` is named anywhere else in
//!    the crate.
//! 2. Code of the program that is entered under a borrow runs as written:
//!    the frame hook asks `under` before anything else, and such a frame
//!    runs on CPython with every frame it enters. Nothing of it is in a
//!    record of the engine's, so
//! 3. the trace in flight on the thread gives up, by a reason that names
//!    it (`WHY`): abandoned where it stands (trace_switch.rs), and no
//!    region at its gate (foreign.rs asks `crossed`), wherever under the
//!    trace it happened. The same for a borrow that was refused (rule 1).
//! 4. What a cell held before a `put` is dropped behind the borrow.
//!
//! MAY ASSUME: a closure handed to `read` or `write` returns; what it
//! returns is dropped by the caller, under no borrow of that cell.
//! MAY NOT ASSUME: that a closure runs no code of the program. Whether one
//! does is a question of what the engine asks an object (the program then
//! runs code the eager run does not), never of the process's life.

use std::cell::{Cell, RefCell};
use std::thread::LocalKey;

use pyo3::prelude::*;

// As a refusal says it.
pub const WHY: &str = "code of the program ran under a record of the engine's own (a key or a name compared by a class of the program's, or a finalizer): what it did is in no record of the trace";

thread_local! {
    // How many borrows of this thread's cells live.
    static UNDER: Cell<u32> = const { Cell::new(0) };
    // Code of the program ran under one, or one was refused, since the
    // thread's last trace began.
    static CROSSED: Cell<bool> = const { Cell::new(false) };
    // A crossing is being told (the telling asks cells of its own).
    static TELLING: Cell<bool> = const { Cell::new(false) };
}

struct Under;

impl Under {
    fn raise() -> Under {
        UNDER.set(UNDER.get() + 1);
        Under
    }
}

impl Drop for Under {
    fn drop(&mut self) {
        UNDER.set(UNDER.get() - 1);
    }
}

// Whether a cell of this thread is borrowed: asked by the frame hook.
#[inline]
pub fn under() -> bool {
    UNDER.get() > 0
}

// A trace begins on this thread.
pub fn begin() {
    CROSSED.set(false);
}

// Why the trace that began last on this thread is no region, if code of the
// program ran under a cell since.
pub fn crossed() -> Option<String> {
    CROSSED.get().then(|| WHY.to_string())
}

// Code of the program runs under a borrow, or a borrow was refused.
pub fn cross() {
    CROSSED.set(true);
    if super::region::tracing() && !TELLING.replace(true) {
        super::trace_switch::abandon(WHY, false);
        TELLING.set(false);
    }
}

pub struct ThreadCell<T>(RefCell<T>);

impl<T> ThreadCell<T> {
    pub const fn new(value: T) -> ThreadCell<T> {
        ThreadCell(RefCell::new(value))
    }
}

pub trait Borrows<T> {
    // What `f` returns of the cell; None where a frame of this thread
    // further out is writing it (or the thread is ending).
    fn read<R>(&'static self, f: impl FnOnce(&T) -> R) -> Option<R>;
    // None where a frame of this thread further out reads or writes it.
    fn write<R>(&'static self, f: impl FnOnce(&mut T) -> R) -> Option<R>;
    fn put(&'static self, value: T);
    fn out(&'static self) -> T
    where
        T: Default;
}

fn told<R>(got: Result<Option<R>, std::thread::AccessError>) -> Option<R> {
    match got {
        Ok(Some(r)) => Some(r),
        Ok(None) => {
            cross();
            None
        }
        // The thread is ending and the cell is gone.
        Err(_) => None,
    }
}

impl<T: 'static> Borrows<T> for LocalKey<ThreadCell<T>> {
    fn read<R>(&'static self, f: impl FnOnce(&T) -> R) -> Option<R> {
        told(self.try_with(|own| {
            own.0.try_borrow().ok().map(|t| {
                let _under = Under::raise();
                f(&t)
            })
        }))
    }

    fn write<R>(&'static self, f: impl FnOnce(&mut T) -> R) -> Option<R> {
        told(self.try_with(|own| {
            own.0.try_borrow_mut().ok().map(|mut t| {
                let _under = Under::raise();
                f(&mut t)
            })
        }))
    }

    fn put(&'static self, value: T) {
        drop(self.write(|t| std::mem::replace(t, value)));
    }

    fn out(&'static self) -> T
    where
        T: Default,
    {
        self.write(std::mem::take).unwrap_or_default()
    }
}

thread_local! {
    static PROBE: ThreadCell<()> = const { ThreadCell::new(()) };
}

/// For the tests of the cells' rules (exec/cells.rs): calls ``probe`` under
/// a borrow of a cell of the engine's own, which is what code of the program
/// is to the engine when one of its own questions runs it. The one place
/// that does so on purpose. False: the cell was borrowed already (a probe
/// under a probe), and ``probe`` was not called.
#[pyfunction]
pub fn _cells(py: Python<'_>, probe: Py<PyAny>) -> PyResult<bool> {
    match PROBE.write(|_| probe.call0(py).map(drop)) {
        Some(called) => called.map(|_| true),
        None => Ok(false),
    }
}
