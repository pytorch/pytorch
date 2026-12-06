//! Every lock of the crate: the one place a thread may wait for another.
//!
//! WHAT IT IS FOR. The engine's state is kept whole by the GIL: a step of
//! the executor reads a pointer and uses it, and no other thread runs in
//! between. Two things break that. A thread that waits for a lock while it
//! holds the GIL, for a thread that holds the lock and waits for the GIL,
//! never ends (a table made on first use by a string of Python code under
//! a `OnceLock` did that to four threads that called one function). And a
//! thread that gives the GIL up to wait for a lock comes back to state that
//! other threads changed meanwhile: what it read before the wait may be
//! freed (a sweep that had read which plan is the current one, waited, and
//! then freed the plan that had become current).
//!
//! THE RULES, and where each is kept.
//! 1. No lock of the crate is held while Python code runs or the GIL is
//!    given up: a `Mutex` has no guard to hold. `locked` runs a closure on
//!    what the lock guards and that is all there is. The closure moves
//!    data: it looks at no object of the program (not at its class, not at
//!    its reference count), and what it takes out it returns, to be dropped
//!    behind the lock (letting go of an object runs its finalizer). What
//!    is decided from an object is decided before the lock or behind it,
//!    on a copy of what the lock guards (kinds.rs `unseen`) or on the
//!    table taken out and put back (run.rs `span_observe`); a second
//!    reference to an object is made before the lock, or the lock guards
//!    an `Arc` of it. What a plan's making asks of Python it asks before
//!    the lock (see `swap_plan`). So a thread that holds the GIL finds
//!    every lock free, and no step of the executor is cut by a lock.
//!    WHO KEEPS IT. The closure's type keeps captures out that cannot
//!    leave the interpreter: a `Python` token, a `Bound`, a reference to
//!    one, a raw pointer (`Send`: pyo3's own bound for code that runs
//!    without the interpreter). It does NOT keep out an address handed in
//!    as an integer and cast back, a `Py<T>` (which is `Send`), a token
//!    made inside (`Python::attach`, `Python::assume_attached`), or a
//!    callee that reaches Python by itself (an import behind a cache, a
//!    look-up of an attribute). Those are kept out by reading, and the
//!    reading is held by a test (TestVmLocks): the text of every closure
//!    handed to `locked` names no pointer cast, no token and nothing of
//!    the C API, and the names it calls are a record, closure by closure.
//! 2. What a closure decides, it decides from what the lock guards and from
//!    what its caller was called with: a value read from shared state
//!    outside it (an atomic, a cell, the current plan) is at most compared
//!    with what is found under the lock, never taken for it.
//! 3. No thread waits for a lock while it holds the GIL: `locked` tries,
//!    and a thread that finds the lock taken gives the GIL up before it
//!    waits. Under rule 1 that never happens to a thread with the GIL; if
//!    it does, a rule was broken somewhere, the wait cannot hang, and it is
//!    counted.
//! 4. A table whose making runs Python code is made by `super::ready`,
//!    where a function goes onto the executor and never from inside it: a
//!    frame entered in the middle of an instruction is no instruction's
//!    (foreign.rs). Its making may fail (an interrupt, the recursion limit):
//!    then nothing is published, the caller has the error and the next
//!    call makes the table again. Counted: such a table made on the
//!    executor.
//! `report` is what was counted: a Python frame entered by a thread under a
//! lock (rule 1; seen by the frame hook, which `super::_locks(watch)` keeps
//! installed off the executor too), a thread that found a lock taken (rule
//! 3), a table made on the executor (rule 4). test/test_vm_gate.py
//! (TestVmLocks) holds it empty over the thread programs, and holds the
//! list of the sites: a lock taken from `std::sync`, `pyo3::sync` or
//! another crate anywhere but here fails it, and so does a `locked`, a
//! `Once::plain` or a `Once::lazy` it does not know.
//!
//! MAY ASSUME: the GIL is held by whoever takes a `Once`'s value out of a
//! closure that runs Python code. MAY NOT ASSUME: that a `Mutex` is taken
//! with the GIL held (`locked` asks, and a thread without it waits as it
//! is), nor that a table's making runs once: two threads that arrive
//! together both make it, one copy is published and the other dropped.

use std::cell::Cell;
use std::marker::PhantomData;
use std::panic::Location;
use std::sync::TryLockError;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

use pyo3::{PyResult, ffi};

type Site = &'static Location<'static>;

thread_local! {
    // How many locks this thread is under, and where it took the last.
    static HELD: Cell<(u32, Option<Site>)> = const { Cell::new((0, None)) };
}

// Lives while this thread is under a lock (or makes a table that says its
// making runs no Python code); its end, an unwind too, puts back what was.
struct Held(Option<Site>);

impl Held {
    fn raise(at: Site) -> Held {
        let (n, before) = HELD.get();
        HELD.set((n + 1, Some(at)));
        Held(before)
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        HELD.set((HELD.get().0 - 1, self.0));
    }
}

// What was counted, by kind: how often, and the first sites.
struct Counted {
    times: AtomicU64,
    sites: [AtomicPtr<Location<'static>>; 8],
}

impl Counted {
    const fn new() -> Self {
        Counted { times: AtomicU64::new(0), sites: [const { AtomicPtr::new(std::ptr::null_mut()) }; 8] }
    }

    fn count(&self, at: Site) {
        self.times.fetch_add(1, Ordering::Relaxed);
        let new = at as *const Location<'static> as *mut Location<'static>;
        for slot in &self.sites {
            match slot.compare_exchange(std::ptr::null_mut(), new, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return,
                Err(there) if there == new => return,
                Err(_) => {}
            }
        }
    }

    fn told(&self) -> Vec<String> {
        let sites = self.sites.iter().map(|s| s.load(Ordering::Acquire)).filter(|s| !s.is_null());
        let mut out: Vec<String> = sites.map(|s| unsafe { &*s }.to_string()).collect();
        if !out.is_empty() {
            out.push(format!("{} times", self.times.load(Ordering::Relaxed)));
        }
        out
    }
}

// Rule 1: a Python frame was entered by a thread under a lock (the site:
// where the lock was taken). Rule 3: a thread found a lock taken (the site:
// where it asked). Rule 4: a table that says its making runs Python code
// was made on the executor.
static CROSSED: Counted = Counted::new();
static WAITED: Counted = Counted::new();
static LATE: Counted = Counted::new();

// The frame hook is entered: Python code runs on this thread from here.
#[inline]
pub fn entering_python() {
    if let (1.., Some(at)) = HELD.get() {
        CROSSED.count(at);
    }
}

// What was counted since the process began: empty lists where the rules
// held.
pub fn report() -> Vec<(&'static str, Vec<String>)> {
    vec![("held into python", CROSSED.told()), ("waited", WAITED.told()), ("made on the executor", LATE.told())]
}

pub struct Mutex<T>(std::sync::Mutex<T>);

impl<T> Mutex<T> {
    pub const fn new(t: T) -> Self {
        Mutex(std::sync::Mutex::new(t))
    }

    // Runs `f` on what the lock guards, under the lock, and gives back what
    // it returns: the only way to it (rules 1 to 3 at the head). A lock
    // that a thread panicked under is poisoned, as std's: every later
    // `locked` of it panics.
    #[track_caller]
    pub fn locked<R>(&self, f: impl FnOnce(&mut T) -> R + Send) -> R {
        self.under(Location::caller(), f)
    }

    fn under<R>(&self, at: Site, f: impl FnOnce(&mut T) -> R) -> R {
        let poisoned = "a thread panicked under this lock of the executor";
        let mut guard = match self.0.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(_)) => panic!("{poisoned}"),
            Err(TryLockError::WouldBlock) => {
                WAITED.count(at);
                let saved = unsafe { if super::ffi::_PyThreadState_UncheckedGet().is_null() { std::ptr::null_mut() } else { ffi::PyEval_SaveThread() } };
                let got = self.0.lock();
                if !saved.is_null() {
                    unsafe { ffi::PyEval_RestoreThread(saved) };
                }
                got.expect(poisoned)
            }
        };
        // (Dropped before the guard: the thread is under the lock no more
        // when the lock is free.)
        let _held = Held::raise(at);
        f(&mut guard)
    }
}

// Calls `f` under a lock of its own: the one place that breaks rule 1, for
// the tests of what `report` counts (`super::_locks(probe)`). No closure
// handed to `locked` may do what `f` may.
#[track_caller]
pub fn probe<R>(f: impl FnOnce() -> R) -> R {
    static PROBE: Mutex<()> = Mutex::new(());
    PROBE.under(Location::caller(), |_| f())
}

impl<T: Default> Default for Mutex<T> {
    fn default() -> Self {
        Mutex::new(T::default())
    }
}

// Whether a table's making may run Python code, and where it may be made.
#[derive(Clone, Copy, PartialEq)]
enum Making {
    // Runs Python code: made by `super::ready`, off the executor (rule 4).
    Ready,
    // Runs no Python code (fields of C structures, interned names, the
    // environment): made wherever it is first asked for. Held to it: a
    // frame entered meanwhile is counted as one entered under a lock.
    Plain,
    // Runs Python code, on first use, on the executor: what needs a module
    // the door does not import. The engine's own call into Python at that
    // moment, as any other of its calls. Two threads that arrive together
    // both run the making (a `Once` never waits), so a making of this kind
    // must give the same objects each time and keep no state: the three
    // there are look up a name of a module (the same object each time) or
    // run trace.py, which defines a class and two functions and holds
    // nothing.
    Lazy,
}

// A value made once and read from then on. Never waits: a thread that finds
// none makes one, and the first to publish wins.
pub struct Once<T> {
    made: AtomicPtr<T>,
    making: Making,
    at: Site,
    owns: PhantomData<T>,
}

unsafe impl<T: Send + Sync> Sync for Once<T> {}
unsafe impl<T: Send> Send for Once<T> {}

impl<T> Once<T> {
    #[track_caller]
    const fn ready() -> Self {
        Once { made: AtomicPtr::new(std::ptr::null_mut()), making: Making::Ready, at: Location::caller(), owns: PhantomData }
    }

    #[track_caller]
    pub const fn plain() -> Self {
        Once { made: AtomicPtr::new(std::ptr::null_mut()), making: Making::Plain, at: Location::caller(), owns: PhantomData }
    }

    #[track_caller]
    pub const fn lazy() -> Self {
        Once { made: AtomicPtr::new(std::ptr::null_mut()), making: Making::Lazy, at: Location::caller(), owns: PhantomData }
    }

    pub fn get(&self) -> Option<&T> {
        unsafe { self.made.load(Ordering::Acquire).as_ref() }
    }

    // For a table whose making runs no Python code and cannot fail
    // (`plain`). One whose making runs Python code can fail, and a failure
    // must not be what the process keeps: that is a `Table`, or a `lazy`
    // through `get_or_try_init`.
    pub fn get_or_init(&self, make: impl FnOnce() -> T) -> &T {
        if let Some(made) = self.get() {
            return made;
        }
        assert!(self.making == Making::Plain, "{}: a making that runs Python code can fail", self.at);
        match self.get_or_try_init(|| Ok::<T, std::convert::Infallible>(make())) {
            Ok(made) => made,
            Err(never) => match never {},
        }
    }

    // The value, made by `make` if there is none. `make` runs under no
    // lock; of two threads that make it together one's copy is dropped.
    pub fn get_or_try_init<E>(&self, make: impl FnOnce() -> Result<T, E>) -> Result<&T, E> {
        if let Some(made) = self.get() {
            return Ok(made);
        }
        let made = match self.making {
            Making::Ready => {
                if super::on_executor() {
                    LATE.count(self.at);
                }
                make()
            }
            Making::Plain => {
                let _held = Held::raise(self.at);
                make()
            }
            Making::Lazy => make(),
        }?;
        Ok(self.publish(made))
    }

    // Publishes `made` unless a value is there already (Err: `made` back).
    pub fn set(&self, made: T) -> Result<(), T> {
        let new = Box::into_raw(Box::new(made));
        match self.made.compare_exchange(std::ptr::null_mut(), new, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => Ok(()),
            Err(_) => Err(*unsafe { Box::from_raw(new) }),
        }
    }

    fn publish(&self, made: T) -> &T {
        // The copy that lost is dropped here, under no lock.
        let _ = self.set(made);
        unsafe { &*self.made.load(Ordering::Acquire) }
    }
}

impl<T> Drop for Once<T> {
    fn drop(&mut self) {
        let made = *self.made.get_mut();
        if !made.is_null() {
            drop(unsafe { Box::from_raw(made) });
        }
    }
}

// A table whose making runs Python code (rule 4), with its making: there is
// one, whoever asks. The making can fail (the program's interrupt arrives
// in it, the recursion limit is near, memory is short): it says so, and
// then nothing is published and no table of defaults is what the process
// keeps; the next asker makes it again.
pub struct Table<T> {
    once: Once<T>,
    make: fn(pyo3::Python<'_>) -> PyResult<T>,
}

impl<T> Table<T> {
    #[track_caller]
    pub const fn new(make: fn(pyo3::Python<'_>) -> PyResult<T>) -> Self {
        Table { once: Once::ready(), make }
    }

    // For `super::ready`: makes the table if there is none. Err: the making
    // failed, and the call that came to the door has the error.
    pub fn ready(&self, py: pyo3::Python<'_>) -> PyResult<()> {
        self.once.get_or_try_init(|| (self.make)(py)).map(|_| ())
    }

    // The table: `super::ready` made it for every thread on the executor.
    // Asked for by a thread that did not pass the door (a function of the
    // extension called from Python), it is made here, and a making that
    // fails there is a panic of that call. (Its name says that it may
    // make: who must make nothing asks `made`.)
    pub fn get_or_make(&self) -> &T {
        let made = self.once.get_or_try_init(|| (self.make)(unsafe { pyo3::Python::assume_attached() }));
        made.unwrap_or_else(|e| panic!("{}: a table of the executor could not be made: {e}", self.once.at))
    }

    // The table if it was made.
    pub fn made(&self) -> Option<&T> {
        self.once.get()
    }
}

// Calls `f` once in the process, whichever thread comes first (the others
// do not wait for it to return): for registering a C callback.
pub struct First(std::sync::atomic::AtomicBool);

impl First {
    pub const fn new() -> Self {
        First(std::sync::atomic::AtomicBool::new(false))
    }

    pub fn call_once(&self, f: impl FnOnce()) {
        if !self.0.swap(true, Ordering::AcqRel) {
            f();
        }
    }
}
