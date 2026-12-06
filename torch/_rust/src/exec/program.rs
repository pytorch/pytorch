//! The compiled program: whose schedule a code is observed, traced, planned
//! and switched cold by.
//!
//! WHAT IT IS FOR. A function put on the VM (`torch.vm(fn)`) is a program
//! with a schedule of its own: the call its regions' inputs are observed
//! from, the call they are traced on, the rounds its codes are planned
//! again in, the call after which the code it has no region in is left to
//! CPython. Kept for the process, each of these was flipped by whichever
//! program reached that call first, for every other: a function compiled
//! after another had run its cold-code call never got a region, and a
//! program's planning round dropped the regions of the one before.
//!
//! THE RULE. What says when a code is observed, traced, planned and
//! switched cold is asked of the program that entered it, and of nothing
//! else. A `Program` is that state. The door (`Token::enter`) makes it the
//! thread's program for one call; the frame hook asks for the `Compiled` of
//! (the thread's program, the code object) (see `further`), and from there
//! on the frame's `Compiled` carries its program: no reader of the schedule
//! asks the thread or a static. A plan is made as the program of its code
//! (optimize_now enters it), also where a round of the program runs in
//! front of its door: what the making looks up by code is that program's. A code two programs enter (a helper both
//! call, the one code object of a factory's closures under two wrappers)
//! has a `Compiled` for each: its own plans, counters, cold mark, clones
//! and regions. A region is an instr of a plan, a plan is of one
//! `Compiled`, a `Compiled` of one program, so no frame reaches a region
//! another program traced.
//!
//! THE UNNAMED PROGRAM is what enters the executor with no token
//! (`call_with_cfg_execution` called as it is: the executor's own tests).
//! The process-level `_set_cfg_regions`, `_set_cfg_region_observe`,
//! `_reoptimize_all` and `_cfg_bypass_cold` speak of it only.
//!
//! MAY ASSUME: the GIL is held wherever a program is looked up or made the
//! thread's. MAY NOT ASSUME: that a program's token is alive because a
//! `Compiled` names the program (the `Compiled`s of a dead program are
//! dropped when the next program enters their code).
//!
//! Nothing here takes a lock or looks at an object of the program.

use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use pyo3::ffi::PyObject;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::cold::{FULL, FULL_MAX, GAP, GAP_MAX, LOOKS};
use super::locks::Once;
use super::{Compiled, Lookup};

// The calls of a program that honour no mark of one kind: the last one, the
// call the next is due at, and the gap that led there.
struct Round {
    on: AtomicU64,
    at: AtomicU64,
    gap: AtomicU64,
}

impl Round {
    const fn new() -> Self {
        Round { on: AtomicU64::new(0), at: AtomicU64::new(0), gap: AtomicU64::new(0) }
    }

    // The next one is `gap` calls from call `now`.
    fn from(&self, now: u64, gap: u64) {
        self.gap.store(gap, Ordering::Relaxed);
        self.at.store(now + gap, Ordering::Relaxed);
    }

    // Call `now` begins: it is one if one is due, and the next is twice the
    // gap from it, `max` at most.
    fn begins(&self, now: u64, max: u64) {
        if now >= self.at.load(Ordering::Relaxed) {
            self.on.store(now, Ordering::Relaxed);
            self.from(now, (self.gap.load(Ordering::Relaxed) * 2).min(max));
        }
    }
}

pub struct Program {
    // Whether its pure blocks are traced into regions, and whether the
    // types of their args are recorded for the traces.
    enabled: AtomicBool,
    observe: AtomicBool,
    // How many runs of its last version a block is traced after.
    after: AtomicU32,
    // How many variants a key of a place may have, and how many keys a place.
    max_regions: AtomicUsize,
    max_keys: AtomicUsize,
    // Whether its cold code was bypassed (see _cfg_bypass_cold): code it
    // first enters from then on is cold too.
    bypassed: AtomicBool,
    // The call its codes were last warm from (0, or where `warm` took a
    // bypass back), how many calls its schedule then gave them up to the
    // bypass, and the call the bypass is due again at (0: none).
    since: AtomicU64,
    given: AtomicU64,
    again_at: AtomicU64,
    // How many times it was entered from outside: what "a call" is to its
    // places.
    calls: AtomicU64,
    // Behind a bypass (cold.rs): the calls that honour no deep mark, those
    // that honour no cold mark either, and how many of the codes it first
    // runs there are still looked at at once (for good: none comes back).
    audit: Round,
    full: Round,
    looks: AtomicU32,
    // Whether its token is alive: no door opens for a program without one.
    alive: AtomicBool,
}

impl Program {
    fn new() -> Self {
        Program {
            enabled: AtomicBool::new(false),
            observe: AtomicBool::new(false),
            after: AtomicU32::new(2),
            max_regions: AtomicUsize::new(4),
            max_keys: AtomicUsize::new(64),
            bypassed: AtomicBool::new(false),
            since: AtomicU64::new(0),
            given: AtomicU64::new(0),
            again_at: AtomicU64::new(0),
            calls: AtomicU64::new(0),
            audit: Round::new(),
            full: Round::new(),
            looks: AtomicU32::new(LOOKS),
            alive: AtomicBool::new(true),
        }
    }

    pub fn set_regions(&self, on: bool, after: u32, variants: usize, keys: usize) {
        self.enabled.store(on, Ordering::Relaxed);
        self.after.store(after.max(1), Ordering::Relaxed);
        self.max_regions.store(variants.max(1), Ordering::Relaxed);
        self.max_keys.store(keys.max(1), Ordering::Relaxed);
    }

    pub fn set_observe(&self, on: bool) {
        self.observe.store(on, Ordering::Relaxed);
    }

    #[inline]
    pub fn enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn observing(&self) -> bool {
        self.observe.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn after(&self) -> u32 {
        self.after.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn max_regions(&self) -> usize {
        self.max_regions.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn max_keys(&self) -> usize {
        self.max_keys.load(Ordering::Relaxed)
    }

    // Whether a block's version (the last, the one traces are made from)
    // should be traced on this run.
    pub fn due(&self, runs: &AtomicU32, off: &AtomicBool) -> bool {
        !off.load(Ordering::Relaxed) && runs.fetch_add(1, Ordering::Relaxed) + 1 == self.after()
    }

    #[inline]
    pub fn bypassed(&self) -> bool {
        self.bypassed.load(Ordering::Relaxed)
    }

    pub fn set_bypassed(&self) {
        self.bypassed.store(true, Ordering::Relaxed);
        self.given.store(self.calls.load(Ordering::Relaxed) - self.since.load(Ordering::Relaxed), Ordering::Relaxed);
        self.again_at.store(0, Ordering::Relaxed);
        // (The call that begins behind this is the first one bypassed. The
        // gap of the full audits is the program's, not the bypass's: one
        // taken back for what an audit found does not shorten it.)
        self.audit.from(self.call() + 1, GAP);
        self.full.from(self.call() + 1, self.full.gap.load(Ordering::Relaxed).max(FULL));
    }

    // Which call this is (see `calls`).
    #[inline]
    pub fn call(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }

    // Whether this call honours no deep mark (cold.rs).
    #[inline]
    pub fn auditing(&self) -> bool {
        self.audit.on.load(Ordering::Relaxed) == self.call() || self.full_auditing()
    }

    // Whether it honours no cold mark either.
    #[inline]
    pub fn full_auditing(&self) -> bool {
        self.full.on.load(Ordering::Relaxed) == self.call()
    }

    // The next audit is `gap` calls from this one.
    pub fn audit_from(&self, gap: u64) {
        self.audit.from(self.call(), gap);
    }

    // The call after this one is an audit.
    pub fn audit_next(&self) {
        self.audit.at.store(self.call() + 1, Ordering::Relaxed);
    }

    // This call is a full audit from here on.
    pub fn full_audit_now(&self) {
        self.full.on.store(self.call(), Ordering::Relaxed);
    }

    // A look at a code first run behind the bypass, if one is left.
    pub fn take_look(&self) -> bool {
        let left = self.looks.load(Ordering::Relaxed);
        if left != 0 {
            self.looks.store(left - 1, Ordering::Relaxed);
        }
        left != 0
    }

    // A plan of one of its codes was made again for what a trace found
    // (value_reads.rs). Which code is cold was judged on the plans of the
    // bypass, and a plan made again ends regions elsewhere: the operators
    // a region held may be those of code below it now, which was cold
    // because that region held them. So a bypass is taken back: code the
    // program enters is planned and traced as before the bypass, and the
    // bypass is due again as many calls from here as the schedule gave the
    // program's codes before it. Whether there was one to take back (the
    // caller then takes the cold marks off: mod.rs `warm`).
    pub fn warm(&self) -> bool {
        if !self.bypassed.swap(false, Ordering::Relaxed) && self.again_at.load(Ordering::Relaxed) == 0 {
            return false;
        }
        let now = self.calls.load(Ordering::Relaxed);
        self.since.store(now, Ordering::Relaxed);
        self.again_at.store(now + self.given.load(Ordering::Relaxed).max(1), Ordering::Relaxed);
        true
    }

    #[inline]
    pub fn alive(&self) -> bool {
        self.alive.load(Ordering::Relaxed)
    }
}

thread_local! {
    // The program of the innermost door open on this thread; null: the
    // unnamed program. The door holds the Arc it points into.
    static CURRENT: Cell<*const Program> = const { Cell::new(std::ptr::null()) };
}

// Made on first use and kept for the process. (Its making runs no Python
// code: of two threads that make it together one's copy is dropped.)
static UNNAMED: Once<Arc<Program>> = Once::plain();

pub fn unnamed() -> Arc<Program> {
    UNNAMED.get_or_init(|| Arc::new(Program::new())).clone()
}

// The thread's program.
pub fn current() -> Arc<Program> {
    let p = CURRENT.get();
    if p.is_null() {
        return unnamed();
    }
    unsafe {
        Arc::increment_strong_count(p);
        Arc::from_raw(p)
    }
}

// Whether `p` is the thread's program.
#[inline]
pub fn is_current(p: &Arc<Program>) -> bool {
    let now = CURRENT.get();
    let now = if now.is_null() { UNNAMED.get().map_or(std::ptr::null(), Arc::as_ptr) } else { now };
    std::ptr::eq(Arc::as_ptr(p), now)
}

// A call of the thread's program begins (call_with_cfg_execution).
pub fn next_call() {
    let program = current();
    let now = program.calls.fetch_add(1, Ordering::Relaxed) + 1;
    if program.bypassed() {
        program.audit.begins(now, GAP_MAX);
        program.full.begins(now, FULL_MAX);
    }
}

// The thread's program, if the bypass of its cold code that `warm` put off
// is due at the call that begins.
pub fn bypass_due() -> Option<Arc<Program>> {
    let program = current();
    let at = program.again_at.load(Ordering::Relaxed);
    (at != 0 && program.calls.load(Ordering::Relaxed) >= at).then_some(program)
}

// Which call of the thread's program this is. A place asks from a frame of
// its code, and a frame's Compiled is of the program whose door it was
// entered under (see `further`): the thread's.
pub fn now() -> u64 {
    current().calls.load(Ordering::Relaxed)
}

// `program` is the thread's until this is dropped: its door is open, or a
// plan of one of its codes is being made (see optimize_now).
pub(super) struct Entered {
    before: *const Program,
    _held: Arc<Program>,
}

impl Entered {
    pub(super) fn new(program: &Arc<Program>) -> Self {
        Entered { before: CURRENT.replace(Arc::as_ptr(program)), _held: program.clone() }
    }
}

impl Drop for Entered {
    fn drop(&mut self) {
        CURRENT.set(self.before);
    }
}

// The Compiled of `code` for the thread's program, which is not the one
// co_extra holds (`head`: the first program's that entered the code). The
// others are kept by the head and freed with it, so with the code object.
// One of a program whose token is gone is dropped here, when another
// program arrives: no door opens for it again, so no frame runs it.
pub(super) unsafe fn further<'a>(code: *mut PyObject, head: &'a Compiled) -> Lookup<'a> {
    let program = current();
    let found = |others: &Vec<Arc<Compiled>>| others.iter().find(|c| Arc::ptr_eq(&c.program, &program)).map(Arc::as_ptr);
    if let Some(c) = found(&*head.others.get()) {
        return Lookup::Compiled(&*c);
    }
    // Taken out first and dropped behind the borrow: a death may run code
    // of the program, which may come here again.
    let (dead, live): (Vec<_>, Vec<_>) = std::mem::take(&mut *head.others.get()).into_iter().partition(|c| !c.program.alive());
    *head.others.get() = live;
    if !dead.is_empty() {
        drop(dead);
        // The registry lets go of what died.
        drop(super::registered());
    }
    Python::attach(|py| {
        let code_obj = Bound::from_borrowed_ptr(py, code);
        match Compiled::new(&code_obj) {
            Ok(c) => {
                // (Making it ran nothing of the program; should it have
                // come here for the same code all the same, that one is kept.)
                if let Some(c) = found(&*head.others.get()) {
                    return Lookup::Compiled(&*c);
                }
                let c = Arc::new(c);
                super::register(&c);
                let p = Arc::as_ptr(&c);
                (*head.others.get()).push(c);
                Lookup::Compiled(&*p)
            }
            Err(e) if !super::left::of_the_code(py, &e) => {
                e.restore(py);
                Lookup::Error
            }
            Err(e) => {
                // No mark is kept for the code (its slot holds the head):
                // it is tried at every entry, and the row is one.
                super::left_row(&code_obj, true, e.to_string());
                Lookup::Left
            }
        }
    })
}

// What a report by code shows: the Compiled of the thread's program if the
// code has one, else the first program's that entered it.
pub(super) unsafe fn shown(head: &Compiled) -> &Compiled {
    let program = current();
    if Arc::ptr_eq(&head.program, &program) {
        return head;
    }
    (*head.others.get()).iter().find(|c| Arc::ptr_eq(&c.program, &program)).map_or(head, |c| &*Arc::as_ptr(c))
}

/// A program of `torch.vm`: the schedule of one function put on the VM.
/// `enter(fn, *args, **kwargs)` calls `fn` with every Python frame entered
/// on this thread during the call run by the executor, as this program's.
#[pyclass(name = "Program", module = "torch._rust", frozen)]
pub struct Token(Arc<Program>);

#[pymethods]
impl Token {
    #[new]
    fn new() -> Self {
        Token(Arc::new(Program::new()))
    }

    #[pyo3(signature = (func, /, *args, **kwargs))]
    fn enter<'py>(&self, func: &Bound<'py, PyAny>, args: &Bound<'py, PyTuple>, kwargs: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        let _entered = Entered::new(&self.0);
        super::call_with_cfg_execution(func, args, kwargs)
    }

    /// See `_set_cfg_regions`: of this program's codes.
    #[pyo3(signature = (on, after=2, variants=4, keys=64))]
    fn regions(&self, on: bool, after: u32, variants: usize, keys: usize) {
        self.0.set_regions(on, after, variants, keys);
    }

    /// See `_set_cfg_region_observe`: of this program's codes.
    fn observe(&self, on: bool) {
        self.0.set_observe(on);
    }

    /// See `_reoptimize_all`: the codes this program entered, and no other.
    fn reoptimize(&self, py: Python<'_>) -> PyResult<usize> {
        super::reoptimize(py, &self.0)
    }

    /// See `_cfg_bypass_cold`: the codes this program entered, and those it
    /// first enters from now on.
    fn bypass_cold(&self) -> usize {
        super::bypass_cold(&self.0)
    }
}

impl Drop for Token {
    fn drop(&mut self) {
        self.0.alive.store(false, Ordering::Relaxed);
    }
}
