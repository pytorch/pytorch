// What the optimizer's verdict covered, asked again while a body is traced.
//
// The optimizer judges code by what it saw it do: a function by the blocks
// its observed calls entered, a call by the callee its visits called. A
// region's trace is one more run, and the first that may leave what was
// seen: take a branch no call took, call another function. What that code
// does besides torch ops (a store, a counter that C code advances) would be
// done once, by the trace, and never by the region.
//
// What it is given
//   - by the optimizer (mod.rs's pure_compiled): the instructions of a code
//     it judged to only compute, by their code units, and for a call the
//     callee its visits called (judged); and those of them it passed as
//     stores into an object the run made and dropped (dropped);
//   - by the executor (run.rs), before a place is traced: how many traces
//     of that place were refused here and left it open (place); and for
//     each instruction that a traced body or a frame under it is about to
//     run: its code and code unit, and for a call the callable and the
//     callee recorded there (step);
//   - by the frame hook (mod.rs's eval_frame): the frames of a code that is
//     observed again, as each starts (observes) and is over (observed).
// What it guarantees
//   - step() is Err, with the reason for torch.vm.regions, before a frame
//     under the body runs an instruction that no verdict covered, and
//     before a call of a callable that is neither one seen there (by the
//     frame's own records, or by a verdict on any copy of the code: the
//     frame a trace runs is often a call site's copy that no call ran), nor
//     judged where it runs (a Python function: by its instructions), nor
//     known to only compute (the engine's tables, a class whose objects
//     Python code makes);
//   - OBSERVED AGAIN. Code a trace is refused for is not lost for good. The
//     refusal marks the code (per code, whichever frame comes next: a call
//     site's clone or the code's own): its next frames, which the place's
//     run as written enters, run the plan that records (also code that is
//     left to CPython otherwise), each is judged when it is over, and what
//     a verdict covers then is covered for the next trace. This until a
//     frame has run the instruction the trace was refused for, FRAMES
//     frames at most. If that frame did more than compute, the code keeps
//     no place open any more;
//   - THE NEXT ARRIVAL IS OBSERVED. A trace that is
//     abandoned runs nothing again: its frame goes on, under the trace, and
//     no frame under it is observed. So the place is owed one arrival that
//     runs as written and is observed: named() says for which code (the
//     place's owner keeps it in an Owed, with the place), and while that
//     arrival runs (a Watch lives) no place under it is traced, that code's
//     frames are observed anew, all of them until the arrival is over (and
//     FRAMES frames behind it), and the arrival after it is traced again.
//     One Owed per
//     abandoned trace that leaves its place open: LATER - 1 per place at
//     most. A place whose trace was not abandoned so has no Owed, and asks
//     for nothing;
//   - THE BOUND. later() says whether the place is left open ("not yet" in
//     torch.vm.regions, with which trace of LATER it was): the first
//     LATER - 1 traces of a place that are refused here, unless the code
//     is known to do more than compute. The place's owner counts. A trace
//     that is refused for a code NO trace of the process was refused for
//     before (by the code's own Compiled: another instruction of a code
//     that was named is no new code) leaves the place open whatever the
//     count: a call chain through functions that C code enters is learned
//     one function a trace, and each is learned once. THE HARD CAP: no
//     place is traced more than CAP times here, whatever its traces name
//     (a place whose every trace comes to code nobody ran before);
//   - TORCH'S HAND-OVER TO A FUNCTION MODE is the trace's machinery, not
//     the program's: a block of torch's own library that no call entered,
//     whose only call is of `handle_torch_function`, and that writes
//     nothing outside its frame, runs because the trace's own mode is on
//     (`has_torch_function` is true for it alone). It is covered as it is
//     (mod.rs's hand_over): the mode calls the function again with itself
//     off, and those frames are asked about as any other;
//   - A TENSOR'S HASH, which C code runs for a key, is taken as the
//     optimizer takes it: by the rule of the instruction that needed it;
//   - A FRAME THAT ENDS IN A RAISE is judged by its blocks as one that
//     returns, where the exception it made is caught by the C code that
//     entered it; step() is Err at the first instruction asked about while
//     the program still has such an exception (raises.rs);
//   - OPERANDS OF A KIND NO VERDICT SAW. Before an instruction that takes
//     the items of an operand, or changes it in place (kinds.rs says which),
//     step() asks whether a verdict saw an operand of that class there, and
//     treats one it did not as code no call ran: the verdict is asked
//     again (of a frame under the body: on its code; of the body's own
//     instruction: as the optimizer judges it, on what was observed until
//     now), and unless it has seen the class by now and still passes the
//     instruction, the trace is refused before the instruction runs and
//     the code is observed again, within the same bound;
//   - step() is Ok(true) for a call the optimizer takes at another's word
//     without looking inside (a callable the pass list calls pure, a call a
//     cfg pass made movable, a torch function another tracer keeps whole):
//     the caller holds a Trusted while it runs. Under it the rule table is
//     asked about every instruction as anywhere, and step() is Err for what
//     the table stops or has no row for; of what the table leaves to the
//     code that decided before, nothing more is asked there (no verdict, no
//     kind of operand, no callee), and only if the table lists it as what
//     such a call may run unheard (rules::hear).
// What it may not assume
//   - that a covered instruction does the same in another frame: a verdict
//     is for what its frame owns (an __init__ on the object just made), and
//     what is kept is per code, not per verdict;
//   - that the operands an instruction only reads are of the kinds seen
//     (kinds.rs asks about those it takes from or changes);
//   - that the run as written takes the way the trace took (state may have
//     changed in between): then nothing new is observed, and the bound is
//     what ends it.

use std::cell::Cell;
use crate::exec::cells::{Borrows, ThreadCell};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use pyo3::ffi;
use pyo3::ffi::PyObject;
use pyo3::prelude::*;

use crate::cfg::ir::Instr;

use super::ffi::*;
use super::{Compiled, effects, kinds, raises, rules, shown};
use super::locks::Mutex;

// The instructions of a code that some verdict covered, by code unit. Kept
// in the code's own Compiled, for its clones too.
#[derive(Default)]
pub struct Units {
    seen: Mutex<Vec<bool>>,
    // The callables a verdict saw called at a code unit.
    called: Mutex<HashMap<u32, Vec<Py<PyAny>>>>,
    // The kinds of operands a verdict saw at a code unit.
    shown: kinds::Shown,
    // The code units of the stores a verdict passed as stores into an
    // object the run made and dropped (dropped.rs).
    dropped: Mutex<Vec<u32>>,
    // While frames of the code are observed again: one more than the code
    // unit a trace was refused for (0: none), and how many more frames.
    wanted: AtomicU32,
    frames: AtomicU32,
    // A frame observed again ran that instruction and did more than
    // compute: no place is left open for this code any more.
    more: AtomicBool,
}

impl Drop for Units {
    fn drop(&mut self) {
        if *self.wanted.get_mut() != 0 {
            WANTED.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

// How many traces of one place may be refused for code no call ran before
// the place is closed, and how many when each of those behind the first
// LATER - 1 is refused for a code no trace was refused for before.
pub const LATER: u32 = 3;
const CAP: u32 = 8;
// The codes that a trace of the process was refused for here, by the
// address of each code's own Compiled (compared, never read through): the
// newest REMEMBERED (mod.rs). A trace refused for one that went is once
// more none of a place's LATER; no place has more than CAP.
static REFUSED_FOR: Mutex<Vec<usize>> = Mutex::new(Vec::new());
// How many frames of a code are observed again for one refusal.
const FRAMES: u32 = 8;
// How many codes are being observed again (the frame hook asks at every
// frame).
static WANTED: AtomicU32 = AtomicU32::new(0);

// The code's own Compiled (`c` itself unless it is a clone), made if it is
// not there yet: the clones of a code come and go with their callers' plans.
unsafe fn own(c: &Compiled) -> &Compiled {
    if c.depth == 0 {
        return c;
    }
    // Of c's program, whichever program's door the thread is in.
    let _as = super::program::Entered::new(&c.program);
    match super::compiled(c.code as *mut PyObject) {
        super::Lookup::Compiled(o) => o,
        _ => {
            ffi::PyErr_Clear();
            c
        }
    }
}

// The optimizer judged the instructions at `units` of c's code to only
// compute, each with the kinds of its operands, if it is one kinds.rs asks
// about, and the callee its visits called, if it is a call that recorded
// one. Kept with `c` as well: its code's own Compiled may not be there yet.
pub fn judged(py: Python<'_>, c: &Compiled, units: impl Iterator<Item = (u32, Option<kinds::Seen>, Option<Py<PyAny>>)>) {
    let units: Vec<(u32, Option<kinds::Seen>, Option<Py<PyAny>>)> = units.collect();
    let o = unsafe { own(c) };
    for at in [Some(c), (!std::ptr::eq(o, c)).then_some(o)].into_iter().flatten() {
        for (u, operands, _) in &units {
            if let Some(operands) = operands {
                at.covered.shown.add(*u, operands.clone());
            }
        }
        // A second reference to every callee is made here, in front of the
        // locks: under them the references are moved into the table, and
        // those it has already come back out, to be let go of behind them.
        let callees: Vec<(u32, Option<Py<PyAny>>)> = units.iter().map(|(u, _, f)| (*u, f.as_ref().map(|f| f.clone_ref(py)))).collect();
        let known_before = at.covered.seen.locked(|seen| {
            at.covered.called.locked(|called| {
                let mut known_before = vec![];
                for (u, callee) in callees {
                    if seen.len() <= u as usize {
                        seen.resize(u as usize + 1, false);
                    }
                    seen[u as usize] = true;
                    if let Some(f) = callee {
                        let known = called.entry(u).or_default();
                        if known.iter().any(|k| k.as_ptr() == f.as_ptr()) {
                            known_before.push(f);
                        } else {
                            known.push(f);
                        }
                    }
                }
                known_before
            })
        });
        drop(known_before);
    }
}

// The optimizer judged the stores at `units` of c's code to go into an object
// the run made and dropped (dropped.rs). Kept as judged() keeps its units.
pub fn dropped(c: &Compiled, units: Vec<u32>) {
    if units.is_empty() {
        return;
    }
    let o = unsafe { own(c) };
    for at in [Some(c), (!std::ptr::eq(o, c)).then_some(o)].into_iter().flatten() {
        at.covered.dropped.locked(|kept| {
            for u in &units {
                if !kept.contains(u) {
                    kept.push(*u);
                }
            }
        });
    }
}

// Whether a verdict passed the store at code unit `unit` of c's code so.
fn passed_dropped(c: &Compiled, unit: u32) -> bool {
    let at = |c: &Compiled| c.covered.dropped.locked(|kept| kept.contains(&unit));
    at(c) || at(unsafe { own(c) })
}

// The optimizer's verdict on one instruction of the code `c` runs passes it
// with operands of these kinds; the instruction is the body's own, so what
// the frames under a body may run of the code is as it was.
pub fn shown(c: &Compiled, unit: u32, operands: kinds::Seen) {
    c.covered.shown.add(unit, operands);
}

// Whether a verdict saw `g` called at code unit `unit` of c's code.
fn called(c: &Compiled, unit: u32, g: *mut PyObject) -> bool {
    let g = g as usize;
    let at = |c: &Compiled| c.covered.called.locked(|called| called.get(&unit).is_some_and(|k| k.iter().any(|f| f.as_ptr() as usize == g)));
    at(c) || at(unsafe { own(c) })
}

// What a place is owed whose trace was abandoned under TORCH_RUST_TRACE=log
// for code no call ran before: one arrival that is observed. `code`: the
// address of that code's own Compiled (0: nothing is owed), `unit`: the
// instruction. The address is compared with that of a frame's code and never
// read through: the code may be gone by then, and another at its address is
// observed for FRAMES frames, which changes nothing a program can see.
#[derive(Default)]
pub struct Owed {
    code: AtomicUsize,
    unit: AtomicU32,
}

impl Owed {
    pub fn set(&self, named: (usize, u32)) {
        self.unit.store(named.1, Ordering::Relaxed);
        self.code.store(named.0, Ordering::Relaxed);
    }

    // What is owed, once.
    pub fn take(&self) -> Option<(usize, u32)> {
        if self.code.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let code = self.code.swap(0, Ordering::Relaxed);
        (code != 0).then(|| (code, self.unit.load(Ordering::Relaxed)))
    }

    // As a new plan of the place's code takes over what `from` holds.
    pub fn follow(&self, from: &Owed) {
        self.set((from.code.load(Ordering::Relaxed), from.unit.load(Ordering::Relaxed)));
    }
}

// While it lives, the arrival a place was owed runs on this thread: as
// written, with no trace of a place under it.
pub struct Watch {
    before: (usize, u32),
}

impl Watch {
    pub fn begin(owed: (usize, u32)) -> Watch {
        WATCHING.set(WATCHING.get() + 1);
        // observes() looks at REARM only while some code is wanted.
        WANTED.fetch_add(1, Ordering::Relaxed);
        Watch { before: REARM.replace(owed) }
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        REARM.set(self.before);
        WANTED.fetch_sub(1, Ordering::Relaxed);
        WATCHING.set(WATCHING.get() - 1);
    }
}

// Whether a Watch lives on this thread: no trace begins.
#[inline]
pub fn watching() -> bool {
    // (A Watch is wanted: the thread's count is read only while one lives.)
    WANTED.load(Ordering::Relaxed) != 0 && WATCHING.get() > 0
}

thread_local! {
    // How many Watches live on this thread.
    static WATCHING: Cell<u32> = const { Cell::new(0) };
    // The code the innermost Watch observes anew, until a frame of it comes.
    static REARM: Cell<(usize, u32)> = const { Cell::new((0, 0)) };
    // The code the last refusal of step() on this thread marked, with the
    // instruction (see named).
    static NAMED: Cell<(usize, u32)> = const { Cell::new((0, 0)) };
    // How many calls taken at another's word are running.
    static TRUSTED: Cell<u32> = const { Cell::new(0) };
    // Whether another tracer keeps a function whole, by its address (those
    // asked about are module-level functions of torch).
    static WHOLE: ThreadCell<HashMap<usize, bool>> = ThreadCell::new(HashMap::new());
    // Whether the last refusal of step() on this thread leaves its place
    // open (see later).
    static AGAIN: Cell<bool> = const { Cell::new(false) };
    // How many traces of the place being traced were refused and left it
    // open before.
    static TRIED: Cell<u32> = const { Cell::new(0) };
}

// A place is about to be traced; `tried`: how many of its traces were
// refused here before and left it open (what later() said, counted by the
// place's owner).
pub fn place(tried: u32) {
    TRIED.set(tried);
    AGAIN.set(false);
    NAMED.set((0, 0));
    raises::begin();
}

// How many codes REFUSED_FOR holds.
pub(super) fn remembered() -> usize {
    REFUSED_FOR.locked(|codes| codes.len())
}

// Whether the trace that just failed on this thread was refused for code
// that is observed again, so that its place is left open. Asked once per
// failed trace.
pub fn later() -> bool {
    raises::over();
    AGAIN.replace(false)
}

// The code that the trace that just failed on this thread was refused for,
// if later() was true for it: what the place's Owed holds.
pub fn named() -> (usize, u32) {
    NAMED.take()
}

// Whether the refusal step() just made leaves its place open.
pub fn pending() -> bool {
    AGAIN.get()
}

// Whether the frame of `c` that is about to run is observed: it runs the
// plan that records, whatever else would run it.
pub unsafe fn observes(c: &Compiled) -> bool {
    raises::over();
    if WANTED.load(Ordering::Relaxed) == 0 {
        return false;
    }
    let o = own(c);
    let (code, unit) = REARM.get();
    if code != 0 && code == o as *const Compiled as usize {
        // The arrival its place was owed has come to this code: its frames
        // are observed from here, as behind the refusal.
        REARM.set((0, 0));
        if o.covered.wanted.swap(unit + 1, Ordering::Relaxed) == 0 {
            WANTED.fetch_add(1, Ordering::Relaxed);
        }
        o.covered.frames.store(FRAMES, Ordering::Relaxed);
    }
    o.covered.wanted.load(Ordering::Relaxed) != 0
}

// The frame of `c` that observes() was true for is over (`returned`: by a
// return, with no exception set). What its code did until now is judged;
// when the frame ran the instruction a trace was refused for (or FRAMES
// frames have not), the code is observed no more.
pub unsafe fn observed(c: &Compiled, returned: bool) {
    let units = &own(c).covered;
    let wanted = units.wanted.load(Ordering::Relaxed);
    if wanted == 0 {
        return;
    }
    let py = Python::assume_attached();
    let judged = if returned { super::outside_executor(|| super::judge(py, c)) } else { None };
    let ran = judged.is_some() && super::entered(c, wanted - 1);
    if ran && judged == Some(false) {
        units.more.store(true, Ordering::Relaxed);
    }
    // (Under a Watch the arrival is the bound: every frame of the code is
    // observed until the arrival is over, and FRAMES count behind it. The
    // instruction a trace was abandoned for can be far behind the first
    // frames of a function this hot: the raise at the end of
    // nn.Module.__getattr__.)
    if (ran || (!watching() && units.frames.fetch_sub(1, Ordering::Relaxed) <= 1)) && units.wanted.swap(0, Ordering::Relaxed) != 0 {
        WANTED.fetch_sub(1, Ordering::Relaxed);
    }
}

fn has(c: &Compiled, unit: u32) -> bool {
    let at = |c: &Compiled| c.covered.seen.locked(|seen| seen.get(unit as usize).copied().unwrap_or(false));
    at(c) || at(unsafe { own(c) })
}

// While it lives, a call the optimizer did not look into is running.
pub struct Trusted;

impl Trusted {
    pub fn enter() -> Trusted {
        TRUSTED.set(TRUSTED.get() + 1);
        Trusted
    }
}

impl Drop for Trusted {
    fn drop(&mut self) {
        TRUSTED.set(TRUSTED.get() - 1);
    }
}

// Whether a Trusted lives: what runs is under a call nobody looked into.
pub fn trusted() -> bool {
    TRUSTED.get() > 0
}

// Whether Dynamo puts calls of the Python function `f` of torch in its
// graphs. Asking runs Python code: not the body's, and not on the executor.
unsafe fn whole(py: Python<'_>, f: *mut PyObject) -> bool {
    if let Some(known) = WHOLE.read(|m| m.get(&(f as usize)).copied()).unwrap_or_default() {
        return known;
    }
    let f = Bound::from_borrowed_ptr(py, f);
    let torch = f.getattr("__module__").and_then(|m| m.extract::<String>()).is_ok_and(|m| m.starts_with("torch"));
    let known = torch && {
        let _paused = super::reads::Recording::pause();
        super::outside_executor(|| super::is_in_graph(&f))
    };
    WHOLE.write(|m| m.insert(f.as_ptr() as usize, known));
    known
}

// Asked before instruction `ins` of `c` runs in a traced body (`under`: in a
// frame under it); `site`: its frame and the objects of its operands,
// `callee`: what it calls, if it is a call, and `seen`: the callee recorded
// for it.
pub unsafe fn step(c: Option<&Compiled>, under: bool, ins: &Instr, site: &rules::Site, callee: Option<*mut PyObject>, seen: Option<&effects::Callee>) -> Result<bool, String> {
    let operands = site.operands;
    // The rule table is asked before anything else (rules/mod.rs), wherever
    // the instruction runs: what a family of it has taken over runs under a
    // trace by a row only. A row takes nothing away from what is asked
    // below; one that reads more than its operands records those reads
    // here, before the instruction runs.
    let what = rules::ops::what(&ins.op, callee);
    let trusted = TRUSTED.get() > 0;
    let classes: Vec<rules::Class> = operands.iter().map(|o| rules::Class::of(*o)).collect();
    let refused = match rules::hear(&what, &classes, site, trusted) {
        rules::Heard::Stop(why) => Some(why),
        // A row that says the call writes operands: the trace is handed
        // those tensors before the call runs (rules/torch.rs), wherever the
        // call is.
        rules::Heard::Row(row) => rules::torch::hand_over(row, &what, site).err(),
        // Left to what is asked below; under a call taken at another's
        // word nothing below is asked, and the table lists what runs so.
        rules::Heard::Older | rules::Heard::Unheard(_) => None,
    };
    if let Some(why) = refused {
        AGAIN.set(false);
        let at = c.map_or(String::new(), |c| format!(" at line {} of {}", c.line(ins.origin), c.qualname));
        return Err(format!("it runs an instruction{at} that the engine's rules have no row for: {why}"));
    }
    // A call of torch.tensor on Python numbers is told before it runs; in
    // a frame under the body, one in a form no region makes again is where
    // the optimizer took the call by its callee alone (built.rs).
    if let Some(why) = super::built::before(c, under && !trusted, ins, callee, operands, site.kwnames) {
        AGAIN.set(false);
        return Err(why);
    }
    if trusted {
        raises::over();
        return Ok(false);
    }
    // A call of the setter of the grad mode, which a verdict passed as one
    // that sets the mode to what it is (ambient.rs): asked before it runs.
    if let Some(why) = callee.filter(|f| super::sets_grad(*f)).and_then(|f| super::ambient::sets_another(ins, f, operands, site.kwnames)) {
        AGAIN.set(false);
        let at = c.map_or(String::new(), |c| {
            super::dropped::found((c.code, ins.origin));
            format!(" at line {} of {}", c.line(ins.origin), c.qualname)
        });
        return Err(format!("it calls torch._C._set_grad_enabled{at} {why}: a region holds such a call only where it sets the grad mode to what the thread has, and the call is no part of a region of this code from now on"));
    }
    // A store that a verdict passed as one into an object the run made and
    // dropped: dropped.rs is told what it stores into before it runs, and
    // the tracer asks when the body is over.
    if let Some(c) = c.filter(|c| under && passed_dropped(c, ins.origin)) {
        super::dropped::note(c.code, ins, callee, operands);
    }
    // kinds.rs is asked about the instructions it names only.
    let operands = if kinds::asked(&ins.op) { operands } else { &[] };
    let py = Python::assume_attached();
    let unit = ins.origin;
    // As the callee of a call is recorded (see slow_step).
    let f = callee.filter(|f| !f.is_null());
    let partial = f.map_or(std::ptr::null_mut(), |f| tr_partial_func(f));
    let call = f.filter(|_| partial.is_null()).map_or(std::ptr::null_mut(), |f| tr_type_function(f, 0));
    let g = f.map_or(std::ptr::null_mut(), |f| tr_bound_function(if !partial.is_null() { partial } else if call.is_null() { f } else { call }));
    let taker = !g.is_null() && shown::takes(g);
    // An exception a frame under the body made and raised, which the
    // program still has: no C code caught it (see raises.rs).
    if let Some(why) = raises::asked(!g.is_null() && raises::class(g)) {
        AGAIN.set(false);
        return Err(why);
    }
    // The class of an operand the instruction takes from or changes that
    // no verdict saw there.
    let unseen = |c: &Compiled| {
        let at = |c: &Compiled| c.covered.shown.unseen(unit, &ins.op, operands, taker);
        if operands.is_empty() { None } else { at(c).and_then(|_| at(own(c))) }
    };
    // The body's own instructions are those the optimizer put in it.
    let covered = !under || c.is_some_and(|c| has(c, unit));
    let mut kind = c.filter(|_| covered).and_then(unseen);
    // A Python kernel of an aten op is part of the op (see pure_indirect).
    if let Some(c) = c
        && !c.filename.contains("/torch/_native/")
        && (!covered || kind.is_some())
    {
        // A tensor's hash (`id(self)`): the optimizer takes it by a rule
        // of the instruction that C code entered it for (the key of a read
        // the region is checked on: see pure_instr), not by a verdict on
        // its code, which says for `id` what a region may not depend on.
        if !covered && c.qualname.ends_with("Tensor.__hash__") && c.filename.contains("/torch/") {
            return Ok(false);
        }
        // Torch's hand-over to the trace's function mode is covered as it
        // is.
        if !covered && let Some(block) = super::hand_over(c, unit) {
            judged(py, c, block.into_iter().map(|u| (u, None, None)));
            return Ok(false);
        }
        let o = own(c);
        let units = &o.covered;
        let more = under && units.more.load(Ordering::Relaxed);
        // Judged now, if its frames ran since: asking runs no code of the
        // body's. The body's own instruction is judged as the optimizer
        // judged it, on what was observed until now.
        let mut why = None;
        let verdict = if more {
            Some(false)
        } else {
            let _paused = super::reads::Recording::pause();
            if under {
                super::outside_executor(|| super::judge(py, c))
            } else {
                why = super::outside_executor(|| super::judge_site(py, c, unit, &ins.op)).err();
                Some(why.is_none())
            }
        };
        if verdict == Some(true) && (!under || has(c, unit)) {
            kind = unseen(c);
        }
        if verdict != Some(true) || (under && !has(c, unit)) || kind.is_some() {
            let none = kind.is_none() && units.seen.locked(|seen| seen.is_empty()) && c.covered.seen.locked(|seen| seen.is_empty());
            let line = if none || c.line(unit) == 0 { String::new() } else { format!("line {} of ", c.line(unit)) };
            // The place's run as written comes to this code next: its
            // frames are observed, and the place is traced again.
            let nth = TRIED.get() + 1;
            let named = o as *const Compiled as usize;
            let fresh = REFUSED_FOR.locked(|codes| super::remember(codes, named));
            let again = verdict != Some(false) && (nth < LATER || (fresh && nth < CAP));
            if again && units.wanted.swap(unit + 1, Ordering::Relaxed) == 0 {
                WANTED.fetch_add(1, Ordering::Relaxed);
            }
            if again {
                units.frames.store(FRAMES, Ordering::Relaxed);
                NAMED.set((o as *const Compiled as usize, unit));
            }
            AGAIN.set(again);
            let what = match &kind {
                Some(k) => format!("it runs {line}{} on a {k}, which no call before it showed there", c.qualname),
                None => format!("it runs {line}{}, which no call before it ran", c.qualname),
            };
            return Err(if again && nth < LATER {
                format!("{what} (trace {nth} of {LATER}: that code is observed as the place runs as written, then the place is traced again)")
            } else if again {
                format!("{what} (trace {nth}: no trace was refused for that code before, so it is not one of the {LATER} of a place, of {CAP} at most: that code is observed as the place runs as written, then the place is traced again)")
            } else if more {
                format!("{what}, and which did more than compute when it was observed")
            } else if let Some(why) = why {
                format!("{what}, and as it was observed since: {why}")
            } else if verdict == Some(false) {
                what
            } else if nth >= CAP {
                format!("{what} (trace {nth} of {CAP} at most)")
            } else if nth > LATER {
                format!("{what} (trace {nth}: a trace was refused for that code before, and the place has had its {LATER})")
            } else {
                format!("{what} (trace {nth} of {LATER})")
            });
        }
    }
    if g.is_null() {
        return Ok(false);
    }
    if super::user_pure(g) || c.is_some_and(|c| c.declared.locked(|d| d.contains(&unit))) {
        return Ok(true);
    }
    if ffi::PyFunction_Check(g) != 0 {
        return Ok(partial.is_null() && call.is_null() && whole(py, g));
    }
    if seen.and_then(|s| s.get(py)).is_some_and(|s| s.as_ptr() == g) || c.is_some_and(|c| called(c, unit, g)) {
        return Ok(false);
    }
    // (What a partial holds for a builtin that takes items is not among the
    // call's operands.)
    let g = Bound::from_borrowed_ptr(py, g);
    if (shown::computes(&g) && (partial.is_null() || !taker)) || super::writes::type_question(g.as_ptr()) || effects::lru_cache_wrapper(g.as_ptr()) || super::plain_class(py, &g) {
        return Ok(false);
    }
    Err(format!("it calls {}, which no call before it called there", super::reads::said(g.as_ptr())))
}
