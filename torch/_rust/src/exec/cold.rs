//! Which cold code runs deep, what becomes of code a program first runs
//! behind its bypass, and when the bypass is taken back.
//!
//! WHAT IT IS FOR. From a program's bypass on (mod.rs bypass_cold) the code
//! it has no region in is cold: CPython runs its frames. A cold frame that
//! is also DEEP runs with no executor on the thread (outside_executor): no
//! frame under it is asked, and the frame hook comes off the interpreter.
//! That is right only while no frame under it is the executor's: code with
//! a region, code that is observed again for a trace, code the program has
//! not run yet. Judged once, from what the first plans recorded, a program
//! lost every region under a frame whose record did not show it: a call
//! site with no record, a clone that never ran, a clone another code's
//! frame passed by, a branch first taken later.
//!
//! THE RULE. Both marks are what was seen, and both are looked at again.
//!   - A cold frame that is not deep is WATCHED: CPython runs it with the
//!     executor on the thread, and it is LOUD if the executor ran a frame
//!     of code that is not cold under it. A clone that is loud makes its
//!     code's own Compiled loud too: that is the one CPython's frames find.
//!   - A code goes deep at its first frame of a call, once the `need` calls
//!     before that one in which it was watched had no loud frame of it
//!     (NEED from a bypass on), and only where the first plans' record
//!     allows it (`recorded`: every frame its frames were seen entering is
//!     a clone's that may be deep too). The record is a veto and no more:
//!     what it refuses is asked about for good, as before; what it allows
//!     is deep by what was seen. Code whose watched frames entered no frame
//!     stays watched: deep, it would save no question and cost the hook
//!     taken off and put back.
//!   - A program AUDITS its deep marks: GAP calls behind its bypass, then
//!     at twice the gap each time up to GAP_MAX, one call honours none of
//!     them. Neither does an arrival that is observed for a trace
//!     (covered::Watch): the code it is observed for may be under one. A
//!     deep code that is loud then is deep no more, its `need` doubles (up
//!     to NEED_MAX), and the program's gap is GAP again. The `need` of
//!     watched code doubles too where it is loud after as many quiet calls
//!     as it needed (its record, or having entered no frame, kept it from
//!     going deep).
//!   - A FULL audit honours no cold mark of planned code either: the call
//!     runs as one before the bypass did, every such frame on the plan its
//!     code has. A cold clone's frame is its code's own Compiled's then,
//!     where that one is not cold: the region CPython's frames reach in
//!     every other call is reached in this one. There is
//!     one FULL calls behind the first bypass, then at twice the gap up to
//!     FULL_MAX; and one when a code that was loud has been quiet for ASK
//!     calls, then for twice as many: what the executor ran under it may
//!     be reached through a block of cold code now. The call behind a full
//!     audit that found a loud frame is an audit.
//!   - A place of cold code that is traced, or observed for a trace, shows
//!     a block that the bypass did not judge, and so does a trace that
//!     ends with a region in code that went cold while it ran (a bypass on
//!     another thread): the bypass is taken back (mod.rs `warm`), and is
//!     due again as after a plan made again.
//!   - Code is LOOKED AT where the bypass could not judge it. For SETTLE
//!     frames it runs as the program's first codes did (planned at its
//!     first return, traced when due); then it is cold unless its plan or
//!     a clone's holds a region. Which code:
//!       * code the bypass finds without a region of which the executor
//!         ran fewer than JUDGED frames while the program's places were
//!         traced: cold with the rest, and a look is owed to it (the mark
//!         comes off at the next frame of it that CPython would run);
//!       * code the program first runs behind its bypass: the first LOOKS
//!         of them at once, before they are cold; every later one is cold
//!         and owed a look from the call LAST behind its first. The looks
//!         are the program's for good and none comes back, so code that a
//!         program makes and drops without end stops being looked at.
//!
//! WHAT IS NOT KEPT. Under cold code that went deep, a region is seen only
//! by an audit: code that NEED calls in a row did not reach has its region
//! when an audit falls on a reach, then while it is reached in one call of
//! `need` (measured: one call in 100 is about 19,000 calls late, one in
//! 1,000 did not come in 400,000 calls). Code first run under deep code
//! waits for an audit (GAP_MAX calls at most where every call reaches it),
//! and with no look left for a second one, LAST calls on (2 GAP_MAX + LAST).
//!
//! WHAT IT COSTS a program whose cold code has nothing of the executor's
//! under it: the frames of NEED calls behind a bypass are asked one by one
//! (of more where a look is owed: the code above code that is looked at is
//! loud meanwhile), then those of one call in GAP, 2 GAP, ... GAP_MAX; one
//! call in FULL, 2 FULL, ... FULL_MAX runs on the executor, and so does
//! one behind 2, 4, 8, ... quiet calls of code that was loud once and is
//! watched for good. Asked frame by frame for good: code the record refuses
//! or no bypass judged yet (as before), and code that enters no frame.
//!
//! MAY ASSUME: the GIL is held. MAY NOT ASSUME: that a call's number is one
//! thread's (threads in one program share the count: a mark made on a mixed
//! count is as good as one made late, and the next audit looks at it).

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};

use pyo3::prelude::*;

use crate::cfg::ir::Site;

use super::{covered, effects, registered, Compiled, GENERATOR_FLAGS};

const NEED: u32 = 64;
const NEED_MAX: u32 = 1024;
const ASK: u32 = 2;
// (The two caps are primes: code that is reached in one call of P is on an
// audit within P of them, whatever P is.)
pub(super) const GAP: u64 = 8;
pub(super) const GAP_MAX: u64 = 257;
pub(super) const FULL: u64 = 64;
pub(super) const FULL_MAX: u64 = 4099;
const SETTLE: u32 = 24;
const JUDGED: u32 = 8;
pub(super) const LOOKS: u32 = 256;
const LAST: u64 = 64;

// What was seen of a Compiled's frames behind its program's bypass.
pub struct Seen {
    deep: AtomicBool,
    // Whether the first plans' record allows that (set by each bypass), and
    // whether a watched frame of it entered a frame: else nothing is saved.
    may: AtomicBool,
    gains: AtomicBool,
    // Calls in a row, of those it was watched in, with no loud frame of it;
    // how many make it deep, and how many a full audit once it was loud.
    quiet: AtomicU32,
    need: AtomicU32,
    ask: AtomicU32,
    // The program's call its last watched frame began in, and that of its
    // last loud one (0: none).
    seen_at: AtomicU64,
    loud_at: AtomicU64,
    // Frames left of its look (0: it has none), and the call from which
    // one is owed to it (0: none is).
    look: AtomicU32,
    owed: AtomicU64,
    // How many frames of it the executor ran while its program's places
    // were traced, up to JUDGED (kept for good).
    frames: AtomicU32,
}

impl Seen {
    pub(super) fn new() -> Self {
        Seen {
            deep: AtomicBool::new(false),
            may: AtomicBool::new(false),
            gains: AtomicBool::new(false),
            quiet: AtomicU32::new(0),
            need: AtomicU32::new(NEED),
            ask: AtomicU32::new(ASK),
            seen_at: AtomicU64::new(0),
            loud_at: AtomicU64::new(0),
            look: AtomicU32::new(0),
            owed: AtomicU64::new(0),
            frames: AtomicU32::new(0),
        }
    }

    // As its code goes cold.
    fn reset(&self) {
        self.deep.store(false, Relaxed);
        self.gains.store(false, Relaxed);
        self.quiet.store(0, Relaxed);
        self.need.store(NEED, Relaxed);
        self.ask.store(ASK, Relaxed);
        self.seen_at.store(0, Relaxed);
        self.loud_at.store(0, Relaxed);
        self.look.store(0, Relaxed);
        self.owed.store(0, Relaxed);
    }
}

// In the process (the GIL is held): the frames the hook decided who runs,
// and those of them that the executor ran and whose code is not cold.
static ASKED: AtomicU64 = AtomicU64::new(0);
static RAN: AtomicU64 = AtomicU64::new(0);

thread_local! {
    // RAN as the last such frame of this thread left it.
    static RAN_HERE: Cell<u64> = const { Cell::new(0) };
}

#[inline]
pub(super) fn asked() {
    ASKED.store(ASKED.load(Relaxed).wrapping_add(1), Relaxed);
}

#[inline]
pub(super) fn ran() {
    let n = RAN.load(Relaxed) + 1;
    RAN.store(n, Relaxed);
    RAN_HERE.set(n);
}

// Both counts as a frame begins.
#[derive(Clone, Copy)]
pub(super) struct Mark(u64, u64);

#[inline]
pub(super) fn mark() -> Mark {
    Mark(ASKED.load(Relaxed), RAN.load(Relaxed))
}

// Whether `c` (of its program's current plans) holds a region, a training
// or a span with regions, or a clone under it does.
pub(super) fn hot(c: &Compiled, memo: &mut HashMap<usize, bool>) -> bool {
    let key = c as *const Compiled as usize;
    if let Some(h) = memo.get(&key) {
        return *h;
    }
    memo.insert(key, false);
    let prep = &c.plan().prep;
    let cfg = &prep.cfg;
    let spans = cfg.spans.iter().any(|s| !s.state.off.load(Relaxed) && !s.state.regions.is_empty());
    let h = !cfg.regions.is_empty() || !cfg.trainings.is_empty() || spans || prep.clones.values().any(|cl| hot(&cl.compiled, memo));
    memo.insert(key, h);
    h
}

// Whether the record of `c`'s first plan allows it to run deep: it has no
// region, and every frame its frames were seen entering is a clone's that
// may be deep too (not a callee found by code, which may be hot; not one
// that C code entered, which may be any).
fn recorded(c: &Compiled, hot_memo: &mut HashMap<usize, bool>, memo: &mut HashMap<usize, bool>) -> bool {
    let key = c as *const Compiled as usize;
    if let Some(d) = memo.get(&key) {
        return *d;
    }
    memo.insert(key, true);
    let clones = &c.plan().prep.clones;
    let effects = unsafe { &*c.first().prep.effects.get() };
    let d = c.flags & GENERATOR_FLAGS == 0
        && !hot(c, hot_memo)
        && effects.by_site().all(|(site, seqs)| {
            seqs.iter().flat_map(|(seq, _)| seq).all(|e| match e {
                effects::Effect::Frame { how: effects::How::Direct, .. } => {
                    matches!(site, Site::Instr(v) if clones.get(&v).is_some_and(|cl| recorded(&cl.compiled, hot_memo, memo)))
                }
                effects::Effect::Frame { .. } => false,
                effects::Effect::TorchOp { .. } => true,
            })
        });
    memo.insert(key, d);
    d
}

// A bypass judges `codes`, every Compiled of one program: which of them
// is cold, which of those may be deep later, and which is owed a look.
// How many are cold.
pub(super) fn judge(codes: &[std::sync::Arc<Compiled>], traced: bool) -> usize {
    let (mut hot_memo, mut memo) = (HashMap::new(), HashMap::new());
    let mut frames: HashMap<usize, u32> = HashMap::new();
    for c in codes {
        *frames.entry(c.code).or_default() += c.seen.frames.load(Relaxed);
    }
    let mut n = 0;
    for c in codes {
        let cold = c.auto_optimized.load(Relaxed) && !hot(c, &mut hot_memo);
        c.seen.may.store(cold && recorded(c, &mut hot_memo, &mut memo), Relaxed);
        if !cold {
            continue;
        }
        n += 1;
        if c.cold.load(Relaxed) {
            continue;
        }
        // (A clone that is owed a look and whose caller is not: `chill`
        // of the caller takes it back, the clone is entered from there.)
        if traced && frames[&c.code] < JUDGED {
            c.seen.reset();
            c.seen.owed.store(1, Relaxed);
            c.cold.store(true, Relaxed);
        } else {
            chill(c);
        }
    }
    n
}

// The code of `c` could not be planned again (left.rs): cold, and never
// deep.
pub(super) fn left(c: &Compiled) {
    c.cold.store(true, Relaxed);
    c.seen.reset();
    c.seen.may.store(false, Relaxed);
}

// A frame of cold `c` arrives: whether it runs deep. A generator's code
// never does (its frames are resumed from anywhere).
#[inline(always)]
pub(super) fn deep(c: &Compiled) -> bool {
    let (s, p) = (&c.seen, &c.program);
    if s.deep.load(Relaxed) {
        return p.bypassed() && !p.auditing() && !covered::watching();
    }
    // (Watched in this call already: no more is asked.)
    s.seen_at.load(Relaxed) != p.call() && first_of_call(c)
}

#[inline(never)]
fn first_of_call(c: &Compiled) -> bool {
    // (Cold with no bypass: its code could not be planned again, left.rs.)
    if !c.program.bypassed() {
        return false;
    }
    let s = &c.seen;
    let now = c.program.call();
    let before = s.seen_at.load(Relaxed);
    s.seen_at.store(now, Relaxed);
    // Its first frame of a call, and the call before that it was watched in
    // had no loud one: one more quiet call.
    if before == 0 || s.loud_at.load(Relaxed) == before {
        return false;
    }
    let quiet = s.quiet.load(Relaxed) + 1;
    s.quiet.store(quiet, Relaxed);
    if s.loud_at.load(Relaxed) != 0 && quiet == s.ask.load(Relaxed) {
        s.ask.store(quiet * 2, Relaxed);
        c.program.full_audit_now();
    }
    if quiet < s.need.load(Relaxed) || !s.may.load(Relaxed) || !s.gains.load(Relaxed) {
        return false;
    }
    s.deep.store(true, Relaxed);
    !c.program.auditing() && !covered::watching()
}

// Whether the frame of cold `c` that arrives runs on the executor all the
// same: a full audit.
#[inline]
pub(super) fn audited(c: &Compiled) -> bool {
    c.program.bypassed() && c.program.full_auditing() && c.auto_optimized.load(Relaxed)
}

// A place of `c` is traced, or observed for a trace, or its trace ended
// with a region.
#[inline]
pub(super) fn traced(c: &Compiled) {
    if c.cold.load(Relaxed) {
        super::warm(&c.program);
    }
}

// A frame of cold `c` that was watched, or that the executor ran, is over;
// `before`: mark() as it began.
#[inline]
pub(super) fn watched(c: &Compiled, before: Mark) {
    if ASKED.load(Relaxed) != before.0 {
        entered(c, before.1);
    }
}

// A frame was asked about since: one that the frame of `c` entered (or, in
// the same time, another thread's).
fn entered(c: &Compiled, before: u64) {
    c.seen.gains.store(true, Relaxed);
    if RAN.load(Relaxed) == before || RAN_HERE.get() <= before {
        return;
    }
    loud(c);
    // (The code object is alive: held by `enter`, or by the clone.)
    if let Some(own) = (c.depth != 0).then(|| unsafe { super::own_compiled(c.code as *mut pyo3::ffi::PyObject) }).flatten() {
        loud(own);
    }
    // (The executor's frames hand on clones: a deep mark of a code's own
    // Compiled that this call did not come by is looked at in the next.)
    if c.program.full_auditing() {
        c.program.audit_next();
    }
}

fn loud(c: &Compiled) {
    let (s, now) = (&c.seen, c.program.call());
    let deep = s.deep.swap(false, Relaxed);
    // (Quiet for as long as it needed, deep by then or kept from it.)
    if deep || s.quiet.load(Relaxed) >= s.need.load(Relaxed) {
        s.need.store((s.need.load(Relaxed) * 2).min(NEED_MAX), Relaxed);
    }
    if deep {
        c.program.audit_from(GAP);
    }
    s.loud_at.store(now, Relaxed);
    s.seen_at.store(now, Relaxed);
    s.quiet.store(0, Relaxed);
}

// The executor ran a frame of `c` on a plan (no trace's body, no recording).
#[inline]
pub(super) fn ran_traced(c: &Compiled) {
    let frames = c.seen.frames.load(Relaxed);
    if frames < JUDGED && c.program.enabled() {
        c.seen.frames.store(frames + 1, Relaxed);
    }
}

// A frame of cold `c` arrives that CPython would run: whether a look is
// owed to it by now. Then it is cold no more, and this frame begins the
// look.
#[inline]
pub(super) fn owed(c: &Compiled) -> bool {
    let from = c.seen.owed.load(Relaxed);
    if from == 0 || c.program.call() < from {
        return false;
    }
    c.seen.owed.store(0, Relaxed);
    c.cold.store(false, Relaxed);
    c.seen.look.store(SETTLE, Relaxed);
    true
}

// `c`, which has no plan but its first, arrives behind its program's
// bypass: whether it is looked at now (else it is cold at once, and owed a
// look once it has lasted).
pub(super) fn look(c: &Compiled) -> bool {
    let s = &c.seen;
    if s.look.load(Relaxed) == 0 {
        if !c.program.take_look() {
            s.owed.store(c.program.call() + LAST, Relaxed);
            return false;
        }
        s.look.store(SETTLE, Relaxed);
    }
    true
}

// A frame of `c` that the executor ran is over.
#[inline]
pub(super) fn frame_over(c: &Compiled) {
    if c.seen.look.load(Relaxed) != 0 {
        looked(c);
    }
}

fn looked(c: &Compiled) {
    let left = c.seen.look.load(Relaxed) - 1;
    c.seen.look.store(left, Relaxed);
    // (A bypass that was taken back judges every code again when it is due.)
    if left == 0 && c.program.bypassed() && !hot(c, &mut HashMap::new()) {
        chill(c);
    }
}

// `c` holds no region and no clone under it does: cold, with its clones
// (they are entered from its frames alone).
fn chill(c: &Compiled) {
    let new = !c.cold.swap(true, Relaxed) || c.seen.owed.load(Relaxed) != 0;
    c.seen.reset();
    if new {
        c.plan().prep.clones.values().for_each(|cl| chill(&cl.compiled));
    }
}

/// What the cold bypass decided and saw, one row per code and clone the
/// executor ran: (qualname, clone depth, the call sites that lead to a
/// clone, whether its frames run on CPython, whether the frames they run
/// are not asked either, whether it was planned, how many regions,
/// trainings and spans with regions its plan has, whether the executor ran
/// a frame under it in the last call it was watched in). Reads only.
#[pyfunction]
pub fn _cfg_cold() -> Vec<(String, u32, String, bool, bool, bool, usize, bool)> {
    registered()
        .into_iter()
        .map(|c| {
            let cfg = &c.plan().prep.cfg;
            let spans = cfg.spans.iter().filter(|s| !s.state.off.load(Relaxed) && !s.state.regions.is_empty()).count();
            let path = c.path.iter().map(|(q, l)| format!("{q}:{l}")).collect::<Vec<_>>().join(" > ");
            let s = &c.seen;
            let loud = s.loud_at.load(Relaxed) != 0 && s.loud_at.load(Relaxed) == s.seen_at.load(Relaxed);
            let regions = cfg.regions.len() + cfg.trainings.len() + spans;
            (c.qualname.clone(), c.depth, path, c.cold.load(Relaxed), s.deep.load(Relaxed), c.auto_optimized.load(Relaxed), regions, loud)
        })
        .collect()
}

/// How many frames the frame hook decided who runs, in the process: the
/// frames entered while the executor was on their thread. A frame under
/// deep cold code is none of them.
#[pyfunction]
pub fn _cfg_frames_asked() -> u64 {
    ASKED.load(Relaxed)
}
