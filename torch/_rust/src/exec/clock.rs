//! The executor's clock: what a region's entries cost the host.
//!
//! A region is entered at one place (region.rs, Variant::enter), which
//! does three things in order: it asks everything a call must pass (the
//! variant's facts and checks, the thread's state, the tensors' keys, what
//! the trace read), it calls the region's function, and it hands out the
//! results (the outputs made, the writes made again). The clock is read at
//! those boundaries, always, and each region keeps the sums:
//!   runs      entries whose function was called and did not turn the call
//!             away (it returned results, or raised: the function counts
//!             such a call as a run too where its graph is not repeatable)
//!   check_ns  of those entries: from the entry's first instruction to the
//!             call of the function (to the end of the comparison the
//!             function asked for, where the entry left it to the function:
//!             region.rs, THE RUN AHEAD)
//!   call_ns   of those entries: from there to the results handed out
//!   turned_away     every other entry: a variant that was asked and
//!                   turned the call away, by any of its checks or by its
//!                   function. (More than the misses of a region's row: a
//!                   variant that was asked and passed over for another
//!                   counts here too.)
//!   turned_away_ns  what those took, whole
//!
//! INTERFACE. `Clock` (one per variant, made by the tracer with the
//! region's record and read from there: `read`); `Clock::enter` gives the
//! entry's `Entry`, which the entry tells when its checks are passed
//! (`checked`) and when the function turned the call away after all
//! (`turned_away`); what an entry was is added when its `Entry` is dropped,
//! which is when Variant::enter returns, by whichever way.
//!
//! GUARANTEES. An entry that runs reads the clock three times and adds to
//! three counters; one that is turned away reads it twice and adds to two.
//! No lock, no allocation, no cell of the thread, no call of Python, and
//! nothing an entry decides by: a region does what it did. The sums are
//! atomics that are only added to, so entries of two threads lose nothing.
//! THE DEFAULT for a way out of the entry that nobody listed is "turned
//! away": only an entry that said `checked` and did not take it back is a
//! run.
//!
//! NOT MEASURED: the place's search for the variant to ask
//! (Variants::candidate), the executor's work between regions, and
//! anything a device does after the function returned.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use pyo3::prelude::*;

#[pyclass(frozen, module = "torch._rust")]
#[derive(Default)]
pub struct Clock {
    runs: AtomicU64,
    check_ns: AtomicU64,
    call_ns: AtomicU64,
    turned_away: AtomicU64,
    turned_away_ns: AtomicU64,
}

#[pymethods]
impl Clock {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// (runs, check_ns, call_ns, turned_away, turned_away_ns): the sums so
    /// far (see exec/clock.rs).
    fn read(&self) -> (u64, u64, u64, u64, u64) {
        let of = |n: &AtomicU64| n.load(Ordering::Relaxed);
        (of(&self.runs), of(&self.check_ns), of(&self.call_ns), of(&self.turned_away), of(&self.turned_away_ns))
    }
}

impl Clock {
    // An entry begins.
    #[inline]
    pub fn enter(&self) -> Entry<'_> {
        Entry { clock: self, began: Instant::now(), checked: None }
    }
}

// One entry of a region, from its first instruction to its return.
pub struct Entry<'a> {
    clock: &'a Clock,
    began: Instant,
    checked: Option<Instant>,
}

impl Entry<'_> {
    // Every check is passed: the function is called next.
    #[inline]
    pub fn checked(&mut self) {
        self.checked = Some(Instant::now());
    }

    // The function turned the call away.
    #[inline]
    pub fn turned_away(&mut self) {
        self.checked = None;
    }

    // The function made the last of the checks itself, at `at` (region.rs,
    // THE RUN AHEAD): what it did until then is the entry's checks.
    #[inline]
    pub fn checked_at(&mut self, at: Instant) {
        if self.checked.is_some() {
            self.checked = Some(at);
        }
    }
}

impl Drop for Entry<'_> {
    #[inline]
    fn drop(&mut self) {
        let end = Instant::now();
        let ns = |from: Instant, to: Instant| to.duration_since(from).as_nanos() as u64;
        let add = |n: &AtomicU64, by: u64| n.fetch_add(by, Ordering::Relaxed);
        match self.checked {
            Some(checked) => {
                add(&self.clock.runs, 1);
                add(&self.clock.check_ns, ns(self.began, checked));
                add(&self.clock.call_ns, ns(checked, end));
            }
            None => {
                add(&self.clock.turned_away, 1);
                add(&self.clock.turned_away_ns, ns(self.began, end));
            }
        }
    }
}
