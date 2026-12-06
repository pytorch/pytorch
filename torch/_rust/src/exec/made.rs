// The containers, the iterators and the objects a traced run made.
//
// A region hands back a list, dict or set that was there before its trace
// as the object it is, and builds one that its run made anew on every call
// (torch._rust_inductor's _held and _template). The reads cannot tell the
// two apart: a run reads what it made (its length, an item, all of it) as it
// reads anything else. The same of an iterator: one that was there before is
// the program's, with its position, and one the run made is made again over
// what it is over. And of an object a region can make again from its fields
// (a dataclass instance): the one a global holds is the program's, the one
// the run constructed is the run's.
//
// What it is given
//   - by the executor (run.rs): every instruction that the traced body, or
//     a frame under it, is about to run, with its place (a code and a code
//     unit) and its operands; every single result of such an instruction,
//     once it is in its slot; and every cell such an instruction makes or
//     stores into;
//   - by reads.rs: when a trace begins and ends, and where it gives up.
// What it guarantees
//   - is(o) is true for a list, dict or set only if an instruction of the
//     run constructed it: a build instruction (a display, a comprehension),
//     a call of a class that gave an object of exactly that class, a call of
//     one of the callables that return a new container (super::makers), a
//     slice of an exact list, or an operator between exact builtin
//     containers that is not in place; and only if nothing but the slot
//     referred to the result at that moment;
//   - is(o) is true for an iterator only if the run made it: GET_ITER or
//     iter() of an object whose class iterates by the C code of a list, a
//     tuple, a dict, a dict view or a range (which gives a new iterator on
//     every call), with nothing but the slot referring to it; a zip or an
//     enumerate object that a call of its class gave; and the iterator
//     inside one of those over an argument of such a class;
//   - is(o) is true for any other object only if a call of its class under
//     the run gave it, and the class is one of Python whose objects `object`
//     allocates and `type` hands out: such a call gives a new object every
//     time (its __init__ ran under the run, whose records refer to the
//     object by then: no count is asked); or a call of `object.__new__`
//     itself gave it, an object of a class of Python with nothing but the
//     slot referring to it (what a `__new__` written in Python makes by
//     `super().__new__(cls)`: the C code allocates a new object every
//     time, and what the `__new__` then hands out is seen where it is
//     stored into or handed on, as any object);
//   - anew(o) is true only if is(o) and a region can make such an object
//     again: not for an object that a call of `object.__new__` itself gave
//     (what stands around that call, a __new__ written in Python or a
//     second constructor, is not what a call of the class does);
//   - every object of a class that the run makes is a read of what the
//     class has under __del__ (reads.rs): a region makes none of them, so
//     none dies on its runs, and a class that is given a finalizer later is
//     not the class that was traced;
//   - new_instance(o) is true only if o is such an object AND still the one
//     that call gave. It is told by a weak reference taken when the call
//     returned (which keeps nothing alive and runs nothing when the object
//     dies); an object of a class that takes none is never one;
//   - own_cell(c) is true for a cell the run made or stored into: what it
//     holds is the run's, not something that was there before. It is false
//     for every cell that was there before the run and that the run did not
//     store into (see A CELL IS NAMED BY ITS ADDRESS);
//   - stores(o) gives the instructions that dropped.rs was told store into
//     the object `o`, as (code, code unit): what the object is (one the run
//     made, one that was there before) is not said by it.
//   - NO ANSWER IS BY AN ADDRESS ALONE. An object that dies leaves its
//     address to the next one of its size: the `__dict__` C code makes for
//     an older object when it is first asked for, a list, a tuple. So every
//     address in `objects` and `stores` stands for ONE object for as long as
//     the record has it, in one of two ways:
//       - HELD: the record owns a reference to the object (a list, a dict,
//         a set, an iterator, what a store went into, an object of a class
//         that takes no weak reference and has no finalizer), so that it
//         cannot die and nothing else can be at its address;
//       - WEAK: an object a call of its class made, of a class that takes
//         a weak reference, is named by that reference, and is(o) asks it:
//         one that died is not there, whatever is at its address now,
//         and its entry is none: the next object named at that address
//         is held like any other (naming and holding are one step).
//     An object is held by ONE reference, however often it is named. An
//     object of a class with a finalizer is not named, and the trace gives
//     up where the run makes one (see WHEN A DEATH RUNS CODE).
//   - A CELL IS NAMED BY ITS ADDRESS, AND NOT HELD. A reference to a cell
//     holds what the cell holds: an object the run puts into a cell and
//     lets go of with it would live as long as the record's reference. The
//     one question about a cell, own_cell, is asked of a cell the run read.
//     An address the record has is that of the cell it named, or of a cell
//     that took the place of one that died: one made after the trace began,
//     which was not there before the run either. So own_cell can only err
//     by saying "the run's" of a cell that was made under the run and that
//     the record was not told of, and what was read from that cell then
//     leads nowhere: a refusal, never a region.
//   - WHAT THE PROGRAM DROPPED IS LET GO OF BY A SWEEP. The record keeps no
//     account of who refers to what. ONE rule lets go: an object the run
//     made whose reference count is one is nobody's but the record's, so
//     the program has dropped it. A sweep (`sweep`) takes every such entry
//     it looks at out with all the record has under its address (`forget`:
//     nothing answers for an address whose object is gone; reads.rs is
//     told), and then drops the reference, until a pass lets go of nothing
//     (what only a dropped list held is the record's alone once the list is
//     gone): the newest entries first, then the other way round, and so on.
//     An object that a store was taken into and that the run did not make
//     stays until the gate (what becomes of that store is asked at the
//     trace's end, dropped.rs). A sweep runs between two instructions of
//     the run, and
//       1. in front of an instruction at a place (a code and a code unit)
//          that handed back THRESHOLD bytes or more of new memory the last
//          time the run ran it; and in front of the next instruction once
//          the new memory that other places handed back since the last
//          sweep totals THRESHOLD, or a place has handed back that much
//          for the first time;
//       2. in front of the next instruction once the record holds twice
//          the entries the last sweep left, and ENTRIES at least;
//       3. in front of the next instruction once the process's resident
//          memory, read every SAMPLE instructions, is RESIDENT above what
//          it was at the first reading behind the last sweep plus what was
//          heard since (memory that has no size to read: see THE BOUND);
//       4. where the body of the trace is over, in front of the tracer's
//          own work. What is held then is parked (`settled`, parked.rs: the
//          ledger counts it as let go of) and dropped at the trace's gate,
//          in the order taken; a trace that never settles parks it where it
//          ends (`clear`).
//     Nothing else lets go of what this record holds. New memory is what
//     `told` hears: the result of an instruction that nothing but its slot
//     refers to: a tensor that shares no memory with an operand, by the
//     bytes its elements span; such tensors in a short tuple or list that
//     a call of C code returned; a `bytes`, a `bytearray` or a `str`, by
//     its size; a list or a tuple, by its own places. (The operator log
//     hears more, but its window is closed where a trace is abandoned, and
//     the record lives on to the trace's end.)
//   - GENERATIONS. Every entry of the three records (below) carries the
//     number of sweeps the trace had made when it was recorded. Sweep
//     number s looks at the entries of the last FRESH * 2^z sweeps, z the
//     number of zero bits s ends in: every sweep at those recorded since
//     FRESH sweeps ago, every second one at twice as far back, every
//     fourth at four times, and all of them at a power of two. An entry
//     that outlived A sweeps is looked at again within A / 8 sweeps (the
//     next one, up to 15), and FRESH + 8 * log2(S / FRESH) times in S
//     sweeps. An entry that is not looked at stays, with what it holds:
//     the count below is of the references of the entries looked at,
//     so an object that an older entry also refers to has a count left
//     and stays too. The sweep where the body is over looks at every
//     entry.
//   - THE BUDGET. The sweeps of a trace look at no more than LOOKS entries
//     for each instruction its run has made, one more for every BYTES
//     bytes of new memory the run was heard to make (an instruction that
//     makes memory takes the time of many), and ALLOWANCE more (an entry
//     of this record and a reference of the other two each count one;
//     nothing else is charged to it). A sweep that is due when that is
//     used up waits: it is asked for again in front of the next
//     instruction. The sweep where the body is over is outside it (one
//     look at each entry of a trace). All of these are counts of the run
//     itself: which sweeps a trace makes does not depend on the time
//     anything takes. NO RESULT OF A TRACE DEPENDS ON WHICH SWEEPS IT
//     MADE: the last one looks at everything, and what an earlier one
//     let go of the last one would have, up to ROUNDS rounds of it (below)
//     (TORCH_RUST_SWEEP=last makes only that one, =every one in front of
//     every instruction, =judged keeps a reference more to all that a
//     sweep names: for tests).
//   - THE BOUND. Beyond what the program holds, the traced call keeps alive
//     what the program dropped since the last sweep that looked at it.
//     For what was made within the last FRESH sweeps that is nothing
//     where a place that makes THRESHOLD or more at once runs again (the
//     sweep is in front of it), and anywhere else less than THRESHOLD and
//     what one instruction hands back. For an entry that outlived A
//     sweeps it is what A / 8 more sweeps take. NOT COVERED: memory that
//     has no size to read (a numpy array, a buffer made in C, a tensor
//     that C code makes and keeps in something else, the several results
//     of one instruction): the resident reading catches it SAMPLE
//     instructions late at most, which bounds no bytes; the first time a
//     place makes THRESHOLD or more at once, which is swept behind it; a
//     sweep that waits for the budget; a reference cycle (below); and
//     what THE THREE RECORDS do not let go of.
//   - THE THREE RECORDS. A trace has two more records that own references
//     to the program's objects: what the run wrote (writes.rs: a write's
//     target, what it stored, what the store replaced; and the log of the
//     writes that reads.rs keeps, wrote.rs) and what it read (reads.rs: the
//     object an entry was read from, the object an entry expects to find).
//     The same rule holds for all three, at the same sweeps: AN OBJECT THAT
//     NOBODY BUT THE THREE RECORDS REFERS TO is one the program has dropped,
//     and each record settles what it has of it there, as it would when the
//     body is over, and lets go (`Looked::rounds`; writes.rs and reads.rs say
//     an entry becomes and why that is what the end would have made of
//     it). "Nobody but the records" is a count that writes nothing
//     (alone.rs): the references of the entries looked at are found by
//     walking the records themselves (`owns` of each: a reference is named
//     where a record owns it and nowhere else), put side by side, and an
//     object is such when its reference count is the number of times they
//     name it, or one more where this record holds it. A reference the
//     walk does not reach (an entry not looked at, a record that is
//     borrowed, a table nobody listed) leaves the count short, and the
//     object stays. Nothing is kept between two sweeps and no address
//     stands for an object in the count. A round of the sweep is this
//     record's own passes (what only it holds) and then one pass over the
//     other two; what a round let go of may be all that held another
//     object (a container goes, and what only it held goes in the next
//     round), so rounds follow until one lets nothing go, ROUNDS at most.
//     With no trace (the call-list recorder alone) the other two records
//     are not swept, and it would free nothing if they were: what a
//     recorded run produced is held by the recorder's own table as well
//     (calls/origins.rs), which no sweep asks. A container such a run
//     dropped stays until the recorder lets go of it: where the run makes
//     the next one, one turn of a loop late.
//   - A REFERENCE CYCLE STAYS UNTIL THE TRACE IS OVER. A made container
//     on a reference cycle (`ctx = {"t": t, "get": lambda: ctx}`, dropped)
//     never has only the records' count, and a record's reference keeps
//     the interpreter's collector from it: the cycle, and all that only it
//     holds, stays for as long as the traced call runs and goes at the
//     trace's gate, where the collector finds it. A loop that makes and
//     drops one a turn holds every turn's until the call is over. The
//     engine has no rule of its own for what nothing reaches: such a rule
//     costs a walk of all that the records reach, and what it finds while
//     a body runs depends on when the interpreter's collector runs. The
//     engine registers nothing with the collector and reads none of its
//     lists.
//     NOT LET GO OF by the count, by the record and the field that holds
//     it: an object
//     that an entry of the reads expects to FIND in something that lives
//     and that the run did not make (reads.rs Item.value, Whole.items,
//     Read.value: that entry is a check of the region, which names the
//     object; at most one object per item read); a key, and a member a set
//     was given or lost (writes.rs Write.args, wrote.rs Wrote.key: they are
//     the write); the target of a store that dropped.rs keeps; a chain of
//     objects each held only by the one before, beyond ROUNDS links per
//     sweep (a round counts every reference of the other two records
//     again: rounds without a bound are the chain's length times that);
//     and what a record parked.rs keeps holds.
//   - WHAT A SWEEP ASKS OF THE INTERPRETER. A sweep, while a body runs
//     and behind it, calls nothing of the interpreter that can run code of
//     the program's or tell the program anything, until it lets go; and
//     it lets go behind a count, never inside one. All it calls:
//       the count (alone.rs `alone`; `references`, writes.rs `owns`,
//         reads.rs `owns`): Py_REFCNT and Py_TYPE, fields of an object's
//         header, over the engine's own tables.
//       the other two records (writes.rs `swept`, `stored_over`, reads.rs
//         `swept`, `forgot`, wrote.rs `forget`): the engine's own tables,
//         by address and token; Py_TYPE and a class's tp_name; and, for
//         the target of a recorded attribute store, PyObject_GenericGetDict
//         (`holder`): C code that reads the object's own dict slot and
//         asks no `__getattr__`. It may make that dict.
//       the pending exception (`Sweeping`): PyErr_GetRaisedException and
//         PyErr_SetRaisedException, fields of the thread.
//       the resident reading (`resident`): read(2) and lseek(2) on a
//         descriptor the engine opened itself with open(2), not through
//         Python's `open` (which tells the hooks).
//     It asks nothing of the interpreter's collector (`gc.get_objects`,
//     `gc.get_referrers` and `gc.get_referents` would tell the hooks of
//     sys.addaudithook, which are code of the program's) and has no entry
//     among its callbacks.
//     None of these tells a hook of the program's anything, runs a
//     finalizer or the callback of a weak reference, or starts a
//     collection: CPython 3.12 starts one only where its loop looks at
//     what is pending, and an object made meanwhile is counted towards
//     the next.
//     THE LETTING GO is where code of the program's can run (the
//     finalizer of what went, the callback of a weak reference to it): a
//     Py_DECREF of a reference the engine owns, in `passes` (an entry at
//     a time, nothing borrowed, the next look made afresh) and in
//     `settle`; each behind the count that named the object and in front
//     of the next count, under `Releasing` (foreign.rs): a frame entered
//     there is one that no instruction called, and the trace is no region.
//   - WHAT IT COSTS. Per instruction of the run: two counters, a look at
//     three flags (and, once a place is known to make THRESHOLD at once,
//     at the map of such places), whether it is a store (of a call:
//     whether its callee is a recorded writer), and whether a result that
//     is a new object is a tensor, a `bytes`, a `str`, a list or a tuple;
//     every SAMPLE instructions one reading of resident memory. A
//     sweep is one pass over the entries it looks at (GENERATIONS) and one
//     more for each pass that let something go, within THE BUDGET.
//   - WHEN A DEATH RUNS CODE. Nothing is promised about the moment at which
//     a finalizer or the callback of a weak reference runs inside a call.
//     A trace gives up where an instruction SHOWS it an object of a class
//     with a finalizer (`dies_aloud`; under the call-list recorder, with no
//     trace, nothing is asked: it stops at the frame such a death runs): the run makes one by calling its
//     class; a display builds one into a list, dict or set; an attribute or
//     item store, an append or add of a comprehension, or a call of one of
//     the recorded writers stores one, or stores into one. A trace that
//     gives up (reads.rs `gives_up`) is no region, its records let go of
//     all they hold there, and nothing is named until it is over: what the
//     run drops from there on dies where the run drops it. An object that
//     no such instruction shows (one from before the call inside a tuple or
//     a closure, one that C code made or put somewhere) is not seen: where
//     the record held what led to it, it dies at a sweep or at the gate,
//     and the frame it runs there makes the trace no region (foreign.rs).
// What it may not assume
//   - that a container for which is(o) is false was there before: one that
//     came about any other way (C code that keeps what it makes in something
//     else, as a defaultdict does for a missing key; an item an iterator
//     gave; a starred target) is neither made nor known, and a region that
//     hands it on is refused;
//   - that an instruction's result is new because nothing else refers to
//     it: a call that takes an item OUT of a container that was there before
//     (pop, popleft, next) gives an old object with one reference. The rule
//     is by what the instruction or the callee is, and the count only
//     narrows it;
//   - that GET_ITER or iter() gives a new iterator: of an iterator it gives
//     the iterator itself, and a class's own __iter__ gives what it likes
//     (its frame is the run's, and what that makes is recorded there);
//   - that a call of a class gives a new object: a __new__ of the class or a
//     __call__ of its metaclass may hand out one that was there before (one
//     instance for all, a pool).

use crate::exec::cells::{Borrows, ThreadCell};
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::ffi::CStr;

use pyo3::ffi;
use pyo3::ffi::PyObject;

use super::ffi::tr_bound_function;
use crate::bindings::ffi as tffi;
use crate::cfg::ir::Op;
use crate::cfg::opcodes;
use super::locks::Once;

// How much new memory, in bytes, makes a sweep due.
const THRESHOLD: usize = 8 << 20;
// The entries below which their number makes no sweep due.
const ENTRIES: usize = 256;
// The rounds of one sweep (see THE THREE RECORDS).
const ROUNDS: usize = 64;
// The sweeps that look at an entry without a gap (see GENERATIONS).
const FRESH: u64 = 16;
// The entries the sweeps may look at for each instruction of the run, the
// bytes of new memory heard that pay for one more, and the entries before
// any (see THE BUDGET).
const LOOKS: u64 = 16;
const BYTES: u64 = 256;
const ALLOWANCE: u64 = 1 << 16;
// The instructions between two readings of resident memory, what a reading
// counts in looks, and the growth that makes a sweep due.
const SAMPLE: u32 = 1024;
const READING: u64 = 512;
const RESIDENT: usize = 16 << 20;

#[derive(Default)]
struct Made {
    // Containers, iterators and objects of classes.
    objects: HashSet<usize>,
    cells: HashSet<usize>,
    // A weak reference to each object a call of its class made, by address
    // (see new_instance).
    instances: HashMap<usize, pyo3::Py<pyo3::PyAny>>,
    // The stores taken for the run's own (dropped.rs), by the address of
    // what each stores into: (code, code unit).
    stores: HashMap<usize, Vec<(usize, u32)>>,
    // Of `objects`: those a call of `object.__new__` itself gave (see anew).
    newed: HashSet<usize>,
    // One reference to every object that `objects` or `stores` has by its
    // address and that `instances` does not name (see the head), in the
    // order taken, each with the sweeps made when it was taken.
    held: Vec<(pyo3::Py<pyo3::PyAny>, u32)>,
    // How many were held behind the last sweep.
    left: usize,
    // The places that handed back THRESHOLD or more of new memory the last
    // time the run ran them; true: a sweep ran in front of the run of it
    // that is in flight, or of its last one.
    big: HashMap<(usize, u32), bool>,
}

// How the sweeps of a process are scheduled (TORCH_RUST_SWEEP, for tests:
// see THE BUDGET).
#[derive(Clone, Copy, PartialEq)]
enum Knob {
    Usual,
    Last,
    Every,
    // Every object a sweep names is kept for the test that asks whether
    // it was right (see _sweep_judged).
    Judged,
}

// What the sweeps of this thread did, so far (see _sweep_stats).
#[derive(Clone, Copy, Default)]
struct Stats {
    sweeps: u64,
    whole: u64,
    waited: u64,
    looks: u64,
    let_go: u64,
    stored_over: u64,
    readings: u64,
    by_resident: u64,
    // Of the trace that ended last: its sweeps, its run's instructions,
    // the looks of its sweeps but the one behind the body, the most of
    // one of them, and the bytes its run was heard to make.
    trace: [u64; 5],
}

thread_local! {
    static MADE: ThreadCell<Made> = ThreadCell::new(Made::default());
    // The new memory, in bytes, that instructions at places not in `big`
    // handed back since the last sweep; and at any place.
    static SINCE: Cell<usize> = const { Cell::new(0) };
    static HEARD: Cell<usize> = const { Cell::new(0) };
    // A sweep is due in front of the next instruction of the run.
    static DUE: Cell<bool> = const { Cell::new(false) };
    // Whether `big` has a place.
    static BIG: Cell<bool> = const { Cell::new(false) };
    // The trace gave up where it was shown an object whose death runs code:
    // nothing is named until it is over.
    static QUIET: Cell<bool> = const { Cell::new(false) };
    // The sweeps of this thread, the entries they looked at and those they
    // let go of (see _made_swept).
    static SWEPT: Cell<(u64, u64, u64)> = const { Cell::new((0, 0, 0)) };
    // The sweeps of the trace on this thread, the instructions its run has
    // made and the entries its sweeps have looked at (GENERATIONS, THE
    // BUDGET).
    static SWEEPS: Cell<u64> = const { Cell::new(0) };
    static INSTRS: Cell<u64> = const { Cell::new(0) };
    static LOOKED: Cell<u64> = const { Cell::new(0) };
    // The new memory, in bytes, that the run's instructions handed back
    // since the trace began.
    static TOLD: Cell<u64> = const { Cell::new(0) };
    // The instructions until the next reading of resident memory, and the
    // first reading behind the last sweep (0: none yet).
    static TICK: Cell<u32> = const { Cell::new(SAMPLE) };
    static LEVEL: Cell<usize> = const { Cell::new(0) };
    // A sweep runs on this thread.
    static SWEEPING: Cell<bool> = const { Cell::new(false) };
    static KNOB: Cell<Knob> = const { Cell::new(Knob::Usual) };
    static STATS: Cell<Stats> = const { Cell::new(Stats { sweeps: 0, whole: 0, waited: 0, looks: 0, let_go: 0, stored_over: 0, readings: 0, by_resident: 0, trace: [0; 5] }) };
    // The most looks of one sweep of the trace, but the one behind the
    // body.
    static MOST: Cell<u64> = const { Cell::new(0) };
    // The file resident memory is read from, with the process that opened
    // it and the size of a page.
    static STATM: ThreadCell<Option<(u32, std::fs::File, usize)>> = const { ThreadCell::new(None) };
    // What this thread's sweeps named, each by one more
    // reference, under TORCH_RUST_SWEEP=judged.
    static JUDGED: ThreadCell<Vec<pyo3::Py<pyo3::PyAny>>> = const { ThreadCell::new(Vec::new()) };
}

// A sweep named the objects at `gone` (alive: the records hold them):
// under TORCH_RUST_SWEEP=judged each is kept by one more
// reference, for the test that asks the interpreter whether they were right.
fn judged(gone: &HashSet<usize>) {
    if KNOB.get() == Knob::Judged {
        JUDGED.write(|kept| kept.extend(gone.iter().map(|at| unsafe { super::reads::own(*at as *mut PyObject) })));
    }
}

fn count(f: impl FnOnce(&mut Stats)) {
    let mut s = STATS.get();
    f(&mut s);
    STATS.set(s);
}

// A trace begins, or is over, on this thread. What the record still held
// is parked: it goes at the trace's gate (or, of a trace that never came
// to one, where the next begins).
pub fn clear() {
    let Made { held, instances, .. } = MADE.out();
    if INSTRS.get() > 0 {
        count(|s| s.trace = [SWEEPS.get(), INSTRS.get(), LOOKED.get(), MOST.get(), TOLD.get()]);
    }
    SINCE.set(0);
    HEARD.set(0);
    DUE.set(false);
    BIG.set(false);
    QUIET.set(false);
    SWEEPS.set(0);
    INSTRS.set(0);
    LOOKED.set(0);
    MOST.set(0);
    TOLD.set(0);
    TICK.set(SAMPLE);
    LEVEL.set(0);
    KNOB.set(match std::env::var_os("TORCH_RUST_SWEEP").as_deref().and_then(|v| v.to_str()) {
        Some("last") => Knob::Last,
        Some("every") => Knob::Every,
        Some("judged") => Knob::Judged,
        _ => Knob::Usual,
    });
    if !held.is_empty() {
        super::parked::park(held.into_iter().map(|(o, _)| o).collect::<Vec<_>>());
    }
    // (Weak references without a callback: nothing runs.)
    drop(instances);
}

// The body of the trace on this thread is over. From here on the record's
// own references are counted as let go of (parked.rs), so that what the
// trace judges by a count is judged as if the run's temporaries had died
// where the run dropped them; the objects live until the gate, and the
// addresses stay theirs until `clear`.
pub fn settled() {
    let held = MADE.write(|m| std::mem::take(&mut m.held)).unwrap_or_default();
    DUE.set(false);
    if !held.is_empty() {
        super::parked::park(held.into_iter().map(|(o, _)| o).collect::<Vec<_>>());
    }
}

// The sweeps the trace on this thread has made: what an entry of a record
// is stamped with (see GENERATIONS).
pub(super) fn clock() -> u32 {
    SWEEPS.get().min(u32::MAX as u64) as u32
}

impl Made {
    // Whether the record holds the object at `at`.
    fn holds(&self, at: usize) -> bool {
        self.stores.contains_key(&at) || (self.objects.contains(&at) && !self.instances.contains_key(&at))
    }

    // Whether the run made the object at `at`: that object, not another at
    // its address.
    fn made(&self, at: usize) -> bool {
        self.objects.contains(&at) && self.instances.get(&at).is_none_or(|w| unsafe { ffi::PyWeakref_GetObject(w.as_ptr()) } as usize == at)
    }

    // The record names `o` by its address from here on, and holds it. (Asked
    // BEFORE `o` is put into `objects` or `stores`: see holds.)
    unsafe fn hold(&mut self, o: *mut PyObject) {
        if !self.holds(o as usize) {
            self.held.push((super::reads::own(o), clock()));
            if self.held.len() >= ENTRIES.max(2 * self.left) {
                DUE.set(true);
            }
        }
    }

    // Takes all the record has under `at` out of it, if the run made the
    // object there: Err where it did not (see the head), else the weak
    // reference that named it, to let go of behind the borrow.
    fn forget(&mut self, at: usize) -> Result<Option<pyo3::Py<pyo3::PyAny>>, ()> {
        if !self.made(at) {
            return Err(());
        }
        self.objects.remove(&at);
        self.newed.remove(&at);
        self.stores.remove(&at);
        Ok(self.instances.remove(&at))
    }
}

// Whether code of the program's runs when `o` itself dies: its class has a
// finalizer. (A weak reference with a callback is not asked for: the call
// that makes one ends a traced block, so no object the run made has one,
// and an object from before the run that something watches so is as any
// other: torch keeps the functions that dispatch on a flag in a
// WeakKeyDictionary, and every block that calls one names it.)
unsafe fn dies_aloud(o: *mut PyObject) -> bool {
    !o.is_null() && ((*ffi::Py_TYPE(o)).tp_finalize.is_some() || (*ffi::Py_TYPE(o)).tp_del.is_some())
}

// Lives while a sweep runs on this thread: with the exception the body
// raised, if the sweep is the one behind a body that raised. A sweep asks
// the interpreter for an object's `__dict__` (writes.rs `holder`), which is
// asked with no exception set; the body's is put back where the sweep is
// over.
struct Sweeping(*mut PyObject);

impl Drop for Sweeping {
    fn drop(&mut self) {
        SWEEPING.set(false);
        if !self.0.is_null() {
            unsafe { ffi::PyErr_SetRaisedException(self.0) };
        }
    }
}

// The entries of this record that a sweep looks at, in the order taken
// (None: let go of), and what it has counted: the entries looked at, the
// entries let go of, the looks at the other two records.
struct Looked {
    held: Vec<Option<(pyo3::Py<pyo3::PyAny>, u32)>>,
    looked: u64,
    gone: u64,
    spent: u64,
}

impl Looked {
    // This record's own passes: every entry looked at whose reference count
    // is one is forgotten and let go of, the newest first, then the other
    // way round, until a pass finds none.
    fn passes(&mut self) {
        let mut newest_first = true;
        loop {
            let before = self.gone;
            for k in 0..self.held.len() {
                let i = if newest_first { self.held.len() - 1 - k } else { k };
                let Some((o, _)) = &self.held[i] else { continue };
                self.looked += 1;
                if unsafe { ffi::Py_REFCNT(o.as_ptr()) } != 1 {
                    continue;
                }
                let at = o.as_ptr() as usize;
                if let Some(Ok(weak)) = MADE.write(|m| m.forget(at)) {
                    super::reads::forgot(at);
                    self.gone += 1;
                    drop(weak);
                    self.held[i] = None;
                }
            }
            if self.gone == before {
                break;
            }
            newest_first = !newest_first;
        }
    }

    // The rounds of a sweep (see the head, THE THREE RECORDS) over the
    // entries stamped `from` or later.
    fn rounds(&mut self, from: u32, records: bool) {
        for _ in 0..ROUNDS {
            self.passes();
            if !records || QUIET.get() {
                break;
            }
            let mut refs = references(from);
            self.spent += refs.len() as u64;
            // (Default: one more reference is somebody else's, and the
            // object stays.)
            let gone: HashSet<usize> = MADE.read(|m| super::alone::alone(&mut refs, |at| m.holds(at))).unwrap_or_default().into_iter().collect();
            judged(&gone);
            if gone.is_empty() || !self.settle(from, &gone) {
                break;
            }
        }
    }

    // The other two records settle what they have of the objects at
    // `gone`, which nobody but the three records refers to: whether
    // something went.
    fn settle(&mut self, from: u32, gone: &HashSet<usize>) -> bool {
        let (tokens, writes) = super::writes::swept(from, gone);
        let (reads, purged) = super::reads::swept(from, gone, &tokens);
        self.spent += purged;
        writes + reads > 0
    }
}

// Every reference the other two records of the thread own in their entries
// stamped `from` or later, one address per reference.
fn references(from: u32) -> Vec<usize> {
    let mut refs: Vec<usize> = vec![];
    let mut own = |o: *mut PyObject| {
        // (A number, a str, None: nothing a sweep would free.)
        if unsafe { !super::reads::exact_value(o) } {
            refs.push(o as usize);
        }
    };
    super::writes::owns(from, &mut own);
    super::reads::owns(from, &mut own);
    refs
}

// THE SWEEP (see the head): every object the run made that the record alone
// refers to, among the entries this sweep looks at, is forgotten and then
// let go of, until a pass finds none; then the other two records let go of
// what nobody but the three refers to, and so on while a round lets
// something go. Each death comes with nothing of the record borrowed; what
// code that a death runs names meanwhile is held like anything else, and
// asked by the next sweep (no sweep runs under a sweep). Called between two
// instructions of the run; `last`: where the body is over.
pub fn sweep(last: bool) {
    if SWEEPING.replace(true) {
        return;
    }
    let _sweeping = Sweeping(unsafe { ffi::PyErr_GetRaisedException() });
    // (Used up: the sweep stays due.)
    if !last && KNOB.get() != Knob::Every && LOOKED.get() > LOOKS * INSTRS.get() + TOLD.get() / BYTES + ALLOWANCE {
        DUE.set(true);
        count(|s| s.waited += 1);
        return;
    }
    DUE.set(false);
    SINCE.set(0);
    HEARD.set(0);
    LEVEL.set(0);
    let records = super::reads::of_trace();
    let mut old = MADE.write(|m| std::mem::take(&mut m.held)).unwrap_or_default();
    if old.is_empty() && !records {
        return;
    }
    let number = SWEEPS.get() + 1;
    SWEEPS.set(number);
    // The entries looked at: those stamped `from` or later.
    let window = if last { u64::MAX } else { FRESH << number.trailing_zeros().min(32) };
    let from = number.saturating_sub(window).min(u32::MAX as u64) as u32;
    // (A frame that a death runs here is one no instruction called: the
    // trace is no region, foreign.rs.)
    let _releasing = super::foreign::Releasing::start();
    let counts = !old.is_empty();
    let young = old.split_off(old.partition_point(|(_, stamp)| *stamp < from));
    let mut all = Looked { held: young.into_iter().map(Some).collect(), looked: 0, gone: 0, spent: 0 };
    all.rounds(from, records);
    let over = if records && !QUIET.get() { super::writes::stored_over(from, last) } else { 0 };
    // What is left goes back in front of what was named meanwhile. (Where
    // the trace gave up under a death, the record has nothing: `quiet`.
    // Where the cell is refused, what is left goes to the gate.)
    old.extend(all.held.into_iter().flatten());
    let mut held = Some(old).filter(|_| !QUIET.get());
    MADE.write(|m| {
        let named = std::mem::replace(&mut m.held, held.take().unwrap_or_default());
        m.held.extend(named);
        m.left = m.held.len();
    });
    if let Some(held) = held.filter(|h| !h.is_empty()) {
        super::parked::park(held.into_iter().map(|(o, _)| o).collect::<Vec<_>>());
    }
    if !last {
        LOOKED.set(LOOKED.get() + all.looked + all.spent);
        MOST.set(MOST.get().max(all.looked + all.spent));
    }
    count(|s| {
        s.sweeps += 1;
        s.whole += u64::from(from == 0);
        s.looks += all.looked + all.spent;
        s.let_go += all.gone;
        s.stored_over += over as u64;
    });
    let (sweeps, a, b) = SWEPT.get();
    SWEPT.set(if counts { (sweeps + 1, a + all.looked, b + all.gone) } else { (sweeps, a, b + all.gone) });
}

// The resident memory of the process, in bytes: None where it cannot be
// read (no such file, a line that is not as expected).
fn resident() -> Option<usize> {
    use std::io::{Read, Seek};
    STATM
        .write(|statm| {
            let me = std::process::id();
            if statm.as_ref().is_none_or(|(process, _, _)| *process != me) {
                // (AT_PAGESZ of the auxiliary vector: pairs of words.)
                let word = std::mem::size_of::<usize>();
                let page = std::fs::read("/proc/self/auxv").ok().and_then(|v| v.chunks_exact(2 * word).map(|c| (usize::from_ne_bytes(c[..word].try_into().unwrap_or_default()), usize::from_ne_bytes(c[word..].try_into().unwrap_or_default()))).find(|(key, _)| *key == 6).map(|(_, size)| size));
                *statm = std::fs::File::open("/proc/self/statm").ok().zip(page).map(|(file, page)| (me, file, page));
            }
            let (_, file, page) = statm.as_mut()?;
            let mut text = [0u8; 128];
            file.rewind().ok()?;
            let n = file.read(&mut text).ok()?;
            let pages: usize = std::str::from_utf8(&text[..n]).ok()?.split_ascii_whitespace().nth(1)?.parse().ok()?;
            Some(pages * *page)
        })
        .flatten()
}

// A reading of resident memory (see the head, trigger 3).
fn reading() {
    let Some(now) = resident() else { return };
    LOOKED.set(LOOKED.get() + READING);
    count(|s| s.readings += 1);
    let level = LEVEL.get();
    if level == 0 {
        LEVEL.set(now.max(1));
    } else if now > level + HEARD.get() + RESIDENT {
        DUE.set(true);
        count(|s| s.by_resident += 1);
    }
}

// The new memory, in bytes, that an instruction of the run handed back as
// its result `o`: a tensor that nothing but the slot refers to and that
// shares no memory with an operand, by what its elements span; and such
// tensors in a tuple or a list of 64 items at most that a call of C code
// returned.
unsafe fn new_memory(op: &Op, operands: &[*mut PyObject], o: *mut PyObject) -> usize {
    let tensor = |t: *mut PyObject| -> usize {
        let p = if ffi::Py_REFCNT(t) == 1 { tffi::tensor_by_type(t as usize) } else { std::ptr::null() };
        let mut span = tffi::TensorSpan::default();
        if p.is_null() || !tffi::tensor_span(&*p, &mut span) {
            return 0;
        }
        let shares = |x: &*mut PyObject| {
            let q = if x.is_null() { std::ptr::null() } else { tffi::tensor_by_type(*x as usize) };
            let mut storage = 0;
            !q.is_null() && tffi::tensor_home(&*q, &mut storage) != 0 && storage == span.storage
        };
        if operands.iter().any(shares) { 0 } else { span.high - span.low }
    };
    let callee = match op {
        Op::Call { .. } if operands.len() >= 2 => operands[if operands[0].is_null() { 1 } else { 0 }],
        _ => std::ptr::null_mut(),
    };
    let (tuple, list) = (ffi::PyTuple_Check(o) != 0, ffi::PyList_CheckExact(o) != 0);
    if callee.is_null() || ffi::PyCFunction_Check(callee) == 0 || !(tuple || list) {
        return tensor(o);
    }
    if (if tuple { ffi::PyTuple_GET_SIZE(o) } else { ffi::PyList_GET_SIZE(o) }) > 64 {
        return 0;
    }
    let mut items = vec![];
    super::parked::owned(o, &mut items);
    items.into_iter().map(tensor).sum()
}

// The instruction at `place` handed back `bytes` of new memory.
fn told(place: (usize, u32), bytes: usize) {
    HEARD.set(HEARD.get() + bytes);
    TOLD.set(TOLD.get() + bytes as u64);
    if bytes == 0 {
    } else if bytes < THRESHOLD {
        SINCE.set(SINCE.get() + bytes);
        if SINCE.get() >= THRESHOLD {
            DUE.set(true);
        }
    } else if MADE.write(|m| m.big.insert(place, false)) != Some(Some(true)) {
        // (Not swept in front: the first time the place makes this much.)
        BIG.set(true);
        DUE.set(true);
    }
}

// The instruction `op` of the traced run is about to run at `place` on
// `operands`. The sweep that is due runs in front of it (see the head). And
// where the instruction puts a value into an object the run made, in the
// executor's sight, the value is asked whether its death runs code.
pub unsafe fn before(place: (usize, u32), op: &Op, operands: &[*mut PyObject]) {
    if QUIET.get() {
        return;
    }
    INSTRS.set(INSTRS.get() + 1);
    match TICK.get() {
        0 => {
            TICK.set(SAMPLE);
            reading();
        }
        left => TICK.set(left - 1),
    }
    // (A place that made THRESHOLD at once the last time it ran: swept in
    // front this time. One that was, and did not make as much since: no
    // longer.)
    let known = BIG.get()
        && MADE
            .write(|m| match m.big.get_mut(&place) {
                Some(swept) if !*swept => {
                    *swept = true;
                    true
                }
                Some(_) => {
                    m.big.remove(&place);
                    BIG.set(!m.big.is_empty());
                    false
                }
                None => false,
            })
            .unwrap_or(false);
    let callee = match op {
        Op::Call { .. } if operands.len() >= 2 => operands[if operands[0].is_null() { 1 } else { 0 }],
        _ => std::ptr::null_mut(),
    };
    let knob = KNOB.get();
    if knob != Knob::Last && (known || DUE.get() || knob == Knob::Every) {
        sweep(false);
    }
    // A store the executor sees: of an attribute or an item, an append or
    // an add of a comprehension, a call of one of the recorded writers.
    let stores = match op {
        Op::StoreAttr(_) | Op::Bytecode { opcode: opcodes::STORE_SUBSCR | opcodes::LIST_APPEND | opcodes::SET_ADD | opcodes::MAP_ADD, .. } => true,
        Op::Call { .. } => !callee.is_null() && super::writes::writes_call(callee),
        _ => false,
    };
    if stores && super::region::tracing() && operands.iter().any(|v| dies_aloud(*v)) {
        gives_up("stores an object, or stores into one,");
    }
}

// The trace on this thread was shown an object whose death runs code (see
// the head): it gives up.
fn gives_up(what: &str) {
    super::reads::gives_up(format!("it {what} whose death runs code of the program's (a finalizer): when such code runs inside a call is not a region's to say"));
}

// The trace on this thread gave up (reads.rs): the record lets go of all it
// holds here and names nothing more until the trace is over, so that what
// the run drops from here on dies where the run drops it.
pub fn quiet() {
    QUIET.set(true);
    DUE.set(false);
    let Made { held, instances, .. } = MADE.out();
    drop(instances);
    drop(held);
}

/// The sweeps of the record of what a traced run made, on this thread and
/// so far: ``(sweeps, entries looked at, entries let go of)``. A sweep is
/// one pass over the entries it looks at and one more for each pass that
/// let something go (exec/made.rs).
#[pyo3::pyfunction]
pub fn _made_swept() -> (u64, u64, u64) {
    SWEPT.get()
}

/// What the sweeps of a trace's records did on this thread, so far, by
/// name (exec/made.rs): ``sweeps``, those that looked at every entry
/// (``whole``), those that waited for the budget (``waited``), the entries
/// and references looked at (``looks``), the entries of the record of what
/// the run made that were let go of (``let_go``), the stores dropped
/// because the next write stored over them (``stored_over``), the readings
/// of resident memory and the sweeps they made due (``readings``,
/// ``by_resident``); and of the trace that ended last: its sweeps, its
/// run's instructions, the looks of its sweeps but the one behind the
/// body, the most of one of them and the bytes its run was heard to make
/// (``trace_sweeps``, ``trace_instructions``, ``trace_looks``,
/// ``trace_most``, ``trace_bytes``).
#[pyo3::pyfunction]
pub fn _sweep_stats() -> HashMap<&'static str, u64> {
    let s = STATS.get();
    HashMap::from([
        ("sweeps", s.sweeps),
        ("whole", s.whole),
        ("waited", s.waited),
        ("looks", s.looks),
        ("let_go", s.let_go),
        ("stored_over", s.stored_over),
        ("readings", s.readings),
        ("by_resident", s.by_resident),
        ("trace_sweeps", s.trace[0]),
        ("trace_instructions", s.trace[1]),
        ("trace_looks", s.trace[2]),
        ("trace_most", s.trace[3]),
        ("trace_bytes", s.trace[4]),
    ])
}

/// For the tests of a sweep's count inside a trace: the objects that the
/// sweeps of this thread judged to be the records' alone since the
/// last call, where the process runs with ``TORCH_RUST_SWEEP=judged`` (each
/// was kept by one more reference, which the list returned takes over: once
/// the trace is over nothing else is to refer to any of them).
#[pyo3::pyfunction]
pub fn _sweep_judged() -> Vec<pyo3::Py<pyo3::PyAny>> {
    JUDGED.out()
}

/// For the tests of a sweep's count (exec/alone.rs): the places in
/// ``owned`` of the objects that nobody but ``owned`` refers to, where the
/// list ``owned`` stands for a trace's records (it owns one reference for
/// each time it names an object, as a record does) and ``held`` for the
/// record of what the run made (one more reference to each object it
/// names).
#[pyo3::pyfunction]
#[pyo3(signature = (owned, held=None))]
pub fn _sweep_alone(owned: &pyo3::Bound<'_, pyo3::types::PyList>, held: Option<&pyo3::Bound<'_, pyo3::types::PyList>>) -> Vec<usize> {
    let items = |list: &pyo3::Bound<'_, pyo3::types::PyList>| -> Vec<usize> { (0..unsafe { ffi::PyList_GET_SIZE(list.as_ptr()) }).map(|i| unsafe { ffi::PyList_GET_ITEM(list.as_ptr(), i) } as usize).collect() };
    let places = items(owned);
    let made: HashSet<usize> = held.map(items).unwrap_or_default().into_iter().collect();
    let mut refs: Vec<usize> = places.iter().copied().filter(|o| unsafe { !super::reads::exact_value(*o as *mut PyObject) }).collect();
    let gone: HashSet<usize> = super::alone::alone(&mut refs, |at| made.contains(&at)).into_iter().collect();
    (0..places.len()).filter(|i| gone.contains(&places[*i])).collect()
}

unsafe fn container(o: *mut PyObject) -> bool {
    ffi::PyList_Check(o) != 0 || ffi::PyDict_Check(o) != 0 || ffi::PyAnySet_Check(o) != 0
}

// An object of a builtin class itself, whose operators run C code that
// gives a new object.
unsafe fn exact(o: *mut PyObject) -> bool {
    !o.is_null()
        && (ffi::PyList_CheckExact(o) != 0
            || ffi::PyDict_CheckExact(o) != 0
            || ffi::PyAnySet_CheckExact(o) != 0
            || ffi::PyTuple_CheckExact(o) != 0
            || ffi::PyLong_CheckExact(o) != 0)
}

// Whether instruction `op`, handed `operands`, constructs its result `o`, a
// list, dict or set.
unsafe fn constructs(op: &Op, operands: &[*mut PyObject], o: *mut PyObject) -> bool {
    let at = |k: usize| operands.get(k).copied().unwrap_or(std::ptr::null_mut());
    match op {
        Op::Bytecode { opcode, .. } => match *opcode {
            opcodes::BUILD_LIST | opcodes::BUILD_MAP | opcodes::BUILD_SET | opcodes::BUILD_CONST_KEY_MAP => true,
            opcodes::BINARY_SLICE => !at(0).is_null() && ffi::PyList_CheckExact(at(0)) != 0,
            opcodes::BINARY_SUBSCR => !at(0).is_null() && !at(1).is_null() && ffi::PyList_CheckExact(at(0)) != 0 && ffi::PySlice_Check(at(1)) != 0,
            _ => false,
        },
        // In place (13 on), the result is the left operand.
        Op::Binary(k) => *k < 13 && exact(at(0)) && exact(at(1)),
        Op::Call { .. } => {
            let callee = if at(0).is_null() { at(1) } else { at(0) };
            !callee.is_null() && (callee == ffi::Py_TYPE(o) as *mut PyObject || super::makers().contains(&(tr_bound_function(callee) as usize)))
        }
        _ => false,
    }
}

// Whether iterating `x` runs the C code of a list, a tuple, a dict, a dict
// view or a range, which makes a new iterator on every call (a class of
// Python that iterates by its own __iter__ does not).
unsafe fn iterable(x: *mut PyObject) -> bool {
    static SLOTS: Once<HashSet<usize>> = Once::plain();
    let slots = SLOTS.get_or_init(|| {
        let classes = [&raw mut ffi::PyList_Type, &raw mut ffi::PyTuple_Type, &raw mut ffi::PyDict_Type, &raw mut ffi::PyDictKeys_Type, &raw mut ffi::PyDictValues_Type, &raw mut ffi::PyDictItems_Type, &raw mut ffi::PyRange_Type];
        classes.iter().filter_map(|c| unsafe { (**c).tp_iter }).map(|f| f as usize).collect()
    });
    !x.is_null() && (*ffi::Py_TYPE(x)).tp_iter.is_some_and(|f| slots.contains(&(f as usize)))
}

// Whether `f` is the interpreter's own `iter`: a builtin function, of that
// exact class, which the C definition of the module `builtins` names `iter`.
// Read off the object: nothing is looked up, so no namespace that a program
// can write is asked (a look-up of `builtins.iter` goes through the class of
// whatever stands in the table of modules under that name, and finds what
// the program put there). A function the program put in the place of `iter`
// is not this one: its call makes no iterator here, and the call of the real
// one inside it is an instruction of its own frame.
unsafe fn builtin_iter(f: *mut PyObject) -> bool {
    if f.is_null() || ffi::Py_TYPE(f) != &raw mut ffi::PyCFunction_Type {
        return false;
    }
    let f = f as *mut ffi::PyCFunctionObject;
    let owner = (*f).m_self;
    if owner.is_null() || ffi::Py_TYPE(owner) != &raw mut ffi::PyModule_Type || CStr::from_ptr((*(*f).m_ml).ml_name) != c"iter" {
        return false;
    }
    let def = ffi::PyModule_GetDef(owner);
    !def.is_null() && CStr::from_ptr((*def).m_name) == c"builtins"
}

// The iterators instruction `op`, handed `operands`, made with its result
// `o`: `o` itself, and for a zip or an enumerate object those inside it that
// its class made over an argument (one that was handed in as an iterator is
// that iterator).
unsafe fn iterators(op: &Op, operands: &[*mut PyObject], o: *mut PyObject) -> Vec<*mut PyObject> {
    let (callee, args, keywords) = match op {
        Op::GetIter => return if operands.first().is_some_and(|x| iterable(*x)) { vec![o] } else { vec![] },
        Op::Call { kw_names, .. } if operands.len() >= 2 => {
            let bound = operands[0].is_null();
            (operands[if bound { 1 } else { 0 }], &operands[if bound { 2 } else { 1 }..], kw_names.is_some())
        }
        _ => return vec![],
    };
    let class = ffi::Py_TYPE(o);
    let zip = class == &raw mut ffi::PyZip_Type;
    if builtin_iter(callee) {
        return if args.len() == 1 && !keywords && iterable(args[0]) { vec![o] } else { vec![] };
    }
    if callee != class as *mut PyObject || !(zip || class == &raw mut ffi::PyEnum_Type) {
        return vec![];
    }
    // (zip, (iterators...)[, strict]) or (enumerate, (iterator, count)).
    let mut made = vec![o];
    let name = ffi::PyUnicode_InternFromString(c"__reduce__".as_ptr());
    let reduced = if name.is_null() { name } else { ffi::PyObject_CallMethodObjArgs(o, name, std::ptr::null_mut::<PyObject>()) };
    ffi::Py_XDECREF(name);
    if reduced.is_null() || ffi::PyTuple_Check(reduced) == 0 || ffi::PyTuple_GET_SIZE(reduced) < 2 || ffi::PyTuple_Check(ffi::PyTuple_GET_ITEM(reduced, 1)) == 0 {
        ffi::PyErr_Clear();
        ffi::Py_XDECREF(reduced);
        return made;
    }
    let inside = ffi::PyTuple_GET_ITEM(reduced, 1);
    // zip's only keyword is `strict`; enumerate's iterable comes first.
    let over = if zip { args.len() - keywords as usize } else { args.len().min(1) };
    for (k, x) in args.iter().take(over.min(ffi::PyTuple_GET_SIZE(inside) as usize)).enumerate() {
        if iterable(*x) {
            made.push(ffi::PyTuple_GET_ITEM(inside, k as ffi::Py_ssize_t));
        }
    }
    ffi::Py_DECREF(reduced);
    made
}

// Whether `f` is `object.__new__` itself: the builtin that C code makes of
// the slot of `object`, bound to that class. Read off the object, as
// builtin_iter reads `iter`.
unsafe fn object_new(f: *mut PyObject) -> bool {
    if f.is_null() || ffi::Py_TYPE(f) != &raw mut ffi::PyCFunction_Type {
        return false;
    }
    let f = f as *mut ffi::PyCFunctionObject;
    (*f).m_self == (&raw mut ffi::PyBaseObject_Type) as *mut PyObject && CStr::from_ptr((*(*f).m_ml).ml_name) == c"__new__"
}

// Whether instruction `op`, handed `operands`, made `o` by calling its
// class: a class of Python that neither allocates its objects itself (a
// __new__ of its own, a C base with one) nor is called by a metaclass's own
// code, so that the object is one `object.__new__` just made. Or by calling
// `object.__new__` itself for a class of Python, with nothing but the slot
// referring to the result.
unsafe fn instance(op: &Op, operands: &[*mut PyObject], o: *mut PyObject) -> Option<Way> {
    let callee = match op {
        Op::Call { .. } if operands.len() >= 2 => operands[if operands[0].is_null() { 1 } else { 0 }],
        Op::Bytecode { opcode: opcodes::CALL_FUNCTION_EX, .. } if !operands.is_empty() => operands[0],
        _ => return None,
    };
    let class = ffi::Py_TYPE(o);
    if matches!(op, Op::Call { .. }) && object_new(callee) {
        return (ffi::PyType_HasFeature(class, ffi::Py_TPFLAGS_HEAPTYPE) != 0 && ffi::Py_REFCNT(o) == 1).then_some(Way::New);
    }
    let slot = |f: Option<ffi::newfunc>| f.map_or(0, |f| f as usize);
    let call = |c: *mut ffi::PyTypeObject| (*c).tp_call.map_or(0, |f| f as usize);
    (callee == class as *mut PyObject
        && ffi::PyType_HasFeature(class, ffi::Py_TPFLAGS_HEAPTYPE) != 0
        && slot((*class).tp_new) == slot((*(&raw mut ffi::PyBaseObject_Type)).tp_new)
        && call(ffi::Py_TYPE(callee)) == call(&raw mut ffi::PyType_Type))
    .then_some(Way::Class)
}

// How the run came by an object of a class (see instance).
#[derive(Clone, Copy, PartialEq)]
enum Way {
    // `type` called the class, whose objects `object` allocates.
    Class,
    // A call of `object.__new__` itself.
    New,
}

// Instruction `op` of the traced run, handed `operands`, put `o` in its slot
// as its one result.
pub unsafe fn result(place: (usize, u32), op: &Op, operands: &[*mut PyObject], o: *mut PyObject) {
    if o.is_null() || QUIET.get() {
        return;
    }
    let alone = ffi::Py_REFCNT(o) == 1;
    if container(o) {
        if alone && constructs(op, operands, o) {
            // (A display builds its operands in.)
            let display = matches!(op, Op::Bytecode { opcode: opcodes::BUILD_LIST | opcodes::BUILD_MAP | opcodes::BUILD_SET | opcodes::BUILD_CONST_KEY_MAP, .. });
            if display && super::region::tracing() && operands.iter().any(|v| dies_aloud(*v)) {
                return gives_up("builds a container that holds an object");
            }
            named(&[o]);
        }
        if alone && ffi::PyList_CheckExact(o) != 0 {
            // (And the list's own places.)
            told(place, new_memory(op, operands, o) + ffi::PyList_GET_SIZE(o) as usize * std::mem::size_of::<usize>());
        }
    } else if alone && (ffi::PyBytes_CheckExact(o) != 0 || ffi::PyByteArray_CheckExact(o) != 0) {
        told(place, ffi::Py_SIZE(o) as usize);
    } else if alone && ffi::PyUnicode_CheckExact(o) != 0 {
        // (Its characters, each of the str's own width.)
        told(place, ffi::PyUnicode_GET_LENGTH(o) as usize * ffi::PyUnicode_KIND(o) as usize);
    } else if alone && ffi::PyTuple_CheckExact(o) != 0 {
        // (And the tuple's own places.)
        told(place, new_memory(op, operands, o) + ffi::PyTuple_GET_SIZE(o) as usize * std::mem::size_of::<usize>());
    } else if alone && (ffi::PyTuple_Check(o) != 0 || !tffi::tensor_by_type(o as usize).is_null()) {
        told(place, new_memory(op, operands, o));
    } else if ffi::PyIter_Check(o) != 0 {
        if alone {
            named(&iterators(op, operands, o));
        }
    } else if let Some(way) = instance(op, operands, o) {
        // Whether something runs when an object of the class dies decided
        // what the run did, and a region makes no such object: a read of
        // the class, so that a class given a finalizer later is another.
        let py = pyo3::Python::assume_attached();
        super::reads::class_has(o, pyo3::types::PyString::intern(py, "__del__").as_ptr());
        if dies_aloud(o) && super::region::tracing() {
            return gives_up("makes an object");
        }
        let weak = ffi::PyWeakref_NewRef(o, std::ptr::null_mut());
        if weak.is_null() {
            ffi::PyErr_Clear();
            // (Default: not named. Holding it would move its finalizer.)
            if !dies_aloud(o) {
                named(&[o]);
                if way == Way::New {
                    MADE.write(|m| m.newed.insert(o as usize));
                }
            }
            return;
        }
        let weak = pyo3::Py::<pyo3::PyAny>::from_owned_ptr(py, weak);
        // (What was named at this address before is dropped behind the
        // borrow: a weak reference to an object that died.)
        drop(MADE.write(|m| {
            m.objects.insert(o as usize);
            if way == Way::New {
                m.newed.insert(o as usize);
            } else {
                m.newed.remove(&(o as usize));
            }
            m.instances.insert(o as usize, weak)
        }));
    }
}

// The run made `objects`: each is named by its address and held.
unsafe fn named(objects: &[*mut PyObject]) {
    drop(MADE.write(|m| {
        let mut were = vec![];
        for o in objects {
            // An address that names a weak instance is of one that died:
            // that entry is none, and nothing holds what is there now.
            // Naming and holding are one step for whatever no live weak
            // reference names; an address the record has without a weak
            // entry is held already, by the object itself.
            m.hold(*o);
            were.extend(m.instances.remove(&(*o as usize)));
            m.newed.remove(&(*o as usize));
            m.objects.insert(*o as usize);
        }
        were
    }));
}

// An instruction of the traced run made the cell `c`, or stored into it.
// (By its address: no reference is taken, see the head.)
pub fn cell(c: *mut PyObject) {
    MADE.write(|m| m.cells.insert(c as usize));
}

// Whether the run of the trace on this thread made the container, the
// iterator or the object `o`: `o` itself, not what was at its address.
pub fn is(o: *mut PyObject) -> bool {
    MADE.read(|m| m.made(o as usize)).unwrap_or_default()
}

// Whether the run made `o` in a way a region can make again: a container
// or an iterator (as their rules say), or an object that `type` gave by
// calling its class. One that `object.__new__` itself gave is the run's
// (is), and what the code around that call made of it is not a call of
// the class.
pub fn anew(o: *mut PyObject) -> bool {
    is(o) && !MADE.read(|m| m.newed.contains(&(o as usize))).unwrap_or(true)
}

// Whether `o` is an object that a call of its class under the run of the
// trace on this thread made, and not another one at its address.
pub unsafe fn new_instance(o: *mut PyObject) -> bool {
    MADE.read(|m| m.instances.get(&(o as usize)).is_some_and(|w| ffi::PyWeakref_GetObject(w.as_ptr()) == o)).unwrap_or_default()
}

// The instruction at `site` (a code and a code unit), a store taken for the
// run's own (dropped.rs), is about to store into `o`.
pub fn stored(o: *mut PyObject, site: (usize, u32)) {
    if QUIET.get() {
        return;
    }
    MADE.write(|m| {
        unsafe { m.hold(o) };
        let sites = m.stores.entry(o as usize).or_default();
        if !sites.contains(&site) {
            sites.push(site);
        }
    });
}

// The instructions that stored() named for the object at `o`.
pub fn stores(o: *mut PyObject) -> Vec<(usize, u32)> {
    MADE.read(|m| m.stores.get(&(o as usize)).cloned()).flatten().unwrap_or_default()
}

// Whether the run of the trace on this thread made or stored into cell `c`.
pub fn own_cell(c: *mut PyObject) -> bool {
    MADE.read(|m| m.cells.contains(&(c as usize))).unwrap_or_default()
}
