// Regions: a pure block's version compiled as one graph.
//
// Once a pure block's (unguarded beyond the optimizer's own checks) version
// has run often enough, its next run is traced: it is an ordinary run under
// a window of the operator log, and torch._rust_inductor's logtrace builds
// the aten graph from the log and hands it to a backend (Inductor). The block
// then gets a version in front of the others whose guard adds what the trace
// depended on (each tensor's dtype, device, sizes, strides and requires_grad,
// each scalar's value, each object's identity, grad mode) and whose body is
// one Op::Region: the compiled graph, called (from Python, which checks the
// containers among them) on the block's params and inputs, once what the
// trace read from elsewhere (see reads.rs) is seen to be as it was. A run whose guard fails falls through to the version
// the trace came from, which traces again (another variant) when it has run
// often enough again.
//
// A place (a block, or a span) has one region per state it was traced in: its
// variants (see Variants). The block has one region version, whose guard is
// that of the version the traces are made from; each variant has the checks
// its own trace added. Where the variants differ by something small that a
// call's args show at once (which object an arg or an item of a tuple arg
// is, the value of an int), they are found by that key instead of being
// asked in turn. A place holds up to max_regions() variants per key and up
// to max_keys() keys.
//
// A key whose object lives for one call (a cache object the caller makes on
// every call, pinned by identity) gives a variant that can never run again,
// and a place that is given such an object would trace one on every call and
// keep each call's object alive. So a place that, MAX_BARREN calls of the
// program in a row, traced under a key it didn't have and ran no variant,
// takes no further key, and drops the variants that never ran with all they
// hold (see Variants::room).
//
// A place may also be told apart by something that comes back, while what
// each variant is traced for does not (the image's number in a batch finds
// the key, the number of boxes found in that image is a size no later call
// has): its keys fill up with variants that never run again, each holding
// what its trace read. So a place where, of the variants that have had
// SETTLED calls of the program to run again, MIN_SETTLED or more exist and
// more than three in four never ran, takes no further variant at all and
// drops those that never ran.
//
// A variant keeps no object of the program alive that it is found or checked
// by (see pin.rs): one whose object died can never run again, and the place
// drops it when it is next entered (see Table::reap).
//
// A place belongs to a code object, and a code object can be the code of
// several functions (types.FunctionType(f.__code__, other_globals), a
// function made again from a code object that was kept), each with globals
// and builtins of its own. What a trace read of the frame's two namespaces is
// checked in the dicts of the frame it ran in (see reads.rs), so a variant is
// for the frames that have those two dicts and for no other (Variant::home):
// a frame with other namespaces is passed over by every variant traced
// elsewhere and gets its own trace.

use crate::exec::cells::{Borrows, ThreadCell};
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use pyo3::ffi;
use pyo3::ffi::PyObject;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::bindings::ffi as tffi;
use crate::cfg::ir::{Check, RegionOut, RegionSpec};
use crate::exec::ffi::{Frame, GilCell, tr_frame_builtins, tr_frame_globals};
use crate::exec::pin::Pin;
use crate::exec::types::Slot;

// Variants asked at a place's entry that their own checks of the args turned
// down (see _cfg_region_passed_over).
static PASSED_OVER: AtomicU64 = AtomicU64::new(0);
static SHAPES_TAKEN: AtomicU64 = AtomicU64::new(0);
// Calls in a row in which a place traced under a new key and ran nothing,
// after which it takes no new key.
const MAX_BARREN: u32 = 3;
// Calls of the program after which a variant that has not run again counts
// against its place, and how many such variants a place is judged by.
const SETTLED: u64 = 32;
const MIN_SETTLED: usize = 16;

// A call of the thread's program begins (call_with_cfg_execution): what "a
// call" is to its places (see program.rs).
#[inline]
pub fn next_call() {
    super::program::next_call();
}
static CHECK_READS: AtomicBool = AtomicBool::new(true);

/// Whether a region is entered only while what its trace read is as it was
/// (see exec/reads.rs). On, except to measure what the check costs: a region
/// that isn't checked computes with what its trace read.
#[pyfunction]
pub fn _set_cfg_region_reads(on: bool) {
    CHECK_READS.store(on, Ordering::Relaxed);
}

// Whether a place finds its variants by the shape of a call's arguments
// (see shape_atom and Table::by_shape), and whether every atom is the same
// number (for tests: every variant then shares one bucket and is asked and
// turned down by its own checks, as without the index).
static SHAPE_INDEX: AtomicBool = AtomicBool::new(true);
static SHAPE_COLLIDE: AtomicBool = AtomicBool::new(false);

/// Whether a place with several variants asks only those traced for the
/// shape of the call's arguments (see exec/region.rs's shape_atom). On,
/// except to compare with the walk it replaces: off, every variant under
/// the call's key is asked in turn, the newest first. `collide`: every
/// shape is taken for the same one (what a collision of two hashes is), so
/// the index holds every variant in one bucket.
#[pyfunction]
#[pyo3(signature = (on, collide=false))]
pub fn _set_cfg_shape_index(on: bool, collide: bool) {
    SHAPE_INDEX.store(on, Ordering::Relaxed);
    SHAPE_COLLIDE.store(collide, Ordering::Relaxed);
}

// How deep the containers of an argument are looked into, and how many
// objects of one argument are looked at (a tuple of 5: 6; a dict of 20
// tensors: 21; a cache of 2 tensors for each of 12, 28, 48 layers: 37, 85,
// 145).
const SHAPE_DEPTH: usize = 6;
const SHAPE_NODES: u32 = 256;
// What stands for everything a shape does not tell apart.
const SHAPE_OTHER: u64 = 0x9e37_79b9_7f4a_7c15;

// THE SHAPE of an argument (borrowed, NULL allowed), as one number: what
// every check of it that a variant makes holds to its trace's, and nothing
// else. Taken of a variant's arguments when its trace begins (trace_log,
// before the body runs: a body may change a tensor's sizes in place) and of
// a call's arguments when its place is entered, by this one function, so
// that a variant whose checks of an argument would hold has the call's
// number there:
//   - a tensor with a key (tensor_key.rs): its key, hashed; every field a
//     variant compares of a tensor is in it;
//   - an exact tuple, list or dict: its class, its length and the shapes of
//     its items in order (a dict's values; its keys are not looked at: a
//     variant holds them to its trace's in the same order);
//   - None, an exact bool, int or str: its value (compared as that class);
//   - anything else (a float, an object, a function, a tensor without a
//     key, a container of another class, what lies deeper than
//     SHAPE_DEPTH): one constant. Such an argument tells no two variants
//     apart here; their own checks do.
// THE WORK IS BOUNDED: an argument of which more than SHAPE_NODES objects
// would be looked at (every path counts: a list that holds one list a
// hundred times is a hundred and one), or that holds a container inside
// itself, is as a whole "anything else". Both are told by what a variant's
// check of the argument holds fixed (the classes and lengths of its
// containers; a check walks the same paths, and none is made of a
// container inside itself), so two calls that one variant would take still
// have one number.
// Two arguments with one number may still differ (a collision, or in what
// the constant stands for): the variants under that number are asked as
// before. Runs no Python code (the hash of an exact int or str runs none).
pub unsafe fn shape_atom(x: *mut PyObject) -> u64 {
    if SHAPE_COLLIDE.load(Ordering::Relaxed) {
        return SHAPE_OTHER;
    }
    shape_within(x, &mut SHAPE_NODES.clone(), &mut [std::ptr::null_mut(); SHAPE_DEPTH], 0).unwrap_or(SHAPE_OTHER)
}

// The shape of `x`, one of `left` objects that may still be looked at,
// inside the `depth` containers `inside`. None: the argument is over its
// bound, or holds a container inside itself.
unsafe fn shape_within(x: *mut PyObject, left: &mut u32, inside: &mut [*mut PyObject; SHAPE_DEPTH], depth: usize) -> Option<u64> {
    *left = left.checked_sub(1)?;
    if x.is_null() {
        return Some(1);
    }
    let tuple = ffi::PyTuple_CheckExact(x) != 0;
    let list = !tuple && ffi::PyList_CheckExact(x) != 0;
    if tuple || list || ffi::PyDict_CheckExact(x) != 0 {
        if inside[..depth].contains(&x) {
            return None;
        }
        if depth >= SHAPE_DEPTH {
            return Some(SHAPE_OTHER);
        }
        inside[depth] = x;
        let mut h;
        if tuple || list {
            let n = if tuple { ffi::PyTuple_GET_SIZE(x) } else { ffi::PyList_GET_SIZE(x) };
            h = mix(if tuple { 11 } else { 12 }, n as u64);
            for i in 0..n {
                let item = if tuple { ffi::PyTuple_GET_ITEM(x, i) } else { ffi::PyList_GET_ITEM(x, i) };
                h = mix(h, shape_within(item, left, inside, depth + 1)?);
            }
        } else {
            h = mix(13, ffi::PyDict_Size(x) as u64);
            let (mut at, mut key, mut value) = (0, std::ptr::null_mut(), std::ptr::null_mut());
            while ffi::PyDict_Next(x, &mut at, &mut key, &mut value) != 0 {
                h = mix(h, shape_within(value, left, inside, depth + 1)?);
            }
        }
        return Some(h);
    }
    if x == ffi::Py_None() {
        return Some(mix(14, 0));
    }
    if x == ffi::Py_True() || x == ffi::Py_False() {
        return Some(mix(15, u64::from(x == ffi::Py_True())));
    }
    if ffi::PyLong_CheckExact(x) != 0 {
        return Some(mix(2, ffi::PyObject_Hash(x) as u64));
    }
    if ffi::PyUnicode_CheckExact(x) != 0 {
        return Some(mix(3, ffi::PyObject_Hash(x) as u64));
    }
    Some(match super::tensor_key::TensorKey::of(x) {
        Some(key) => {
            use std::hash::{Hash, Hasher};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            key.hash(&mut hasher);
            mix(16, hasher.finish())
        }
        None => SHAPE_OTHER,
    })
}

/// For tests: the shape of ``x`` as a place's second index takes it (see
/// exec/region.rs's shape_atom): one number for what every check of an
/// argument holds to its trace's.
#[pyfunction]
pub fn _shape_atom(x: &Bound<'_, PyAny>) -> u64 {
    unsafe { shape_atom(x.as_ptr()) }
}

// Asked when a trace begins (torch/_rust_inductor/logtrace.py `begin`), and
// the trace is closed under that answer: a region keeps what it runs.
static REGION_LOG: AtomicBool = AtomicBool::new(true);

/// Whether a region whose execution no block pass takes over runs the graph
/// of its trace's operator log: one call per record, the record's own
/// overload on its own arguments, none dropped (torch/_rust_inductor's
/// build.py `build`). On, except to compare with what ran before: off, such
/// a region runs the graph that is rebuilt from the log on stand-in tensors
/// (build.py `normalize`).
#[pyfunction]
pub fn _set_cfg_region_log(on: bool) {
    REGION_LOG.store(on, Ordering::Relaxed);
}

/// What `_set_cfg_region_log` set.
#[pyfunction]
pub fn _cfg_region_log() -> bool {
    REGION_LOG.load(Ordering::Relaxed)
}

/// Compile pure blocks into regions (see exec/region.rs) once a version has
/// run `after` times: up to `variants` for each key of a place (one per
/// input specialization) and up to `keys` keys (a loop body over different
/// modules has one per module); a place whose variants differ by nothing a
/// key is made of has one key. Of the code that enters the executor under
/// no program of torch.vm (see program.rs); a program has its own.
#[pyfunction]
#[pyo3(signature = (on, after=2, variants=4, keys=64))]
pub fn _set_cfg_regions(on: bool, after: u32, variants: usize, keys: usize) {
    super::program::unnamed().set_regions(on, after, variants, keys);
}

/// How many times a variant of a place was asked at the place's entry and
/// turned down by its own checks of the args (before its reads were checked
/// or anything of it ran), over all places. A place whose variants are found
/// by their key adds nothing here; one whose variants differ only by tensor
/// metadata adds one for each variant in front of the one that runs.
#[pyfunction]
pub fn _cfg_region_passed_over() -> u64 {
    PASSED_OVER.load(Ordering::Relaxed)
}

/// For tests: how many times a place took the shape of a call's arguments
/// for its second index (see Variants::candidate), over all places. A place
/// with one variant adds nothing here: that one is asked without an index.
#[pyfunction]
pub fn _cfg_region_shapes_taken() -> u64 {
    SHAPES_TAKEN.load(Ordering::Relaxed)
}

/// Record the types of the args of the blocks and spans that would be
/// traced, for their traces (torch.vm's input_types), whether or not regions
/// are on. Of the code that enters the executor under no program of
/// torch.vm, as _set_cfg_regions.
#[pyfunction]
pub fn _set_cfg_region_observe(on: bool) {
    super::program::unnamed().set_observe(on);
}

// How many times a span's trace may give up before the span isn't traced any
// more. A run that leaves the span by a way no earlier run took says nothing
// about the runs that don't.
pub const MAX_GAVE_UP: u32 = 3;

// Joins a run's args (borrowed, NULL allowed) into their types.
pub unsafe fn observe(types: &mut Vec<Slot>, args: &[*mut PyObject]) {
    types.resize_with(args.len(), Slot::default);
    for (slot, a) in types.iter_mut().zip(args) {
        if !slot.skips(*a) {
            slot.observe(*a, false);
        }
    }
}

// Runs the body being traced on the given args (borrowed); Ok(its outputs,
// owned) or Err with the body's exception set.
pub type Body<'a> = dyn FnMut(&[*mut PyObject]) -> Result<Vec<*mut PyObject>, ()> + 'a;

thread_local! {
    static TRACING: Cell<bool> = const { Cell::new(false) };
}

// Whether the body of a trace is running on this thread: the executor
// records what it reads and asks about every instruction under it.
#[inline]
pub fn tracing() -> bool {
    TRACING.get()
}

// Whether a trace is running or being closed on this thread. No region is
// entered then (a running trace wouldn't see its ops) and no other trace
// begins: one that began while a trace is being closed would reset what
// that trace has not handed over yet (foreign::Closing says what and until
// when). Asked by run.rs wherever a trace begins or a region is entered.
#[inline]
pub fn engaged() -> bool {
    TRACING.get() || super::foreign::closing()
}

fn null_sentinel(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    static NULL: super::locks::Once<Py<PyAny>> = super::locks::Once::lazy();
    NULL.get_or_try_init(|| Ok::<_, PyErr>(crate::exec::interp::module(py, "torch._rust_inductor")?.getattr("NULL")?.unbind())).map(|n| n.bind(py).clone())
}

// A check a variant makes of its place's args (by position), beyond those of
// the guard its block's region version has.
pub enum Own {
    // The arg is this object.
    Is(u32, Pin),
    // On the arg, or on global state (None).
    Check(Option<u32>, Check),
}

// Where a fact is about: an arg, or (with an index other than WHOLE) an item
// of an arg that is an exact tuple or list.
pub type Pos = (u32, u32);
const WHOLE: u32 = u32::MAX;

// One region of a place: the state it was traced in (what its trace
// depended on among the place's args), and what runs then. It runs by
// `enter` and by nothing else.
pub struct Variant {
    // A block's: what the trace added to the guard. A span's region makes
    // every check itself (see RegionSpec::quick and its func).
    checks: Vec<Own>,
    pub spec: RegionSpec,
    // The ambient word of its trace (see ambient.rs): a call under another
    // is not for this variant. No variant is made without one.
    word: tffi::Word,
    // What its checks (these, the quick ones, func's) pin to one object or
    // to one small value, by position (sorted): the atom the arg or item has
    // whenever they hold. A call whose atom there is another is not for this
    // variant.
    facts: Vec<(Pos, u64)>,
    // The objects of the facts, each for as long as the program keeps it:
    // an atom that is an address is compared only while they all live.
    pins: Vec<Pin>,
    // The shape (shape_atom) its trace's arguments had when the trace
    // began, at the positions where it checks a tensor or a container
    // (sorted): a call with another shape there is one its checks turn
    // down.
    shape: Vec<(u32, u64)>,
    // The globals and the builtins of the frame it was traced in (see
    // namespace): the dicts its reads of globals are checked in.
    home: [Pin; 2],
    // Whether it ever ran.
    ran: AtomicBool,
    // What its entries cost the host (clock.rs), read by `enter` alone.
    clock: Py<super::clock::Clock>,
    // The call of the program it was traced in.
    born: u64,
}

impl Variant {
    // Whether a call with these args, in a frame with the namespaces `home`
    // (see namespaces), has the variant's facts: asked before anything else
    // of it, so that a variant for another object or value is passed over
    // whichever of its checks the fact comes from (func's, for a str or a
    // bound method), and one traced in a frame with other globals or
    // builtins whatever its checks say of the dicts it was traced in.
    unsafe fn facts_hold(&self, args: &[*mut PyObject], home: &[*mut PyObject; 2]) -> bool {
        self.home.iter().zip(home).all(|(mine, now)| mine.is(*now)) && !self.pins.iter().any(Pin::dead) && self.facts.iter().all(|(p, a)| atom_at(args, *p) == *a)
    }

    // THE ENTRY of a region: the one place its graph is run from, for a
    // block's region and for a span's alike. Everything that must hold of a
    // call before any region may take it is asked here, in this order, and
    // each "no" is the same answer, Ok(None): this variant is not for the
    // call, and the code runs as written unless another variant takes it.
    //   1. The frame has the namespaces of the traced frame, the objects the
    //      variant is found by live, and its facts and its own checks of
    //      the args hold (`check`: the guard's evaluation of one check).
    //   2. The thread is neutral (ambient.rs), which includes that its word
    //      can be read.
    //   3. The quick checks of the args hold.
    //   4. The thread's word is the word of the trace.
    //   5. What the trace read is as it was (reads.rs).
    // THE INVARIANT: between the last read of the thread's state and the
    // call of the region's function nothing is released and nothing of the
    // program's runs. The checks of steps 1 to 5 may let go of what they
    // hold (the reads drop the entries of a holder that died, and with them
    // the last reference to an object whose finalizer is the program's; a
    // lowering bound to constants is bound anew), so the state read in step
    // 2 only turns a call away early and cheaply. What decides is `run`'s
    // read of it again, behind every check and every release, as the last
    // thing before the function is called.
    // THE RUN AHEAD. A region whose reads say so (reads.rs `Reads::ahead`: its
    // function checks tensors only, and what it runs is one replay of a
    // recording that can be taken back) is entered in another order: step 5
    // is left to the function, which asks for it through `_region_ahead`
    // behind its argument checks, with the replay that is started there. What
    // the entry still does in front: the releases of step 5 (`release`), and
    // a look at where the data of the constants is (`bound_holds`): a call
    // at which one moved goes the ordinary way, where the comparison tells
    // the function's check of how its tensors share memory and the lowering
    // is bound anew. The constants' keys are the comparison's. THE INVARIANT
    // there is `_region_ahead`'s: between the launch and the verdict it runs
    // no Python code and releases nothing, the interpreter stays with the
    // thread, the thread's state is read inside, and nothing compared is
    // memory of a device. A function that returns results without having
    // asked raises here: no region runs with its reads uncompared.
    // `args` (borrowed): the place's args, in a frame with the namespaces
    // `home`. Some(the place's outputs, owned), or Err with an exception set.
    pub unsafe fn enter(&self, args: &[*mut PyObject], home: &[*mut PyObject; 2], check: &dyn Fn(&Check, *mut PyObject) -> bool) -> Result<Option<Vec<*mut PyObject>>, ()> {
        // (The executor's clock: this entry is a run to it if `run` says
        // its checks are passed, and turned away by any other way out.)
        let mut timed = self.clock.get().enter();
        // (A check that the engine did not make, where a key of a namespace
        // is no str, has no answer: a miss, behind the last check.)
        let asked = super::names::count();
        let own = self.facts_hold(args, home)
            && self.checks.iter().all(|c| match c {
                Own::Is(k, o) => o.is(args[*k as usize]),
                Own::Check(k, c) => check(c, k.map_or(std::ptr::null_mut(), |k| args[k as usize])),
            });
        if !own {
            passed_over();
            return Ok(None);
        }
        let py = Python::assume_attached();
        let spec = &self.spec;
        let debug = |what: &str| {
            if std::env::var_os("TORCH_RUST_REGION_DEBUG").is_some() {
                eprintln!("region {}: {what}", spec.name);
            }
        };
        // Under a mode, a transform or a tracer of the program the code runs
        // as written: its calls are to be seen one by one. (The thread's
        // state is asked once: a neutral thread says its word.)
        let word = match super::ambient::region_state() {
            Ok(word) => word,
            Err(why) => {
                debug(&format!("not entered: {why}"));
                return Ok(None);
            }
        };
        // The region of another state of its place (another input size) is
        // passed over here, for next to nothing.
        if !spec.quick.iter().all(|q| q.holds(py, args)) {
            passed_over();
            return Ok(None);
        }
        // Before anything of the region runs.
        if word != self.word {
            spec.reads.get().missed("thread state");
            debug("miss on thread state");
            return Ok(None);
        }
        let reads = spec.reads.get();
        let checked = CHECK_READS.load(Ordering::Relaxed);
        if checked {
            reads.release();
        }
        let ahead = checked && reads.runs_ahead() && reads.bound_holds();
        if !ahead {
            if checked && !reads.compare() {
                debug(&format!("miss on {}", reads.last()));
                return Ok(None);
            }
            if super::names::count() != asked {
                reads.missed("a namespace with a key that is no str");
                debug("miss on a namespace with a key that is no str");
                return Ok(None);
            }
        }
        // (Every entry puts its own word here, also "none": a region entered
        // inside another's function asks for its own comparison or for none.)
        let outer = AHEAD.replace(ahead.then_some(Ahead { reads, word: self.word, asked, at: None }));
        let kept = KEPT.replace(0);
        let r = run(spec, self.word, args, &mut timed);
        let at = AHEAD.replace(outer).and_then(|a| a.at);
        KEPT.set(kept);
        match (at, r) {
            (Some(at), r) => {
                timed.checked_at(at);
                r
            }
            (None, Ok(Some(outs))) if ahead => {
                outs.into_iter().for_each(|x| ffi::Py_XDECREF(x));
                ffi::PyErr_SetString(ffi::PyExc_RuntimeError, c"CFG executor: a region that compares its reads behind its launch returned without the comparison".as_ptr());
                Err(())
            }
            (None, r) => {
                // Turned away in front of the comparison: the reads' own
                // book (misses, an object that died) is still kept.
                if ahead && matches!(r, Ok(None)) {
                    reads.compare();
                }
                r
            }
        }
    }

    // THE GATE'S QUESTION (asked by `trace`, once, behind every release of
    // the trace): whether a call that came now, in the state the traced
    // body leaves behind, would be turned away by nothing but what the
    // body itself changed. What `enter` asks of the thread and of the
    // reads, in a mode that runs nothing, releases nothing and counts no
    // miss: the thread's state and word; that the objects it is found by
    // live; every read against what is there (reads::Reads::parted, which
    // lets an entry the run itself wrote to be what its writes left). None:
    // yes. Some(why): the trace is no region. What `enter` asks of the
    // call's ARGUMENTS (facts, checks, quick checks, the function's own) is
    // not asked: the next call brings its own, and they are compared with
    // the trace's START, which the body's own writes and operators in
    // place have left behind.
    pub unsafe fn parted(&self) -> Option<String> {
        use super::reads::PARTED;
        match super::ambient::region_state() {
            Err(why) => return Some(format!("the thread is not neutral {PARTED}: {why}")),
            Ok(word) if word != self.word => return Some(format!("the state of the thread is another than its trace began under {PARTED}")),
            Ok(_) => {}
        }
        if self.pins.iter().chain(&self.home).any(Pin::dead) {
            return Some(format!("an object it is found by is gone {PARTED}: no call enters it again"));
        }
        self.spec.reads.get().parted()
    }

    // Whether it can never run again: an object it is found by died (a
    // module whose dict was a namespace of its frame too), or one its reads
    // expect to find (see reads.rs).
    fn dead(&self) -> bool {
        self.pins.iter().chain(&self.home).any(Pin::dead) || self.spec.reads.get().dead()
    }
}

// The globals and the builtins of frame `f` (borrowed).
pub unsafe fn namespaces(f: *mut Frame) -> [*mut PyObject; 2] {
    [tr_frame_globals(f), tr_frame_builtins(f)]
}

// How a variant holds a namespace (the globals, the builtins) of the frame
// it was traced in. A dict takes no weak reference. One that is the dict of
// the module loaded under the name the dict gives itself
// (`sys.modules[d["__name__"]].__dict__ is d`: the globals of a function of
// a module, the builtins) is found through that module, held weakly (a
// module's dict is the same one for as long as the module lives), and the
// variant dies with the module. Any other (the globals of exec, of
// types.FunctionType, of a module that is no longer loaded) is counted for
// as long as the variant lives, with what it holds.
unsafe fn namespace(dict: *mut PyObject) -> Pin {
    let mut pin = Pin::counted(dict);
    let modules = ffi::PyImport_GetModuleDict();
    if ffi::PyDict_CheckExact(dict) != 0 && ffi::PyDict_CheckExact(modules) != 0 {
        let key = ffi::PyUnicode_InternFromString(c"__name__".as_ptr());
        if key.is_null() {
            ffi::PyErr_Clear();
            return pin;
        }
        let name = super::reads::dict_get(dict, key);
        ffi::Py_DECREF(key);
        let module = if !name.is_null() && ffi::PyUnicode_CheckExact(name) != 0 { super::reads::dict_get(modules, name) } else { std::ptr::null_mut() };
        if !module.is_null() && ffi::PyModule_Check(module) != 0 {
            // (Stays counted unless the module has this dict.)
            pin.through(&Pin::weak(module));
        }
    }
    pin
}

#[inline]
fn mix(h: u64, x: u64) -> u64 {
    (h.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95)
}

// What a key is made of at one position: the value of an exact int or str
// (their hashes run no Python code); for a bound method what it is bound to
// (`layer.forward` is another method object on every read); else which
// object it is.
unsafe fn atom(x: *mut PyObject) -> u64 {
    if x.is_null() {
        1
    } else if ffi::PyLong_CheckExact(x) != 0 {
        mix(2, ffi::PyObject_Hash(x) as u64)
    } else if ffi::PyUnicode_CheckExact(x) != 0 {
        mix(3, ffi::PyObject_Hash(x) as u64)
    } else {
        let bound_to = super::ffi::tr_bound_self(x);
        if bound_to.is_null() { mix(4, x as usize as u64) } else { mix(5, bound_to as usize as u64) }
    }
}

unsafe fn atom_at(args: &[*mut PyObject], (i, j): Pos) -> u64 {
    let a = args.get(i as usize).copied().unwrap_or(std::ptr::null_mut());
    if j == WHOLE {
        return atom(a);
    }
    let j = j as ffi::Py_ssize_t;
    if a.is_null() {
        0
    } else if ffi::PyTuple_CheckExact(a) != 0 && j < ffi::PyTuple_GET_SIZE(a) {
        atom(ffi::PyTuple_GET_ITEM(a, j))
    } else if ffi::PyList_CheckExact(a) != 0 && j < ffi::PyList_GET_SIZE(a) {
        atom(ffi::PyList_GET_ITEM(a, j))
    } else {
        0
    }
}

#[derive(Default)]
struct Table {
    // In the order they were traced.
    all: Vec<Arc<Variant>>,
    // The key's positions: those every variant has a fact for.
    at: Vec<Pos>,
    // By key (the facts at `at`, hashed): indices into `all`, in order.
    // Empty while `at` is.
    by_key: HashMap<u64, Vec<u32>>,
    // The call of its program (program::now) it was last entered in, and what happened in it: a
    // variant ran, a variant was traced under a key it didn't have.
    call: u64,
    ran: bool,
    new_key: bool,
    // Calls in a row, up to the last, with a new key and no run.
    barren: u32,
    // It takes no new key any more (see MAX_BARREN).
    closed: bool,
    // It takes no variant any more (see SETTLED).
    shut: bool,
    // THE SECOND INDEX, which only says which variants are asked: the
    // positions every variant has a shape for, and the variants by their
    // key (0 without one) and their shapes there, in order. A call asks the
    // variants under its own key and shapes, the newest first: every other
    // variant under its key has a check that the call fails (shape_atom),
    // so the variant that takes the call is the one the walk through all of
    // them would reach. What a place may hold (room) counts by `by_key`
    // alone.
    shape_at: Vec<u32>,
    by_shape: HashMap<(u64, u64), Vec<u32>>,
    // THE LOOK FOR A DEATH, for the variants the second index leaves
    // unasked (see Variants::candidate): every object whose death one of
    // the variants lets go by (reads::Reads::watch), once, by a pin that
    // counts nothing; the weak references they go by (`seen`); and whether
    // one of them was dead when the list was made (a death no look has
    // acted on yet).
    watched: Vec<Pin>,
    seen: HashSet<usize>,
    unseen: bool,
    // The facts of the variants the place let go of because abc's counter
    // of registrations outgrew them (see reap). They count for `room` as
    // if they were still in the place, under the key their facts give: a
    // place that keeps outgrowing its variants (a class registered at
    // every call) stops being traced where it would have stopped holding
    // them, and is not traced at every call for ever. At most
    // max_regions() per key that was traced: no variant is traced under a
    // key that has that many.
    outgrown: Vec<Vec<(Pos, u64)>>,
}

impl Table {
    unsafe fn key_of(&self, args: &[*mut PyObject]) -> u64 {
        self.at.iter().fold(0, |h, p| mix(h, atom_at(args, *p)))
    }

    fn key(&self, v: &Variant) -> u64 {
        // Every position of `at` is one of v's facts.
        self.key_by(&v.facts)
    }

    fn key_by(&self, facts: &[(Pos, u64)]) -> u64 {
        self.at.iter().fold(0, |h, p| mix(h, facts.iter().find(|f| f.0 == *p).map_or(0, |f| f.1)))
    }

    // How many variants under key k the place let go of as outgrown.
    fn outgrown_under(&self, k: u64) -> usize {
        self.outgrown.iter().filter(|facts| self.key_by(facts) == k).count()
    }

    // A variant's shapes at `shape_at`, as one number, and a call's.
    fn shape(&self, v: &Variant) -> u64 {
        self.shape_at.iter().fold(0, |h, p| mix(h, v.shape.iter().find(|s| s.0 == *p).map_or(0, |s| s.1)))
    }

    unsafe fn shape_of(&self, args: &[*mut PyObject]) -> u64 {
        self.shape_at.iter().fold(0, |h, p| mix(h, shape_atom(args.get(*p as usize).copied().unwrap_or(std::ptr::null_mut()))))
    }

    // The second index, anew (behind every change of `all` or of `at`).
    fn reshape(&mut self) {
        self.shape_at = match self.all.first() {
            Some(first) => first.shape.iter().map(|s| s.0).filter(|p| self.all.iter().all(|v| v.shape.iter().any(|s| s.0 == *p))).collect(),
            None => vec![],
        };
        self.by_shape.clear();
        if !self.shape_at.is_empty() {
            for j in 0..self.all.len() {
                let k = (self.key(&self.all[j]), self.shape(&self.all[j]));
                self.by_shape.entry(k).or_default().push(j as u32);
            }
        }
    }

    // What is watched, anew (behind a death, and behind every variant that
    // is dropped): the objects that live. Whether one is dead already.
    unsafe fn rewatch(&mut self) -> bool {
        self.watched.clear();
        self.seen.clear();
        let mut died = false;
        for v in &self.all {
            died |= v.spec.reads.get().watch(&mut self.seen, &mut self.watched);
        }
        died
    }

    // Drops the variants that never ran. `settled`: because most of those
    // that had the time never ran again; otherwise because every call brought
    // a key the place didn't have.
    unsafe fn drop_unrun(&mut self, settled: bool) {
        let why = if settled { "settled" } else { "barren" };
        self.drop_where(|v| !v.ran.load(Ordering::Relaxed), |_| why);
    }

    // Drops the variants that can never run again because an object they
    // were traced for died. Asked when the place is entered: a pin per fact
    // of each variant, and what the reads of the variants asked since found
    // (or the place's own look for a death: Variants::candidate).
    unsafe fn reap(&mut self) {
        if self.all.iter().any(|v| v.dead()) {
            // One that never ran, after MAX_BARREN calls in a row that each
            // brought a new key: the object is another on every call, and
            // the place is about to close (see room).
            let barren = self.barren >= MAX_BARREN;
            self.drop_where(Variant::dead, |v| {
                if barren && !v.ran.load(Ordering::Relaxed) {
                    "barren"
                } else if v.spec.reads.get().outgrown() {
                    "registered"
                } else {
                    "gone"
                }
            });
        }
    }

    unsafe fn drop_where(&mut self, gone: impl Fn(&Variant) -> bool, why: impl Fn(&Variant) -> &'static str) {
        let (dropped, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut self.all).into_iter().partition(|v| gone(v));
        self.all = kept;
        self.index();
        let py = Python::assume_attached();
        for v in dropped {
            let why = why(&v);
            if why == "registered" {
                self.outgrown.push(v.facts.clone());
            }
            // The record of its trace lets go of what the trace read. (The
            // engine's own code: no frame of the program's.)
            let told = super::outside_executor(|| crate::exec::interp::module(py, "torch._rust_inductor").and_then(|m| m.call_method1("_dropped", (v.spec.func.clone_ref(py), why))));
            if let Err(e) = told {
                e.write_unraisable(py, None);
            }
        }
    }

    // Entered: a new call of the program closes the account of the last.
    fn enter(&mut self) {
        let now = super::program::now();
        if now != self.call {
            if self.ran {
                self.barren = 0;
            } else if self.new_key {
                self.barren += 1;
            }
            (self.call, self.ran, self.new_key) = (now, false, false);
        }
    }

    // The keys of the variants, anew: the positions every one of them has a
    // fact for, and each variant under its key.
    fn index(&mut self) {
        self.at = match self.all.first() {
            Some(first) => first.facts.iter().map(|f| f.0).filter(|p| self.all.iter().all(|v| v.facts.iter().any(|f| f.0 == *p))).collect(),
            None => vec![],
        };
        self.by_key.clear();
        if !self.at.is_empty() {
            for j in 0..self.all.len() {
                let k = self.key(&self.all[j]);
                self.by_key.entry(k).or_default().push(j as u32);
            }
        }
        self.reshape();
        self.unseen |= unsafe { self.rewatch() };
    }
}

// The variants of a place. Shared by every Cfg made from the one the place
// got its first region in; read and changed with the GIL held.
pub struct Variants(GilCell<Table>);

impl Default for Variants {
    fn default() -> Self {
        Variants(GilCell::new(Table::default()))
    }
}

impl Variants {
    pub fn len(&self) -> usize {
        unsafe { (*self.0.get()).all.len() }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn keys(&self) -> usize {
        unsafe { (*self.0.get()).by_key.len().max(1) }
    }

    // The plan the place is part of went for one made again (mod.rs),
    // which the place is no part of: its variants go, and the record of
    // each one's trace says so.
    pub fn went(&self) {
        unsafe { (*self.0.get()).drop_where(|_| true, |_| "planned") }
    }

    // The i-th variant to ask for a call with these args (the newest first):
    // with a key, only those under the call's (computed once, into `key`),
    // and of those only the ones traced for the shapes of the call's
    // arguments (computed once, into `shape`; see Table::by_shape and
    // _set_cfg_shape_index). One variant alone is asked without either.
    //
    // A variant that a call passes over by its shape alone is not asked,
    // so its reads are not looked at either. What `Reads::check` does when
    // an object died that a variant read from or expects to find (it finds
    // a variant dead that can hold for no call again, for `reap` to drop at
    // the next entry, and drops the entries of a holder that died, with
    // what they still count) is done here in its place. The place looks
    // once per entry whether an object any of its variants watches died
    // (`watched`: a pointer test each), and at its first entry after a
    // death EVERY variant of the place, under every key, is asked that
    // (reads::Reads::sweep): no variant is found dead, dropped or made to
    // let go later than the walk through all of them did, which asked only
    // the variants in front of the one that took the call. Linear in the
    // place's variants at that entry only.
    pub unsafe fn candidate(&self, args: &[*mut PyObject], key: &mut Option<u64>, shape: &mut Option<u64>, i: usize) -> Option<Arc<Variant>> {
        let t = &mut *self.0.get();
        if i == 0 {
            t.enter();
            t.reap();
        }
        let n = t.all.len();
        let keyed = n > 1 && !t.at.is_empty();
        if n > 1 && !t.shape_at.is_empty() && SHAPE_INDEX.load(Ordering::Relaxed) {
            let k = if keyed { *key.get_or_insert_with(|| t.key_of(args)) } else { 0 };
            let s = *shape.get_or_insert_with(|| {
                SHAPES_TAKEN.fetch_add(1, Ordering::Relaxed);
                t.shape_of(args)
            });
            let mut swept = vec![];
            if i == 0 && (std::mem::take(&mut t.unseen) | t.watched.iter().any(Pin::dead)) {
                t.rewatch();
                swept = t.all.clone();
            }
            let found = t.by_shape.get(&(k, s)).and_then(|under| under.len().checked_sub(i + 1).map(|at| t.all[under[at] as usize].clone()));
            // Behind every use of the table: letting go may run code of the
            // program's (a finalizer), which may enter this place.
            for v in swept {
                v.spec.reads.get().sweep();
            }
            return found;
        }
        let j = if !keyed {
            n.checked_sub(i + 1)?
        } else {
            let k = *key.get_or_insert_with(|| t.key_of(args));
            let under = t.by_key.get(&k)?;
            under[under.len().checked_sub(i + 1)?] as usize
        };
        // Shared: it outlives the borrow of the table, which a trace made
        // under the call may add to and a closing place takes from.
        Some(t.all[j].clone())
    }

    // Variant v ran. In the call of the program it was traced in it runs
    // on what its trace ran on (the same objects, which may all be that
    // call's own: an iterator over that call's tensors): that says nothing
    // about a later call, and is no run to the place's account.
    pub fn ran(&self, v: &Variant) {
        if v.born == super::program::now() {
            return;
        }
        v.ran.store(true, Ordering::Relaxed);
        unsafe { (*self.0.get()).ran = true };
    }

    // Whether the place may get another variant for a call with these args:
    // its key has fewer than max_regions(), and is one of at most max_keys(),
    // of the program `of` whose code the place is in.
    // A key the place doesn't have is turned away once the place has been
    // given new keys for MAX_BARREN calls in a row without any of its
    // variants running (the key is an object or a value that is another on
    // every call): the place is closed to new keys, and the variants that
    // never ran are dropped (torch._rust_inductor._dropped says so of each).
    pub unsafe fn room(&self, args: &[*mut PyObject], of: &super::program::Program) -> bool {
        let t = &mut *self.0.get();
        t.enter();
        if t.shut {
            return false;
        }
        let now = super::program::now();
        let settled = t.all.iter().filter(|v| v.born + SETTLED <= now);
        let (n, never) = settled.fold((0, 0), |(n, never), v| (n + 1, never + usize::from(!v.ran.load(Ordering::Relaxed))));
        if n >= MIN_SETTLED && never * 4 > n * 3 {
            (t.shut, t.closed) = (true, true);
            t.drop_unrun(true);
            return false;
        }
        // A place whose variants each died with the object they were traced
        // for (see reap) has none left to tell a key by: its calls each
        // brought a new key all the same.
        if t.all.is_empty() && t.barren >= MAX_BARREN {
            t.closed = true;
        }
        // (The variants the place let go of as outgrown count with those
        // it has: see Table::outgrown.)
        if t.at.is_empty() {
            // (A closed place whose variants were all dropped has no key
            // positions left, and stays as it is.)
            return !t.closed && t.all.len() + t.outgrown.len() < of.max_regions();
        }
        let k = t.key_of(args);
        let gone = t.outgrown_under(k);
        if let Some(under) = t.by_key.get(&k) {
            return under.len() + gone < of.max_regions();
        }
        if gone > 0 {
            // A key the place had: every variant under it was outgrown.
            return gone < of.max_regions();
        }
        if t.closed {
            return false;
        }
        if t.barren < MAX_BARREN {
            return t.by_key.len() < of.max_keys();
        }
        t.closed = true;
        t.drop_unrun(false);
        false
    }

    pub fn push(&self, v: Variant) {
        let t = unsafe { &mut *self.0.get() };
        let at: Vec<Pos> = if t.all.is_empty() { v.facts.iter().map(|f| f.0).collect() } else { t.at.iter().copied().filter(|p| v.facts.iter().any(|f| f.0 == *p)).collect() };
        t.unseen |= unsafe { v.spec.reads.get().watch(&mut t.seen, &mut t.watched) };
        t.all.push(Arc::new(v));
        if at != t.at {
            // A variant without one of the positions: the keys are of those
            // left.
            t.at = at;
            t.by_key.clear();
        }
        if t.at.is_empty() {
            t.reshape();
            return;
        }
        let from = if t.by_key.is_empty() { 0 } else { t.all.len() - 1 };
        let mut alone = None;
        for j in from..t.all.len() {
            let k = t.key(&t.all[j]);
            let under = t.by_key.entry(k).or_default();
            under.push(j as u32);
            if j + 1 == t.all.len() && under.len() == 1 {
                alone = Some(k);
            }
        }
        // The newest is the first under its key: a key the place didn't
        // have, unless variants under it were let go of as outgrown.
        if alone.is_some_and(|k| t.outgrown_under(k) == 0) {
            t.new_key = true;
        }
        t.reshape();
    }
}

impl std::fmt::Debug for Variants {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} variants, {} keys", self.len(), self.keys())
    }
}

// Counts a variant asked at entry whose own checks turned the call down.
#[inline]
pub fn passed_over() {
    PASSED_OVER.fetch_add(1, Ordering::Relaxed);
}

// What a trace produced.
pub struct Traced {
    pub variant: Variant,
}

fn parse_own(t: &Bound<'_, PyTuple>, n_args: usize) -> PyResult<Own> {
    let bad = || pyo3::exceptions::PyValueError::new_err(format!("bad check {t}"));
    Ok(match super::parse_check_tuple(t)? {
        super::Parsed::Is(i, o) if i < n_args => Own::Is(i as u32, unsafe { Pin::weak(o.as_ptr()) }),
        super::Parsed::Check(None, c) => Own::Check(None, c),
        super::Parsed::Check(Some(i), c) if i < n_args => Own::Check(Some(i as u32), c),
        _ => return Err(bad()),
    })
}

// (arg, item or None, the object or value the checks pin it to): see
// torch._rust_inductor._keys.
unsafe fn parse_facts(keys: &[Bound<'_, PyTuple>]) -> PyResult<(Vec<(Pos, u64)>, Vec<Pin>)> {
    let mut facts: Vec<(Pos, u64)> = vec![];
    let mut held = vec![];
    for k in keys {
        let i: u32 = k.get_item(0)?.extract()?;
        let j: Option<u32> = k.get_item(1)?.extract()?;
        let want = k.get_item(2)?;
        let pos = (i, j.unwrap_or(WHOLE));
        if facts.iter().all(|f| f.0 != pos) {
            facts.push((pos, atom(want.as_ptr())));
            // What the atom is the address of: a bound method is another
            // object on every read, what it is bound to is not.
            let bound_to = super::ffi::tr_bound_self(want.as_ptr());
            held.push(Pin::weak(if bound_to.is_null() { want.as_ptr() } else { bound_to }));
        }
    }
    facts.sort_by_key(|f| f.0);
    Ok((facts, held))
}

// Traces a run of a block's version. `args`: its params then inputs
// (borrowed, NULL allowed), of which those at `unread` aren't read by the
// version's instrs (NULL if not used at all), and `types` their types over
// the runs observed (see observing); `same`, by output of the body: the arg
// that the output IS (the value itself, handed on untouched), None for one
// an instruction made; `body` runs it in frame `f`. Ok(None):
// not worth a region. With `span` (a span's run, which no guard checks
// first), the region makes all its checks itself; with `asked` (a span a cfg
// pass asked for) it is a region however few ops it runs.
// With the result, the guard under which no trace begins: the caller keeps
// it until it has read what the trace left for it (whether it was
// abandoned, covered::later).
#[allow(clippy::too_many_arguments)]
pub unsafe fn trace(name: &str, args: &[*mut PyObject], types: &[Slot], unread: &[u32], same: &[Option<u32>], span: bool, asked: bool, f: *mut Frame, body: &mut Body<'_>) -> (PyResult<Option<Traced>>, super::foreign::Closing) {
    let closing = super::foreign::Closing::start();
    (trace_log(name, args, types, unread, same, span, asked, f, body), closing)
}

// The trace of a place as an ORDINARY RUN of its body:
//   1. the tracer's `begin` (torch/_rust_inductor/logtrace.py), outside the
//      executor and before anything of the body runs: what the place's
//      region will check of a call's args, read off the args as the call
//      hands them over. None: the place is not traced, and `body` is not
//      called (the caller runs its code as usual);
//   2. `body`, called here, on the executor, on the args themselves, under
//      a window of the operator log (oplog.rs) and with the reads and
//      writes recorded as under any trace. No mode is on, nothing of the
//      program is patched or stood in for, no frame of the tracer is on the
//      stack. What it returns is the run's outcome and the caller's to
//      act on: Ok, or Err with the program's own exception set (or none:
//      a span left by another way). Nothing is run again and nothing is
//      taken back, whatever becomes of the trace;
//   3. the window is closed, and the tracer's `end` makes the region from
//      the log and the body's outputs, or says why there is none: the body
//      was left by an exception, the trace was abandoned on the way
//      (trace_switch::abandon), the log is no graph (build.py), or any
//      reason the tracer has behind its body.
// Then the gate, as for any trace. An exception of the program's is put
// aside while the tracer's code and the gate run and is set again as the
// last thing: the caller finds it as the body left it.
#[allow(clippy::too_many_arguments)]
unsafe fn trace_log(name: &str, args: &[*mut PyObject], types: &[Slot], unread: &[u32], same: &[Option<u32>], span: bool, asked: bool, f: *mut Frame, body: &mut Body<'_>) -> PyResult<Option<Traced>> {
    let py = Python::assume_attached();
    let null = null_sentinel(py)?;
    let word = super::ambient::word();
    let objs: Vec<*mut PyObject> = args.to_vec();
    let items: Vec<Bound<'_, PyAny>> = args.iter().map(|a| Bound::from_borrowed_ptr_or_opt(py, *a).unwrap_or_else(|| null.clone())).collect();
    let n_args = args.len();
    let args = PyTuple::new(py, items)?;
    let types = (0..args.len())
        .map(|i| match types.get(i).and_then(|s| s.ty.as_ref()) {
            Some(t) => t.to_py(py),
            None => Ok(py.None().into_bound(py)),
        })
        .collect::<PyResult<Vec<_>>>()?;
    let tracer = super::interp::module(py, "torch._rust_inductor.logtrace")?;
    // The arguments' shapes as the call hands them over (see shape_atom).
    let shapes: Vec<u64> = objs.iter().map(|o| shape_atom(*o)).collect();
    super::trace_switch::begin();
    super::reads::begin();
    super::backward::init();
    super::writes::begin();
    super::hist::begin();
    let open = tracer.call_method1("begin", (name, &args, unread.to_vec(), same.to_vec(), span, types, asked));
    // The program's exception, if the body was left by one (owned).
    let mut raised: *mut PyObject = std::ptr::null_mut();
    let r = open.and_then(|open| {
        if open.is_none() {
            return Ok(open);
        }
        // A trace runs on this thread from here until the body's window is
        // closed, and no longer: the tracer's `begin` and `end` run with no
        // executor active, and a frame the executor is handed under them
        // (a pass of the program that calls a compiled function) is none of
        // a traced body's: it runs as written, as at the gate.
        TRACING.set(true);
        let (outs, log) = {
            let _exec = super::ExecGuard::new();
            let _recording = super::reads::Recording::start();
            let window = super::oplog::open();
            if let Err(why) = &window {
                super::trace_switch::abandon(why, false);
            }
            // Where the body's floats come from and go (floats.rs).
            if window.is_ok() {
                super::floats::open(&objs);
            }
            let outs = (*body)(&objs);
            // (The body is over: what its run dropped is let go of in front
            // of the tracer's own work, made.rs.)
            super::made::sweep(true);
            if let Ok(outs) = &outs {
                outs.iter().for_each(|o| super::floats::output(*o));
            }
            (outs, window.ok().map(super::oplog::Window::close))
        };
        TRACING.set(false);
        // (Taken on every way out: the table holds floats of the run.)
        let floats = super::floats::take(py);
        let gone = super::trace_switch::why();
        let (why, later) = gone.map_or((None, false), |(why, later)| (Some(why), later));
        let (handed, left) = match outs {
            Ok(outs) => {
                // (Counted until the trace's gate, like everything the
                // tracer's Python code is handed: foreign.rs.)
                outs.iter().for_each(|o| super::foreign::keep(*o));
                let items: Vec<Bound<'_, PyAny>> = outs.into_iter().map(|o| Bound::from_owned_ptr_or_opt(py, o).unwrap_or_else(|| null.clone())).collect();
                (Some(PyTuple::new(py, items)?), None)
            }
            Err(()) => {
                raised = ffi::PyErr_GetRaisedException();
                // Its class's name as C has it: nothing of the program's is
                // asked.
                let left = if raised.is_null() {
                    "its run left the span by another way than its trace is for".to_string()
                } else {
                    format!("its run raised a {}", std::ffi::CStr::from_ptr((*ffi::Py_TYPE(raised)).tp_name).to_string_lossy())
                };
                (None, Some(left))
            }
        };
        // The log as plain data only where a graph may come of it.
        let plain = match &log {
            Some(log) if handed.is_some() && why.is_none() && log.abandoned.is_none() => Some(super::oplog_door::plain(py, log)?),
            _ => None,
        };
        let why = why.or_else(|| log.as_ref().and_then(|log| log.abandoned.clone()));
        // (Only where a graph may come of the log.)
        let floats = if plain.is_some() { floats? } else { None };
        tracer.call_method1("end", (open, handed, plain, why, later, left, super::trace_switch::has_written(), floats))
    });
    let made = {
        let _releasing = super::foreign::Releasing::start();
        super::reads::end();
        let made = r.and_then(|r| traced(name, r, n_args, span, f, word, &shapes));
        drop(args);
        made
    };
    // THE GATE: nothing the trace held is released behind this line, so it
    // is the one moment at which what a region will ask at its next entry
    // can be compared with what IS. WHAT A REGION RESTS ON, from here:
    //   1. No frame ran since the body's first instruction that no
    //      instruction of the body called, whatever let go of the object it
    //      ran for (foreign.rs). Such a frame is code of the program's that
    //      the region would leave out.
    //   2. With everything let go of, the thread is in the state the trace
    //      began in, the objects the region is found by live, and each of
    //      its reads is as it was read or as the run's own recorded writes
    //      left it (Variant::parted). Code that a death runs WITHOUT a
    //      frame (a C callable as the callback of a weak reference) is seen
    //      by nothing; what it changed of what the region checks is found
    //      here, whenever the object died: under the body, where the
    //      comparisons of _region_settled found it too, or behind them,
    //      when the trace let go of what it still held.
    // What neither gives: code a death runs without a frame that changes
    // nothing the region checks; what such code does to the call's
    // arguments (Variant::parted says why they are not asked); a death the
    // REGION puts off, by what it counts itself (its constants, the
    // objects its writes are made on).
    let why = super::foreign::gate();
    let made = match made {
        Ok(Some(made)) => match why.or_else(|| made.variant.parted()) {
            Some(why) => super::interp::module(py, "torch._rust_inductor").and_then(|m| m.call_method1("_unmade", (made.variant.spec.func.clone_ref(py), why))).map(|_| None),
            None => Ok(Some(made)),
        },
        other => other,
    };
    // An exception that is no Exception, out of the tracer's own code: the
    // program's (its handler raised it there), and the program gets it,
    // behind the body, unless the body was left by an exception of its own.
    let made = match made {
        Err(e) if !e.is_instance_of::<pyo3::exceptions::PyException>(py) => {
            if raised.is_null() {
                raised = e.into_value(py).into_ptr();
                super::trace_switch::interrupt();
            }
            Ok(None)
        }
        other => other,
    };
    if !raised.is_null() {
        ffi::PyErr_SetRaisedException(raised);
    }
    made
}

// The region the tracer's result `r` is (None: no region). `word`: the
// thread's word when the trace began.
unsafe fn traced(name: &str, r: Bound<'_, PyAny>, n_args: usize, span: bool, f: *mut Frame, word: Option<tffi::Word>, shapes: &[u64]) -> PyResult<Option<Traced>> {
    if r.is_none() {
        return Ok(None);
    }
    // No region without the word of its trace and the reads of its trace,
    // and none whose trace ended under another word than it began under or
    // on a thread that is no longer neutral: what the body did after the
    // change is not what a run under the first word does. (The tracer
    // refuses each of these itself, with its reason; this is the same
    // answer where it did not.)
    let Some(word) = word.filter(|w| super::ambient::region_state() == Ok(*w)) else {
        return Ok(None);
    };
    #[allow(clippy::type_complexity)]
    let (func, outputs, objects, checks, reads, quick, keys, writes, shaped, clock): (
        Bound<'_, PyAny>,
        Vec<Bound<'_, PyAny>>,
        Vec<Bound<'_, PyAny>>,
        Vec<Bound<'_, PyTuple>>,
        Option<Py<super::reads::Reads>>,
        Vec<Bound<'_, PyTuple>>,
        Vec<Bound<'_, PyTuple>>,
        Vec<Bound<'_, PyAny>>,
        Vec<u32>,
        Py<super::clock::Clock>,
    ) = r.extract()?;
    let Some(reads) = reads else { return Ok(None) };
    let writes = writes.iter().map(parse_out).collect::<PyResult<Vec<_>>>()?;
    let quick = quick.iter().map(parse_quick).collect::<PyResult<Vec<_>>>()?;
    let outputs = outputs.iter().map(parse_out).collect::<PyResult<Vec<_>>>()?;
    // A span's region makes the checks itself (func, and the quick ones).
    let checks = if span { vec![] } else { checks.iter().map(|c| parse_own(c, n_args)).collect::<PyResult<Vec<_>>>()? };
    let (facts, held) = parse_facts(&keys)?;
    // (Ascending: the positions of its checks of a tensor or a container.)
    let mut shape: Vec<(u32, u64)> = shaped.iter().filter_map(|i| shapes.get(*i as usize).map(|s| (*i, *s))).collect();
    shape.sort_unstable();
    shape.dedup_by_key(|s| s.0);
    Ok(Some(Traced {
        variant: Variant {
            checks,
            spec: RegionSpec {
                func: func.unbind(),
                outputs,
                objects: objects.into_iter().map(Bound::unbind).collect(),
                writes,
                name: name.to_string(),
                reads,
                quick,
            },
            word,
            facts,
            pins: held,
            shape,
            home: namespaces(f).map(|dict| namespace(dict)),
            ran: AtomicBool::new(false),
            clock,
            born: super::program::now(),
        },
    }))
}

// A check of a region's args that its func makes too, asked first (see
// torch._rust_inductor._quick).
pub enum Quick {
    // Arg i is this object (true), or the same value by exact::same.
    Arg(u32, bool, Pin),
    // Arg i is an exact tuple or list whose item j is this (likewise).
    Item(u32, u32, bool, Pin),
    // These args, as a tuple, pass the TreeChecks.
    Tensors(Vec<u32>, Py<super::TreeChecks>),
    // Arg i (a container of tensors and plain values) passes the TreeChecks.
    Tree(u32, Py<super::TreeChecks>),
}

fn parse_quick(q: &Bound<'_, PyTuple>) -> PyResult<Quick> {
    let kind: String = q.get_item(0)?.extract()?;
    Ok(match kind.as_str() {
        "arg" => Quick::Arg(q.get_item(1)?.extract()?, q.get_item(2)?.extract()?, unsafe { Pin::weak(q.get_item(3)?.as_ptr()) }),
        "item" => Quick::Item(q.get_item(1)?.extract()?, q.get_item(2)?.extract()?, q.get_item(3)?.extract()?, unsafe { Pin::weak(q.get_item(4)?.as_ptr()) }),
        "tensors" => Quick::Tensors(q.get_item(1)?.extract()?, q.get_item(2)?.extract()?),
        "tree" => Quick::Tree(q.get_item(1)?.extract()?, q.get_item(2)?.extract()?),
        _ => return Err(pyo3::exceptions::PyValueError::new_err(format!("bad quick check {q}"))),
    })
}

impl Quick {
    // No Python code runs: a value is compared by exact::same (a Tree's
    // TreeChecks is one that is `quick`).
    unsafe fn holds(&self, py: Python<'_>, args: &[*mut PyObject]) -> bool {
        // A value compared by exact::same is of a class that takes no weak
        // reference (an int, a str, None): its pin never dies.
        let is = |x: *mut PyObject, same: bool, want: &Pin| if same { want.is(x) } else { want.live().is_some_and(|w| super::exact::same(x, w)) };
        let arg = |i: u32| args.get(i as usize).copied().unwrap_or(std::ptr::null_mut());
        match self {
            Quick::Arg(i, same, want) => is(arg(*i), *same, want),
            Quick::Item(i, j, same, want) => {
                let (a, j) = (arg(*i), *j as ffi::Py_ssize_t);
                if a.is_null() {
                    false
                } else if ffi::PyTuple_CheckExact(a) != 0 && j < ffi::PyTuple_GET_SIZE(a) {
                    is(ffi::PyTuple_GET_ITEM(a, j), *same, want)
                } else if ffi::PyList_CheckExact(a) != 0 && j < ffi::PyList_GET_SIZE(a) {
                    is(ffi::PyList_GET_ITEM(a, j), *same, want)
                } else {
                    false
                }
            }
            Quick::Tensors(idx, checks) => {
                if idx.iter().any(|i| arg(*i).is_null()) {
                    return false;
                }
                let Ok(t) = PyTuple::new(py, idx.iter().map(|i| Bound::from_borrowed_ptr(py, arg(*i)))) else {
                    ffi::PyErr_Clear();
                    return false;
                };
                checks.get().passes(t.as_any())
            }
            Quick::Tree(i, checks) => {
                let a = arg(*i);
                !a.is_null() && checks.get().passes(&Bound::from_borrowed_ptr(py, a))
            }
        }
    }
}

fn parse_out(o: &Bound<'_, PyAny>) -> PyResult<RegionOut> {
    let t = o.cast::<PyTuple>()?;
    let kind: String = t.get_item(0)?.extract()?;
    Ok(match kind.as_str() {
        "arg" => RegionOut::Arg(t.get_item(1)?.extract()?),
        "out" => RegionOut::Out(t.get_item(1)?.extract()?),
        "obj" => RegionOut::Obj(t.get_item(1)?.extract()?),
        "null" => RegionOut::Null,
        "tuple" | "list" => {
            let items = t.get_item(1)?.try_iter()?.map(|x| parse_out(&x?)).collect::<PyResult<Vec<_>>>()?;
            if kind == "tuple" { RegionOut::Tuple(items) } else { RegionOut::List(items) }
        }
        "dict" => {
            let keys: Vec<u32> = t.get_item(1)?.extract()?;
            let items = t.get_item(2)?.try_iter()?.map(|x| parse_out(&x?)).collect::<PyResult<Vec<_>>>()?;
            RegionOut::Dict(keys, items)
        }
        "iter" => RegionOut::Iter(Box::new(parse_out(&t.get_item(1)?)?)),
        "call" => {
            let items = t.get_item(2)?.try_iter()?.map(|x| parse_out(&x?)).collect::<PyResult<Vec<_>>>()?;
            RegionOut::Call(t.get_item(1)?.extract()?, items)
        }
        _ => return Err(pyo3::exceptions::PyValueError::new_err(format!("bad region output {o}"))),
    })
}

thread_local! {
    // See _region_entry_door.
    static DOOR: ThreadCell<Option<Py<PyAny>>> = const { ThreadCell::new(None) };
    // See _region_ahead_door.
    static BACK: ThreadCell<Option<Py<PyAny>>> = const { ThreadCell::new(None) };
    // The entry on this thread that left its comparison to the region's
    // function (Variant::enter, THE RUN AHEAD), while that function runs.
    static AHEAD: Cell<Option<Ahead>> = const { Cell::new(None) };
    // The recording whose launch ``_region_ahead`` kept on this thread,
    // until the region's function returns (0: none): what
    // ``_region_ahead_back`` may take back.
    static KEPT: Cell<usize> = const { Cell::new(0) };
}

// What `_region_ahead` compares for an entry: the reads, the word the thread
// is to be under, the count of lookups the engine did not make as the entry
// began; `at`: when the function asked, once it has.
#[derive(Clone, Copy)]
struct Ahead {
    reads: *const super::reads::Reads,
    word: tffi::Word,
    asked: u64,
    at: Option<std::time::Instant>,
}

// A launch `_region_ahead` made is neither kept nor taken back yet, and how
// many it made and took back in this process: for tests.
static IN_FLIGHT: AtomicBool = AtomicBool::new(false);
static LAUNCHED: AtomicU64 = AtomicU64::new(0);
static TAKEN_BACK: AtomicU64 = AtomicU64::new(0);

/// A recording THE RUN AHEAD may launch, as the engine was given it
/// (``_region_ahead_recorded``): what a lowering's ``ahead`` answers with.
/// It holds the graphs, so that the handles stay theirs.
#[pyclass(frozen, module = "torch._rust")]
pub struct Recorded {
    _graphs: Vec<Py<PyAny>>,
    exec: usize,
    undo: usize,
    check: usize,
    device: i64,
    stream: Py<PyAny>,
}

impl Recorded {
    // The ``cudaStream_t`` the thread is on now, on the recording's device.
    fn stream(&self, py: Python<'_>) -> PyResult<usize> {
        self.stream.bind(py).call1((self.device,))?.extract()
    }
}

fn not_taken_back(e: std::ffi::c_int) -> PyErr {
    pyo3::exceptions::PyRuntimeError::new_err(format!(
        "torch.vm: the take-back of a run launched ahead of its checks could not be launched (CUDA error {e}): tensors the region writes hold a run the program did not make"
    ))
}

/// For a lowering that names a run ahead (``vm.lower_to``), when it has
/// made a recording: ``graph`` (a ``torch.cuda.CUDAGraph``: one replay that
/// is all a call comes to on the device), ``undo`` (the recording that puts
/// back every byte the first writes outside memory of its own; None: there
/// is none) and ``check`` (a recording launched behind a launch that is
/// kept; None: none), on the device with the index ``device``. Returns what
/// ``ahead`` answers with: ``_region_ahead`` launches nothing else, and
/// always on the stream the thread is on.
#[pyfunction]
#[pyo3(signature = (graph, undo=None, check=None, device=0))]
pub fn _region_ahead_recorded(py: Python<'_>, graph: &Bound<'_, PyAny>, undo: Option<&Bound<'_, PyAny>>, check: Option<&Bound<'_, PyAny>>, device: i64) -> PyResult<Recorded> {
    let class = super::interp::module(py, "torch")?.getattr("cuda")?.getattr("CUDAGraph")?;
    let handle = |g: &Bound<'_, PyAny>| -> PyResult<usize> {
        if !g.is_instance(&class)? {
            return Err(pyo3::exceptions::PyTypeError::new_err("torch.vm: a recording is a torch.cuda.CUDAGraph"));
        }
        g.call_method0("raw_cuda_graph_exec")?.extract()
    };
    Ok(Recorded {
        exec: handle(graph)?,
        undo: undo.map(&handle).transpose()?.unwrap_or(0),
        check: check.map(&handle).transpose()?.unwrap_or(0),
        device,
        stream: super::interp::module(py, "torch._C")?.getattr("_cuda_getCurrentRawStream")?.unbind(),
        _graphs: [Some(graph), undo, check].into_iter().flatten().map(|g| g.clone().unbind()).collect(),
    })
}

/// THE RUN AHEAD (Variant::enter), for the function of a region whose reads
/// were told ``ahead()``: called once per entry, behind the function's
/// argument checks and in front of everything else it does. ``recording``:
/// what ``_region_ahead_recorded`` returned for the replay this call comes
/// to; with anything else nothing is launched, and nothing is raised for
/// it. In this order: the launch; the thread's state, what the trace read
/// and the engine's own lookups, compared as the entry compares them; the
/// take-back, if a launch was made and the comparison failed, or found the
/// data of a constant somewhere else than the entry's look did (the replay
/// read and wrote where the lowering was bound to it); the recording's
/// check, if the launch is kept. Between the launch and the end of the
/// take-back no Python code runs, nothing is released, the thread keeps the
/// interpreter, and no memory of a device is read. (A thread of the program
/// that is inside a tensor operator then, without the interpreter, can read
/// what the launch wrote before it is put back.)
///
/// Returns 0: nothing was launched and the comparison holds (the function
/// runs as ever; a lowering whose constant moved is bound anew first); 1: the
/// launch was made and is kept (the function hands out its results, and does
/// what else a replay does on the host); 2: nothing was launched and the call
/// is a miss; 3: the launch was made and taken back, and the call is a miss.
/// On 2 and 3 the function returns None. An entry that did not leave its
/// comparison to the function, or was asked already: 0. Raises only if the
/// take-back itself could not be launched: tensors of the program then hold
/// a run it did not make.
#[pyfunction]
#[pyo3(signature = (reads, recording=None))]
pub fn _region_ahead(py: Python<'_>, reads: &Bound<'_, super::reads::Reads>, recording: Option<&Bound<'_, PyAny>>) -> PyResult<u32> {
    use super::ffi::tr_cuda_graph_launch;
    let reads = reads.get();
    let Some(mut ahead) = AHEAD.get().filter(|a| std::ptr::eq(a.reads, reads) && a.at.is_none()) else { return Ok(0) };
    let recorded = recording.and_then(|r| r.cast::<Recorded>().ok()).map(|r| r.get());
    let (exec, undo, check, stream) = match recorded.map(|r| (r, r.stream(py))) {
        Some((r, Ok(stream))) => (r.exec, r.undo, r.check, stream),
        _ => (0, 0, 0, 0),
    };
    let launch = |graph: usize| unsafe { tr_cuda_graph_launch(graph as *mut std::ffi::c_void, stream as *mut std::ffi::c_void) };
    unsafe {
        let launched = exec != 0 && {
            IN_FLIGHT.store(true, Ordering::Relaxed);
            launch(exec) == 0
        };
        let holds = if super::ambient::region_state() != Ok(ahead.word) {
            reads.missed("thread state");
            false
        } else if !reads.compare() {
            false
        } else if super::names::count() != ahead.asked {
            reads.missed("a namespace with a key that is no str");
            false
        } else if launched && reads.rebind_waits() {
            reads.missed("where the data of a constant is");
            false
        } else {
            true
        };
        let undone = if launched && !holds && undo != 0 { launch(undo) } else { 0 };
        IN_FLIGHT.store(false, Ordering::Relaxed);
        if launched && holds && check != 0 {
            launch(check);
        }
        ahead.at = Some(std::time::Instant::now());
        AHEAD.set(Some(ahead));
        KEPT.set(if launched && holds { recording.map_or(0, |r| r.as_ptr() as usize) } else { 0 });
        if launched {
            LAUNCHED.fetch_add(1, Ordering::Relaxed);
        }
        if launched && !holds {
            TAKEN_BACK.fetch_add(1, Ordering::Relaxed);
        }
        if undone != 0 {
            return Err(not_taken_back(undone));
        }
        // (For tests: what a take-back left, before the call goes on.)
        if launched
            && !holds
            && let Some(door) = BACK.read(|d| d.as_ref().map(|f| f.clone_ref(py))).unwrap_or_default()
        {
            door.call0(py)?;
        }
        if holds && !launched {
            // As `run` does in front of the function: a lowering whose
            // constant moved since the entry looked is bound anew, and the
            // thread's state is read behind that.
            reads.rebind(py)?;
            if super::ambient::region_state() != Ok(ahead.word) {
                reads.missed("thread state");
                return Ok(2);
            }
        }
        Ok(u32::from(launched) | if holds { 0 } else { 2 })
    }
}

/// For the function of a region, where the ``kept`` of a lowering raised
/// behind a launch that ``_region_ahead`` kept: the launch of ``recording``
/// is taken back, and the call goes on as one that was not launched ahead.
/// Only the launch this thread's ``_region_ahead`` kept last, while the
/// region's function has not returned: for any other recording, and a
/// second time, nothing is launched (False).
#[pyfunction]
pub fn _region_ahead_back(py: Python<'_>, recording: &Bound<'_, Recorded>) -> PyResult<bool> {
    if KEPT.replace(0) != recording.as_ptr() as usize {
        return Ok(false);
    }
    let r = recording.get();
    let stream = r.stream(py)?;
    TAKEN_BACK.fetch_add(1, Ordering::Relaxed);
    let e = if r.undo != 0 { unsafe { super::ffi::tr_cuda_graph_launch(r.undo as *mut std::ffi::c_void, stream as *mut std::ffi::c_void) } } else { 0 };
    if e != 0 { Err(not_taken_back(e)) } else { Ok(true) }
}

/// For a lowering's proof of a take-back, at a call that records: one
/// launch of ``recording``, the launch of ``seen`` (a recording that notes
/// which of the saved bytes the first changed) and the take-back, with no
/// Python code between them: code of the program never finds the tensors
/// the recording writes holding the proof's run.
#[pyfunction]
pub fn _region_ahead_proof(py: Python<'_>, recording: &Bound<'_, Recorded>, seen: &Bound<'_, Recorded>) -> PyResult<()> {
    let (r, seen) = (recording.get(), seen.get());
    let stream = r.stream(py)?;
    let launch = |graph: usize| unsafe { super::ffi::tr_cuda_graph_launch(graph as *mut std::ffi::c_void, stream as *mut std::ffi::c_void) };
    let mut e = launch(r.exec);
    if e == 0 {
        e = launch(seen.exec);
        let back = if r.undo != 0 { launch(r.undo) } else { 0 };
        if back != 0 {
            return Err(not_taken_back(back));
        }
    }
    if e != 0 {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(format!("torch.vm: a launch of the proof failed (CUDA error {e})")));
    }
    Ok(())
}

/// The bytes of the CUDA tensor ``tensor`` (contiguous), read behind a
/// synchronization of the thread's stream, by the CUDA runtime itself:
/// torch's own read is a synchronizing operation the program can ask to be
/// told of (``torch.cuda.set_sync_debug_mode``), and the proof of a
/// take-back is not the program's.
#[pyfunction]
pub fn _cuda_peek<'py>(py: Python<'py>, tensor: &Bound<'py, PyAny>) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    let at = tensor.call_method0("data_ptr")?.extract::<usize>()?;
    let n = tensor.call_method0("numel")?.extract::<usize>()? * tensor.call_method0("element_size")?.extract::<usize>()?;
    let device = tensor.getattr("device")?.getattr("index")?.extract::<i64>()?;
    let stream = super::interp::module(py, "torch._C")?.getattr("_cuda_getCurrentRawStream")?.call1((device,))?.extract::<usize>()?;
    let mut out = vec![0u8; n];
    let e = unsafe { super::ffi::tr_cuda_peek(stream as *mut std::ffi::c_void, out.as_mut_ptr().cast(), at as *const std::ffi::c_void, n) };
    if e != 0 {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(format!("torch.vm: device memory could not be read (CUDA error {e})")));
    }
    Ok(pyo3::types::PyBytes::new(py, &out))
}

/// For tests of THE RUN AHEAD: whether a launch of ``_region_ahead`` is
/// neither kept nor taken back at this moment (code of the program that
/// runs is to find False), and how many launches it made and how many of
/// them it took back in this process.
#[pyfunction]
pub fn _region_ahead_in_flight() -> (bool, u64, u64) {
    (IN_FLIGHT.load(Ordering::Relaxed), LAUNCHED.load(Ordering::Relaxed), TAKEN_BACK.load(Ordering::Relaxed))
}

/// For tests of THE RUN AHEAD: `door` (None: no door) is called on this
/// thread by ``_region_ahead`` behind every take-back, before the call goes
/// on: what the tensors the region writes hold then.
#[pyfunction]
#[pyo3(signature = (door=None))]
pub fn _region_ahead_door(door: Option<Py<PyAny>>) {
    BACK.put(door);
}

/// For tests of the entry's invariant: `door` (None: no door) is called on
/// this thread inside every region entry, behind the last of its checks and
/// in front of the last read of the thread's state: where a release that a
/// check makes would run a finalizer of the program.
#[pyfunction]
#[pyo3(signature = (door=None))]
pub fn _region_entry_door(door: Option<Py<PyAny>>) {
    DOOR.put(door);
}

// Runs a region's graph on `args` (borrowed: the block's params, then the
// version's inputs), for Variant::enter, which has asked everything a call
// must pass, under the word `word`, which it reads once more: Some(the
// block's outputs, owned), None if the thread is no longer under that word
// or the region's own checks failed (run the version it was traced from),
// or Err with an exception set. `timed`: the entry to the executor's clock,
// told in front of the function's call and where the function says None.
unsafe fn run(spec: &RegionSpec, word: tffi::Word, args: &[*mut PyObject], timed: &mut super::clock::Entry<'_>) -> Result<Option<Vec<*mut PyObject>>, ()> {
    let py = Python::assume_attached();
    // A lowering bound to the region's constants is bound anew first if the
    // data of one moved (see reads.rs).
    if spec.reads.get().rebind(py).is_err() {
        return Err(());
    }
    let Ok(null) = null_sentinel(py) else { return Err(()) };
    let list = ffi::PyList_New(args.len() as ffi::Py_ssize_t);
    if list.is_null() {
        return Err(());
    }
    for (i, a) in args.iter().enumerate() {
        let a = if a.is_null() { null.as_ptr() } else { *a };
        ffi::Py_INCREF(a);
        ffi::PyList_SET_ITEM(list, i as ffi::Py_ssize_t, a);
    }
    // (For tests: what a release behind the checks would run.)
    if let Some(door) = DOOR.read(|d| d.as_ref().map(|f| f.clone_ref(py))).unwrap_or_default()
        && let Err(e) = super::outside_executor(|| door.call0(py))
    {
        e.restore(py);
        ffi::Py_DECREF(list);
        return Err(());
    }
    // The last look at the thread (see Variant::enter): nothing is released
    // and nothing of the program's runs between it and the call below.
    if super::ambient::region_state() != Ok(word) {
        ffi::Py_DECREF(list);
        spec.reads.get().missed("thread state");
        if std::env::var_os("TORCH_RUST_REGION_DEBUG").is_some() {
            eprintln!("region {}: miss on thread state, behind its checks", spec.name);
        }
        return Ok(None);
    }
    timed.checked();
    // The compiled graph's Python wrappers run on CPython.
    let r = super::outside_executor(|| ffi::PyObject_CallOneArg(spec.func.as_ptr(), list));
    ffi::Py_DECREF(list);
    if r.is_null() {
        return Err(());
    }
    if r == ffi::Py_None() {
        ffi::Py_DECREF(r);
        timed.turned_away();
        return Ok(None);
    }
    let outs = if ffi::PyList_CheckExact(r) != 0 || ffi::PyTuple_CheckExact(r) != 0 { r } else { ffi::PySequence_Fast(r, c"region outputs".as_ptr()) };
    if outs.is_null() {
        ffi::Py_DECREF(r);
        return Err(());
    }
    let item = |k: u32| -> *mut PyObject {
        if ffi::PyList_CheckExact(outs) != 0 { ffi::PyList_GET_ITEM(outs, k as ffi::Py_ssize_t) } else { ffi::PyTuple_GET_ITEM(outs, k as ffi::Py_ssize_t) }
    };
    let n = ffi::PySequence_Size(outs);
    unsafe fn make(spec: &RegionSpec, o: &RegionOut, args: &[*mut PyObject], item: &dyn Fn(u32) -> *mut PyObject, n: isize) -> *mut PyObject {
        match o {
            RegionOut::Arg(i) => {
                let a = args[*i as usize];
                if !a.is_null() {
                    ffi::Py_INCREF(a);
                }
                a
            }
            RegionOut::Out(k) => {
                if *k as isize >= n {
                    ffi::PyErr_SetString(ffi::PyExc_RuntimeError, c"CFG executor: a region returned too few outputs".as_ptr());
                    return std::ptr::null_mut();
                }
                let x = item(*k);
                ffi::Py_INCREF(x);
                x
            }
            RegionOut::Obj(i) => {
                let x = spec.objects[*i as usize].as_ptr();
                ffi::Py_INCREF(x);
                x
            }
            RegionOut::Null => std::ptr::null_mut(),
            RegionOut::Call(f, items) => {
                let list = ffi::PyList_New(items.len() as isize);
                for (i, it) in items.iter().enumerate() {
                    let x = make(spec, it, args, item, n);
                    if x.is_null() {
                        ffi::Py_DECREF(list);
                        return std::ptr::null_mut();
                    }
                    ffi::PyList_SET_ITEM(list, i as isize, x);
                }
                let r = ffi::PyObject_CallOneArg(spec.objects[*f as usize].as_ptr(), list);
                ffi::Py_DECREF(list);
                r
            }
            RegionOut::Tuple(items) | RegionOut::List(items) => {
                let tuple = matches!(o, RegionOut::Tuple(_));
                let c = if tuple { ffi::PyTuple_New(items.len() as isize) } else { ffi::PyList_New(items.len() as isize) };
                for (i, it) in items.iter().enumerate() {
                    let x = make(spec, it, args, item, n);
                    if x.is_null() {
                        ffi::Py_DECREF(c);
                        return std::ptr::null_mut();
                    }
                    if tuple {
                        ffi::PyTuple_SET_ITEM(c, i as isize, x);
                    } else {
                        ffi::PyList_SET_ITEM(c, i as isize, x);
                    }
                }
                c
            }
            RegionOut::Dict(keys, items) => {
                let d = ffi::PyDict_New();
                for (k, it) in keys.iter().zip(items) {
                    let x = make(spec, it, args, item, n);
                    if x.is_null() || ffi::PyDict_SetItem(d, spec.objects[*k as usize].as_ptr(), x) < 0 {
                        ffi::Py_XDECREF(x);
                        ffi::Py_DECREF(d);
                        return std::ptr::null_mut();
                    }
                    ffi::Py_DECREF(x);
                }
                d
            }
            RegionOut::Iter(items) => {
                let c = make(spec, items, args, item, n);
                if c.is_null() {
                    return c;
                }
                let it = ffi::PyObject_GetIter(c);
                ffi::Py_DECREF(c);
                it
            }
        }
    }
    let mut result = Vec::with_capacity(spec.outputs.len());
    let mut ok = true;
    for o in &spec.outputs {
        let x = make(spec, o, args, &item, n);
        if x.is_null() && !matches!(o, RegionOut::Null | RegionOut::Arg(_)) {
            ok = false;
            break;
        }
        result.push(x);
    }
    // The graph ran and every output is made: now the run's writes, in the
    // order the trace made them (see writes.rs).
    ok = ok && super::writes::replay(&spec.writes, &spec.objects, &|o| make(spec, o, args, &item, n));
    if outs != r {
        ffi::Py_DECREF(outs);
    }
    ffi::Py_DECREF(r);
    if !ok {
        result.into_iter().for_each(|x| ffi::Py_XDECREF(x));
        return Err(());
    }
    Ok(Some(result))
}
