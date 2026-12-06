// What a region's trace read, and the check that it still reads the same.
//
// A region is the tensor ops of one traced run. Whatever else that run read
// from something that outlives it is baked in: a scalar as a constant of the
// graph, a branch as the path taken, a callee as the code that ran. The
// block's guard covers the block's own inputs; this covers the rest, at any
// call depth: while the body is traced (see region.rs), the executor runs
// every frame under it and reports here
//   - a global load: the dict that had the name (or, for a builtin, also that
//     the globals don't have it), the name, the value;
//   - an attribute or method load (and getattr, hasattr): the object's class
//     by identity, what the class (with its bases) has under that name and
//     under __getattribute__ and __getattr__ (so that a method, a property
//     or a class attribute bound anew is seen), and the instance's __dict__
//     (or the module's) by item, present or absent; a slot or another C data
//     descriptor is read again by the check. What the class has under the
//     name, if it is an object of a Python class: its class, and what that
//     has as __get__, __set__ and __delete__ (whether a load asks it, and
//     before the __dict__ or after). A class that is loaded from: the same
//     of its metaclass, which is asked first. A module that lacks the name:
//     the item __getattr__ of its dict;
//   - super().name: the order the object's class resolves its bases in, and
//     what each class behind the method's in that order has there itself, up
//     to the first that has the name;
//   - a call, a subscript, an iteration, a length or a truth test of an
//     instance of a Python class: the object's class, and what the class has
//     as the special method that ran; a call of a Python class: what its
//     metaclass has as __call__, and the class as __new__ and __init__;
//   - a subscript or a membership test of a dict (str or int key) or a list
//     (int index), and dict.get: the item (of a defaultdict that stored the
//     key because it was asked for it: the item it stored), and of a
//     subclass also the special method as above; a subscript of a class:
//     its __class_getitem__, as a load of that name;
//   - a cell read: the cell's content;
//   - a tensor found by one of these reads that the run then asks something
//     of (an attribute, a method, its length, its class) or hands to C code,
//     itself or inside a tuple, a list, a set or a dict: the tensor's key
//     (exec/tensor_key.rs) as it was when it was first asked (see Keyed);
//   - a frame of a Python function: which code the function has, and the
//     defaults a call fills its arguments from (the tuple by identity, the
//     keyword-only ones also item by item);
//   - an attribute found in (or missing from) an object's __dict__: which
//     dict the object has;
//   - a call of a functools.partial: its function and arguments, and its
//     keywords whole;
//   - a question about a class (isinstance, issubclass, type(obj), and what
//     a metaclass's own methods end in): the object's class, the order that
//     class resolves its bases in, the metaclass of the class asked about,
//     and for a class with ABCMeta's machinery abc's counter of
//     registrations (see asked.rs);
//   - an object of a Python class handed to a builtin or to an instruction
//     the interpreter implements in C (float(obj), `obj == 1`, f"{obj}"):
//     the object's class, and what the class has under each name C code
//     resolves (see special.rs);
//   - any other instruction or builtin handed a dict, a list, a set or a dict
//     view (iterating it, unpacking it, slicing it, zip, sorted, ...): the
//     whole content, in order (an OrderedDict's own order, which is not the
//     order of the dict's table); len() and truth: the length (of a dict
//     view or a mappingproxy: that of the dict it shows). C code reads
//     through what it is handed (the list inside the tuple of a subscript,
//     the rows of a nested list made into a tensor): the lists, dicts, sets
//     and tuples inside a container or a tuple are read whole too, and what
//     those hold.
// A tuple or a frozenset itself isn't recorded (its items can't be bound
// anew); the containers it holds are.
//
// ONE READ OF A VALUE IS A READ OF ITS PRESENCE: what the __getattr__ of a
// class returns to the builtin `hasattr`. hasattr's C code calls it where
// the lookup found nothing, takes that it returned for "yes" and drops what
// it returned. Where the last instruction of that frame is a subscript of a
// dict and the frame returns what the subscript found (`return d[name]`:
// the value has no other use), the item is recorded as present, not as
// that object: no later call can tell which object it was. It is so only
// for that callee, that function and that shape (see asked_whether); a
// value that reaches anything else is recorded as the object it is.
//
// Values are compared by exact type and value if they are an int, a float
// (by bits) or a str (exec/exact.rs), and by identity otherwise. The entries are grouped by
// holder; a dict or a class whose CPython version tag is the one it had when
// it last passed is skipped whole, so a check that passes costs one
// comparison per dict and per class. A class is compared by what its names
// give, not by the tag alone: fx binds nn.Module's __call__ and __getattr__
// to its own while a region is traced and puts them back, which changes the
// tag of every module class and nothing a region depends on. What a class
// has under a name is taken when the name is read; a name the run read
// while the trace had its own object bound there (_region_bound) is taken
// again once the trace has put the class's own back.
//
// The thread state a graph is specialized on and no instruction reads
// (autocast, the default dtype, deterministic algorithms) is the ambient
// word, taken when the trace starts and compared where a region is entered,
// before these reads and whether or not they are checked (region.rs).
//
// Two kinds of entries are dropped rather than checked. One whose holder
// nothing else refers to: nothing can change it. And one whose holder is a
// list, dict or set the traced run made (made.rs), whoever still refers to
// it: a region's run makes its own. They keep the traced call's temporaries
// and results from being kept alive, and from failing every check.
//
// While the trace runs the entries count a reference to each object (an
// entry is found again by the object's address). Once it is over they hold
// by pin.rs: weakly where the object's class takes a weak reference, and an
// instance's __dict__ through the instance, so that a region keeps nothing
// alive that the program dropped. An entry whose holder then died is
// nothing to check and is dropped (no later call can come by the holder,
// as above); an object an entry expects to FIND that died can never be
// found again, and the region is dead (see Reads::dead). What is still
// counted: see the list at `weaken`. An entry
// of anything else is never dropped: one that is not as it was read when the
// traced body is over refuses the trace, unless the run's own recorded
// writes to that very item left what is there (see _region_settled and
// wrote.rs), because what else changed it is something no region would do
// again; and one that changes later is a later call's miss. That is one
// moment for every kind of entry (_region_settled, which says what that
// rests on). A read the run makes again (of an item, of a container whole,
// of a length, of a cell, of a slot, of a name of a class, of the class of
// an object, of the bases of a class) is held to the first in the same
// way, at the read.
//
// WHILE THE TRACE RUNS the entries let go of what nobody but the trace's
// records refers to, at the sweeps of made.rs (THE THREE RECORDS; `swept`).
// Such an object is one the program has dropped: no instruction of the run
// comes by it again, and no later call does. So what was read FROM it (its
// items, its length, all of it, its slots, its class, its __dict__, its
// code and defaults) is settled there as it would be when the body is over,
// by the first of the two rules above: nothing can change it, so there is
// nothing to check, and the entry is dropped; and no table answers for the
// object's address any more (an object made later at that address is
// another): the tables keyed by an address alone are told of every object
// that went, those keyed by an address and a name are looked through
// where an entry or a logged write of such an object went, which is where
// one of them can name it (`swept`). A sweep looks at the entries
// recorded since a number of sweeps ago (made.rs GENERATIONS), each kind
// in the order recorded. One comparison is made for a dropped object as
// the end makes it
// for every object: that its class is the class it was first seen with.
// What was read from a container the run made and still has is no entry
// either (the second rule), so an item of it, or its whole content, that
// holds an object only the records refer to is dropped too: the container
// no longer holds that object. An object that an entry of anything else
// expects to FIND (an item of a container that was there before the run,
// what a cell or a slot held) stays counted, as before: that entry is a
// check of the region, which names the object.
//
// The writes of the traced run to what outlives it are recorded by writes.rs:
// a region makes them again, in order, on every run. Here is what they mean
// for the reads. What the run reads of an item after it wrote that item is
// what it wrote, and no entry. What it read of a container (or an object)
// before writing to it stays as it was read, so the region is entered only
// in the state the trace found before its writes; a run that changes what
// it read (a counter) therefore finds a state no later call has again, and
// every call gets a region of its own until the place closes. A container
// read whole after the run changed it is refused.

use std::cell::Cell;
use crate::exec::cells::{Borrows, ThreadCell};
use std::collections::{HashMap, HashSet};

use pyo3::ffi;
use pyo3::ffi::PyObject;
use pyo3::prelude::*;

use super::asked;
use super::exact;
use super::ffi::*;
use super::overlap::Overlap;
use super::parked;
use super::pin::{self, Pin};
use super::special;
use crate::bindings::ffi as tffi;
use super::tensor_key::{Keys, TensorKey};
use super::wrote::{self, How, Since};

// What a tensor answers about itself that a region neither checks nor
// computes, so that a trace that asks is refused: what autograd keeps on it,
// which memory and which object it is, how often it was written, and the
// marks a region does not look at (conjugate, negative, zero, names,
// coalesced). A region finds a tensor argument by its key alone (its class,
// dtype, device, sizes, strides, requires_grad and the names of its own
// attributes: exec/tensor_key.rs), and makes the tensors of its block anew. The one list of these: exec/shown.rs takes the methods among them
// out of torch's functions that only compute.
pub(super) const UNCHECKED_OF_A_TENSOR: &[&str] = &[
    "grad",
    "grad_fn",
    "_grad",
    "_grad_fn",
    "_base",
    "is_leaf",
    "output_nr",
    "retains_grad",
    "_version",
    "_cdata",
    "data_ptr",
    "storage_offset",
    "untyped_storage",
    "storage",
    "is_set_to",
    "is_shared",
    "is_pinned",
    "is_inference",
    "_is_view",
    "is_conj",
    "is_neg",
    "_is_zerotensor",
    "has_names",
    "is_coalesced",
    "__dict__",
];

// Entries a region may have, and items a container read whole may have.
const MAX_ENTRIES: usize = 1 << 15;
const MAX_ITEMS: usize = 1 << 12;
// A round of the sweep drops what only the records hold; what was held by
// something a round dropped goes in the next (a call's arguments, held by the
// cells of a closure, held by the closure).
const SWEEP_ROUNDS: usize = 64;
// How deep what C code is handed is walked (a tuple in a tuple, a slice in a
// slice): one that nests deeper refuses the trace.
const MAX_DEPTH: usize = 64;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Want {
    Absent,
    Present,
    // The same object.
    Is,
    // An int, float or str of the same type and value.
    Equal,
}

struct Item {
    key: Py<PyAny>,
    want: Want,
    value: Option<Pin>,
    // How many writes the run had recorded when this was read (see wrote.rs);
    // the same of every `after` below.
    after: usize,
    // What the run's own recorded writes since the read left here, if one
    // was to it (see Left): the same of every `left` below.
    left: Option<Left>,
}

// A frame under the traced body that is running: its function, when it was
// entered (as frames() counts), and the last subscript of a dict in it that
// left an entry holding the object it found.
#[derive(Clone, Copy)]
struct Running {
    func: usize,
    entered: u64,
    read: Option<Subscript>,
}

// Such a subscript: the dict, the key and what was found, by address; the
// instruction it was (INSTRS); the frame's first two locals when it ran (by
// address, never read through; 0: the thread's innermost frame was not one
// of the frame's function); and what the item's entry wanted before it,
// and since when (None: there was no entry).
#[derive(Clone, Copy)]
struct Subscript {
    holder: usize,
    key: usize,
    value: usize,
    instr: u64,
    locals: (usize, usize),
    before: Option<(Want, usize)>,
}

// The reference an entry counted for a value it no longer holds to: parked
// until the trace's gate, as every record the trace lets go of.
struct LetGo(Pin);

impl parked::Holds for LetGo {
    fn each(&self, f: &mut dyn FnMut(*mut PyObject)) {
        self.0.counts().into_iter().for_each(|o| f(o.as_ptr()));
    }
}

struct Whole {
    // A dict's keys then values pairwise; a list's or a set's items.
    items: Vec<Pin>,
    // Where it was read (for describe).
    at: String,
    after: usize,
    // What it holds once the run's own writes since the read are made on
    // what was read, if there were any.
    left: Option<Vec<Left>>,
}

#[derive(Clone, Copy, PartialEq)]
enum Holder {
    Dict,
    List,
    Set,
}

struct Group {
    holder: Pin,
    kind: Holder,
    // The dict's version tag when the group last held.
    version: Cell<u64>,
    items: Vec<Item>,
    whole: Option<Whole>,
    len: Option<isize>,
    len_after: usize,
    // The length once the run's own writes since it was read have grown it,
    // if they did.
    len_left: Option<isize>,
    // Read whole (or measured) after the traced run changed it.
    late: bool,
    late_at: String,
    // A namespace a global was loaded from: there before any run.
    root: bool,
    // The sweeps the trace had made when the entry was recorded (made.rs
    // GENERATIONS): the same of every `born` below. A sweep looks at the
    // entries of a kind from a stamp on; they are in the order recorded.
    born: u32,
}

struct Typed {
    obj: Pin,
    class: Pin,
    born: u32,
}

// A class and the tuple it resolves its bases in.
struct Mro {
    class: Pin,
    mro: Py<PyAny>,
}

struct Class {
    class: Pin,
    // Not 0: the names are looked up in the class's own namespace and in
    // that of no base (tr_own_lookup): what super() goes by, class by
    // class, and what type's own descriptors read. The entry then goes by
    // the version tag of that namespace, which is here (tr_own_version:
    // the dict is the class's for as long as the class lives): a store
    // into the dict behind the class moves that tag and not the class's,
    // and a class with no tag to go by has one there.
    own: usize,
    // The class's version tag when the entry last held, or its namespace's.
    tag: Cell<u64>,
    // What the class has under each name looked up (None: nothing), found
    // when the name was read (see looked).
    names: Vec<(Py<PyAny>, Option<Pin>)>,
}

struct Read {
    // A cell (name None) or an object and the attribute a C descriptor gives.
    obj: Pin,
    name: Option<Py<PyAny>>,
    want: Want,
    value: Option<Pin>,
    // Where an attribute was read, for the refusal if it can't be checked.
    at: String,
    after: usize,
    left: Option<Left>,
    // For a slot: the object's class, that class's version tag, and
    // whether the read is the object's `__dict__` under the plain getset of
    // a heap class, as a check last found it (tr_dict_slot_plain); tag 0:
    // not asked, or the class has no tag to go by. While the object is of
    // that class and the class has that tag the answer stands: for a yes
    // `holds` reads the dict the object has without the lookup
    // (tr_dict_slot_now), for a no it is not asked for again.
    plain: Cell<(usize, u32, bool)>,
    // Where the value is, for a field of a class (tr_type_field: its name,
    // which no version tag follows, its bases, their order); 0: no such
    // read. The check reads it there.
    field: usize,
    born: u32,
}

// A Python function a frame of which ran under the traced body: the code
// that ran, and the defaults its call was filled from, are the function's
// for as long as it has them (`f.__code__ = ...`, `f.__defaults__ = ...`).
struct Function {
    func: Pin,
    code: Pin,
    defaults: Option<Pin>,
    kwdefaults: Option<Pin>,
    born: u32,
}

// An object and the __dict__ its attributes were read from: the items read
// are the object's for as long as it has that dict (`obj.__dict__ = {...}`).
struct Dicted {
    obj: Pin,
    dict: Pin,
    born: u32,
}

// A tensor the traced run found by a read (an item, a cell, an attribute:
// state, not an argument) and asked something of: its dtype or shape, whether
// it requires grad, its length, its class, a method. The answer is in the
// region as a constant or as the path taken, and the block's guard covers the
// region's arguments only: the region is entered while the tensor has the
// key it had when it was first asked (one that is also among what the place
// was entered with: the key it had when the trace began, see
// _region_settled). It lives as long as an entry that leads to the tensor
// (see led): the read that found it says it is still the one.
struct Keyed {
    obj: Pin,
    key: TensorKey,
    // See Asked.
    ours: bool,
    // The tensor is also a constant of the region with this very key (set
    // by Reads::constants): `check` leaves the question to the constant,
    // which it asks first and which counts the object.
    constant: Cell<bool>,
}

// A tensor the run asked something of, while the trace runs: most are the
// run's own (an argument, a result), so it is held weakly, and a tensor made
// later at the address of one that died is asked anew.
struct Asked {
    weak: Py<PyAny>,
    // None: it has no key (see exec/tensor_key.rs).
    key: Option<TensorKey>,
    // An input of the trace or the result of an operator it recorded (see
    // _region_settled): the guard's to compare, or the graph's to make.
    ours: bool,
    // It no longer had that key when the body was over.
    changed: bool,
}

#[derive(Default)]
struct Entries {
    groups: Vec<Group>,
    typed: Vec<Typed>,
    classes: Vec<Class>,
    reads: Vec<Read>,
    functions: Vec<Function>,
    dicted: Vec<Dicted>,
    mros: Vec<Mro>,
    // abc's counter of registrations when a class with ABCMeta's machinery
    // was asked about.
    abc: Option<u64>,
    keyed: Vec<Keyed>,
}

impl Entries {
    fn len(&self) -> usize {
        let groups: usize = self.groups.iter().map(|g| g.items.len() + g.whole.as_ref().map_or(0, |w| w.items.len()) + usize::from(g.len.is_some())).sum();
        let asked = self.mros.len() + usize::from(self.abc.is_some());
        groups + self.typed.len() + self.classes.iter().map(|c| c.names.len()).sum::<usize>() + self.reads.len() + self.functions.len() + self.dicted.len() + asked + self.keyed.len()
    }

    // The body is over: every entry the run itself wrote to since it read
    // there is given what those writes left (see Left), from the log, as
    // `settled` answers it for each kind. (Every pin is counted: none is
    // dead.)
    unsafe fn leave(&mut self, log: &wrote::Log) {
        for g in &mut self.groups {
            let (h, kind) = (g.holder.as_ptr(), g.kind);
            for i in &mut g.items {
                i.left = Left::since(i.put(log, h, kind));
            }
            if let Some(w) = &mut g.whole {
                let was: Vec<*mut PyObject> = w.items.iter().map(|p| p.as_ptr()).collect();
                let made = match kind {
                    Holder::Dict => log.dict(h, w.after, was.clone()),
                    Holder::List => log.list(h, w.after, was.clone()),
                    Holder::Set => log.set(h, w.after, was.clone()),
                };
                w.left = match made {
                    Some(made) if made == was => None,
                    Some(made) => Some(made.into_iter().map(|m| Left::of(m)).collect()),
                    // Writes the log cannot make on what was read.
                    None => Some(vec![Left::Unplaced]),
                };
            }
            let grew = log.grew(h, g.len_after);
            g.len_left = g.len.filter(|_| grew != 0).map(|n| n + grew);
        }
        for r in &mut self.reads {
            r.left = Left::since(r.put(log));
        }
    }
}

// The reads of a trace in progress.
#[derive(Default)]
struct Trace {
    entries: Entries,
    group_of: HashMap<usize, usize>,
    class_of: HashMap<(usize, bool), usize>,
    seen: HashSet<(usize, usize)>,
    refused: Option<String>,
    count: usize,
    // The items (holder, key) the traced run wrote (see writes.rs), and the
    // containers it changed.
    written: HashSet<(usize, usize)>,
    changed: HashSet<usize>,
    // The defaultdicts a load of the traced run stored a missing key into,
    // with where.
    filled: HashMap<usize, String>,
    // The tensors the run asked something of, in order, and each one's place
    // by address.
    asked_of: Vec<Asked>,
    asked_at: HashMap<usize, usize>,
    // The run's recorded writes, as what they left where it had read, until
    // the body is over (see _region_settled).
    wrote: wrote::Log,
    // What was no longer as it was read, and no write of the run explains
    // it, by the address of what it was read from: found when the run read
    // an item again (see item) and when the body was over (see
    // _region_settled).
    stale: Vec<(Stale, usize, String)>,
    // The cells whose content then was what the run's own last store into
    // them put there: what such a cell held before is no check.
    restored: HashSet<usize>,
    // The tuples and containers one handing to C code has walked (see
    // through).
    walked: HashSet<usize>,
    // Where the read of a cell (name 0) or of an attribute a descriptor of
    // C gives is among the entries, by the addresses of the object and the
    // name, while the body runs.
    read_at: HashMap<(usize, usize), usize>,
    // Which class each object whose class decided something was of when
    // that was first recorded, and the place of each class among the orders
    // of bases: by address, while the body runs.
    typed_as: HashMap<usize, usize>,
    mro_at: HashMap<usize, usize>,
    // What the trace itself has bound on classes of the program's while the
    // body runs (see _region_bound).
    bound: Vec<Py<PyAny>>,
    // The dicts found to hold only keys that are a str or an int (see
    // looks_up), each with the version tag it had then.
    plain: HashMap<usize, u64>,
    // What the instruction or the callee does with what is being handed
    // over (see Use).
    how: Use,
    // How deep the walk of what is being handed over is (see MAX_DEPTH).
    depth: usize,
    // What is being handed on is an item of a container or a member of a
    // slice (see handed).
    inside: bool,
    // The iterators of C the run made that give only values (see
    // Trace::yielded), by address.
    gives_values: HashSet<usize>,
    // Those that give pairs whose first is a value (a zip whose first
    // operand holds values, an enumerate).
    gives_pairs: HashSet<usize>,
    // Per depth of frames under the body: when (as frames() counts) a
    // frame at that depth last gave something that is no value to whatever
    // resumed or called it, and of which class; and the same for
    // something that is neither a value nor a pair whose first is one
    // (see frame_gives).
    given: HashMap<u32, [Option<(u64, String)>; 2]>,
    // The frames under the body that are running, by depth, and the one
    // that ended last if it returned what its last instruction, a subscript
    // of a dict, found (see asked_whether).
    running: HashMap<u32, Running>,
    ended: Option<(u32, Running)>,
}

// What an instruction or a callee of C does with what it is handed, as far
// as that is less than reading it: each says which objects WITH state (see
// stateful) do not refuse the trace there. With none of them an operand is
// read, by code nothing here knows: the default.
#[derive(Clone, Copy, Default)]
struct Use {
    // It asks only WHICH object, or of which class, an operand is (and an
    // item of a container among them): none refuses.
    apart: bool,
    // It compares or hashes an operand (and an item): one whose class does
    // both by which object it is does not refuse.
    compares: bool,
    // It compares an operand with None: one whose class answers that
    // without reading the object (see Builtins::blind) does not refuse.
    none: bool,
    // It takes the items of an operand that is an iterator of C: such an
    // operand does not refuse. (What it gives is told as before: an
    // iterator the run made is over what was read when it was made, a
    // generator gives by frames.)
    iterates: bool,
    // It calls an operand that is a function, a class or a method object,
    // and the call is told as any call: such an operand does not refuse.
    calls: bool,
    // It moves what a container among the operands holds and reads nothing
    // of an item: the items are not handed on.
    moves: bool,
    // The operand is held as an item is (see handed): not at all, if the
    // run made it. The key of a membership test, which was not handed
    // before items were.
    item: bool,
    // It reads what an operand that it iterates gives it, or what a
    // function it calls returns (a truth test, a comparison, a hash, a
    // sum): what it is given there is to be values (see Trace::yielded).
    yields: bool,
    // Of what it is given so, a pair, it reads the first and moves the
    // second (a dict made of pairs).
    pairs: bool,
}

// What a stale read was read from: a cell, a function (its code and
// defaults), an object (its __dict__), a container (an item, all of it, its
// length), a class (what it has under a name), an object (a slot or
// another attribute C code gives). Fresh: an attribute C code makes another
// object for on every read, which no check can compare.
enum Stale {
    Cell,
    Function,
    Dict,
    Group,
    Class,
    Slot,
    Fresh,
}

thread_local! {
    static TRACE: ThreadCell<Option<Trace>> = const { ThreadCell::new(None) };
    // Whether the frames running now are the traced body's.
    static ON: Cell<bool> = const { Cell::new(false) };
    // Frames the eval-frame hook has seen on this thread (the program's:
    // not the executor's own empty function, mod.rs `enter`).
    static FRAMES: Cell<u64> = const { Cell::new(0) };
    // Whether an instr of the traced body (or of a frame under it) is
    // running: a frame entered then is one the body called. One entered
    // between instrs (a finalizer or a weakref callback, run when the
    // executor drops a value) isn't the body's, and isn't recorded.
    static IN_INSTR: Cell<bool> = const { Cell::new(false) };
    // How many frames the executor is running on this thread, one inside
    // the other.
    static DEPTH: Cell<u32> = const { Cell::new(0) };
    // How often an instruction of a frame that records its reads began or
    // went on (after a frame under it) on this thread: two reads of one
    // count are of one instruction with no frame in between.
    static INSTRS: Cell<u64> = const { Cell::new(0) };
}

// The executor starts to run a frame (or to run one on: a generator).
#[inline]
pub fn frame_begins() {
    DEPTH.set(DEPTH.get() + 1);
}

// The frame the executor ran gives `value` (NULL: it raised) to whatever
// called or resumed it. Under a trace, with an instruction in flight, that
// may be C code that reads what it is given where no instruction shows it
// (any, sorted with a key): something that is no value is noted, by the
// frame's depth, for the callee to ask about (see Trace::yielded). Nothing
// is held: the note is a class's name.
#[inline]
pub unsafe fn frame_gives(value: *mut PyObject) {
    let depth = DEPTH.get();
    DEPTH.set(depth.saturating_sub(1));
    if ON.get() {
        with(|t| t.frame_ends(depth, value));
    }
    if ON.get() && !value.is_null() && !plain_value(value, 0) {
        let pair = ffi::PyTuple_CheckExact(value) != 0 && ffi::PyTuple_GET_SIZE(value) == 2 && plain_value(ffi::PyTuple_GET_ITEM(value, 0), 0);
        with(|t| {
            let at = t.given.entry(depth).or_default();
            at[0] = Some((FRAMES.get(), type_name(value)));
            if !pair {
                at[1] = at[0].clone();
            }
        });
    }
}

// Whether a frame entered now is to record what it reads.
#[inline]
pub fn entered_by_body() -> bool {
    ON.get() && IN_INSTR.get()
}

#[inline]
pub fn in_instr() -> bool {
    IN_INSTR.get()
}

#[inline]
pub fn set_in_instr(on: bool) -> bool {
    if on {
        INSTRS.set(INSTRS.get().wrapping_add(1));
    }
    IN_INSTR.replace(on)
}

#[inline]
pub fn on() -> bool {
    ON.get()
}

#[inline]
pub fn frames() -> u64 {
    FRAMES.get()
}

#[inline]
pub fn frame_entered() {
    FRAMES.set(FRAMES.get().wrapping_add(1));
}

// Starts the reads of a trace on this thread.
pub fn begin() {
    super::foreign::begin();
    // Looked up here, outside the executor: not a read of the body's.
    builtins();
    super::made::clear();
    asked::init();
    super::built::init();
    TRACE.put(Some(Trace::default()));
    OWNER.set(Owner::Trace);
}

pub fn end() {
    super::made::clear();
    // (The reads of a trace that came to nothing: parked like every record
    // of a trace, and let go of at its gate.)
    if let Some(mut t) = TRACE.out() {
        parked::park(std::mem::take(&mut t.entries));
        parked::park(std::mem::take(&mut t.wrote));
    }
    ON.set(false);
    OWNER.set(Owner::Nobody);
}

// Records while it lives: around the traced body, and around what the
// trace's own handlers call back into.
pub struct Recording(bool);

impl Recording {
    pub fn start() -> Recording {
        let active = TRACE.read(|t| t.is_some()).unwrap_or_default();
        Recording(ON.replace(active))
    }

    pub fn pause() -> Recording {
        Recording(ON.replace(false))
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        ON.set(self.0);
    }
}

fn with(f: impl FnOnce(&mut Trace)) {
    // (A read made while one is being recorded isn't the body's, and the
    // trace gives up: cells.rs.)
    TRACE.write(|t| {
        if let Some(t) = t.as_mut().filter(|t| t.refused.is_none()) {
            f(t);
            if t.count > MAX_ENTRIES {
                t.refused = Some(format!("it depends on more than {MAX_ENTRIES} reads"));
            }
            if let Some(why) = t.refused.as_mut() {
                why.push_str(&unsafe { place() });
            }
        }
    });
}

// The trace on this thread was shown an object whose death runs code of the
// program's, going where a record of it would keep that object alive
// (made.rs WHEN A DEATH RUNS CODE). It is no region, and its records (the
// reads, the writes, what the run made) let go of all they hold HERE and
// not at its gate: what the run drops from here on dies where the run drops
// it. Nothing of the program's dies of this that the run had not let go of
// already.
pub(super) fn gives_up(why: String) {
    if super::region::tracing() {
        super::trace_switch::abandon(&why, false);
    }
    let had = TRACE.write(|t| t.as_mut().map(|t| std::mem::replace(t, Trace { refused: Some(why), ..Trace::default() })));
    super::writes::gives_up();
    drop(had);
    super::made::quiet();
}

// The record of what the run made let go of the object at `at` (made.rs
// `forget`): nothing here answers for that address from now on. The two
// tables of iterators are the ones that name an object the run made by its
// address with no reference of an entry's to it.
pub(super) fn forgot(at: usize) {
    TRACE.write(|t| {
        if let Some(t) = t.as_mut() {
            t.gives_values.remove(&at);
            t.gives_pairs.remove(&at);
        }
    });
}

// " (in QUALNAME, line N)" for the frame running now.
unsafe fn place() -> String {
    let f = tr_current_frame(ffi::PyThreadState_Get());
    if f.is_null() {
        return String::new();
    }
    let line = PyCode_Addr2Line(tr_frame_code(f), tr_frame_get_instr(f) * 2);
    format!(" (in {}, line {line})", text(tr_frame_qualname(f)))
}

// The trace can't be a region: it depends on something no check covers.
pub fn refuse(why: String) {
    with(|t| t.refused = Some(why));
}

unsafe fn exact_scalar(o: *mut PyObject) -> bool {
    let tp = ffi::Py_TYPE(o);
    tp == &raw mut ffi::PyLong_Type || tp == &raw mut ffi::PyFloat_Type || tp == &raw mut ffi::PyUnicode_Type
}

// An exact int, float, str or bytes, None or a bool: an object that holds
// no other and that no death of runs code (as Left::Exact has them).
pub(super) unsafe fn exact_value(o: *mut PyObject) -> bool {
    exact_scalar(o) || ffi::PyBytes_CheckExact(o) != 0 || o == ffi::Py_None() || ffi::PyBool_Check(o) != 0
}

// A key the engine may look up itself: a str or an int, and no instance of a
// subclass of one (whose class hashes and compares it).
unsafe fn key_ok(k: *mut PyObject) -> bool {
    let tp = ffi::Py_TYPE(k);
    tp == &raw mut ffi::PyLong_Type || tp == &raw mut ffi::PyUnicode_Type
}

unsafe fn want_of(o: *mut PyObject) -> Want {
    if exact_scalar(o) { Want::Equal } else { Want::Is }
}

pub(super) unsafe fn own(o: *mut PyObject) -> Py<PyAny> {
    Py::from_borrowed_ptr(Python::assume_attached(), o)
}

// As an entry holds an object while the trace runs.
unsafe fn counted(o: *mut PyObject) -> Pin {
    Pin::counted(o)
}

// What an entry keeps of what a read found (`value`, NULL: nothing), for
// what the run asked: the object where it asked for the value (Is, Equal),
// and NOTHING where it asked only whether something is there. A Present
// entry compares that something is there and never what (see same), so it
// holds no reference: one that counted what was there would keep it alive
// for as long as the region lives. The one answer for an item of a
// container (`key in d`) and for an attribute a descriptor of C gives
// (`hasattr(obj, name)` of a slot).
unsafe fn kept(want: Want, value: *mut PyObject) -> Option<Pin> {
    (!value.is_null() && matches!(want, Want::Is | Want::Equal)).then(|| counted(value))
}

// The first read (`first`: what its entry wants, holds, and when it was
// made) asked only whether something is there, and a later one asks what:
// from here on the value is what the entry checks. The one answer for an
// item (`key in d`, then `d[key]`) and for an attribute (`hasattr(obj,
// name)`, then `obj.name`).
fn valued(first: (&mut Want, &mut Option<Pin>, &mut usize), want: Want, value: Option<Pin>, after: usize) {
    if *first.0 == Want::Present && value.is_some() {
        (*first.0, *first.1, *first.2) = (want, value, after);
    }
}

// Whether `now` (borrowed, NULL: nothing there) is what was read. What is
// wanted Equal is an exact int, float or str (want_of): the one value it is
// to every reader (exec/exact.rs).
unsafe fn same(now: *mut PyObject, want: Want, value: Option<&Pin>) -> bool {
    match want {
        Want::Absent => now.is_null(),
        Want::Present => !now.is_null(),
        Want::Is => value.is_some_and(|v| v.is(now)),
        // (Its pin stays counted. Nothing there is not what was read.)
        Want::Equal => !now.is_null() && value.and_then(Pin::live).is_some_and(|v| exact::same(now, v)),
    }
}

// Whether `now` (NULL: nothing there) is `put`, what the run left there
// (NULL: nothing): that object, or an int, a float or a str of its exact
// value, as an entry compares what it expects (see same).
unsafe fn left(now: *mut PyObject, put: *mut PyObject) -> bool {
    put == now || (!put.is_null() && !now.is_null() && exact_scalar(now) && exact::same(now, put))
}

// What a recorded write of the run left where the run had read before. An
// entry is given it when the body is over (_region_settled, where the log
// of the writes still is) and asked for it at the trace's gate
// (Reads::parted), where the log is gone and everything the trace held is
// let go of. It counts no reference to an object whose death can run code:
// an entry that kept what the run wrote alive would put the object's death
// behind the gate.
enum Left {
    // The write took the item out.
    Nothing,
    // An exact int, float, str or bytes, None or a bool: the object itself
    // (no finalizer, no weak reference, nothing in it to change).
    Exact(Py<PyAny>),
    // A weak reference to what the write put. Dead at the gate: the object
    // is not what is there.
    Weak(Py<PyAny>),
    // What the write put is of a class that takes no weak reference (an
    // exact list, dict or tuple, a cell, an instance with __slots__): its
    // address and its class. NOT EXACT: an object of that class made at
    // that address once the written one died passes for it.
    At(usize, usize),
    // A write the log cannot place: nothing is what it left.
    Unplaced,
}

impl Left {
    unsafe fn of(put: *mut PyObject) -> Left {
        if put.is_null() {
            return Left::Nothing;
        }
        if exact_value(put) {
            return Left::Exact(own(put));
        }
        let weak = ffi::PyWeakref_NewRef(put, std::ptr::null_mut());
        if weak.is_null() {
            ffi::PyErr_Clear();
            return Left::At(put as usize, ffi::Py_TYPE(put) as usize);
        }
        Left::Weak(Py::from_owned_ptr(Python::assume_attached(), weak))
    }

    // For what the log says of an item: None, no write was to it.
    unsafe fn since(put: Since) -> Option<Left> {
        match put {
            Since::Nothing => None,
            Since::Put(put) => Some(Left::of(put)),
            Since::Unplaced => Some(Left::Unplaced),
        }
    }

    // Whether `now` (NULL: nothing there) is what the write left, as
    // `left` answers it while the written object is counted.
    unsafe fn is(&self, now: *mut PyObject) -> bool {
        match self {
            Left::Nothing => now.is_null(),
            Left::Exact(put) => left(now, put.as_ptr()),
            Left::Weak(weak) => {
                let put = ffi::PyWeakref_GetObject(weak.as_ptr());
                !now.is_null() && put != ffi::Py_None() && put == now
            }
            Left::At(at, class) => !now.is_null() && now as usize == *at && ffi::Py_TYPE(now) as usize == *class,
            Left::Unplaced => false,
        }
    }
}

// How a refusal at the trace's gate ends (see Reads::parted).
pub(super) const PARTED: &str = "when its trace has let go of everything it held";

// What a tuple or a frozenset holds (borrowed), or None for anything else:
// the two builtin containers whose items cannot be bound anew, so that what
// leads to one leads to what it holds, and no entry is of one.
unsafe fn fixed(o: *mut PyObject) -> Option<Vec<*mut PyObject>> {
    if ffi::PyTuple_Check(o) != 0 {
        Some((0..ffi::PyTuple_GET_SIZE(o)).map(|i| ffi::PyTuple_GET_ITEM(o, i)).collect())
    } else if ffi::PyAnySet_Check(o) != 0 && ffi::PySet_Check(o) == 0 {
        Some(snapshot(o, Holder::Set))
    } else {
        None
    }
}

pub(super) unsafe fn tensor(o: *mut PyObject) -> bool {
    !tffi::tensor_by_type(o as usize).is_null()
}

pub(super) unsafe fn text(o: *mut PyObject) -> String {
    let mut n: ffi::Py_ssize_t = 0;
    let p = if ffi::PyUnicode_Check(o) != 0 { ffi::PyUnicode_AsUTF8AndSize(o, &mut n) } else { std::ptr::null() };
    if p.is_null() {
        ffi::PyErr_Clear();
        return "?".into();
    }
    String::from_utf8_lossy(std::slice::from_raw_parts(p as *const u8, n as usize)).into_owned()
}

pub(super) unsafe fn type_name(o: *mut PyObject) -> String {
    std::ffi::CStr::from_ptr((*ffi::Py_TYPE(o)).tp_name).to_string_lossy().into_owned()
}

// For a refusal: an int, a float or a str as it prints (C code), anything
// else by its class; NULL is nothing.
unsafe fn shown(o: *mut PyObject) -> String {
    if o.is_null() {
        return "nothing".into();
    }
    if !exact_scalar(o) {
        return format!("a {}", type_name(o));
    }
    let r = ffi::PyObject_Repr(o);
    if r.is_null() {
        ffi::PyErr_Clear();
        return "?".into();
    }
    let out = text(r);
    ffi::Py_DECREF(r);
    out
}

// What the namespace d (a dict) has under the name k (borrowed), NULL if
// nothing: asked only where every key of d, and k, is a str itself
// (names.rs; NULL too where it is not, and counted). No Python code runs.
pub(super) unsafe fn dict_get(d: *mut PyObject, k: *mut PyObject) -> *mut PyObject {
    tr_names_get(d, k)
}

// The dict's own lookup of an ITEM by its key (borrowed; NULL: none), for
// who has asked first that neither the key nor a key of the dict is
// compared or hashed by code of the program: `find` and `snapshot` here (a
// dict whose every key is a str or an int, by such a key) and the recorder
// of writes behind its `unaskable`. Never for a name in a namespace: that
// is dict_get.
pub(super) unsafe fn key_get(d: *mut PyObject, k: *mut PyObject) -> *mut PyObject {
    let x = ffi::PyDict_GetItemWithError(d, k);
    if x.is_null() && !ffi::PyErr_Occurred().is_null() {
        ffi::PyErr_Clear();
    }
    x
}

// Whether the engine looks a name up on obj as a load of an attribute does
// (names.rs): in the namespaces of its class, in the __dict__ it has, and,
// of a class, in the namespaces of that class. Counts a refusal.
pub(super) unsafe fn asks(obj: *mut PyObject) -> bool {
    tr_names_asks_object(obj) != 0
}

// PyObject_GenericGetAttr(obj, name), a new reference, or NULL: nothing
// there, or the engine does not ask (names.rs: a namespace of obj's class,
// or the __dict__ obj has, holds a key that is no str itself). Of a class,
// its name, its bases and their order are read where they are, which asks
// no namespace (tr_type_field).
unsafe fn generic_get(obj: *mut PyObject, name: *mut PyObject) -> *mut PyObject {
    let field = tr_type_field(obj, name);
    if !field.is_null() {
        ffi::Py_XINCREF(*field);
        return *field;
    }
    if !asks(obj) {
        return std::ptr::null_mut();
    }
    let x = ffi::PyObject_GenericGetAttr(obj, name);
    if x.is_null() {
        ffi::PyErr_Clear();
    }
    x
}

// Whether every key of dict d is a str or an int: finding one again (as an
// OrderedDict does for each step of its iterator) runs no Python code.
unsafe fn plain_keys(d: *mut PyObject) -> bool {
    let (mut pos, mut k, mut v) = (0, std::ptr::null_mut(), std::ptr::null_mut());
    while ffi::PyDict_Next(d, &mut pos, &mut k, &mut v) != 0 {
        if !key_ok(k) {
            return false;
        }
    }
    true
}

// Whether every key of dict d is a str or an int (plain_keys), by the dict's
// version tag where d is the dict last asked about: the items of one dict
// are looked at one after the other.
unsafe fn plain(d: *mut PyObject) -> bool {
    thread_local! {
        static LAST: Cell<(usize, u64, bool)> = const { Cell::new((0, 0, false)) };
    }
    let tag = tr_dict_version(d);
    let (at, was, ok) = LAST.get();
    if tag != 0 && at == d as usize && was == tag {
        return ok;
    }
    let ok = plain_keys(d);
    LAST.set((d as usize, tag, ok));
    ok
}

// What a message of the engine's calls `o`, a callee: its repr where that
// is C code that looks no name up in a namespace of the program's and runs
// none of its code (a Python function, a C function or descriptor, a class
// of the metaclass `type` whose namespaces hold str keys alone: names.rs);
// else its class.
pub(super) unsafe fn said(o: *mut PyObject) -> String {
    let tp = ffi::Py_TYPE(o);
    let plain = [&raw mut ffi::PyFunction_Type, &raw mut ffi::PyCFunction_Type, &raw mut ffi::PyMethodDescr_Type, &raw mut ffi::PyClassMethodDescr_Type, &raw mut ffi::PyWrapperDescr_Type].contains(&tp);
    if !plain && !(tp == &raw mut ffi::PyType_Type && tr_names_asks_class(o as *mut ffi::PyTypeObject) != 0) {
        return format!("a {}", type_name(o));
    }
    let r = ffi::PyObject_Repr(o);
    if r.is_null() {
        ffi::PyErr_Clear();
        return "?".into();
    }
    let out = text(r);
    ffi::Py_DECREF(r);
    out
}

// The item of dict `d` under `key`, a str or an int itself (borrowed; NULL:
// none found), and whether that is what a lookup of the program's finds.
// No code of the program runs here, which a lookup of the dict's own does
// wherever the dict holds a key of a class of the program's (one with the
// hash of `key` is compared by its class's __eq__): the dict's own lookup
// only where every key of the dict is a str or an int, and else a walk over
// its keys that compares `key` with those of its own class alone. A key of
// that class that is equal to `key` is the one entry the program finds
// too. Where the walk finds none, the program may still find a key of
// another class that is equal: not sure. The one way an entry looks an
// item of a dict up, when it is recorded and when it is checked.
unsafe fn find(d: *mut PyObject, key: *mut PyObject) -> (*mut PyObject, bool) {
    if plain(d) {
        return (key_get(d, key), true);
    }
    let (mut pos, mut k, mut v) = (0, std::ptr::null_mut(), std::ptr::null_mut());
    while ffi::PyDict_Next(d, &mut pos, &mut k, &mut v) != 0 {
        if k == key || (ffi::Py_TYPE(k) == ffi::Py_TYPE(key) && exact::same(k, key)) {
            return (v, true);
        }
    }
    (std::ptr::null_mut(), false)
}

// Whether what `holder` holds can be compared in the order C code reads it
// in: an OrderedDict only while its keys are plain (see snapshot).
unsafe fn ordered_ok(holder: *mut PyObject, kind: Holder) -> bool {
    kind != Holder::Dict || tr_ordered(holder) == 0 || plain_keys(holder)
}

// What `holder` holds, in the order its own C code hands it out. An
// OrderedDict's order is not its table's (move_to_end changes the one and
// not the other): its keys are taken from the iterator of OrderedDict
// itself. Call only when ordered_ok.
unsafe fn snapshot(holder: *mut PyObject, kind: Holder) -> Vec<*mut PyObject> {
    let mut out = vec![];
    match kind {
        Holder::Dict if tr_ordered(holder) != 0 => {
            let keys = tr_ordered_keys(holder);
            while !keys.is_null() {
                let k = ffi::PyIter_Next(keys);
                if k.is_null() {
                    break;
                }
                // The dict holds the key as well.
                ffi::Py_DECREF(k);
                let v = key_get(holder, k);
                if v.is_null() {
                    break;
                }
                out.extend([k, v]);
            }
            ffi::Py_XDECREF(keys);
            ffi::PyErr_Clear();
        }
        Holder::Dict => {
            let (mut pos, mut k, mut v) = (0, std::ptr::null_mut(), std::ptr::null_mut());
            while ffi::PyDict_Next(holder, &mut pos, &mut k, &mut v) != 0 {
                out.push(k);
                out.push(v);
            }
        }
        Holder::List => out.extend((0..ffi::PyList_GET_SIZE(holder)).map(|i| ffi::PyList_GET_ITEM(holder, i))),
        Holder::Set => {
            let (mut pos, mut k, mut h) = (0, std::ptr::null_mut(), 0);
            while _PySet_NextEntry(holder, &mut pos, &mut k, &mut h) != 0 {
                out.push(k);
            }
        }
    }
    out
}

unsafe fn size(holder: *mut PyObject, kind: Holder) -> isize {
    match kind {
        Holder::Dict => ffi::PyDict_Size(holder),
        Holder::List => ffi::PyList_GET_SIZE(holder),
        Holder::Set => ffi::PySet_Size(holder),
    }
}

// What the run's recorded writes since `after` say of item `key` of
// `holder` (an index of a list from the front, as an item is read).
unsafe fn put(log: &wrote::Log, holder: *mut PyObject, kind: Holder, key: *mut PyObject, after: usize) -> Since {
    match kind {
        Holder::Dict => log.item(holder, after, key),
        Holder::List => log.index(holder, after, ffi::PyLong_AsSsize_t(key)),
        // (No read is of an item of a set.)
        Holder::Set => Since::Unplaced,
    }
}

impl Item {
    // What `holder` has as this item now (borrowed), NULL for nothing.
    unsafe fn now(&self, holder: *mut PyObject, kind: Holder) -> *mut PyObject {
        match kind {
            Holder::Dict => find(holder, self.key.as_ptr()).0,
            Holder::List => {
                let i = ffi::PyLong_AsSsize_t(self.key.as_ptr());
                if i >= 0 && i < ffi::PyList_GET_SIZE(holder) { ffi::PyList_GET_ITEM(holder, i) } else { std::ptr::null_mut() }
            }
            Holder::Set => std::ptr::null_mut(),
        }
    }

    // (Of a dict that holds a key of another kind: only what find is sure
    // of. That a key is absent is not, there.)
    unsafe fn holds(&self, holder: *mut PyObject, kind: Holder) -> bool {
        (kind != Holder::Dict || find(holder, self.key.as_ptr()).1) && same(self.now(holder, kind), self.want, self.value.as_ref())
    }

    // What the run's own writes since the read say of the item.
    unsafe fn put(&self, log: &wrote::Log, holder: *mut PyObject, kind: Holder) -> Since {
        put(log, holder, kind, self.key.as_ptr(), self.after)
    }

    // Whether the item is as the run left it: what its own last write put
    // there, or with no such write, as it was read. Never with a write the
    // log cannot place.
    unsafe fn settled(&self, log: &wrote::Log, holder: *mut PyObject, kind: Holder) -> bool {
        match self.put(log, holder, kind) {
            Since::Put(put) => left(self.now(holder, kind), put),
            Since::Nothing => self.holds(holder, kind),
            Since::Unplaced => false,
        }
    }

    // At the trace's gate: whether the item is what the run's own last
    // write to it left (see Left), or with no such write, as it was read.
    // `settled`'s answer, asked again without the log.
    unsafe fn parted(&self, holder: *mut PyObject, kind: Holder) -> bool {
        let now = self.now(holder, kind);
        match &self.left {
            Some(left) => left.is(now),
            None => same(now, self.want, self.value.as_ref()),
        }
    }

    // For a refusal: what the item was to be, and what is there.
    unsafe fn differs(&self, log: &wrote::Log, holder: *mut PyObject, kind: Holder) -> String {
        let was = match (self.put(log, holder, kind), self.want) {
            (Since::Put(put), _) => format!("{} by the run's own write", shown(put)),
            (Since::Unplaced, _) => "what a write of the run that cannot be placed left (under a key that may be this one, or behind a deletion from the list)".into(),
            (Since::Nothing, Want::Absent) => "nothing".into(),
            (Since::Nothing, Want::Present) => "something".into(),
            (Since::Nothing, Want::Is | Want::Equal) => shown(self.value.as_ref().map_or(std::ptr::null_mut(), |v| v.as_ptr())),
        };
        format!("item {} of a {}, which was {was} and is {}", shown(self.key.as_ptr()), type_name(holder), shown(self.now(holder, kind)))
    }
}

impl Whole {
    unsafe fn holds(&self, holder: *mut PyObject, kind: Holder) -> bool {
        if !ordered_ok(holder, kind) {
            return false;
        }
        let now = snapshot(holder, kind);
        now.len() == self.items.len() && now.iter().zip(&self.items).all(|(a, b)| b.live().is_some_and(|b| *a == b || (exact_scalar(*a) && exact::same(*a, b))))
    }

    // Whether `holder` holds what the run left: what was read with the
    // run's own writes since the read made on it, in order (with none: what
    // was read). (While the trace runs every pin is counted: none is dead.)
    unsafe fn settled(&self, log: &wrote::Log, holder: *mut PyObject, kind: Holder) -> bool {
        let was: Vec<*mut PyObject> = self.items.iter().map(|p| p.as_ptr()).collect();
        let made = match kind {
            Holder::Dict => log.dict(holder, self.after, was),
            Holder::List => log.list(holder, self.after, was),
            Holder::Set => log.set(holder, self.after, was),
        };
        let Some(made) = made.filter(|_| ordered_ok(holder, kind)) else { return false };
        let now = snapshot(holder, kind);
        // A set's members are in no order.
        now.len() == made.len() && if kind == Holder::Set { made.iter().all(|m| now.iter().any(|n| left(*n, *m))) } else { now.iter().zip(&made).all(|(n, m)| left(*n, *m)) }
    }

    // At the trace's gate: `settled`'s answer without the log.
    unsafe fn parted(&self, holder: *mut PyObject, kind: Holder) -> bool {
        let Some(left) = &self.left else { return self.holds(holder, kind) };
        if !ordered_ok(holder, kind) {
            return false;
        }
        let now = snapshot(holder, kind);
        // A set's members are in no order.
        now.len() == left.len() && if kind == Holder::Set { left.iter().all(|m| now.iter().any(|n| m.is(*n))) } else { now.iter().zip(left).all(|(n, m)| m.is(*n)) }
    }
}

// For a refusal: what an entry expected by a pin that may have died.
unsafe fn expected(want: Want, value: Option<&Pin>, left: Option<&Left>) -> String {
    match (left, want, value) {
        (Some(_), _, _) => "what the run's own write left".into(),
        (None, Want::Absent, _) => "nothing".into(),
        (None, Want::Present, _) => "something".into(),
        (None, _, Some(v)) if !v.dead() => shown(v.as_ptr()),
        _ => "an object that is gone".into(),
    }
}

impl Group {
    // At the trace's gate (Reads::parted), of the holder `h`: what of the
    // group is neither as it was read nor as the run's own writes left it,
    // as a refusal says it. None: nothing.
    unsafe fn parted(&self, h: *mut PyObject) -> Option<String> {
        let (kind, of) = (self.kind, type_name(h));
        if let Some(i) = self.items.iter().find(|i| !i.parted(h, kind)) {
            return Some(format!("item {} of a {of}, which was {} and is {} {PARTED}", shown(i.key.as_ptr()), expected(i.want, i.value.as_ref(), i.left.as_ref()), shown(i.now(h, kind))));
        }
        if let Some(w) = self.whole.as_ref().filter(|w| !w.parted(h, kind)) {
            return Some(format!("a {of} whole{}, which holds something else {PARTED}", w.at));
        }
        let n = size(h, kind);
        self.len.map(|was| self.len_left.unwrap_or(was)).filter(|was| n != *was).map(|was| format!("the length of a {of}, which was {was} and is {n} {PARTED}"))
    }

    unsafe fn holds(&self) -> bool {
        let h = self.holder.as_ptr();
        self.len.is_none_or(|n| size(h, self.kind) == n) && self.items.iter().all(|i| i.holds(h, self.kind)) && self.whole.as_ref().is_none_or(|w| w.holds(h, self.kind))
    }

    fn empty(&self) -> bool {
        self.items.is_empty() && self.whole.is_none() && self.len.is_none() && !self.late
    }

    // The length read first, or that of what was read whole, and how many
    // writes the run had recorded then.
    fn measured(&self) -> Option<(isize, usize)> {
        let per = if self.kind == Holder::Dict { 2 } else { 1 };
        self.len.map(|n| (n, self.len_after)).or_else(|| self.whole.as_ref().map(|w| ((w.items.len() / per) as isize, w.after)))
    }
}

impl Class {
    // The one answer to "does the class have under this name what the run
    // read there": the names (by their place) under which it has something
    // else now, each with what it has (NULL: nothing). Asked when the run
    // reads a name of the class again (Trace::looked), when the body is
    // over (_region_settled), when the trace has taken its own objects off
    // the classes (_region_reads), and before a region is entered (holds).
    unsafe fn differing(&self) -> impl Iterator<Item = (usize, *mut PyObject)> + '_ {
        let tp = self.class.as_ptr() as *mut ffi::PyTypeObject;
        // (A class the engine does not ask, names.rs, has under no name
        // what was read there.)
        let asked = tr_names_asks_class(tp) != 0;
        self.names.iter().enumerate().filter_map(move |(i, (name, had))| {
            let now = match self.own {
                _ if !asked => std::ptr::null_mut(),
                0 => tr_type_lookup(tp, name.as_ptr()),
                _ => tr_own_lookup(tp, name.as_ptr()),
            };
            (!asked || !pin::was(had, now)).then_some((i, now))
        })
    }

    unsafe fn holds(&self) -> bool {
        self.differing().next().is_none()
    }

    // The tag to remember (0: none to go by), and whether it is still the
    // one remembered: one comparison.
    unsafe fn version(&self, tp: *mut ffi::PyTypeObject) -> u64 {
        if self.own != 0 { *(self.own as *const u64) } else { tr_type_version(tp) as u64 }
    }

    unsafe fn unchanged(&self, tp: *mut ffi::PyTypeObject) -> bool {
        if self.own != 0 { *(self.own as *const u64) == self.tag.get() } else { tr_type_version_is(tp, self.tag.get() as u32) != 0 }
    }

    // For a refusal: the name at place `i`, what was read there and `now`.
    unsafe fn differs(&self, i: usize, now: *mut PyObject, when: &str) -> String {
        let (name, had) = &self.names[i];
        let was = had.as_ref().map_or(std::ptr::null_mut(), |v| v.as_ptr());
        let class = std::ffi::CStr::from_ptr((*(self.class.as_ptr() as *mut ffi::PyTypeObject)).tp_name).to_string_lossy();
        let has = if self.own != 0 { "itself has" } else { "has" };
        format!("what the class {class} {has} as .{}, which was {} and is {} {when}", text(name.as_ptr()), shown(was), shown(now))
    }
}

impl Mro {
    // The same classes in the same order: bases bound back make an equal
    // tuple, not the same one.
    unsafe fn holds(&self) -> bool {
        let (now, was) = ((*(self.class.as_ptr() as *mut ffi::PyTypeObject)).tp_mro, self.mro.as_ptr());
        let n = ffi::PyTuple_GET_SIZE(was);
        now == was || (!now.is_null() && ffi::PyTuple_GET_SIZE(now) == n && (0..n).all(|i| ffi::PyTuple_GET_ITEM(now, i) == ffi::PyTuple_GET_ITEM(was, i)))
    }
}

impl Function {
    // Three fields of the function object: no attribute is looked up.
    unsafe fn holds(&self) -> bool {
        let f = self.func.as_ptr() as *mut ffi::PyFunctionObject;
        self.code.is((*f).func_code) && pin::was(&self.defaults, (*f).func_defaults) && pin::was(&self.kwdefaults, (*f).func_kwdefaults)
    }
}

impl Read {
    // Whether `now` (NULL: nothing) is what the run left in the cell or the
    // slot: what its own last store there since the read put, or with none,
    // what was read; never with a store the log cannot place. The one
    // answer for a read the run makes again (Trace::given, cell) and for
    // the end of the body (_region_settled).
    unsafe fn settled(&self, log: &wrote::Log, now: *mut PyObject) -> bool {
        match self.put(log) {
            Since::Nothing => same(now, self.want, self.value.as_ref()),
            Since::Put(put) => left(now, put),
            Since::Unplaced => false,
        }
    }

    // What the run's own stores since the read say of the cell or the slot.
    unsafe fn put(&self, log: &wrote::Log) -> Since {
        let obj = self.obj.as_ptr();
        match &self.name {
            None => log.cell(obj, self.after),
            Some(name) => log.slot(obj, self.after, name.as_ptr()),
        }
    }

    // At the trace's gate (Reads::parted), of an object that lives: None
    // if the cell or the slot holds what the run's own last store left
    // (see Left) or, with no such store, what was read (`settled`'s answer
    // without the log); else what it holds instead, as a refusal says it.
    // A slot is asked as `holds` asks it.
    unsafe fn parted(&self) -> Option<String> {
        let obj = self.obj.as_ptr();
        let now = match &self.name {
            None => PyCell_Get_borrowed(obj),
            Some(name) => generic_get(obj, name.as_ptr()),
        };
        let ok = match &self.left {
            Some(left) => left.is(now),
            None => same(now, self.want, self.value.as_ref()),
        };
        let was = expected(self.want, self.value.as_ref(), self.left.as_ref());
        let what = match &self.name {
            None => format!("a cell that held {was} and holds {} {PARTED}", shown(now)),
            Some(name) => format!(".{} of a {}, which was {was} and is {} {PARTED}", text(name.as_ptr()), type_name(obj), shown(now)),
        };
        if self.name.is_some() {
            // (The slot holds it too.)
            ffi::Py_XDECREF(now);
        }
        (!ok).then_some(what)
    }

    unsafe fn holds(&self) -> bool {
        match &self.name {
            None => same(PyCell_Get_borrowed(self.obj.as_ptr()), self.want, self.value.as_ref()),
            Some(_) if self.field != 0 => same(*(self.field as *const *mut PyObject), self.want, self.value.as_ref()),
            Some(name) => {
                let obj = self.obj.as_ptr();
                // An object's `__dict__` under the plain getset of a heap
                // class is the dict the object has: read where it is.
                let (class, tag, plain) = self.plain.get();
                let class = class as *mut ffi::PyTypeObject;
                let mut asked = false;
                if tag != 0 {
                    if plain {
                        let mut dict = std::ptr::null_mut();
                        if tr_dict_slot_now(obj, class, tag, &mut dict) != 0 {
                            return same(dict, self.want, self.value.as_ref());
                        }
                    } else {
                        asked = ffi::Py_TYPE(obj) == class && tr_type_version_is(class, tag) != 0;
                    }
                    if !asked {
                        self.plain.set((0, 0, false));
                    }
                }
                // The data descriptor's own answer: no __getattribute__ of
                // the class runs.
                let now = generic_get(obj, name.as_ptr());
                let ok = same(now, self.want, self.value.as_ref());
                ffi::Py_XDECREF(now);
                if ok && !asked {
                    let tp = ffi::Py_TYPE(obj);
                    let mut tag = 0;
                    let plain = tr_dict_slot_plain(tp, name.as_ptr(), B.made().map_or(0, |b| b.dict_getter) as *mut std::ffi::c_void, &mut tag) != 0;
                    self.plain.set((tp as usize, tag, plain));
                }
                ok
            }
        }
    }
}

// A cell's content, borrowed (the cell keeps it alive while the GIL is held).
#[allow(non_snake_case)]
unsafe fn PyCell_Get_borrowed(cell: *mut PyObject) -> *mut PyObject {
    let x = PyCell_Get(cell);
    ffi::Py_XDECREF(x);
    x
}

impl Trace {
    unsafe fn group(&mut self, holder: *mut PyObject, kind: Holder) -> &mut Group {
        let i = match self.group_of.get(&(holder as usize)) {
            Some(i) => *i,
            None => {
                self.entries.groups.push(Group { holder: counted(holder), kind, version: Cell::new(0), items: vec![], whole: None, len: None, len_after: 0, len_left: None, late: false, late_at: String::new(), root: false, born: super::made::clock() });
                self.group_of.insert(holder as usize, self.entries.groups.len() - 1);
                self.entries.groups.len() - 1
            }
        };
        &mut self.entries.groups[i]
    }

    // The first read of an item is the one recorded. A later one is to find
    // what the first found, or what the run's own writes since made of it:
    // anything else changed under the run by no write it recorded, and is
    // noted at once (see _region_settled), whatever the run writes there
    // afterwards.
    unsafe fn item(&mut self, holder: *mut PyObject, kind: Holder, key: *mut PyObject, want: Want, value: *mut PyObject) {
        if kind == Holder::Dict && !self.looks_up(holder, key) {
            // No item, which a check could not find again: the dict whole,
            // which is compared by what it holds, in order, and looks
            // nothing up.
            return self.whole(holder, kind);
        }
        let mut noted = false;
        if self.written.contains(&(holder as usize, key as usize)) {
            match put(&self.wrote, holder, kind, key, 0) {
                // What the run wrote itself is what it reads back, and no
                // entry: if its last write put what is there.
                Since::Put(p) if left(value, p) => return,
                // No recorded write is to the item (the one that marked it
                // raised, or was to a slot of that name): a read as any.
                Since::Nothing => {}
                _ => {
                    self.stale.push((Stale::Group, holder as usize, format!("item {} of a {}, which the run wrote and which is {} when it reads it back", shown(key), type_name(holder), shown(value))));
                    noted = true;
                }
            }
        }
        let value = kept(want, value);
        let after = self.wrote.len();
        // (Seen and no item of the holder: the pair is another kind of read
        // of an object that is also a dict. Then this is the first.)
        let first = if self.seen.insert((holder as usize, key as usize)) { None } else { self.group_of.get(&(holder as usize)).and_then(|g| self.entries.groups[*g].items.iter_mut().find(|i| i.key.as_ptr() == key)) };
        if let Some(i) = first {
            if !noted && !i.settled(&self.wrote, holder, kind) {
                self.stale.push((Stale::Group, holder as usize, format!("{} when the run reads it again", i.differs(&self.wrote, holder, kind))));
            }
            valued((&mut i.want, &mut i.value, &mut i.after), want, value, after);
            return;
        }
        self.count += 1;
        self.group(holder, kind).items.push(Item { key: own(key), want, value, after, left: None });
    }

    // What the entry of item `key` of `holder` wants, and since when.
    fn item_wants(&self, holder: *mut PyObject, key: *mut PyObject) -> Option<(Want, usize)> {
        let items = &self.entries.groups[*self.group_of.get(&(holder as usize))?].items;
        items.iter().find(|i| i.key.as_ptr() == key).map(|i| (i.want, i.after))
    }

    // A subscript of the dict `holder` by `key` was just recorded; `before`:
    // item_wants before it. Noted for the frame it ran in if the entry holds
    // the object it found.
    unsafe fn subscripted(&mut self, holder: *mut PyObject, key: *mut PyObject, before: Option<(Want, usize)>) {
        let found = self.group_of.get(&(holder as usize)).and_then(|g| self.entries.groups[*g].items.iter().find(|i| i.key.as_ptr() == key));
        let value = found.filter(|i| i.want == Want::Is).and_then(|i| i.value.as_ref()).map(|v| v.as_ptr() as usize);
        if let Some(r) = self.running.get_mut(&DEPTH.get()) {
            // (Where a frame starts this module is told its function, not
            // the frame: its locals are read here, where it runs.)
            let frame = tr_current_frame(ffi::PyThreadState_Get());
            let mut locals = (0, 0);
            if !frame.is_null() && tr_frame_func(frame) as usize == r.func && tr_frame_nlocalsplus(frame) >= 2 {
                let slots = tr_frame_localsplus(frame);
                locals = (*slots as usize, *slots.add(1) as usize);
            }
            r.read = value.map(|value| Subscript { holder: holder as usize, key: key as usize, value, instr: INSTRS.get(), locals, before });
        }
    }

    // The frame at `depth` gives `value` (NULL: it raised) to what called
    // it. It is kept as the frame that ended last only if it returns what
    // its last instruction, a subscript of a dict, found.
    fn frame_ends(&mut self, depth: u32, value: *mut PyObject) {
        let ran = self.running.remove(&depth);
        self.ended = ran.filter(|r| !value.is_null() && r.read.is_some_and(|s| s.value == value as usize && s.instr == INSTRS.get())).map(|r| (depth, r));
    }

    // `hasattr(obj, name)` ran frames since `since` and said yes. Its C
    // code drops what it is handed, so a value that reached nothing else
    // was read for its presence. That is taken to be so only where the
    // frame that returned the value was entered by CPython's own fallback
    // for a name the ordinary lookup does not find (slot_tp_getattr_hook:
    // `type(obj).__getattr__(obj, name)`, whose result goes to hasattr and
    // nowhere else), which is so where ALL of this holds; the item's entry
    // is then "something is there":
    //   - the class of obj has NOTHING under `name` (no descriptor of any
    //     kind: a property's getter, an operator.attrgetter, is other C
    //     code that may be handed what a __getattr__ returns and read it)
    //     and its __getattribute__ is object's own. Both are reads the
    //     entry checks (see attr): a property added later is a miss;
    //   - ONE frame was entered under this call, one deeper than the
    //     call: no frame before it, none after it;
    //   - its function is what the class of obj has under __getattr__
    //     (looked up in C), and where its last subscript ran its first two
    //     locals were obj and hasattr's own name object: not a frame of
    //     that function for another object or another name;
    //   - its last instruction was a subscript of a dict by a key the
    //     engine looks up itself, and it returned the object that found:
    //     nothing else of the frame was handed the value;
    //   - the entry holds that object because of that subscript: one that
    //     held it before (an earlier read of the value) stays, and one
    //     that wanted "present" before (`name in d`) wants that again.
    // Anything else leaves the entry as the subscript made it.
    unsafe fn asked_whether(&mut self, obj: *mut PyObject, name: *mut PyObject, since: u64) {
        let Some((depth, ran)) = self.ended.take() else { return };
        let Some(read) = ran.read else { return };
        let tp = ffi::Py_TYPE(obj);
        // What the class has under a name the engine spells (borrowed;
        // None: no such str could be made).
        let under = |spelled: &std::ffi::CStr| {
            let special = ffi::PyUnicode_InternFromString(spelled.as_ptr());
            if special.is_null() {
                ffi::PyErr_Clear();
                return None;
            }
            // (Recorded with the name where the lookup of hasattr itself
            // was: a class that is given another is a miss.)
            let read = self.seen.contains(&(tp as usize, special as usize)) || tr_type_immutable(tp) != 0;
            let found = tr_type_lookup(tp, special);
            ffi::Py_DECREF(special);
            read.then_some(found)
        };
        let (Some(getattr), Some(getattribute)) = (under(c"__getattr__"), under(c"__getattribute__")) else { return };
        let generic = getattribute as usize == builtins().getattribute;
        let recorded = self.seen.contains(&(tp as usize, name as usize)) || tr_type_immutable(tp) != 0;
        if !generic || !recorded || !tr_type_lookup(tp, name).is_null() {
            return;
        }
        let only = ran.entered == FRAMES.get() && ran.entered == since.wrapping_add(1);
        if depth != DEPTH.get() + 1 || !only || getattr.is_null() || ran.func != getattr as usize || read.locals != (obj as usize, name as usize) {
            return;
        }
        let Some(g) = self.group_of.get(&read.holder) else { return };
        let Some(i) = self.entries.groups[*g].items.iter_mut().find(|i| i.key.as_ptr() as usize == read.key) else { return };
        if i.want != Want::Is || !i.value.as_ref().is_some_and(|v| v.as_ptr() as usize == read.value) {
            return;
        }
        let after = match read.before {
            None => i.after,
            Some((Want::Present, after)) => after,
            Some(_) => return,
        };
        (i.want, i.after) = (Want::Present, after);
        if let Some(pin) = i.value.take() {
            parked::park(LetGo(pin));
        }
    }

    // Whether the engine finds item `key` of the dict `d` itself, to record
    // it and to check it later (see find): a str or an int (key_ok) that
    // the dict's own lookup may be asked for, because every key of the dict
    // is such, or that a walk over the dict's keys finds. (By the dict's
    // version tag where that is the one of the last look.)
    unsafe fn looks_up(&mut self, d: *mut PyObject, key: *mut PyObject) -> bool {
        if !key_ok(key) {
            return false;
        }
        let tag = tr_dict_version(d);
        if tag != 0 && self.plain.get(&(d as usize)) == Some(&tag) {
            return true;
        }
        let plain = plain_keys(d);
        if plain && tag != 0 {
            self.plain.insert(d as usize, tag);
        }
        plain || find(d, key).1
    }

    unsafe fn dict_item(&mut self, d: *mut PyObject, key: *mut PyObject, present_only: bool) {
        if !self.looks_up(d, key) {
            return self.whole(d, Holder::Dict);
        }
        let now = find(d, key).0;
        let want = if now.is_null() {
            Want::Absent
        } else if present_only {
            Want::Present
        } else {
            want_of(now)
        };
        self.item(d, Holder::Dict, key, want, now);
    }

    // Notes that `holder`, read before, is not what the run finds now: once
    // per holder.
    unsafe fn again(&mut self, holder: *mut PyObject, what: String) {
        if !self.stale.iter().any(|(kind, at, _)| matches!(kind, Stale::Group) && *at == holder as usize) {
            self.stale.push((Stale::Group, holder as usize, format!("{what} when the run reads it again")));
        }
    }

    // The first read of a container whole is the one recorded. A later one
    // is to find what the first found with the run's own writes since made
    // on it, as a later read of an item is (see item).
    unsafe fn whole(&mut self, holder: *mut PyObject, kind: Holder) {
        if let Some(w) = self.group_of.get(&(holder as usize)).and_then(|i| self.entries.groups[*i].whole.as_ref()) {
            if !w.settled(&self.wrote, holder, kind) {
                let what = format!("a {} whole{}, which holds something else", type_name(holder), w.at);
                self.again(holder, what);
            }
            return;
        }
        // What cannot be compared later is refused when the trace is over,
        // unless the holder died with the run.
        if self.changed.contains(&(holder as usize)) || !ordered_ok(holder, kind) {
            let at = place();
            let g = self.group(holder, kind);
            g.late = true;
            g.late_at = at;
            return;
        }
        let items = snapshot(holder, kind);
        if items.len() > MAX_ITEMS {
            self.refused = Some(format!("it reads a {} of {} items whole", type_name(holder), size(holder, kind)));
            return;
        }
        self.count += items.len() + 1;
        let items = items.into_iter().map(|x| counted(x)).collect();
        let after = self.wrote.len();
        self.group(holder, kind).whole = Some(Whole { items, at: place(), after, left: None });
    }

    unsafe fn length(&mut self, holder: *mut PyObject, kind: Holder) {
        if self.changed.contains(&(holder as usize)) {
            let at = place();
            let g = self.group(holder, kind);
            g.late = true;
            g.late_at = at;
            return;
        }
        let (n, after) = (size(holder, kind), self.wrote.len());
        let g = self.group(holder, kind);
        match g.measured() {
            None => {
                g.len = Some(n);
                g.len_after = after;
                self.count += 1;
            }
            // A later one is to find that and what the run's own writes
            // since added.
            Some((was, at)) => {
                if n != was + self.wrote.grew(holder, at) {
                    let what = format!("the length of a {}, which was {was} and is {n}", type_name(holder));
                    self.again(holder, what);
                }
            }
        }
    }

    // The run asks something of the tensor `o`, or hands it to C code: its
    // key as it is now, once per tensor (see Keyed).
    unsafe fn keyed(&mut self, o: *mut PyObject) {
        if let Some(i) = self.asked_at.get(&(o as usize))
            && ffi::PyWeakref_GetObject(self.asked_of[*i].weak.as_ptr()) == o
        {
            return;
        }
        let weak = ffi::PyWeakref_NewRef(o, std::ptr::null_mut());
        if weak.is_null() {
            ffi::PyErr_Clear();
            self.refused = Some(format!("it asks about a {}, which takes no weak reference", type_name(o)));
            return;
        }
        self.asked_at.insert(o as usize, self.asked_of.len());
        self.asked_of.push(Asked { weak: Py::from_owned_ptr(Python::assume_attached(), weak), key: TensorKey::of(o), ours: false, changed: false });
    }

    unsafe fn container(o: *mut PyObject) -> Option<(*mut PyObject, Holder)> {
        if ffi::PyDict_Check(o) != 0 {
            Some((o, Holder::Dict))
        } else if ffi::PyList_Check(o) != 0 {
            Some((o, Holder::List))
        } else if ffi::PySet_Check(o) != 0 {
            Some((o, Holder::Set))
        } else {
            // A view of a dict, or a class's namespace.
            let d = tr_view_dict(o);
            let d = if d.is_null() { tr_proxy_dict(o) } else { d };
            (!d.is_null()).then_some((d, Holder::Dict))
        }
    }

    // An instruction or a callee that does `how` with its operands was
    // handed `objs`.
    unsafe fn handing(&mut self, how: Use, objs: &[*mut PyObject]) {
        self.how = how;
        objs.iter().for_each(|o| self.used(*o, false));
        self.how = Use::default();
    }

    // A callee or an instruction that reads what it is yielded (Use::yields)
    // was handed `objs`, with `since` frames entered before it ran. What it
    // was given where no instruction shows it is to be values:
    //   - by an operand that is an iterator of C: one the run made that
    //     gives only values (plain: see sourced); any other (one that was
    //     there before, a zip over a list of bytearrays, a map of a function
    //     of C) is refused. A container among the operands is walked, and
    //     its items are handed as any operand's (see used);
    //   - by a frame directly under it (a generator it resumes, a key
    //     function, the function of a map it takes from): a frame at that
    //     depth that gave something else since refuses the trace.
    // `pairs`: the callee reads only the first of each pair it is given
    // (Use::pairs).
    unsafe fn yielded(&mut self, objs: &[*mut PyObject], since: u64, pairs: bool) {
        for o in objs {
            if !o.is_null() && iterator(*o) && ffi::PyGen_Check(*o) == 0 && !self.gives_values.contains(&(*o as usize)) && !(pairs && self.gives_pairs.contains(&(*o as usize))) {
                self.refused = Some(format!("it hands a {} to C code that reads what that gives it, which no instruction shows", type_name(*o)));
                return;
            }
        }
        if let Some((_, what)) = self.given.get(&(DEPTH.get() + 1)).and_then(|at| at[pairs as usize].as_ref()).filter(|(at, _)| *at > since) {
            self.refused = Some(format!("it calls C code that reads what a frame under it gave it (a {what}), where no check covers it"));
        }
    }

    // Whether `o`, an operand of a callee that makes an iterator over its
    // operands, gives that iterator only values (plain_value): a str, a
    // range or a number, a tuple or a container of values, or an iterator
    // that is plain itself.
    unsafe fn sourced(&self, o: *mut PyObject) -> bool {
        if let Some((h, kind)) = Self::container(o) {
            return ordered_ok(h, kind) && size(h, kind) <= MAX_ITEMS as isize && snapshot(h, kind).into_iter().all(|x| plain_value(x, 0));
        }
        if let Some(items) = fixed(o) {
            return items.into_iter().all(|x| plain_value(x, 0));
        }
        if iterator(o) { self.gives_values.contains(&(o as usize)) } else { plain_value(o, 0) }
    }

    // `bound`: `o` is what C code came by through something it was handed
    // (an item, the self of a builtin method), not an operand itself.
    unsafe fn used(&mut self, o: *mut PyObject, bound: bool) {
        if o.is_null() {
            return;
        }
        if !bound {
            self.walked.clear();
            self.depth = 0;
            self.inside = self.how.item;
        }
        // (Every way down goes through here: a container's items, a
        // slice's members, what a builtin method is bound to.)
        if self.depth >= MAX_DEPTH {
            self.refused = Some(format!("it hands C code something that nests deeper than {MAX_DEPTH} (a {})", type_name(o)));
            return;
        }
        self.depth += 1;
        if let Some((h, kind)) = Self::container(o) {
            self.whole(h, kind);
            self.factory(o);
            self.through(h, Some(kind));
        } else if fixed(o).is_some() {
            self.through(o, None);
        } else if ffi::Py_TYPE(o) == &raw mut ffi::PyDictProxy_Type {
            self.refused = Some("it reads the namespace of something that isn't a class".into());
        } else if !bound {
            self.used(tr_builtin_self(o), true);
        }
        self.handed(o, !bound);
        self.depth -= 1;
    }

    // A defaultdict holds, besides its items, the factory it makes a
    // missing item with, which C code that is handed it reads (its repr, a
    // copy): read as a slot is (see given), of one that was there before
    // the run. One whose class has something of its own under the name is
    // refused: the check would run that.
    unsafe fn factory(&mut self, o: *mut PyObject) {
        let b = builtins();
        if b.defaultdict == 0 || ffi::PyObject_TypeCheck(o, b.defaultdict as *mut ffi::PyTypeObject) == 0 || super::made::is(o) {
            return;
        }
        let name = ffi::PyUnicode_InternFromString(c"default_factory".as_ptr());
        let descr = if name.is_null() { name } else { tr_type_lookup(ffi::Py_TYPE(o), name) };
        let get = if descr.is_null() || descr as usize != b.default_factory { None } else { (*ffi::Py_TYPE(descr)).tp_descr_get };
        let value = get.map_or(std::ptr::null_mut(), |get| get(descr, o, ffi::Py_TYPE(o) as *mut PyObject));
        if value.is_null() {
            ffi::PyErr_Clear();
            self.refused = Some(format!("it hands C code a {}, whose factory it cannot read", type_name(o)));
        } else {
            self.given(o, name, value, Want::Is);
            ffi::Py_DECREF(value);
        }
        ffi::Py_XDECREF(name);
    }

    // C code that is handed a tuple or a frozenset (`kind` None) or a
    // container reads through it: the list inside the tuple of a subscript,
    // the rows of a nested list that is made into a tensor, the tensors of
    // the list that torch.cat is handed, of a starred tuple, of a `**` dict. The tuples,
    // lists, dicts and sets that `o` holds are read whole as well, and what
    // those hold; a tensor `o` holds is handed as one handed directly is.
    // Each is walked once per handing (one may hold itself; by address, so
    // not once per trace: a tuple that died leaves its address to the
    // next), and no further once the trace has more entries than a region
    // may have. Anything else `o` holds is not looked at: an object of a
    // Python class answers C code by frames, which record what they read.
    unsafe fn through(&mut self, o: *mut PyObject, kind: Option<Holder>) {
        if self.count > MAX_ENTRIES || !self.walked.insert(o as usize) {
            return;
        }
        let items = match kind {
            None => fixed(o).unwrap_or_default(),
            Some(kind) if ordered_ok(o, kind) && size(o, kind) <= MAX_ITEMS as isize => snapshot(o, kind),
            // One that cannot be walked: whole() refuses it now or when the
            // trace is over, but not one the run made (its entries are
            // dropped), so what it holds would be handed on unseen.
            Some(_) => {
                if !self.how.moves {
                    self.refused = Some(format!("it hands C code a {} that cannot be walked in the order C code reads it (an OrderedDict with a key that is neither a str nor an int, or more than {MAX_ITEMS} items)", type_name(o)));
                }
                vec![]
            }
        };
        for x in items {
            if tensor(x) {
                self.keyed(x);
            } else if ffi::PyTuple_Check(x) != 0 || ffi::PyList_Check(x) != 0 || ffi::PyDict_Check(x) != 0 || ffi::PyAnySet_Check(x) != 0 {
                self.used(x, true);
            } else if !self.how.moves {
                // C code that is handed a container comes by what it holds
                // (the repr of a list is of its items).
                let outer = std::mem::replace(&mut self.inside, true);
                self.handed(x, false);
                self.inside = outer;
            }
        }
    }

    // C code was handed `o` (`top`: as an operand, not inside one).
    //
    // What is recorded: for an object of a class that can change, what the
    // class has under each name C code resolves (see special.rs), and that
    // the object is of that class, by identity. That entry counts a
    // reference until the trace is over, so for an ITEM of a container or a
    // member of a slice (which no entry held before items were handed on):
    //   - none, if a call of its class under this run made it (made.rs): it
    //     is of the class that was called, which the run read, and no later
    //     call finds it again;
    //   - else the entry, if the object is already held by one (seen), or
    //     its class takes a weak reference (then the run did not make it by
    //     a class call: made.rs would know), or its class has no finalizer
    //     (nothing runs when it dies, and no weak reference tells);
    //   - else (a finalizer and no weak reference: an object of a class
    //     with __slots__ and __del__) the trace is refused: whether the run
    //     made it cannot be told (made.rs tells by a weak reference; an
    //     address says only that what is there now was allocated after the
    //     call returned, not by what), and the entry would run its
    //     finalizer when the trace is over instead of where the program
    //     lets go of it.
    // (An operand itself is held as it was before items were handed on:
    // the entries of typed and special hold it too.)
    // A tensor is asked (see keyed): its class is in its key, or the
    // guard's. A slice hands on its three members.
    //
    // What is refused: an object WITH state (see stateful) wherever the
    // instruction or the callee is not known to leave that state unread
    // (see Use), and a function of C that reads by which operand is which,
    // which the code it is handed to calls with operands no instruction
    // shows (map, reduce); and an object of a class that has, under one of
    // those names, code whose reads no entry follows (see class_told).
    unsafe fn handed(&mut self, o: *mut PyObject, top: bool) {
        let tp = ffi::Py_TYPE(o);
        // (A refused trace records nothing more: an entry made now would
        // only hold `o`.)
        if self.refused.is_some() {
            return;
        }
        if tensor(o) {
            self.keyed(o);
            return;
        }
        if ffi::PySlice_Check(o) != 0 {
            let s = o as *mut ffi::PySliceObject;
            let outer = std::mem::replace(&mut self.inside, true);
            for member in [(*s).start, (*s).stop, (*s).step] {
                self.used(member, true);
            }
            self.inside = outer;
        }
        if tr_type_immutable(tp) == 0 {
            if !self.inside || self.seen.contains(&(o as usize, 0)) || (!super::made::new_instance(o) && ((*tp).tp_weaklistoffset != 0 || !finalized(tp))) {
                self.of_class(o);
            } else if !super::made::new_instance(o) {
                self.refused = Some(format!("it hands C code a container that holds a {}, an object with a finalizer that takes no weak reference: whether the run made it cannot be told, and holding it would move its finalizer", type_name(o)));
                return;
            }
            self.class_told(tp as *mut PyObject);
        }
        let how = self.how;
        if stateful(o)
            && !how.apart
            && !(how.compares && by_identity(tp))
            && !(how.none && (by_identity(tp) || (*tp).tp_richcompare.is_some_and(|f| builtins().blind.contains(&(f as usize)))))
            && !(top && how.iterates && iterator(o))
            && !(top && how.calls && code(o))
            // (A class that is subscripted or iterated: its class's own
            // __getitem__ or __iter__, a frame, or a __class_getitem__
            // looked up by name as before; `type` has neither.)
            && !(top && (how.moves || how.iterates) && ffi::PyType_Check(o) != 0)
        {
            self.refused = Some(format!("it hands C code a {}, whose state no check covers", type_name(o)));
        }
        if ffi::PyType_Check(o) == 0 && tr_calls_builtin(o) != 0 && unseen(tr_bound_function(o) as usize) {
            self.refused = Some("it hands C code a C function that reads by which operand is which (a lookup by name, a question about a class, a format), which that code calls with operands no instruction shows".into());
        }
    }

    // obj's class decides what `name` gives: obj's class by identity, and
    // what the class has under that name.
    unsafe fn typed(&mut self, obj: *mut PyObject, name: *mut PyObject) {
        let tp = ffi::Py_TYPE(obj);
        if tr_type_immutable(tp) != 0 {
            return;
        }
        self.of_class(obj);
        self.looked(tp, name);
    }

    // Which class obj is of decides something: the class it is of now, once
    // per object. Whenever the run asks again it is to be of that class: no
    // write of the run gives an object another (writes.rs refuses the
    // store), so anything else did, and the trace is refused whatever
    // becomes of obj, as when the body is over (_region_settled).
    unsafe fn of_class(&mut self, obj: *mut PyObject) {
        let tp = ffi::Py_TYPE(obj);
        if self.seen.insert((obj as usize, 0)) {
            self.count += 1;
            self.typed_as.insert(obj as usize, tp as usize);
            self.entries.typed.push(Typed { obj: counted(obj), class: counted(tp as *mut PyObject), born: super::made::clock() });
        } else if self.typed_as.get(&(obj as usize)) != Some(&(tp as usize)) {
            self.refused = Some(format!("the class of a {} changed while it was traced", type_name(obj)));
        }
    }

    // C code was handed the class `c` to work on (the class a builtin is
    // bound to, the class a __new__ is to make an object of), or an object
    // of it (see handed): what the class has under each name C code
    // resolves (see special.rs), once per class.
    // And what that is: C code runs it where no instruction shows the call
    // (sum(obj) its __iter__, `a, b = obj` too, float(obj) its __float__),
    // so it is to be code whose reads an entry follows. A function of
    // Python, as it is or in a staticmethod or a classmethod: its frame's
    // reads. C code that is handed the object, or the class, and nothing
    // more: a method or a slot of C (a base's own, one of an extension, a
    // pybind11 method); a builtin function that is bound to no object (a
    // class's own __new__) or a class of C that cannot change, which read
    // the operands the instruction handed over. Under the three names C
    // code reads a value by and calls nothing (__class__ and the array
    // interfaces): any descriptor but one that answers by other C code
    // (tr_descr_answers). Anything else (a method of ANOTHER object in C:
    // `__iter__ = rows.__iter__`; a partial; a slot that holds one; another
    // descriptor, which hands C code what it calls) is refused, by name.
    unsafe fn class_told(&mut self, c: *mut PyObject) {
        let tp = c as *mut ffi::PyTypeObject;
        if ffi::PyType_Check(c) != 0 && tr_type_immutable(tp) == 0 && self.seen.insert((tp as usize, usize::MAX - 1)) {
            for name in special::names() {
                let name = *name as *mut PyObject;
                self.looked(tp, name);
                let f = tr_type_lookup(tp, name);
                if f.is_null() || f == ffi::Py_None() || ffi::PyFunction_Check(tr_method_wraps(f)) != 0 {
                    continue;
                }
                let (me, mut by) = (tr_builtin_self(f), std::ptr::null_mut());
                let handed = [&raw mut ffi::PyMethodDescr_Type, &raw mut ffi::PyWrapperDescr_Type, &raw mut ffi::PyClassMethodDescr_Type, &raw mut super::ffi::PyInstanceMethod_Type].contains(&ffi::Py_TYPE(f))
                    || (ffi::PyCFunction_Check(f) != 0 && (me.is_null() || ffi::PyType_Check(me) != 0) && !unseen(f as usize))
                    || (ffi::PyType_Check(f) != 0 && tr_type_immutable(f as *mut ffi::PyTypeObject) != 0);
                if !handed && !(matches!(text(name).as_str(), "__class__" | "__array_interface__" | "__cuda_array_interface__") && tr_descr_answers(f, &mut by) != 2) {
                    self.refused = Some(format!("it hands C code a {} (or that class), which has a {} under {}: C code whose reads no check covers", std::ffi::CStr::from_ptr((*tp).tp_name).to_string_lossy(), type_name(f), text(name)));
                }
            }
        }
    }

    // As typed, for a special method the interpreter looks up by its name
    // (of a class: on its metaclass, as of any object on its class).
    // A module can be given another class although the class of modules
    // itself cannot change (`m.__class__ = Sub`), and what the interpreter
    // looks up follows the module's class: which class it is of is recorded
    // (of_class), as it is for an instance of a class that can change.
    // Gives what the class has there (borrowed; NULL: nothing, or a class
    // of C that is not asked).
    unsafe fn special(&mut self, obj: *mut PyObject, name: &std::ffi::CStr) -> *mut PyObject {
        let mut found = std::ptr::null_mut();
        if !obj.is_null() && tr_type_heap(ffi::Py_TYPE(obj)) != 0 {
            let name = ffi::PyUnicode_InternFromString(name.as_ptr());
            if !name.is_null() {
                self.typed(obj, name);
                found = tr_type_lookup(ffi::Py_TYPE(obj), name);
                ffi::Py_DECREF(name);
            }
        } else if !obj.is_null() && ffi::PyModule_Check(obj) != 0 {
            self.of_class(obj);
        }
        found
    }

    // As special, where an instruction of the program's has the interpreter
    // call what obj's class has under `name` (obj[k], k in obj, a loop over
    // obj, len(obj), its truth, a call of obj, a load that goes by obj's
    // __get__), and the instruction's own record is of what a base's
    // method of that name reads of obj.
    // A function of Python, as it is or in a staticmethod or a classmethod:
    // its frame's reads. A method or a slot of C that goes by that very
    // name (a base's own, one of an extension): what the instruction
    // recorded. dict.get as the __getitem__ of a dict: the item, which the
    // subscript recorded. Anything else there reads where no entry follows
    // it: a method of C under another name (`__contains__ = dict.get`
    // answers by the item's truth, `__getitem__ = list.index` by every
    // item before), a method of another object in C, a partial. Refuses,
    // and says who. (Where C code is handed obj and calls what the class
    // has, with no instruction for it: class_told.)
    unsafe fn answers(&mut self, obj: *mut PyObject, name: &std::ffi::CStr) {
        let f = self.special(obj, name);
        if f.is_null() || f == ffi::Py_None() || ffi::PyFunction_Check(tr_method_wraps(f)) != 0 {
            return;
        }
        let own = [&raw mut ffi::PyMethodDescr_Type, &raw mut ffi::PyWrapperDescr_Type].contains(&ffi::Py_TYPE(f))
            && (text(tr_descr_name(f)) == name.to_string_lossy() || (f as usize == builtins().dict_get && name == c"__getitem__" && ffi::PyDict_Check(obj) != 0));
        if !own {
            self.refused = Some(format!("it asks a {} for what the {} of its class answers, a {}: C code whose reads no check covers", type_name(obj), name.to_string_lossy(), type_name(f)));
        }
    }

    // What class tp has under `name` decides something: what it has now,
    // which it is to have when the body is over (see _region_settled). The
    // first read of a name is the one recorded. Whenever the run reads a
    // name of the class again, every name read of it so far is to give
    // what it gave: no write of the run is to a class (writes.rs refuses
    // the store), so nothing explains another answer. (By the class's
    // version tag where that is the one of the last read: one comparison.)
    unsafe fn looked(&mut self, tp: *mut ffi::PyTypeObject, name: *mut PyObject) {
        self.looked_in(tp, false, name);
    }

    // As looked; `own`: what the class has under `name` itself, in its own
    // namespace (see Class).
    unsafe fn looked_in(&mut self, tp: *mut ffi::PyTypeObject, own_only: bool, name: *mut PyObject) {
        if tr_type_immutable(tp) != 0 {
            return;
        }
        let i = match self.class_of.get(&(tp as usize, own_only)) {
            Some(i) => *i,
            None => {
                let own = if own_only { tr_own_version(tp) as usize } else { 0 };
                self.entries.classes.push(Class { class: counted(tp as *mut PyObject), own, tag: Cell::new(0), names: vec![] });
                self.class_of.insert((tp as usize, own_only), self.entries.classes.len() - 1);
                self.entries.classes.len() - 1
            }
        };
        // (`seen` has the same key for a class that was itself asked for
        // the name, in given: the entry says whether this read is on it.)
        let first = (!own_only && self.seen.insert((tp as usize, name as usize))) || !self.entries.classes[i].names.iter().any(|(n, _)| n.as_ptr() == name);
        let c = &self.entries.classes[i];
        if !c.unchanged(tp) {
            if let Some((n, now)) = self.class_differs(c, true)
                && !self.stale.iter().any(|(kind, at, _)| matches!(kind, Stale::Class) && *at == tp as usize)
            {
                let what = c.differs(n, now, "when the run reads the class again");
                self.stale.push((Stale::Class, tp as usize, what));
            }
        }
        if first {
            self.count += 1;
            if tr_names_asks_class(tp) == 0 {
                self.refused = Some(format!("it reads a name of the class {}, {}", std::ffi::CStr::from_ptr((*tp).tp_name).to_string_lossy(), super::names::WHY));
            }
            let found = if own_only { tr_own_lookup(tp, name) } else { tr_type_lookup(tp, name) };
            self.entries.classes[i].names.push((own(name), (!found.is_null()).then(|| counted(found))));
        }
        let c = &self.entries.classes[i];
        c.tag.set(c.version(tp));
    }

    // Whether the trace itself bound `o` on a class (see _region_bound).
    fn bound(&self, o: *mut PyObject) -> bool {
        !o.is_null() && self.bound.iter().any(|b| b.as_ptr() == o)
    }

    // The first name of class `c` that does not give what the run read
    // there (Class::differing), as long as the trace has its own objects on
    // classes. A name that gives one of those now is the trace's to take
    // off again, and is compared then (_region_reads). `body`: the body
    // runs, and the tracer takes its own off and puts them back around a
    // call of the program's (autograd.Function.apply): a name READ AS one
    // of them may give the class's own now. When the body is over
    // (_region_settled) they are all on, and such a name changed.
    unsafe fn class_differs(&self, c: &Class, body: bool) -> Option<(usize, *mut PyObject)> {
        c.differing().find(|(n, now)| !self.bound(*now) && !(body && c.names[*n].1.as_ref().is_some_and(|had| self.bound(had.as_ptr()))))
    }

    // The order the class `of` resolves its bases in decided something (a
    // question about a class, the match of an exception): that order, once
    // per class; a later one is to find it (as the class of an object: see
    // of_class), or the trace is refused (false).
    unsafe fn resolved_as(&mut self, of: *mut ffi::PyTypeObject) -> bool {
        if tr_type_immutable(of) == 0 {
            if self.seen.insert((of as usize, usize::MAX)) {
                self.count += 1;
                self.mro_at.insert(of as usize, self.entries.mros.len());
                self.entries.mros.push(Mro { class: counted(of as *mut PyObject), mro: own((*of).tp_mro) });
            } else if !self.mro_at.get(&(of as usize)).and_then(|i| self.entries.mros.get(*i)).is_some_and(|m| m.class.as_ptr() == of as *mut PyObject && m.holds()) {
                self.refused = Some(format!("the bases of {} changed while it was traced", std::ffi::CStr::from_ptr((*of).tp_name).to_string_lossy()));
                return false;
            }
        }
        true
    }

    // The traced run asked a question about a class (see asked.rs): what the
    // answer depends on besides the operands themselves.
    unsafe fn asked(&mut self, q: asked::Question) {
        let class_name = ffi::PyUnicode_InternFromString(c"__class__".as_ptr());
        let getattribute = ffi::PyUnicode_InternFromString(c"__getattribute__".as_ptr());
        if class_name.is_null() || getattribute.is_null() {
            ffi::PyErr_Clear();
            self.refused = Some("a name could not be made".into());
            return;
        }
        let of = if q.instance { ffi::Py_TYPE(q.subject) } else { q.subject as *mut ffi::PyTypeObject };
        if !q.instance && ffi::PyType_Check(q.subject) == 0 {
            self.refused = Some(format!("it asks issubclass of a {}, which is no class", type_name(q.subject)));
        } else if q.instance && tensor(q.subject) {
            // Which class a tensor is of is in its key.
            self.keyed(q.subject);
            self.looked(of, class_name);
            self.looked(of, getattribute);
        } else if q.instance && !q.against.is_null() && asked::answers_class_itself(q.subject, of, class_name, getattribute) {
            self.refused = Some(format!("it asks isinstance of a {}, which answers .__class__ itself", type_name(q.subject)));
        } else if q.instance {
            self.typed(q.subject, class_name);
            self.looked(of, getattribute);
        }
        ffi::Py_DECREF(class_name);
        ffi::Py_DECREF(getattribute);
        if self.refused.is_some() || q.against.is_null() {
            return;
        }
        if !self.resolved_as(of) {
            return;
        }
        let special = if q.instance { c"__instancecheck__" } else { c"__subclasscheck__" };
        let mut against = vec![];
        asked::members(q.against, &mut against);
        let mut abstract_ = q.abstract_;
        for c in against {
            if ffi::PyType_Check(c) == 0 {
                self.special(c, special);
                continue;
            }
            abstract_ |= asked::abstract_(c);
            // Which metaclass decides, and what it has as the method.
            let name = ffi::PyUnicode_InternFromString(special.as_ptr());
            if !name.is_null() {
                self.typed(c, name);
                ffi::Py_DECREF(name);
            }
        }
        if abstract_ {
            let now = asked::token();
            if self.entries.abc.is_some_and(|was| was != now) {
                self.refused = Some("a class was registered with an ABC while it was traced".into());
            }
            self.entries.abc = Some(now);
        }
    }

    // A frame of the function `f` starts under the traced body. Its
    // keyword-only defaults are a dict: read whole, as a call fills from it.
    unsafe fn function(&mut self, f: *mut PyObject) {
        if f.is_null() || ffi::PyFunction_Check(f) == 0 || !self.seen.insert((f as usize, 1)) {
            return;
        }
        let o = f as *mut ffi::PyFunctionObject;
        let (code, defaults, kwdefaults) = ((*o).func_code, (*o).func_defaults, (*o).func_kwdefaults);
        let held = |p: *mut PyObject| (!p.is_null()).then(|| counted(p));
        self.count += 1;
        self.entries.functions.push(Function { func: counted(f), code: counted(code), defaults: held(defaults), kwdefaults: held(kwdefaults), born: super::made::clock() });
        if !kwdefaults.is_null() && ffi::PyDict_Check(kwdefaults) != 0 {
            self.whole(kwdefaults, Holder::Dict);
        }
    }

    // obj's attributes were looked up in `dict`, its __dict__.
    unsafe fn dicted(&mut self, obj: *mut PyObject, dict: *mut PyObject) {
        if !dict.is_null() && self.seen.insert((obj as usize, 2)) {
            self.count += 1;
            self.entries.dicted.push(Dicted { obj: counted(obj), dict: counted(dict), born: super::made::clock() });
        }
    }

    // What `f`, which something of C calls for the run (a bound method its
    // function, a functools.partial its func), does with what it is handed
    // there: true if `f` is C code that may read it (the caller then hands
    // it over as an instruction would: see used). A Python function, a
    // method of one, a Python class and an instance of one hand it to a
    // frame, which records what it reads. Any other callable of C (another
    // partial, an operator.itemgetter) is refused: nothing here says what
    // it reads.
    unsafe fn hands_to_c(&mut self, f: *mut PyObject, of: &str) -> bool {
        let method = ffi::Py_TYPE(f) == &raw mut super::ffi::PyMethod_Type;
        let c = if method { tr_bound_function(f) } else { f };
        if tr_calls_builtin(c) != 0 && unseen(tr_bound_function(c) as usize) {
            self.refused = Some(format!("it calls {of} a C function that reads by which operand is which (a lookup by name, a question about a class, a format), with operands that are put together where no instruction shows them"));
        }
        if tr_calls_builtin(f) != 0 {
            // (A method of C bound to an object: the object is handed too.)
            self.used(f, false);
            return true;
        }
        if method && tr_calls_builtin(tr_bound_function(f)) != 0 {
            self.walked.clear();
            self.used(tr_bound_self(f), true);
            return true;
        }
        if !method && ffi::PyFunction_Check(f) == 0 && ffi::PyType_Check(f) == 0 {
            if tr_type_heap(ffi::Py_TYPE(f)) == 0 {
                self.refused = Some(format!("it calls {of} a {}, which reads what it is handed where no check covers it", type_name(f)));
            }
            self.special(f, c"__call__");
        }
        false
    }

    // What a call of `obj` reads from it, for the classes of C whose
    // objects a region may call: a functools.partial's function, arguments
    // and keywords (a dict: whole), and where the function is C code, what
    // those hold (see hands_to_c); what a method object of a function of C
    // is bound to (`types.MethodType(dict.get, d)`); and the cache of a
    // function behind functools.lru_cache, which nothing here can look at.
    unsafe fn state_called(&mut self, obj: *mut PyObject) {
        if obj.is_null() {
            return;
        }
        if ffi::Py_TYPE(obj) == &raw mut super::ffi::PyMethod_Type {
            if tr_calls_builtin(tr_bound_function(obj)) != 0 {
                if unseen(tr_bound_function(tr_bound_function(obj)) as usize) {
                    self.refused = Some("it calls a method object of a C function that reads by which operand is which (a lookup by name, a question about a class, a format), with operands that are put together where no instruction shows them".into());
                }
                self.used(tr_bound_self(obj), false);
            }
        } else if ffi::PyObject_TypeCheck(obj, builtins().partial as *mut ffi::PyTypeObject) != 0 {
            let mut c_code = false;
            for name in [c"func", c"args", c"keywords"] {
                let n = ffi::PyUnicode_InternFromString(name.as_ptr());
                let v = if n.is_null() { n } else { generic_get(obj, n) };
                if v.is_null() {
                    ffi::PyErr_Clear();
                    self.refused = Some("it calls a functools.partial it cannot read".into());
                } else {
                    if name == c"func" {
                        c_code = self.hands_to_c(v, "a functools.partial of");
                    } else if c_code {
                        self.used(v, true);
                    }
                    if self.seen.insert((obj as usize, n as usize)) {
                        self.count += 1;
                        self.read_at.insert((obj as usize, n as usize), self.entries.reads.len());
                        self.entries.reads.push(Read { obj: counted(obj), name: Some(own(n)), want: Want::Is, value: Some(counted(v)), at: place(), after: self.wrote.len(), left: None, plain: Cell::new((0, 0, false)), field: 0, born: super::made::clock() });
                    }
                    if ffi::PyDict_Check(v) != 0 {
                        self.whole(v, Holder::Dict);
                    }
                    ffi::Py_DECREF(v);
                }
                ffi::Py_XDECREF(n);
            }
        } else if super::effects::lru_cache_wrapper(obj) {
            if !super::user_pure(obj) {
                self.refused = Some("it calls a function behind functools.lru_cache, whose cache it cannot check".into());
            }
        } else if !tensor(obj) && !code(obj) && stateful(obj) {
            // An operator.attrgetter, a weak reference: what the call
            // gives is read from state no check covers. (A function, a
            // class and a method object are called as an instruction says.)
            self.refused = Some(format!("it calls a {}, whose state no check covers", type_name(obj)));
        }
    }

    // A descriptor of C (a slot, a getset) gave `value` for obj.name (NULL:
    // nothing), and the run asked for `want`: the value, or only whether
    // there is one. The first read is the one recorded. What the run reads
    // of a slot it wrote is what its last store put there, and no entry; a
    // later read is to find what the first found, or what the run's own
    // last store since put there (see item).
    unsafe fn given(&mut self, obj: *mut PyObject, name: *mut PyObject, value: *mut PyObject, want: Want) {
        let at = (obj as usize, name as usize);
        let note = |t: &mut Trace, how: &str| {
            if !t.stale.iter().any(|(kind, a, _)| matches!(kind, Stale::Slot) && *a == obj as usize) {
                t.stale.push((Stale::Slot, obj as usize, format!(".{} of a {}, which {how} and is {} when the run reads it again", text(name), type_name(obj), shown(value))));
            }
        };
        if self.written.contains(&at) {
            match self.wrote.slot(obj, 0, name) {
                Since::Put(p) if left(value, p) => return,
                // (The store that marked it raised: a read as any.)
                Since::Nothing => {}
                _ => return note(self, "the run wrote"),
            }
        }
        let held = kept(want, value);
        let after = self.wrote.len();
        // (Of a class, `looked` has the same key for what the class's
        // namespaces have under the name, which is no read of this.)
        if self.seen.insert(at) || (ffi::PyType_Check(obj) != 0 && !self.read_at.contains_key(&at)) {
            self.count += 1;
            self.read_at.insert(at, self.entries.reads.len());
            self.entries.reads.push(Read { obj: counted(obj), name: Some(own(name)), want, value: held, at: place(), after, left: None, plain: Cell::new((0, 0, false)), field: tr_type_field(obj, name) as usize, born: super::made::clock() });
        } else if let Some(r) = self.read_at.get(&at).and_then(|i| self.entries.reads.get_mut(*i)).filter(|r| r.obj.as_ptr() == obj && r.name.as_ref().is_some_and(|n| n.as_ptr() == name)) {
            let stale = (!r.settled(&self.wrote, value)).then(|| format!("was {}", shown(r.value.as_ref().map_or(std::ptr::null_mut(), |v| v.as_ptr()))));
            valued((&mut r.want, &mut r.value, &mut r.after), want, held, after);
            if let Some(was) = stale {
                note(self, &was);
            }
        } else {
            // Read before, and the first read is not among the entries:
            // nothing says what this one is to find.
            self.refused = Some(format!("it reads .{} of a {} again, and the first read is not on record", text(name), type_name(obj)));
        }
    }

    // `d` is what a class has under a name a load found there (NULL:
    // nothing). How the load hands it over is for d's own class to say: by
    // its `__get__` (which the interpreter calls: see answers), and in
    // front of the __dict__ of the object asked where it has a `__set__`
    // or a `__delete__`. (Not for a tensor, whose class is its key's to
    // name and no entry's.)
    unsafe fn descriptor(&mut self, d: *mut PyObject) {
        if !d.is_null() && !tensor(d) {
            self.answers(d, c"__get__");
            for name in [c"__set__", c"__delete__"] {
                self.special(d, name);
            }
        }
    }

    // `d`, what the class has under the name, goes before what obj holds
    // and answers obj.name by C code that is not a getset's, a member's or
    // a namedtuple field's (tr_descr_answers): a property over
    // operator.attrgetter, or over len. What that looks up before it
    // answers, or before it comes to a frame, no entry records, and an
    // entry that held the value would run it again. Refuses, and says who.
    unsafe fn answered_in_c(&mut self, obj: *mut PyObject, name: *mut PyObject, d: *mut PyObject) -> bool {
        let mut by = std::ptr::null_mut();
        if d.is_null() || tr_descr_answers(d, &mut by) != 2 {
            return false;
        }
        let who = if by.is_null() { format!("a {} answers", type_name(d)) } else { format!("a {} answers by a {}", type_name(d), type_name(by)) };
        self.refused = Some(format!("it reads .{} of a {}, which {who}: C code whose reads no check covers", text(name), type_name(obj)));
        true
    }

    // An attribute lookup on an instance of tp: which code resolves it.
    // Gives the `__getattr__` the class has (see special).
    unsafe fn resolves(&mut self, obj: *mut PyObject) -> *mut PyObject {
        self.special(obj, c"__getattribute__");
        self.special(obj, c"__getattr__")
    }

    // The ordinary lookup of obj.name may not have answered (nothing under
    // the name, an empty slot, a descriptor that raised), and then `f`
    // does: the `__getattr__` of obj's class, or of a module's namespace
    // (NULL: none). A function of Python, as it is or in a staticmethod
    // or a classmethod: its frame's reads. dict.get or dict.__getitem__
    // itself in the class of a dict (`class dotdict(dict): __getattr__ =
    // dict.get`): the item of obj under the name, as where the program
    // calls it (call_read). Any other is C code that reads where no entry
    // follows it. Refuses, and says who.
    unsafe fn fell_back(&mut self, obj: *mut PyObject, name: *mut PyObject, f: *mut PyObject) {
        let b = builtins();
        if f.is_null() || ffi::PyFunction_Check(tr_method_wraps(f)) != 0 {
        } else if (f as usize == b.dict_get || f as usize == b.dict_getitem) && ffi::PyDict_Check(obj) != 0 && key_ok(name) {
            self.dict_item(obj, name, false);
            if f as usize == b.dict_getitem && find(obj, name).0.is_null() {
                self.answers(obj, c"__missing__");
            }
        } else {
            self.refused = Some(format!("it reads .{} of a {}, which a {} answers as __getattr__: C code whose reads no check covers", text(name), type_name(obj), type_name(f)));
        }
    }

    // `generic`: the load was object.__getattribute__'s own (called on obj
    // directly), so it is resolved as that does, whatever obj's class does
    // with a load of its own.
    unsafe fn attr(&mut self, obj: *mut PyObject, name: *mut PyObject, value: *mut PyObject, ran: bool, generic: bool) {
        // A bound method is bound to the same function and object for as long
        // as it lives; its other attributes are its function's.
        if ffi::Py_TYPE(obj) == &raw mut super::ffi::PyMethod_Type {
            let n = text(name);
            if n != "__func__" && n != "__self__" {
                // (What the method object holds: no name is looked up.)
                let func = own(tr_bound_function(obj));
                self.attr(func.as_ptr(), name, value, ran, false);
            }
            return;
        }
        if tensor(obj) {
            // What a tensor's key names (exec/tensor_key.rs) is the guard's
            // to compare for an argument and the key's of a tensor the run
            // read from state (see Keyed); its values are the graph's.
            // Nothing else it can be asked is: one of UNCHECKED_OF_A_TENSOR,
            // or an attribute the program put on the object (what it holds
            // is in no key). A name the tensor does not have of its own is
            // the class's to answer, present there or not: the key names
            // the tensor's own attributes, so no tensor that has the name
            // enters the region.
            self.keyed(obj);
            let n = text(name);
            let mut dict = std::ptr::null_mut();
            // (Asked of a tensor that has a __dict__ only: none is made.
            // 1: the class's, and not among the object's own; 3: a data
            // descriptor of the class, which the object's own cannot hide.)
            let home = if tr_instance_dict(obj).is_null() { 1 } else { tr_attr_home(obj, name, &mut dict, 1) };
            ffi::Py_XDECREF(dict);
            if home == 2 || UNCHECKED_OF_A_TENSOR.contains(&n.as_str()) {
                self.refused = Some(format!("it reads a tensor's .{n}"));
            } else if home != 1 && home != 3 {
                self.refused = Some(format!("it reads .{n} of a tensor, which it cannot check"));
            } else {
                // What the class has under the name (a method the program
                // put on torch.Tensor) and how that is handed over, and
                // what answers in its place: a __getattribute__ of the
                // class instead of the lookup, a __getattr__ for a name
                // that is not there. Which class it is, its key says.
                let tp = ffi::Py_TYPE(obj);
                self.looked(tp, name);
                self.descriptor(tr_type_lookup(tp, name));
                let mut getattr = std::ptr::null_mut();
                for special in [c"__getattribute__", c"__getattr__"] {
                    let special = ffi::PyUnicode_InternFromString(special.as_ptr());
                    if special.is_null() {
                        ffi::PyErr_Clear();
                        self.refused = Some("a name could not be made".into());
                    } else {
                        self.looked(tp, special);
                        getattr = tr_type_lookup(tp, special);
                        ffi::Py_DECREF(special);
                    }
                }
                if ran || home == 3 || tr_type_lookup(tp, name).is_null() {
                    self.fell_back(obj, name, getattr);
                }
            }
            return;
        }
        let mut dict = std::ptr::null_mut();
        let home = tr_attr_home(obj, name, &mut dict, generic as std::ffi::c_int);
        if matches!(home, 1..=4) {
            self.descriptor(tr_type_lookup(ffi::Py_TYPE(obj), name));
        }
        match home {
            0 => {}
            // A method, a class attribute, the class's __getattr__: the class,
            // and the instance not having it itself.
            1 => {
                self.typed(obj, name);
                let getattr = self.resolves(obj);
                self.dicted(obj, dict);
                if !dict.is_null() {
                    self.item(dict, Holder::Dict, name, Want::Absent, std::ptr::null_mut());
                }
                // (What the class has under the name answers, unless it
                // is a descriptor whose frame raised.)
                if !generic && (ran || tr_type_lookup(ffi::Py_TYPE(obj), name).is_null()) {
                    self.fell_back(obj, name, getattr);
                }
            }
            2 => {
                self.typed(obj, name);
                self.resolves(obj);
                self.dicted(obj, dict);
                self.dict_item(dict, name, false);
            }
            3 => {
                self.typed(obj, name);
                let getattr = self.resolves(obj);
                // `__dict__` too: the items read from the dict it gave are
                // obj's for as long as obj has that dict.
                let slot = tr_store_attr_kind(ffi::Py_TYPE(obj), name, 1, 0) == 3;
                let held = if slot { tr_slot_get(obj, name) } else { std::ptr::null_mut() };
                // (A slot that holds something answers. Any other
                // descriptor may have raised, and nothing here tells one
                // that answered from one that raised: a property, a getset
                // or an empty slot of a class whose `__getattr__` is other
                // C code is refused even where the descriptor answered.)
                if !generic && text(name) != "__class__" && !(slot && !held.is_null()) {
                    self.fell_back(obj, name, getattr);
                }
                if self.answered_in_c(obj, name, tr_type_lookup(ffi::Py_TYPE(obj), name)) {
                } else if text(name) == "__class__" || (ran && !(slot && held.is_null())) {
                    // (Code of the class answered; which class: typed. An
                    // empty slot that the class's `__getattr__` answered
                    // for is read as any, below.)
                } else if !slot {
                    // A descriptor of C that is no slot (a getset, a member
                    // of a C type): the value it gave. A load that it gave
                    // none (it raised, or hasattr asked) records nothing
                    // more than the class: whether the descriptor answers
                    // is taken to follow from the class of the object,
                    // which it does not for every one (a getset may raise
                    // by what the object holds).
                    if !value.is_null() {
                        self.given(obj, name, value, want_of(value));
                    }
                } else {
                    // A slot: what it holds, whatever the load answered
                    // (hasattr hands no value, a load of an empty slot
                    // raises, getattr hands its default for one). (NULL
                    // from tr_slot_get is "empty" and any error of the
                    // descriptor alike: both are recorded as nothing.)
                    if held.is_null() {
                        self.given(obj, name, held, Want::Absent);
                    } else if value.is_null() {
                        self.given(obj, name, held, Want::Present);
                    } else if held == value {
                        self.given(obj, name, value, want_of(value));
                    } else {
                        self.refused = Some(format!("it reads .{} of a {}, and the load gave something the slot does not hold", text(name), type_name(obj)));
                    }
                }
                // (The slot holds it.)
                ffi::Py_XDECREF(held);
            }
            4 => {
                if ffi::Py_TYPE(obj) != &raw mut ffi::PyModule_Type {
                    self.typed(obj, name);
                }
                // (Which class the module is of, `m.__class__ = Sub`, and
                // what a class of the program's answers a load by.)
                let by_class = self.resolves(obj);
                self.dict_item(dict, name, false);
                // A name the module does not have is its `__getattr__`'s
                // to answer, if its dict has one, and then its class's.
                let getattr = ffi::PyUnicode_InternFromString(c"__getattr__".as_ptr());
                if getattr.is_null() {
                    ffi::PyErr_Clear();
                    self.refused = Some("a name could not be made".into());
                } else {
                    if find(dict, name).0.is_null() {
                        self.dict_item(dict, getattr, false);
                        if !generic && (ran || tr_type_lookup(ffi::Py_TYPE(obj), name).is_null()) {
                            self.fell_back(obj, name, find(dict, getattr).0);
                            self.fell_back(obj, name, by_class);
                        }
                    }
                    ffi::Py_DECREF(getattr);
                }
            }
            5 => {
                // A class is answered by its metaclass first, where that
                // has a data descriptor under the name (one with a
                // `__get__` and a `__set__`); then by itself and its
                // bases; then by whatever else the metaclass has. Which
                // metaclass it is of, what that has under the name and
                // under the names that answer in the lookup's place (as
                // for an object: typed, resolves), and how each of the two
                // finds is handed over.
                let (class, meta) = (obj as *mut ffi::PyTypeObject, ffi::Py_TYPE(obj));
                self.typed(obj, name);
                let mut getattr = std::ptr::null_mut();
                for special in [c"__getattribute__", c"__getattr__"] {
                    let special = ffi::PyUnicode_InternFromString(special.as_ptr());
                    if special.is_null() {
                        ffi::PyErr_Clear();
                        self.refused = Some("a name could not be made".into());
                    } else {
                        self.looked(meta, special);
                        getattr = tr_type_lookup(meta, special);
                        ffi::Py_DECREF(special);
                    }
                }
                let by_meta = tr_type_lookup(meta, name);
                self.descriptor(by_meta);
                if !generic && (ran || (by_meta.is_null() && tr_type_lookup(class, name).is_null())) {
                    self.fell_back(obj, name, getattr);
                }
                let n = text(name);
                if by_meta.is_null() || (*ffi::Py_TYPE(by_meta)).tp_descr_get.is_none() || (*ffi::Py_TYPE(by_meta)).tp_descr_set.is_none() {
                    self.looked(class, name);
                    self.descriptor(tr_type_lookup(class, name));
                } else if by_meta != tr_type_lookup(&raw mut ffi::PyType_Type, name) {
                    // A data descriptor of the metaclass's own answers. One
                    // of Python: its frame's reads. A getset or a member of
                    // a metaclass of C: the value it gave, as in 3. Any
                    // other is C code that reads where no entry follows it,
                    // whether or not it came to a frame.
                    self.looked(class, name);
                    let tp = ffi::Py_TYPE(by_meta);
                    if self.answered_in_c(obj, name, by_meta) {
                    } else if ran {
                    } else if (tp != &raw mut ffi::PyGetSetDescr_Type && tp != &raw mut ffi::PyMemberDescr_Type) || matches!(n.as_str(), "__name__" | "__qualname__" | "__bases__" | "__mro__" | "__base__") {
                        self.refused = Some(format!("it reads .{n} of a {}, which it cannot check", type_name(obj)));
                    } else if !value.is_null() {
                        self.given(obj, name, value, want_of(value));
                    }
                } else if matches!(n.as_str(), "__doc__" | "__annotations__" | "__module__" | "__abstractmethods__" | "__type_params__") {
                    // type's own descriptor, which reads the namespace of
                    // the class itself and of no base (and hands on what
                    // is there as `__doc__` or `__annotations__` by its
                    // `__get__`): what that has, whatever the load
                    // answered, and no value the check would have to ask
                    // the descriptor for.
                    self.looked_in(class, true, name);
                    self.descriptor(tr_own_lookup(class, name));
                } else if n != "__class__" && n != "__dict__" && tr_type_immutable(class) == 0 {
                    // type's own, for a field of the class (its name, its
                    // bases and their order: tr_type_field) or for what
                    // the class was made with (`__basicsize__`,
                    // `__flags__`): what it gives, whatever the load
                    // answered. None of them runs code or reads a
                    // namespace. (`__dict__` gives a view of the class's
                    // namespace, which is read where the view is.)
                    let held = generic_get(obj, name);
                    if held.is_null() {
                        self.refused = Some(format!("it reads .{n} of a {}, {}", type_name(obj), super::names::WHY));
                    } else if ran || value.is_null() || left(held, value) {
                        self.given(obj, name, held, want_of(held));
                    } else {
                        self.refused = Some(format!("it reads .{n} of a {}, and the load gave something its descriptor does not give again", type_name(obj)));
                    }
                    ffi::Py_XDECREF(held);
                }
            }
            // (Whatever ran: C code looked the name up in that dict, and
            // the engine does not, see tr_dict_names.)
            -2 => self.refused = Some(format!("it reads .{} of a {}, {}", text(name), type_name(obj), super::names::WHY)),
            _ => {
                if ran {
                    self.typed(obj, name);
                    self.resolves(obj);
                } else {
                    // Whatever becomes of obj: a class that resolves loads
                    // its own way in C may hand on what another object holds
                    // (a weak proxy does), which no entry would cover.
                    self.refused = Some(format!("it reads .{} of a {}, which it cannot check", text(name), type_name(obj)));
                }
            }
        }
        ffi::Py_XDECREF(dict);
    }
}

// WHICH OBJECTS C CODE MAY BE HANDED. Two closed lists, and the default of
// both is to refuse the trace.
//
// (1) VALUES: the classes of C whose objects hold nothing that C code can
// read differently on a later call. Any callee may be handed one. Each is
// here by an argument:
//   - object: an object of it holds nothing (what a class of Python
//     inherits from it compares, hashes and prints an object by which
//     object it is; the methods that take an object's state,
//     __reduce_ex__ and its kin, are named: reads_whole);
//   - int, bool, float, complex, str, bytes, None, Ellipsis,
//     NotImplemented, range: values that cannot change;
//   - code: what it holds is set when it is made;
//   - the functions and descriptors of C (a builtin, a method or slot
//     wrapper, a getset, a member): the definition and the object one is
//     bound to are set when it is made, and what it is bound to is handed
//     with it (see used);
//   - torch's dtype, device, layout and memory format: values;
//   - torch's Generator: the one entry WITH state. Its state moves by the
//     draws, which have rows of their own (rules/torch), and it compares,
//     hashes and prints by which object it is;
//   - the record that a function of torch's C++ code is bound to
//     (pybind11's): the program has no way into it;
//   - numpy's numbers (Builtins::numbers): values;
//   - typing.Generic: a class of C whose objects are the size of object's
//     and hold nothing (it has two methods, both of the class): an object
//     of a class of Python over it is one over `object`;
//   - re.Pattern: what a compiled pattern holds (the pattern, the flags,
//     the groups) is set when it is compiled, its members cannot be
//     stored into, and it prints, compares and hashes by them.
// And a class that cannot change (a builtin class, `float` as a dtype):
// CPython refuses every store on it.
// A tuple or a frozenset, a container, a view of a dict, a class's namespace
// and a slice are no values: they are read whole or walked (see used), and
// what they hold is handed on. A tensor has its key.
//
// Every other object is one WITH state (stateful): a module, a function, a
// method object, a class that can change, an alias or a union of classes, a
// functools.partial, a namespace, an exception, a deque, an iterator of C,
// an array, and any object of a class nothing here knows. `str` of a
// function prints its __qualname__, of a module its __name__ and __spec__,
// of a class its __module__ and __qualname__, of a method object what it is
// bound to: no entry of the reads covers those.
//
// (2) THE CALLEES AND INSTRUCTIONS THAT LEAVE STATE UNREAD (Use, and the
// table in Builtins::callees): an object with state may be handed to these,
// each for the stated kind of operand, and to nothing else.
//   - told apart (which object, which class): `is`, the match of an
//     exception against a handler's classes, a raise and what a handler
//     does with the exception it has (told_apart); isinstance, issubclass,
//     type of one operand, callable, and the functions the first two end
//     in (asked.rs), whose reads of the class are recorded there;
//   - compared or hashed, for an object whose class does both by which
//     object it is (by_identity): a comparison, a membership test, the key
//     of a subscript and of dict.get;
//   - compared with None, for an object whose class answers an operand of
//     another class without reading itself (Builtins::blind);
//   - a truth test of an object whose class has neither a truth nor a
//     length of its own (truth): the answer is yes for every object of it;
//   - iterated, for an iterator of C: a loop, an unpacking, a star, the
//     callees marked `I` in CALLEES, and the iterator's own __next__,
//     __iter__, send, throw and close;
//   - called, for a function, a class and a method object: the callees
//     marked `C` (the call is told as any call);
//   - a call of the object itself (state_called);
//   - a class that is subscripted, iterated, measured or tested for truth:
//     what its own class has under the special name runs, a frame;
//   - the class a builtin is bound to (a classmethod of C, a method of
//     `type`) and the class a `__new__` of C is asked to make an object
//     of: told as before there was this list (what such a callee looks up
//     on the class by name is in no check: not closed here).
// A callee that is not in the table reads what it is handed.
//
// "A class of Python" is said in four places, which must agree where they
// overlap: python_class here (a class statement's class, by how CPython
// lets go of its objects), shown.rs's python_defined (a heap class whose C
// methods are object's or a listed class's), tr_calls_builtin (a class
// that is not a heap class is C code that reads what it is handed: a deque
// and a partial, heap classes of C, are therefore told as Python classes
// there, and state_called refuses a call of their objects) and
// tr_type_immutable (a class no store can change). shown.rs's table of
// classes whose objects are read without effect is wider than VALUES on
// purpose: it says that a read WRITES nothing, not that it reads nothing.
// TestVmHandedLists.test_every_entry_of_the_lists_has_a_program reads the
// two lists (and the instructions of run.rs's note_read) from the source
// and fails for an entry that has no program in its table.
const VALUES: &[&std::ffi::CStr] = &[
    c"object",
    c"int",
    c"bool",
    c"float",
    c"complex",
    c"str",
    c"bytes",
    c"type(None)",
    c"type(...)",
    c"type(NotImplemented)",
    c"range",
    c"__import__('types').CodeType",
    c"__import__('types').BuiltinFunctionType",
    c"__import__('types').MethodDescriptorType",
    c"__import__('types').WrapperDescriptorType",
    c"__import__('types').MethodWrapperType",
    c"__import__('types').ClassMethodDescriptorType",
    c"__import__('types').GetSetDescriptorType",
    c"__import__('types').MemberDescriptorType",
    c"__import__('torch').dtype",
    c"__import__('torch').device",
    c"__import__('torch').layout",
    c"__import__('torch').memory_format",
    c"__import__('torch').Generator",
    c"type(__import__('torch')._C._dispatch_has_kernel.__self__)",
    c"__import__('typing').Generic",
    c"__import__('re').Pattern",
];

// The callees of C that leave the state of an operand unread, each with
// what it does instead (see Use): `T` tells its operands apart, `C` calls
// an operand that is a function, a class or a method object, `I` iterates
// an operand that is an iterator, `H` hashes or compares what it is handed
// and what its containers hold, `M` only moves what its containers hold,
// `Y` reads what an iterator among its operands, or a function it calls,
// gives it (Trace::yielded: values only), `P` of each pair it is given so
// only the first. Row by row:
//   - isinstance, issubclass, callable, id, type's and abc's checks: which
//     object, of which class (asked.rs records the class's side);
//   - functools.partial: it keeps its operands and reads none, but for one
//     that is a partial itself, whose function and arguments it copies
//     (call_read refuses that one);
//   - hash, list.index, list.count, tuple.index, tuple.count: a hash or a
//     comparison of each operand and item;
//   - map, functools.reduce: they call their function, a frame; what a
//     map gives is the consumer's to ask about (yielded);
//   - sorted, min, max: a comparison of the items, or of what the key
//     function returns; sum, math.prod: an addition, a product; any, all:
//     a truth test; set, frozenset, dict.fromkeys: a hash and a
//     comparison; dict, OrderedDict: the same of the first of each pair
//     they are given, and the second is moved;
//   - next, list, tuple, zip, enumerate, iter, reversed, itertools.chain,
//     chain.from_iterable, islice, zip_longest, dict.items, keys, values,
//     dict.copy, list.copy, and OrderedDict's own items, keys and values:
//     the items are moved (a view of an OrderedDict shows the dict as a
//     dict's view does: what reads it, reads the dict whole, in its order);
//   - str.join: it takes the text of each item, which is fixed, and raises
//     for an item that is no str.
// filter is not here: it tests what its function returns when whatever
// takes from it asks for the next item, which is no call of filter's.
// torch's has_torch_function family is not here: its answer under a trace
// is not eager's for an object that is no tensor.
const CALLEES: &[(&std::ffi::CStr, &str)] = &[
    (c"isinstance", "T"),
    (c"issubclass", "T"),
    (c"callable", "T"),
    (c"id", "T"),
    (c"hash", "H"),
    (c"type.__dict__['__instancecheck__']", "T"),
    (c"type.__dict__['__subclasscheck__']", "T"),
    (c"__import__('_abc')._abc_instancecheck", "T"),
    (c"__import__('_abc')._abc_subclasscheck", "T"),
    (c"__import__('functools').partial", "T"),
    (c"map", "CI"),
    (c"sorted", "CIHY"),
    (c"min", "CIHY"),
    (c"max", "CIHY"),
    (c"__import__('functools').reduce", "CI"),
    (c"sum", "IY"),
    (c"any", "IY"),
    (c"all", "IY"),
    (c"set", "IHY"),
    (c"frozenset", "IHY"),
    (c"dict", "IHYP"),
    (c"__import__('collections').OrderedDict", "IHYP"),
    (c"dict.__dict__['fromkeys']", "IHY"),
    (c"next", "I"),
    (c"str.__dict__['join']", "I"),
    (c"__import__('math').prod", "IY"),
    (c"list", "IM"),
    (c"tuple", "IM"),
    (c"zip", "IM"),
    (c"enumerate", "IM"),
    (c"iter", "IM"),
    (c"reversed", "IM"),
    (c"__import__('itertools').chain", "IM"),
    (c"__import__('itertools').chain.__dict__['from_iterable']", "IM"),
    (c"__import__('itertools').islice", "IM"),
    (c"__import__('itertools').zip_longest", "IM"),
    (c"dict.__dict__['items']", "M"),
    (c"dict.__dict__['keys']", "M"),
    (c"dict.__dict__['values']", "M"),
    (c"__import__('collections').OrderedDict.__dict__['items']", "M"),
    (c"__import__('collections').OrderedDict.__dict__['keys']", "M"),
    (c"__import__('collections').OrderedDict.__dict__['values']", "M"),
    (c"dict.__dict__['copy']", "M"),
    (c"list.__dict__['copy']", "M"),
    (c"list.__dict__['index']", "H"),
    (c"list.__dict__['count']", "H"),
    (c"tuple.__dict__['index']", "H"),
    (c"tuple.__dict__['count']", "H"),
];

// Whether `tp` is a class of Python: one a class statement (or a call of a
// metaclass) made, whose objects hold, on top of what its base holds, only
// a __dict__ and slots, which C code reads by name. Not every class that
// can change is one: C code makes such classes too, with state of their
// own (a deque, a functools.partial). Told by how CPython lets go of the
// objects: a class statement's class by the one function it has for all of
// them, a class of C with state by its own.
unsafe fn python_class(tp: *mut ffi::PyTypeObject) -> bool {
    let dealloc = builtins().dealloc;
    tr_type_heap(tp) != 0 && dealloc != 0 && (*tp).tp_dealloc.is_some_and(|f| f as usize == dealloc)
}

// Whether `o` is an object WITH state: one that C code which is handed it
// can read differently on a later call, where no entry of the reads says
// so. Not: an object of one of VALUES or of a class of Python whose first
// base of C is one (C code asks such an object by its class's special
// methods, which are frames or that base's: see handed); a class that
// cannot change; and what `used` read whole or walked before it came here.
// Everything else is, a class nothing here knows first of all.
unsafe fn stateful(o: *mut PyObject) -> bool {
    let tp = ffi::Py_TYPE(o);
    if ffi::PyType_Check(o) != 0 {
        return tr_type_immutable(o as *mut ffi::PyTypeObject) == 0 || tr_type_immutable(tp) == 0;
    }
    // The first base that is a class of C (the class itself, for an object
    // of one).
    let mut base = tp;
    while !base.is_null() && python_class(base) {
        base = (*base).tp_base;
    }
    let held = ffi::PyTuple_Check(o) != 0 || ffi::PyAnySet_Check(o) != 0 || Trace::container(o).is_some() || ffi::PySlice_Check(o) != 0;
    let b = builtins();
    let value = b.values.contains(&(base as usize)) || b.numbers.iter().any(|n| *n != 0 && ffi::PyType_IsSubtype(base, *n as *mut ffi::PyTypeObject) != 0);
    !held && !value
}

// Whether an object of class `tp` is compared and hashed by which object it
// is: the class has for both what `object` has (a function, a module, a
// class, an exception, a generator; not a namespace, a deque, a method
// object or an alias, which compare what they hold).
unsafe fn by_identity(tp: *mut ffi::PyTypeObject) -> bool {
    let object = &raw mut ffi::PyBaseObject_Type;
    let same = |a: Option<usize>, b: Option<usize>| a.is_some() && a == b;
    same((*tp).tp_richcompare.map(|f| f as usize), (*object).tp_richcompare.map(|f| f as usize)) && same((*tp).tp_hash.map(|f| f as usize), (*object).tp_hash.map(|f| f as usize))
}

// Whether something runs when an object of class `tp` dies: the class (or a
// base) has a __del__ or a finalizer of C.
unsafe fn finalized(tp: *mut ffi::PyTypeObject) -> bool {
    (*tp).tp_finalize.is_some() || (*tp).tp_del.is_some()
}

// Whether `x` is a value as C code that compares, hashes, adds or tests it
// reads it: a tensor (which has its key), an object of one of VALUES itself
// (not of a class of Python over one: C code asks such a class's special
// methods, which nothing has recorded for an object no instruction handed
// over), or a tuple of such. A list, a dict, a set and anything with state
// are none.
unsafe fn plain_value(x: *mut PyObject, depth: usize) -> bool {
    if tensor(x) {
        return true;
    }
    // (A tuple itself, or of a class of C that cannot change: torch.Size.)
    if ffi::PyTuple_CheckExact(x) != 0 || (ffi::PyTuple_Check(x) != 0 && tr_type_immutable(ffi::Py_TYPE(x)) != 0) {
        return depth < 8 && (0..ffi::PyTuple_GET_SIZE(x)).all(|i| plain_value(ffi::PyTuple_GET_ITEM(x, i), depth + 1));
    }
    Trace::container(x).is_none() && fixed(x).is_none() && ffi::PySlice_Check(x) == 0 && !python_class(ffi::Py_TYPE(x)) && !stateful(x)
}

// Whether `o` is an iterator of C (a generator, a zip or a map object, the
// iterator of a list): what a callee that iterates takes its items from.
unsafe fn iterator(o: *mut PyObject) -> bool {
    !python_class(ffi::Py_TYPE(o)) && ffi::PyIter_Check(o) != 0
}

// Whether `o` is code that a call enters as an instruction says: a Python
// function, a class, a method object.
unsafe fn code(o: *mut PyObject) -> bool {
    ffi::PyFunction_Check(o) != 0 || ffi::PyType_Check(o) != 0 || ffi::Py_TYPE(o) == &raw mut super::ffi::PyMethod_Type
}

// Whether a truth test (or len) of an object of class `tp` reads nothing of
// the object: the class has no truth and no length of its own, so every
// object of it is true (and has no length).
unsafe fn no_truth(tp: *mut ffi::PyTypeObject) -> bool {
    let (number, mapping, sequence) = ((*tp).tp_as_number, (*tp).tp_as_mapping, (*tp).tp_as_sequence);
    (number.is_null() || (*number).nb_bool.is_none()) && (mapping.is_null() || (*mapping).mp_length.is_none()) && (sequence.is_null() || (*sequence).sq_length.is_none())
}

// The text of the str `o`, or None where it has none (a lone surrogate).
unsafe fn utf8(o: *mut PyObject) -> Option<String> {
    let mut n: ffi::Py_ssize_t = 0;
    let p = ffi::PyUnicode_AsUTF8AndSize(o, &mut n);
    if p.is_null() {
        ffi::PyErr_Clear();
        return None;
    }
    Some(String::from_utf8_lossy(std::slice::from_raw_parts(p as *const u8, n as usize)).into_owned())
}

// Whether the format string `s` of str.format has a replacement field that
// goes on from its argument to an attribute or an item of it ("{0.t}",
// "{a[k]}"): a '.' or a '[' in a field before its conversion ('!') and its
// format spec (':'). As str.format reads it: a doubled brace outside a
// field is text, and a brace inside a format spec opens a field of its own
// ("{:{.t}}"). Anything it does not parse is taken for such a field.
fn names_a_member(s: &str) -> bool {
    let b = s.as_bytes();
    // Per open field: whether its name is still being read.
    let mut open: Vec<bool> = vec![];
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'{' if open.is_empty() && b.get(i + 1) == Some(&b'{') => i += 1,
            b'{' => open.push(true),
            b'}' => {
                open.pop();
            }
            b'!' | b':' => {
                if let Some(name) = open.last_mut() {
                    *name = false;
                }
            }
            b'.' | b'[' if open.last() == Some(&true) => return true,
            _ => {}
        }
        i += 1;
    }
    false
}

// Whether the builtin `f` (as tr_bound_function gives it) reads the object
// it is called on whole, where no check follows it: vars and dir, and the
// methods of object (or of another class of C) that take an object's
// state: __reduce_ex__, __reduce__, __getstate__, __dir__.
unsafe fn reads_whole(f: usize) -> bool {
    let b = builtins();
    let tp = ffi::Py_TYPE(f as *mut PyObject);
    let method = tp == &raw mut ffi::PyMethodDescr_Type || tp == &raw mut ffi::PyWrapperDescr_Type;
    f == b.vars || f == b.dir || (method && matches!(text(tr_descr_name(f as *mut PyObject)).as_str(), "__reduce_ex__" | "__reduce__" | "__getstate__" | "__dir__"))
}

// The builtins whose reads are recorded by item rather than whole.
struct Builtins {
    partial: usize,
    getattr: usize,
    hasattr: usize,
    getattribute: usize,
    len: usize,
    dict_get: usize,
    dict_getitem: usize,
    dict_contains: usize,
    str_format: usize,
    str_format_map: usize,
    vars: usize,
    dir: usize,
    // The classes of C whose objects C code reads nothing of (VALUES).
    values: HashSet<usize>,
    // The callees that leave the state of an operand unread, each with
    // what it does instead (CALLEES).
    callees: HashMap<usize, Use>,
    type_: usize,
    bool_: usize,
    map: usize,
    // The comparisons of C that answer an operand of another class without
    // reading their own: a namespace's (both operands are to be
    // namespaces, or it says it does not know).
    blind: [usize; 1],
    // collections.defaultdict and the descriptor of its default_factory.
    defaultdict: usize,
    default_factory: usize,
    // How CPython lets go of an object of a class made by a class
    // statement (see python_class).
    dealloc: usize,
    // numpy's numbers and its bool, the bases of its scalar classes (0:
    // there is no numpy): values, as int and float are.
    numbers: [usize; 2],
    // What a class has as tp_new and tp_init where its __new__ and its
    // __init__ are functions of Python: a call of it enters a frame (see
    // made_in_c).
    frames: [usize; 2],
    // The getter of the `__dict__` a class made by a class statement has
    // (0: not told): what Read::holds reads without the lookup.
    dict_getter: usize,
}

// Makes the tables of this file and of asked.rs: where a function goes
// onto the executor (and asked for again where a trace begins).
pub fn ready(py: Python<'_>) -> PyResult<()> {
    B.ready(py)?;
    asked::ready(py)
}

static B: super::locks::Table<Builtins> = super::locks::Table::new(|py| {
    let at = |code: &std::ffi::CStr| super::interp::at(py, code).map(|o| o.as_ptr() as usize);
    // 0 where the module is not there to import: any other failure is the
    // making's, and nothing is published.
    let absent = |e: PyErr| if e.is_instance_of::<pyo3::exceptions::PyImportError>(py) { Ok(0) } else { Err(e) };
    let [new, init, dealloc, dict_getter] = super::interp::made_by_type(py)?;
    let uses = |flags: &str| Use { apart: flags.contains('T'), calls: flags.contains('C'), iterates: flags.contains('I'), compares: flags.contains('H'), moves: flags.contains('M'), yields: flags.contains('Y'), pairs: flags.contains('P'), ..Use::default() };
    Ok(Builtins {
        partial: at(c"__import__('functools').partial")?,
        getattr: at(c"getattr")?,
        hasattr: at(c"hasattr")?,
        getattribute: at(c"object.__getattribute__")?,
        len: at(c"len")?,
        dict_get: at(c"dict.__dict__['get']")?,
        dict_getitem: at(c"dict.__dict__['__getitem__']")?,
        dict_contains: at(c"dict.__dict__['__contains__']")?,
        str_format: at(c"str.__dict__['format']")?,
        str_format_map: at(c"str.__dict__['format_map']")?,
        vars: at(c"vars")?,
        dir: at(c"dir")?,
        values: VALUES.iter().map(|code| at(code)).collect::<PyResult<_>>()?,
        callees: CALLEES.iter().map(|(code, flags)| Ok((at(code)?, uses(flags)))).collect::<PyResult<_>>()?,
        type_: at(c"type")?,
        bool_: at(c"bool")?,
        map: at(c"map")?,
        blind: [match at(c"__import__('types').SimpleNamespace")? {
            0 => 0,
            ns => unsafe { (*(ns as *mut ffi::PyTypeObject)).tp_richcompare.map_or(0, |f| f as usize) },
        }],
        defaultdict: at(c"__import__('collections').defaultdict")?,
        default_factory: at(c"__import__('collections').defaultdict.__dict__['default_factory']")?,
        numbers: [at(c"__import__('numpy').number").or_else(absent)?, at(c"__import__('numpy').bool_").or_else(absent)?],
        frames: [new, init],
        dealloc,
        dict_getter,
    })
});

fn builtins() -> &'static Builtins {
    B.get_or_make()
}

/// For tests: the interpreter's eight dict watchers as the entry's walk
/// judges them (csrc/exec_ops.c, TOLD IS NOT CHANGED), each "none", "own"
/// (the engine's watcher of the dicts its entries find, at its id), "known"
/// (another whose callback the engine knows to call nothing: PyTorch's and
/// the engine's own) or "other"; and whether a watched dict was told of
/// under one the engine does not know (no walk passes a dict unread again).
#[pyfunction]
pub fn _entry_watchers() -> (Vec<&'static str>, bool) {
    let mut slots = [0 as std::ffi::c_int; 8];
    let wild = unsafe { tr_holders_slots(slots.as_mut_ptr()) } != 0;
    (slots.iter().map(|s| ["none", "own", "known", "other"][*s as usize]).collect(), wild)
}

// How often, in this process, a region's entry answered a read of an
// object's `__dict__` where the dict is (Read::holds), and took the own
// names of a constant as remembered (tensor_key.rs Keys::hold): for tests.
#[pyfunction]
pub fn _entry_trims() -> (u64, u64) {
    unsafe { (tr_dict_slots_plain(), tr_names_remembered()) }
}

// ---- For writes.rs: what the run's own writes mean for its reads -----------

// The traced run is about to store or delete item `key` of `holder` (a dict,
// a list, or for a slot the object itself): what it reads of that item from
// here on is what it wrote, and no entry.
pub(super) fn wrote_item(holder: *mut PyObject, key: *mut PyObject) {
    with(|t| {
        t.written.insert((holder as usize, key as usize));
    });
}

// The traced run makes a write that writes.rs recorded as `token` (0: a
// store into a cell, which a region does not make again), or made one that
// raised and is none: see wrote.rs. `key` and `value`: NULL for none.
pub(super) unsafe fn wrote(target: *mut PyObject, token: usize, how: How, key: *mut PyObject, value: *mut PyObject, grew: isize) {
    let mut over = None;
    with(|t| {
        // A store into a cell the run has not read answers no question (a
        // read made later is of what the store put), and the log would be
        // all that keeps the value alive once the cell is gone. A cell
        // that was read is held by its entry, and holds the value itself.
        if how != How::Cell || t.seen.contains(&(target as usize, 0)) {
            over = t.wrote.add(target, token, how, key, value, grew);
        }
    });
    // (What an earlier store into the cell put there: let go of here,
    // where the trace is not borrowed.)
    drop(over);
}

pub(super) fn unwrote(token: usize) {
    with(|t| t.wrote.take_back(token));
}

// The traced run is about to change `container` (an item of it, or its
// length): read whole or measured from here on, it is not what a later call
// finds (see Group::late).
pub(super) fn changed(container: *mut PyObject) {
    with(|t| {
        t.changed.insert(container as usize);
    });
}

// A deletion of `d[key]` raises unless the key is there: that it is, is a
// read.
pub(super) unsafe fn needs_key(d: *mut PyObject, key: *mut PyObject) {
    with(|t| t.dict_item(d, key, true));
}

// A store by index is in range for a list as long as this one: its length is
// a read.
pub(super) unsafe fn needs_length(list: *mut PyObject) {
    with(|t| t.length(list, Holder::List));
}

// Drops the entries of the running trace that only its own records keep
// alive (see sweep).
pub(super) fn sweep_trace() {
    TRACE.write(|t| {
        if let Some(t) = t {
            unsafe { sweep(&mut t.entries) };
            t.read_at.clear();
            t.typed_as.clear();
            t.mro_at.clear();
            t.group_of = t.entries.groups.iter().enumerate().map(|(i, g)| (g.holder.as_ptr() as usize, i)).collect();
        }
    });
}

// Every reference the reads of the running trace own, each once, for the
// count of a sweep (made.rs): those of the entries and those of the log of
// the run's writes, recorded since sweep `from`.
pub(super) fn owns(from: u32, count: &mut impl FnMut(*mut PyObject)) {
    TRACE.read(|t| {
        if let Some(t) = t {
            held(&t.entries, from, &mut |o: &Py<PyAny>| count(o.as_ptr()));
            t.wrote.each_from(from, count);
        }
    });
}

// A sweep (made.rs) found that nobody but the trace's records refers to the
// objects at `gone`, by the records made since sweep `from`, and the record
// of the writes let go of those recorded as `tokens` (see the head, WHILE
// THE TRACE RUNS). Returns how many entries and references went, and how
// many places of the tables by address it looked at. Each goes where
// nothing here is borrowed, under the caller's `Releasing`.
pub(super) fn swept(from: u32, gone: &HashSet<usize>, tokens: &HashSet<usize>) -> (usize, u64) {
    let went = TRACE.write(|t| {
        let t = t.as_mut()?;
        let at = |p: &Pin| gone.contains(&(p.as_ptr() as usize));
        let e = &mut t.entries;
        // (Compared for every object when the body is over, whatever became
        // of it: _region_settled.)
        if t.refused.is_none()
            && let Some(c) = e.typed.iter().find(|c| c.born >= from && at(&c.obj) && unsafe { ffi::Py_TYPE(c.obj.as_ptr()) } as *mut PyObject != c.class.as_ptr())
        {
            t.refused = Some(format!("the class of a {} changed while it was traced", unsafe { type_name(c.obj.as_ptr()) }));
        }
        // (Most sweeps find none of a kind: its entries stay where they
        // are. An entry of before `from` holds none of these objects: its
        // reference was not counted, and the object would have stayed.)
        fn part<T>(all: &mut Vec<T>, young: impl Fn(&T) -> bool, gone: impl Fn(&T) -> bool) -> Vec<T> {
            let start = all.partition_point(|x| !young(x));
            if !all[start..].iter().any(&gone) {
                return vec![];
            }
            let mut tail = all.split_off(start);
            let out = parked::part(&mut tail, gone);
            all.append(&mut tail);
            out
        }
        let from_gone = Entries {
            typed: part(&mut e.typed, |x| x.born >= from, |x| at(&x.obj)),
            reads: part(&mut e.reads, |x| x.born >= from, |r| at(&r.obj)),
            groups: part(&mut e.groups, |x| x.born >= from, |g| at(&g.holder)),
            functions: part(&mut e.functions, |x| x.born >= from, |f| at(&f.func)),
            dicted: part(&mut e.dicted, |x| x.born >= from, |d| at(&d.obj)),
            ..Entries::default()
        };
        let (mut items, mut wholes) = (vec![], vec![]);
        let start = e.groups.partition_point(|g| g.born < from);
        for g in e.groups[start..].iter_mut() {
            let item = |i: &Item| i.value.as_ref().is_some_and(&at);
            let whole = g.whole.as_ref().is_some_and(|w| w.items.iter().any(&at));
            if (whole || g.items.iter().any(item)) && super::made::is(g.holder.as_ptr()) {
                items.extend(parked::part(&mut g.items, item));
                wholes.extend(g.whole.take_if(|_| whole));
            }
        }
        let (log, were) = t.wrote.forget(from, tokens, gone);
        let entries = from_gone.typed.len() + from_gone.reads.len() + from_gone.groups.len() + from_gone.functions.len() + from_gone.dicted.len() + items.len() + wholes.len();
        // Nothing answers for the address of an object that went. The
        // tables keyed by an address alone: of every object at `gone`.
        for a in gone.iter().chain(&were) {
            t.changed.remove(a);
        }
        for a in gone {
            t.filled.remove(a);
            t.plain.remove(a);
            t.typed_as.remove(a);
        }
        // Those keyed by an address and a name are looked through where
        // one can have such an address: an entry of the object went (what
        // `seen` and a stale note name is, or was, an entry that holds the
        // object), or a logged write to it did (`written`).
        let mut looked = 0;
        if entries > 0 || !were.is_empty() {
            looked = (t.seen.len() + t.written.len() + t.stale.len()) as u64;
            let written = |a: &usize| gone.contains(a) || were.contains(a);
            t.seen.retain(|(a, _)| !gone.contains(a));
            t.written.retain(|(a, _)| !written(a));
            // (What a class has under a name stays an entry: see sweep.)
            t.stale.retain(|(kind, a, _)| matches!(kind, Stale::Class) || !gone.contains(a));
        }
        if !from_gone.groups.is_empty() {
            looked += t.entries.groups.len() as u64;
            t.group_of = t.entries.groups.iter().enumerate().map(|(i, g)| (g.holder.as_ptr() as usize, i)).collect();
        }
        if !from_gone.reads.is_empty() {
            looked += t.entries.reads.len() as u64;
            t.read_at = t.entries.reads.iter().enumerate().map(|(i, r)| ((r.obj.as_ptr() as usize, r.name.as_ref().map_or(0, |n| n.as_ptr() as usize)), i)).collect();
        }
        Some((entries + log.len(), looked, from_gone, items, wholes, log))
    });
    let Some(Some((n, looked, from_gone, items, wholes, log))) = went else { return (0, 0) };
    drop((from_gone, items, wholes, log));
    (n, looked)
}

// Whether the reads of this thread are a trace's (see Owner).
pub(super) fn of_trace() -> bool {
    OWNER.get() == Owner::Trace
}

// Every reference the running trace's entries hold, reported to `hold`.
pub(super) fn held_by_trace(hold: &mut impl FnMut(&Py<PyAny>)) {
    TRACE.read(|t| {
        if let Some(t) = t {
            held(&t.entries, 0, hold);
        }
    });
}

// A global load in a frame with these globals and builtins gave `value`.
pub unsafe fn global(globals: *mut PyObject, builtins: *mut PyObject, name: *mut PyObject, value: *mut PyObject) {
    with(|t| {
        if ffi::PyDict_Check(globals) == 0 || ffi::PyDict_Check(builtins) == 0 {
            t.refused = Some("it loads a global from a namespace that isn't a dict".into());
            return;
        }
        if tr_names_asks(globals) == 0 || tr_names_asks(builtins) == 0 || ffi::PyUnicode_CheckExact(name) == 0 {
            t.refused = Some(format!("it loads a global from {}", super::names::WHY));
            return;
        }
        if dict_get(globals, name).is_null() {
            t.item(globals, Holder::Dict, name, Want::Absent, std::ptr::null_mut());
            t.item(builtins, Holder::Dict, name, want_of(value), value);
            t.group(builtins, Holder::Dict).root = true;
        } else {
            t.item(globals, Holder::Dict, name, want_of(value), value);
        }
        t.group(globals, Holder::Dict).root = true;
    });
}

// obj.name was loaded: `value` (NULL: it isn't there), `ran` if that entered
// a Python frame (a property, __getattr__), whose own reads are recorded.
// The exception set, if any, is kept.
pub unsafe fn attr(obj: *mut PyObject, name: *mut PyObject, value: *mut PyObject, ran: bool) {
    let raised = if value.is_null() { ffi::PyErr_GetRaisedException() } else { std::ptr::null_mut() };
    with(|t| t.attr(obj, name, value, ran, false));
    if !raised.is_null() {
        ffi::PyErr_SetRaisedException(raised);
    }
}

// What obj's class has under `name` decided what ran (a guard's check).
pub unsafe fn class_of(obj: *mut PyObject, name: *mut PyObject) {
    with(|t| t.typed(obj, name));
}

// What the class of obj has under `name` decided how a store into obj is
// carried out (writes.rs), whichever object of the class obj is. Unlike
// class_of this holds no reference to obj: an object the run makes and lets
// go of dies where it died before there was this read.
pub unsafe fn class_has(obj: *mut PyObject, name: *mut PyObject) {
    with(|t| t.looked(ffi::Py_TYPE(obj), name));
}

// obj is of the class it has now, by identity, whatever that class is. For
// an object that can be given another class although the class itself cannot
// change, where typed() records nothing: a module (`m.__class__ = Sub`).
pub unsafe fn class_is(obj: *mut PyObject) {
    with(|t| t.of_class(obj));
}

// super().name was loaded in a method of class `cls` on `obj`, with `sup`
// what the name `super` gave: the order the class of obj (obj itself, for
// a class: a classmethod) resolves its bases in, what each class behind
// `cls` in it has under the name itself, up to the first that has it, and
// how that is handed over. (Class by class: an entry is of one class, and
// holds for every object and every method that goes by it.)
pub unsafe fn super_attr(sup: *mut PyObject, cls: *mut PyObject, obj: *mut PyObject, name: *mut PyObject) {
    with(|t| {
        t.typed(obj, name);
        let class = |o: *mut PyObject| ffi::PyType_Check(o) != 0 && ffi::PyType_Check(cls) != 0 && ffi::PyType_IsSubtype(o as *mut ffi::PyTypeObject, cls as *mut ffi::PyTypeObject) != 0;
        let start = if class(obj) { obj } else { ffi::Py_TYPE(obj) as *mut PyObject };
        if sup != &raw mut ffi::PySuper_Type as *mut PyObject || !class(start) {
            // (Something else under the name `super`, or an object that
            // says by its `__class__` what it stands in for.)
            t.refused = Some(format!("it asks super() about a {} in a way it cannot check", type_name(obj)));
        } else if t.resolved_as(start as *mut ffi::PyTypeObject) {
            let mro = (*(start as *mut ffi::PyTypeObject)).tp_mro;
            let behind = (0..ffi::PyTuple_GET_SIZE(mro)).map(|i| ffi::PyTuple_GET_ITEM(mro, i) as *mut ffi::PyTypeObject).skip_while(|c| *c as *mut PyObject != cls).skip(1);
            for c in behind {
                t.looked_in(c, true, name);
                let found = tr_own_lookup(c, name);
                if !found.is_null() {
                    t.descriptor(found);
                    // One that goes before what obj holds answers from obj
                    // (a class is handed it as it is): by C code as a
                    // load's does (answered_in_c), or it is a slot, a
                    // getset or a member, whose value an entry would ask
                    // obj's own class for and not this one.
                    let tp = ffi::Py_TYPE(found);
                    if start == obj || (*tp).tp_descr_set.is_none() || t.answered_in_c(obj, name, found) {
                    } else if tp == &raw mut ffi::PyGetSetDescr_Type || tp == &raw mut ffi::PyMemberDescr_Type {
                        t.refused = Some(format!("it reads .{} of a {} by super(), which it cannot check", text(name), type_name(obj)));
                    }
                    break;
                }
            }
        }
    });
}

// A frame of the Python function `f` starts under the traced body.
pub unsafe fn function(f: *mut PyObject) {
    with(|t| {
        t.function(f);
        t.running.insert(DEPTH.get(), Running { func: f as usize, entered: FRAMES.get(), read: None });
    });
}

// obj, which is no function, was called: its class's __call__ ran, and if
// its class is C's, what that reads from the object. A class: type's own
// __call__ makes the object by what the class has as __new__ and sets it up
// by what it has as __init__ (a class made in C is told in call()).
pub unsafe fn called(obj: *mut PyObject) {
    with(|t| {
        t.answers(obj, c"__call__");
        if ffi::PyType_Check(obj) != 0 {
            for name in [c"__new__", c"__init__"] {
                let found = ffi::PyUnicode_InternFromString(name.as_ptr());
                if found.is_null() {
                    ffi::PyErr_Clear();
                    t.refused = Some("a name could not be made".into());
                } else {
                    t.looked(obj as *mut ffi::PyTypeObject, found);
                    t.descriptor(tr_type_lookup(obj as *mut ffi::PyTypeObject, found));
                    ffi::Py_DECREF(found);
                }
            }
        }
        t.state_called(obj);
    });
}

// A load is about to ask the defaultdict `container`, which outlives the
// run, for a key it does not have: C code stores what the factory makes.
// The load's item is then recorded as it is afterwards, whether or not the
// factory ran a frame; and where the region checks the dict itself, as it
// is handed it (no entry of the reads stands for it), the trace is refused
// when it is over (see _region_reads).
pub unsafe fn fills(container: *mut PyObject) {
    with(|t| {
        t.filled.entry(container as usize).or_insert_with(|| place());
    });
}

// container[key] was read (`ran`: by Python code, which records its own).
pub unsafe fn subscript(container: *mut PyObject, key: *mut PyObject, ran: bool) {
    with(|t| {
        if ffi::PyDict_Check(container) != 0 && t.looks_up(container, key) {
            // (A frame under the lookup is the container's own code only
            // where no key of the dict can have entered one.)
            let ran = ran && plain(container);
            // A dict subclass's __missing__ ran because C code found no such
            // key: no frame reads that, and one that stores nothing leaves
            // the key absent. Nor does the frame of a defaultdict's factory
            // read that the key was missing.
            if !ran || find(container, key).0.is_null() || t.filled.contains_key(&(container as usize)) {
                let before = t.item_wants(container, key);
                t.dict_item(container, key, false);
                t.subscripted(container, key, before);
            }
            // (Of a subclass of dict: a key the dict does not have, or has
            // since a frame under the lookup, is its class's `__missing__`
            // to answer.)
            if ran || find(container, key).0.is_null() {
                t.answers(container, c"__missing__");
            }
        } else if ffi::PyList_Check(container) != 0 && ffi::Py_TYPE(key) == &raw mut ffi::PyLong_Type && !ran {
            let i = ffi::PyLong_AsSsize_t(key);
            if i >= 0 && i < ffi::PyList_GET_SIZE(container) {
                t.item(container, Holder::List, key, want_of(ffi::PyList_GET_ITEM(container, i)), ffi::PyList_GET_ITEM(container, i));
            } else {
                // From the end: the length is part of it.
                ffi::PyErr_Clear();
                t.whole(container, Holder::List);
            }
        } else {
            // (The item is handed out, and nothing of the others is read;
            // the key is hashed and compared, or read as an index.)
            t.handing(Use { moves: true, ..Use::default() }, &[container]);
            t.handing(Use { compares: true, ..Use::default() }, &[key]);
            // (A class answers by its `__class_getitem__`, which C code
            // loads from it as an attribute and calls: as under a special
            // name (see class_told), a function of Python, a classmethod
            // of C, or types.GenericAlias, which keeps the class and the
            // key.)
            if ffi::PyType_Check(container) != 0 {
                let (tp, name) = (container as *mut ffi::PyTypeObject, ffi::PyUnicode_InternFromString(c"__class_getitem__".as_ptr()));
                if name.is_null() {
                    ffi::PyErr_Clear();
                    t.refused = Some("a name could not be made".into());
                } else {
                    t.attr(container, name, std::ptr::null_mut(), ran, false);
                    t.looked(tp, name);
                    let f = if tr_type_immutable(tp) == 0 { tr_type_lookup(tp, name) } else { std::ptr::null_mut() };
                    if !f.is_null() && f != ffi::Py_None() && ffi::PyFunction_Check(tr_method_wraps(f)) == 0 && ffi::Py_TYPE(f) != &raw mut ffi::PyClassMethodDescr_Type && tr_method_wraps(f) != (&raw mut ffi::Py_GenericAliasType).cast() {
                        t.refused = Some(format!("it subscripts the class {}, whose __class_getitem__ is a {}: C code whose reads no check covers", std::ffi::CStr::from_ptr((*tp).tp_name).to_string_lossy(), type_name(f)));
                    }
                    ffi::Py_DECREF(name);
                }
            }
        }
        // (Also of a subclass of dict or list whose item was found above.)
        t.answers(container, c"__getitem__");
    });
}

// `key in container` was evaluated.
pub unsafe fn contains(container: *mut PyObject, key: *mut PyObject, ran: bool) {
    with(|t| {
        if ffi::PyDict_Check(container) != 0 && t.looks_up(container, key) {
            // (As for a subscript: a frame is the container's own code only
            // in a dict whose keys cannot have entered one.)
            if !(ran && plain(container)) {
                t.dict_item(container, key, true);
            }
        } else {
            // What the container holds is compared with the key, by C code
            // that is handed both; an iterator is asked for its items.
            // (An iterator's items are compared where no instruction
            // shows them: only one that gives values. A generator's are a
            // frame's, which is not asked here: refused.)
            if iterator(container) && !t.gives_values.contains(&(container as usize)) {
                t.refused = Some(format!("it looks for something in a {}, whose items are compared where no instruction shows them", type_name(container)));
            }
            t.handing(Use { compares: true, iterates: true, ..Use::default() }, &[container]);
            t.handing(Use { compares: true, item: true, ..Use::default() }, &[key]);
        }
        // (Also of a subclass of dict whose item was looked up above.)
        t.answers(container, c"__contains__");
    });
}

// obj was iterated.
pub unsafe fn iterated(obj: *mut PyObject) {
    with(|t| {
        // (Its items are moved, not read.)
        t.handing(Use { moves: true, iterates: true, ..Use::default() }, &[obj]);
        t.answers(obj, c"__iter__");
    });
}

// A cell's content was read.
pub unsafe fn cell(cell: *mut PyObject, value: *mut PyObject) {
    with(|t| {
        if t.seen.insert((cell as usize, 0)) {
            t.count += 1;
            t.read_at.insert((cell as usize, 0), t.entries.reads.len());
            t.entries.reads.push(Read { obj: counted(cell), name: None, want: want_of(value), value: Some(counted(value)), at: String::new(), after: t.wrote.len(), left: None, plain: Cell::new((0, 0, false)), field: 0, born: super::made::clock() });
        } else if let Some(r) = t.read_at.get(&(cell as usize, 0)).and_then(|i| t.entries.reads.get(*i)).filter(|r| r.name.is_none() && r.obj.as_ptr() == cell) {
            // A later read is to find what the first found, or what the
            // run's own last store since put there (see Trace::item).
            if !r.settled(&t.wrote, value) && !t.stale.iter().any(|(kind, at, _)| matches!(kind, Stale::Cell) && *at == cell as usize) {
                let was = r.value.as_ref().map_or(std::ptr::null_mut(), |v| v.as_ptr());
                t.stale.push((Stale::Cell, cell as usize, format!("a cell that held {} and holds {} when the run reads it again", shown(was), shown(value))));
            }
        } else {
            t.refused = Some("it reads a cell again, and the first read is not on record".into());
        }
    });
}

// An instruction that ran C code was handed these: the containers among them
// are read whole.
pub unsafe fn used(objs: &[*mut PyObject]) {
    with(|t| t.handing(Use::default(), objs));
}

// An instruction that hashes and compares what its operands hold (a set
// that is updated from an iterable).
pub unsafe fn hashed(objs: &[*mut PyObject]) {
    with(|t| {
        if let Some(o) = objs.iter().find(|o| !o.is_null() && iterator(**o) && !t.gives_values.contains(&(**o as usize))) {
            t.refused = Some(format!("it puts what a {} gives into a set, which hashes and compares it where no instruction shows it", type_name(*o)));
        }
        t.handing(Use { compares: true, iterates: true, ..Use::default() }, objs);
    });
}

// `a == b` (or another comparison) ran: C code that compares what it is
// handed, and what a container among them holds.
pub unsafe fn compared(a: *mut PyObject, b: *mut PyObject) {
    with(|t| {
        t.handing(Use { compares: true, none: b == ffi::Py_None(), ..Use::default() }, &[a]);
        t.handing(Use { compares: true, none: a == ffi::Py_None(), ..Use::default() }, &[b]);
    });
}

// Whether what the trace on this thread has read so far leads to `o` from
// what was there before its run and is none of its arguments: the
// namespaces and the cells (see led). For which.rs, of a container an `is`
// is about to be asked of.
pub unsafe fn led_to(o: *mut PyObject) -> bool {
    TRACE.read(|t| t.as_ref().is_some_and(|t| led(&t.entries, Start::Before(&[])).contains(&(o as usize)))).unwrap_or_default()
}

// An instruction that asks only WHICH object, or of which class, its
// operands are: `is`, the match of an exception against a handler's
// classes, a raise and what a handler does with the exception it has. The
// operands are recorded as any (see used: for an object of a class that can
// change, which class it is of and what that class has under the special
// names), but the state of an object is not read there, so none refuses
// the trace.
pub unsafe fn told_apart(objs: &[*mut PyObject]) {
    with(|t| t.handing(Use { apart: true, ..Use::default() }, objs));
}

// The exception `exc` was matched against a handler's classes: it matches
// by the order its class resolves its bases in (no __instancecheck__ and no
// __class__ is asked). Which class the exception is of is recorded as for
// any operand that is told apart; here the order too.
pub unsafe fn matched(exc: *mut PyObject, classes: *mut PyObject) {
    told_apart(&[exc, classes]);
    if !exc.is_null() {
        let of = if ffi::PyType_Check(exc) != 0 { exc as *mut ffi::PyTypeObject } else { ffi::Py_TYPE(exc) };
        with(|t| {
            t.resolved_as(of);
        });
    }
}

// `a + b`, `a * b` or `a | b` (`op`: 0, 5, 7 as BINARY_OP counts) ran. Two
// lists or two tuples joined, a list or a tuple repeated and two dicts
// merged only move what they hold (the dicts' keys keep their hashes, and
// are compared where two are equal, as when the dicts were filled): the
// containers are read whole and nothing of an item. Anything else is C
// code that reads its operands.
pub unsafe fn binary(op: u32, a: *mut PyObject, b: *mut PyObject) {
    let (list, tuple, dict, int) = (|o| ffi::PyList_CheckExact(o) != 0, |o| ffi::PyTuple_CheckExact(o) != 0, |o| ffi::PyDict_CheckExact(o) != 0, |o| ffi::PyLong_CheckExact(o) != 0);
    let moves = match op {
        0 => (list(a) && list(b)) || (tuple(a) && tuple(b)),
        5 => ((list(a) || tuple(a)) && int(b)) || (int(a) && (list(b) || tuple(b))),
        7 => dict(a) && dict(b),
        _ => false,
    };
    if moves { moved(&[a, b]) } else { used(&[a, b]) }
}

// An instruction that only MOVES what its operands hold: a loop over a
// container, an unpacking, a list extended, the operands of a starred call
// (which the callee is told one by one). The containers are read whole, as
// any operand (see used), and nothing is read of an item they hold: an item
// whose class keeps state in C does not refuse the trace.
pub unsafe fn moved(objs: &[*mut PyObject]) {
    with(|t| t.handing(Use { moves: true, iterates: true, ..Use::default() }, objs));
}

// `f(*o)` ran with a callee of C, which reads what it is handed. A lone
// starred operand that is no tuple is made into the call's tuple by the
// instruction itself: what it holds reaches the callee without an
// instruction of its own. A tuple, a frozenset, a list, a set, a dict and a
// view of one are read as any operand is (see used), and an iterator the
// run made is over something that was read when it was made (made.rs).
// Anything else (a deque, an array, a generator, a map object) hands on
// members that no check covers: refused.
pub unsafe fn spread(o: *mut PyObject) {
    if !o.is_null() && fixed(o).is_none() && Trace::container(o).is_none() && !super::made::is(o) {
        refuse(format!("it stars a {} into C code, whose members no check covers", type_name(o)));
    }
}

// `f(*o)` ran with a Python callee. A lone starred operand that is no tuple
// is made into the frame's tuple by the instruction itself, in C: a container
// is read whole, in order (its items are handed on unread), and an object of
// a Python class is iterated as its class says. A tuple is the frame's as it
// is: nothing is read.
pub unsafe fn starred(o: *mut PyObject) {
    if o.is_null() || ffi::PyTuple_CheckExact(o) != 0 {
        return;
    }
    with(|t| {
        if let Some((h, kind)) = Trace::container(o) {
            t.whole(h, kind);
        }
        // (The instruction takes its items, and reads nothing of them. An
        // operand, not an item: `inside` is whatever the handing before
        // this one left.)
        t.how = Use { moves: true, iterates: true, ..Use::default() };
        t.inside = false;
        t.handed(o, true);
        t.how = Use::default();
    });
}

// The truth (or length) of obj was taken.
// A view of a dict (keys, values, items) has the dict's length, and a
// mappingproxy what the mapping it shows answers: a dict's own length, or
// for an instance of a Python class what its class says.
pub unsafe fn truth(obj: *mut PyObject) {
    with(|t| {
        if let Some((h, kind)) = Trace::container(obj) {
            t.length(h, kind);
            if h != obj && tr_view_dict(obj).is_null() {
                t.answers(h, c"__len__");
            }
        } else if ffi::Py_TYPE(obj) == &raw mut ffi::PyDictProxy_Type {
            t.refused = Some("it measures the namespace of something that isn't a class".into());
        } else if tensor(obj) {
            t.keyed(obj);
        } else if stateful(obj) && !no_truth(ffi::Py_TYPE(obj)) && ffi::PyType_Check(obj) == 0 {
            // (A class with neither a truth nor a length of its own: every
            // object of it is true, whatever it holds. And a class object
            // answers by its class's __bool__ and __len__, which are
            // frames: `type` has neither.)
            t.refused = Some(format!("it measures a {}, whose state no check covers", type_name(obj)));
        }
        // (Also of a subclass of dict or list, measured above, and of a
        // class, by what its metaclass has.)
        t.answers(obj, c"__bool__");
        t.answers(obj, c"__len__");
    });
}

// `callee` (a builtin: a C function, a method of a builtin type, a builtin
// type) was called with these positional arguments (then keyword values)
// and returned `result` (null: it raised; the exception set is kept).
// `since`: frames() before it ran.
pub unsafe fn call(callee: *mut PyObject, args: &[*mut PyObject], result: *mut PyObject, since: u64) {
    let raised = if result.is_null() { ffi::PyErr_GetRaisedException() } else { std::ptr::null_mut() };
    call_read(callee, args, result, since);
    built(callee, args, result);
    if !raised.is_null() {
        ffi::PyErr_SetRaisedException(raised);
    }
}

unsafe fn call_read(callee: *mut PyObject, args: &[*mut PyObject], result: *mut PyObject, since: u64) {
    let b = builtins();
    let ran = frames() != since;
    let f = tr_bound_function(callee) as usize;
    let me = tr_builtin_self(callee);
    let mut all = vec![];
    if !me.is_null() {
        all.push(me);
    }
    all.extend_from_slice(args);
    if by_name(f) {
        // The name: a str itself. One of a subclass of str (an enum member,
        // a class of the program's) finds what its class hashes and
        // compares it to, which is no attribute a check can find again, and
        // anything else raises.
        let name = all.get(1).copied().filter(|n| ffi::Py_TYPE(*n) == &raw mut ffi::PyUnicode_Type);
        match name {
            Some(name) if f == b.getattr || f == b.getattribute || f == b.hasattr => {
                let value = if f == b.hasattr { std::ptr::null_mut() } else { result };
                with(|t| t.attr(all[0], name, value, ran, f == b.getattribute));
                if f == b.hasattr && ran && all.len() == 2 && result == ffi::Py_True() {
                    with(|t| t.asked_whether(all[0], name, since));
                }
            }
            // Another class's own way to resolve a name (a module's, a
            // class's), called as a function.
            Some(_) => refuse(format!("it calls the __getattribute__ of {}, which resolves a name its own way", std::ffi::CStr::from_ptr((*(*(f as *mut ffi::PyDescrObject)).d_type).tp_name).to_string_lossy())),
            None => refuse(format!("it looks an attribute up by a name that is {}, not a str itself: no check finds again what such a name finds", all.get(1).map_or("not given".into(), |n| format!("a {}", type_name(*n))))),
        }
    } else if (f == b.dict_get || f == b.dict_getitem || f == b.dict_contains) && all.len() >= 2 && ffi::PyDict_Check(all[0]) != 0 && key_ok(all[1]) {
        with(|t| {
            t.dict_item(all[0], all[1], f == b.dict_contains);
            // (dict.__getitem__ asks the `__missing__` of a subclass too.)
            if f == b.dict_getitem && find(all[0], all[1]).0.is_null() {
                t.answers(all[0], c"__missing__");
            }
        });
    } else if (f == b.dict_get || f == b.dict_getitem || f == b.dict_contains) && all.len() >= 2 && ffi::PyDict_Check(all[0]) != 0 {
        // A key of another class: the dict is read whole, its items are
        // handed out unread, and the key is hashed and compared.
        with(|t| {
            t.handing(Use { moves: true, ..Use::default() }, &all[..1]);
            t.handing(Use { compares: true, ..Use::default() }, &all[1..2]);
            t.handing(Use { moves: true, ..Use::default() }, &all[2..]);
        });
    } else if (f == b.len || callee as usize == b.bool_) && all.len() == 1 {
        // (`bool(x)` is the truth test of x.)
        truth(all[0]);
    } else {
        if let Some(q) = asked::question(f, &all).or_else(|| asked::question(callee as usize, &all)) {
            with(|t| t.asked(q));
        }
        if reads_whole(f) {
            refuse("it calls C code that reads an object whole (vars, dir, __reduce_ex__ and its kin), where no check follows it".into());
        }
        // A replacement field that goes on to an attribute or an item is a
        // read str.format makes itself, of whatever the argument is.
        // (A format string that cannot be read, a lone surrogate in it, is
        // taken to have one.)
        if (f == b.str_format || f == b.str_format_map) && all.first().is_some_and(|s| ffi::PyUnicode_Check(*s) != 0 && utf8(*s).is_none_or(|s| names_a_member(&s))) {
            refuse("it formats with a field that reads an attribute or an item of its argument (\"{0.t}\"), which no check covers".into());
        }
        // What the callee does with its operands, if it is one of those
        // that leave their state unread (`type` only with one operand:
        // with three it makes a class).
        let how = [f, callee as usize].iter().find_map(|c| b.callees.get(c)).copied();
        let how = how.or((all.len() == 1 && (f == b.type_ || callee as usize == b.type_)).then_some(Use { apart: true, ..Use::default() })).unwrap_or_default();
        // A partial made of a partial copies that one's function and
        // arguments, which no entry covers.
        if callee as usize == b.partial && all.iter().any(|o| ffi::PyObject_TypeCheck(*o, b.partial as *mut ffi::PyTypeObject) != 0) {
            refuse("it makes a functools.partial of a functools.partial, whose function and arguments it copies where no check covers them".into());
        }
        if how.yields {
            with(|t| t.yielded(&all, since, how.pairs));
        }
        // An iterator the callee made over its operands: whether it gives
        // only values. By address: every iterator a call of C returns is
        // judged here, so one that takes the address of a plain one that
        // died is taken out again.
        if !result.is_null() && iterator(result) {
            let python = |f: *mut PyObject| ffi::PyFunction_Check(f) != 0 || (ffi::Py_TYPE(f) == &raw mut super::ffi::PyMethod_Type && ffi::PyFunction_Check(tr_bound_function(f)) != 0);
            with(|t| {
                // (What a map of a Python function gives is a frame's:
                // see yielded.)
                let moves = me.is_null() && how.moves && how.iterates;
                let plain = if callee as usize == b.map { all.first().is_some_and(|f| python(*f)) } else { moves && all.iter().all(|o| t.sourced(*o)) };
                let class = ffi::Py_TYPE(result);
                let pairs = moves && (class == &raw mut ffi::PyEnum_Type || (class == &raw mut ffi::PyZip_Type && all.len() == 2 && t.sourced(all[0])));
                if plain {
                    t.gives_values.insert(result as usize);
                } else {
                    t.gives_values.remove(&(result as usize));
                }
                if pairs {
                    t.gives_pairs.insert(result as usize);
                } else {
                    t.gives_pairs.remove(&(result as usize));
                }
            });
        }
        if me.is_null() {
            with(|t| t.handing(how, &all));
        } else {
            // What the callee is bound to: a class is told as before (see
            // the list), and so is the class a `__new__` is to make an
            // object of; an iterator is advanced by its own methods.
            let class = ffi::PyType_Check(me) != 0;
            let tp = ffi::Py_TYPE(f as *mut PyObject);
            let named = tp == &raw mut ffi::PyMethodDescr_Type || tp == &raw mut ffi::PyWrapperDescr_Type;
            let steps = named && matches!(text(tr_descr_name(f as *mut PyObject)).as_str(), "__next__" | "__iter__" | "send" | "throw" | "close");
            let makes = class && ffi::PyCFunction_Check(callee) != 0 && std::ffi::CStr::from_ptr((*(*(callee as *mut ffi::PyCFunctionObject)).m_ml).ml_name) == c"__new__";
            let told = Use { apart: true, ..Use::default() };
            with(|t| {
                t.handing(Use { apart: how.apart || class, iterates: how.iterates || steps, ..how }, &all[..1]);
                let rest = if makes && all.len() > 1 { 2 } else { 1 };
                t.handing(told, &all[1..rest]);
                t.handing(how, &all[rest..]);
                // What the callee asks of the class it is bound to, or is
                // to make an object of, by the class's slots (a
                // dict.fromkeys of a subclass stores by its __setitem__,
                // object.__new__ refuses an abstract class): recorded as
                // for the class of an object. What it looks up on the
                // class by a name of its own is in no check.
                if class {
                    t.class_told(me);
                }
                if rest == 2 && ffi::PyType_Check(all[1]) != 0 && tr_type_immutable(all[1] as *mut ffi::PyTypeObject) == 0 {
                    t.class_told(all[1]);
                    let name = ffi::PyUnicode_InternFromString(c"__abstractmethods__".as_ptr());
                    if !name.is_null() {
                        t.looked(all[1] as *mut ffi::PyTypeObject, name);
                        ffi::Py_DECREF(name);
                    }
                }
            });
        }
    }
}

// As call(), for a starred call of a builtin: `args` is the starred operand
// and `kwargs` the dict (or NULL). The callee reads its operands as in a
// plain call, and is told them the same way. Only a tuple or a list is
// spread in an order that is known here: of anything else (a set, a dict)
// a callee that reads by which operand is which is refused.
pub unsafe fn call_starred(callee: *mut PyObject, args: *mut PyObject, kwargs: *mut PyObject, result: *mut PyObject, since: u64) {
    if ffi::PyTuple_Check(args) == 0 && ffi::PyList_Check(args) == 0 && by_operands(tr_bound_function(callee) as usize) {
        refuse(format!("it stars a {} into a C function that reads by which operand is which", type_name(args)));
    }
    call(callee, &super::built::spread(args, kwargs), result, since);
}

// Whether the builtin `f` (as tr_bound_function gives it) looks a name up on
// its first operand: getattr, hasattr, and the __getattribute__ of a class
// of C (object's, a module's, a class's own).
unsafe fn by_name(f: usize) -> bool {
    let b = builtins();
    let wrapper = ffi::Py_TYPE(f as *mut PyObject) == &raw mut ffi::PyWrapperDescr_Type;
    f == b.getattr || f == b.hasattr || f == b.getattribute || (wrapper && text(tr_descr_name(f as *mut PyObject)) == "__getattribute__")
}

// Whether what the builtin `f` reads goes by WHICH operand is which, in a
// way that handing the operands over (see used) does not record: a lookup
// by name (by_name), a question about a class (asked.rs). The one place that
// records such a call is call_read, which is told the operands as the call
// has them: a plain call, a starred call. Where the run calls `f` any other
// way (as the function of a functools.partial or of a method object, whose
// operands are put together in C), the trace is refused.
unsafe fn by_operands(f: usize) -> bool {
    by_name(f) || asked::asks(f)
}

// Whether the builtin `f` may only be called where an instruction shows its
// operands: one that reads by which operand is which (by_operands), and
// str.format and str.format_map, whose first operand says what they read of
// the others (names_a_member).
unsafe fn unseen(f: usize) -> bool {
    let b = builtins();
    by_operands(f) || f == b.str_format || f == b.str_format_map
}

// `callee`, which is no Python function, was handed `args` (positional, then
// keyword values) and returned `result` (NULL: it raised) to the traced
// run: what it built that the region's graph does not make refuses the
// trace (built.rs, which is told of a call that raised too).
pub unsafe fn built(callee: *mut PyObject, args: &[*mut PyObject], result: *mut PyObject) {
    if let Some(why) = super::built::refusal(callee, args, result) {
        refuse(why);
    }
}

// As built(), for a starred call: `args` is the starred operand and
// `kwargs` the dict (or NULL).
pub unsafe fn built_starred(callee: *mut PyObject, args: *mut PyObject, kwargs: *mut PyObject, result: *mut PyObject) {
    built(callee, &super::built::spread(args, kwargs), result);
}

// Where a tensor's first element is and in which storage (tensor_home).
fn home(t: &tffi::Tensor) -> (usize, usize) {
    let mut storage = 0;
    (tffi::tensor_home(t, &mut storage), storage)
}

// A tensor the region's graph reads that is none of its arguments: a weight.
// The region holds the object (the read of its home says it is still the
// one) and is entered while it has the metadata of the trace, which the
// graph is specialized on. Where its data is may change under the same
// object (`param.data = ...`): the graph reads the tensor wherever it is,
// and a lowering that was bound to the constants is bound anew first.
struct Constant {
    obj: Py<PyAny>,
    // What it was at the trace (the class too: the program can bind another
    // to the same object).
    key: TensorKey,
    // Where its first element was at the last look, and in which storage
    // (tensor_home).
    home: Cell<(usize, usize)>,
    // For a constant a pass keeps something derived from (torch.vm.Unwritten):
    // its version counter when the pass looked. The region is entered while
    // the counter is that and the storage's copy-on-write mark is still set.
    unwritten: Option<i64>,
}

// What a region is checked against when it is entered (see the top of the
// file). Made by torch._rust._region_reads when the body's trace is over.
#[pyclass(frozen, module = "torch._rust")]
pub struct Reads {
    entries: GilCell<Entries>,
    consts: GilCell<Vec<Constant>>,
    // The constants' keys, laid out for the one call that compares them
    // (tensor_key.rs), in the order of `consts`, which holds the objects;
    // and where that call puts their homes.
    keys: GilCell<Keys>,
    homes: GilCell<Vec<usize>>,
    // The holders of the groups, in the groups' order, as the entry walks
    // them (see groups_fail). None until a check needs them and from
    // wherever the groups change (`lost`, `pin`, `forget`): the rows point
    // at what the groups' pins hold.
    rows: GilCell<Option<Vec<HolderRow>>>,
    // What the holders' watcher (csrc/exec_ops.c) had told of when a walk
    // last found every row whose dict is given to it alive and under its
    // tag (0: no such walk since the rows were made): while the watcher
    // has told of nothing more, those rows are that still (groups_fail).
    quiet: Cell<u64>,
    // Called before the region's function when a constant's data moved (set
    // for a lowering bound to the constants), and whether one did.
    rebind: GilCell<Option<Py<PyAny>>>,
    moved: Cell<bool>,
    // How the region's tensors share memory, which is told when a constant's
    // data moved (see exec/overlap.rs).
    overlap: GilCell<Option<Py<Overlap>>>,
    // An entry's holder was found dead at the last check: such entries are
    // dropped at the next.
    lost: Cell<bool>,
    // An object the entries expect to find died, or abc's counter of
    // registrations is past what the trace read: no check passes again.
    dead: Cell<bool>,
    // The second of those (see `outgrown`).
    outgrown: Cell<bool>,
    misses: Cell<u64>,
    last: Cell<&'static str>,
    // The group the last failed check failed on, looked at first: a region
    // traced for a state that is gone fails there again.
    hot: Cell<usize>,
    // The checks that failed in a row, up to the last (see check).
    failed: Cell<u32>,
    // The region's function starts its run ahead of the comparison and asks
    // for it there (region.rs, THE RUN AHEAD): set once, by `ahead`.
    ahead: Cell<bool>,
}

unsafe impl Sync for Reads {}

// Drops what was read from an object that nothing but these entries refers
// to any more: an object the traced run made (or let go of), which no later
// call can reach, so there is nothing to check. What was read from it was
// its own (its __dict__, its slots: the entries here are of loads resolved
// from the object itself or from its class, and the class's stay). An object
// is such when every reference to it is one of the entries' own (as what was
// read from, or as a value read). Repeated: an object dropped may have been
// all that held another (an instance and its __dict__, a temporary and what
// it was made of).
unsafe fn sweep(e: &mut Entries) {
    for _ in 0..SWEEP_ROUNDS {
        let mut mine: HashMap<usize, isize> = HashMap::new();
        held(e, 0, &mut |o: &Py<PyAny>| *mine.entry(o.as_ptr() as usize).or_insert(0) += 1);
        // Judged before any entry goes: one that goes lets go of what it
        // holds, and the counts above would no longer be the entries' (an
        // object with as many other owners as entries that went before it
        // would pass for gone, and the checks on it would be lost). The
        // count of an object is the one it would have had everything the
        // trace parked so far been dropped (parked.rs).
        parked::settle();
        let gone: HashSet<usize> = mine.iter().filter(|(o, n)| parked::refs(**o as *mut PyObject) == **n).map(|(o, _)| *o).collect();
        let gone = |o: &Pin| gone.contains(&(o.as_ptr() as usize));
        // What goes is parked, not dropped: this runs inside the tracer,
        // and an object the entries alone held dies at the trace's gate.
        // (Each kind by itself, in the order they went in when they were
        // dropped here: the gate lets go of them in that order.)
        let typed = Entries { typed: parked::part(&mut e.typed, |t| gone(&t.obj)), ..Entries::default() };
        let reads = Entries { reads: parked::part(&mut e.reads, |r| gone(&r.obj)), ..Entries::default() };
        let groups = Entries { groups: parked::part(&mut e.groups, |g| gone(&g.holder) || g.empty()), ..Entries::default() };
        let functions = Entries { functions: parked::part(&mut e.functions, |f| gone(&f.func)), ..Entries::default() };
        let dicted = Entries { dicted: parked::part(&mut e.dicted, |d| gone(&d.obj)), ..Entries::default() };
        let swept = [typed, reads, groups, functions, dicted];
        let none = swept.iter().all(|s| s.typed.len() + s.reads.len() + s.groups.len() + s.functions.len() + s.dicted.len() == 0);
        swept.into_iter().for_each(parked::park);
        if none {
            break;
        }
    }
    unfound(e);
}

// Where a walk of the reads starts (see led).
#[derive(Clone, Copy)]
enum Start<'a> {
    // From what was there before the traced run: the namespaces globals
    // were loaded from, the cells the run read and neither made nor stored
    // into, and these (the region's arguments). That an entry was read FROM
    // an object leads nowhere: a run reads what it made too (made.rs).
    Before(&'a [*mut PyObject]),
    // From every entry, whatever it was read from: what the entries hold
    // the program to, for as long as they are entries.
    Entries,
}

// The objects the reads `e` lead to, by address: the one answer to "do the
// reads lead to this object", for a container a region hands back
// (Reads.knows, _region_known), a tensor the run asked about (Keyed) and an
// input the run also read (Reads.values). An object is led to from where
// the walk starts by what the entries expect by identity, and only by that:
//   - an item of a namespace or of a container that is led to, read alone
//     or with the whole content;
//   - an attribute of an object that is led to: an item of its __dict__, a
//     slot or another attribute C code gives, what its class or a base has
//     under a name;
//   - the items of a tuple or a frozenset, at any depth; what a bound
//     method (of a Python function or of C code) is bound to; the dict a
//     view of a dict (keys, values, items) or a mappingproxy shows: none of
//     them can be bound anew;
//   - the defaults and the keyword-only defaults of a function a frame of
//     which ran (its Function entry says they are still the ones).
// Nothing else leads anywhere: an object some C code handed out, an item of
// a container no entry is of, a default of a function that did not run.
unsafe fn led(e: &Entries, start: Start) -> HashSet<usize> {
    let mut known: HashSet<usize> = HashSet::new();
    let (mut fresh, all) = match start {
        Start::Before(given) => (given.to_vec(), false),
        Start::Entries => (vec![], true),
    };
    // (NULL for an object that died: the walk passes over it.)
    let is = |v: &Option<Pin>| v.as_ref().map(|v| v.as_ptr());
    loop {
        // What an object that is led to brings with it.
        while let Some(o) = fresh.pop() {
            if o.is_null() || !known.insert(o as usize) {
                continue;
            }
            if let Some(items) = fixed(o) {
                fresh.extend(items);
            } else if !tr_view_dict(o).is_null() || !tr_proxy_dict(o).is_null() {
                // A view of a dict and a mappingproxy show the one dict they
                // were made of for as long as they live.
                fresh.push(if tr_view_dict(o).is_null() { tr_proxy_dict(o) } else { tr_view_dict(o) });
            } else if !tr_bound_self(o).is_null() {
                fresh.push(tr_bound_self(o));
            } else if !tr_builtin_self(o).is_null() {
                fresh.push(tr_builtin_self(o));
            } else if !all && ffi::PyFunction_Check(o) == 0 && ffi::PyList_Check(o) == 0 && ffi::PyDict_Check(o) == 0 && ffi::PyAnySet_Check(o) == 0 {
                // Its __dict__, whose items are entries of their own (from
                // every entry, those start the walk already). The one it
                // has: an object without a dict object has no item an entry
                // is of (a read of an attribute makes the dict first), and
                // the walk makes none for it: not for a tensor or a
                // parameter, a plain object, an exception or a class of C.
                fresh.push(tr_instance_dict_if_any(o));
            }
            // Its class and the bases were there before it.
            let class = if ffi::PyType_Check(o) != 0 { o as *mut ffi::PyTypeObject } else { ffi::Py_TYPE(o) };
            let mro = (*class).tp_mro;
            if !mro.is_null() && known.insert(class as usize) {
                known.extend((0..ffi::PyTuple_GET_SIZE(mro)).map(|i| ffi::PyTuple_GET_ITEM(mro, i) as usize));
            }
        }
        // What was read from an object that died (or from the __dict__ of
        // an owner that has none now) leads nowhere, wherever the walk
        // starts: no later call comes by it, and the entry is dropped at the
        // next check.
        let alive = |o: &Pin| o.live().filter(|o| !o.is_null());
        let led = |o: &Pin| alive(o).is_some_and(|o| all || known.contains(&(o as usize)));
        for g in e.groups.iter().filter(|g| g.root || led(&g.holder)) {
            fresh.extend(g.items.iter().filter(|i| i.want == Want::Is).filter_map(|i| is(&i.value)));
            fresh.extend(g.whole.iter().flat_map(|w| w.items.iter().map(|x| x.as_ptr())));
        }
        for r in e.reads.iter().filter(|r| r.want == Want::Is) {
            let from = if r.name.is_none() { alive(&r.obj).is_some_and(|c| all || !super::made::own_cell(c)) } else { led(&r.obj) };
            fresh.extend(is(&r.value).filter(|_| from));
        }
        for c in e.classes.iter().filter(|c| led(&c.class)) {
            fresh.extend(c.names.iter().filter_map(|(_, had)| is(had)));
        }
        for f in e.functions.iter().filter(|f| led(&f.func)) {
            fresh.extend(is(&f.defaults).into_iter().chain(is(&f.kwdefaults)));
        }
        fresh.retain(|o| !o.is_null() && !known.contains(&(*o as usize)));
        if fresh.is_empty() {
            return known;
        }
    }
}

// Drops the key of a tensor no entry leads to any more: the read that found
// it is gone (its holder died, or is the region's own to check), and with it
// the way a later call would come by the tensor. Returns whether one of the
// tensors dropped is neither an input of the trace nor a result of it.
unsafe fn unfound(e: &mut Entries) -> bool {
    if e.keyed.is_empty() {
        return false;
    }
    let led = led(e, Start::Entries);
    let before = e.keyed.iter().filter(|k| !k.ours).count();
    e.keyed.retain(|k| led.contains(&(k.obj.as_ptr() as usize)));
    e.keyed.iter().filter(|k| !k.ours).count() != before
}

impl parked::Holds for Entries {
    fn each(&self, f: &mut dyn FnMut(*mut PyObject)) {
        held(self, 0, &mut |o: &Py<PyAny>| f(o.as_ptr()));
    }
}

// Every reference the entries count, reported to `hold`: of the entries
// recorded since sweep `from` (made.rs GENERATIONS; 0: of all). What a
// class has under a name, an order of bases and the key of a tensor are
// let go of by no sweep, and are reported with all only.
fn held(e: &Entries, from: u32, hold: &mut impl FnMut(&Py<PyAny>)) {
    let mut pin = |p: &Pin| p.counts().into_iter().for_each(&mut *hold);
    let (typed, reads, groups) = (&e.typed[e.typed.partition_point(|x| x.born < from)..], &e.reads[e.reads.partition_point(|x| x.born < from)..], &e.groups[e.groups.partition_point(|x| x.born < from)..]);
    for t in typed {
        pin(&t.obj);
        pin(&t.class);
    }
    for r in reads {
        pin(&r.obj);
        r.value.iter().for_each(&mut pin);
    }
    for f in &e.functions[e.functions.partition_point(|x| x.born < from)..] {
        pin(&f.func);
        pin(&f.code);
        f.defaults.iter().chain(&f.kwdefaults).for_each(&mut pin);
    }
    for d in &e.dicted[e.dicted.partition_point(|x| x.born < from)..] {
        pin(&d.obj);
        pin(&d.dict);
    }
    for g in groups {
        pin(&g.holder);
        g.items.iter().filter_map(|i| i.value.as_ref()).for_each(&mut pin);
        g.whole.iter().flat_map(|w| &w.items).for_each(&mut pin);
    }
    if from == 0 {
        for c in &e.classes {
            pin(&c.class);
            c.names.iter().filter_map(|(_, had)| had.as_ref()).for_each(&mut pin);
        }
        e.mros.iter().for_each(|m| pin(&m.class));
        e.keyed.iter().for_each(|k| pin(&k.obj));
        for c in &e.classes {
            c.names.iter().for_each(|(n, _)| hold(n));
        }
        e.mros.iter().for_each(|m| hold(&m.mro));
    }
    reads.iter().filter_map(|r| r.name.as_ref()).for_each(&mut *hold);
    groups.iter().flat_map(|g| &g.items).for_each(|i| hold(&i.key));
}

// The trace is over: from now on the entries hold by pin.rs, so that the
// region keeps alive nothing the program drops. By a weak reference: an
// instance, a module, a function, a code object, a class, a tensor, a set, a
// bound method, an instance of a subclass of dict or list. An instance's (or
// a module's) __dict__: through the instance, and the items read are then
// compared in the dict the instance has when the region is entered, which
// must be the dict it had: the entry that says which dict the instance has
// stays, by the dict's address (Pin::at), because something else may still
// read the dict that was read (a view or a mappingproxy made of it, kept
// somewhere) after the instance was given an equal one. Only
// where the instance is the one way the trace came by the dict: a dict that
// outlives its instance and is found some other way must stay checked when
// the instance died. Still counted, for as long as the region lives,
// because the class takes no weak reference and nothing here knows an owner
// to find it through:
//   - an int, a float, a str, a tuple, None: nothing mutable the program
//     could see live on, except what a tuple holds;
//   - an exact dict or list that is no instance's __dict__ (a dict found as
//     a value: nn.Module's _parameters, _modules and _buffers; a function's
//     keyword defaults), and with it what it holds;
//   - a __dict__ that is also a namespace a global was loaded from, that
//     two instances have, or that an entry expects to find as a value (what
//     `obj.__dict__` gave);
//   - a cell;
//   - an instance of a class with __slots__ and no __weakref__, and the
//     __dict__ of such an instance;
//   - a property, a staticmethod, a slot descriptor and the like a class
//     has under a name (dropped with the entry when the class died).
unsafe fn weaken(e: &mut Entries) {
    for t in &mut e.typed {
        t.obj.weaken();
        t.class.weaken();
    }
    // (Before anything is weakened: every pin is of a live object.)
    let found = led(e, Start::Entries);
    let dicts: Vec<usize> = e.dicted.iter().map(|d| d.dict.as_ptr() as usize).collect();
    let alone = |dict: usize| !found.contains(&dict) && dicts.iter().filter(|d| **d == dict).count() == 1;
    for d in &mut e.dicted {
        d.obj.weaken();
    }
    let groups = &mut e.groups;
    for d in &mut e.dicted {
        let dict = d.dict.as_ptr();
        let group = groups.iter_mut().find(|g| g.holder.is(dict));
        // (A namespace a global was loaded from stays counted.)
        if alone(dict as usize) && !group.as_ref().is_some_and(|g| g.root) && d.dict.at(&d.obj) && let Some(g) = group {
            g.holder.through(&d.obj);
        }
    }
    for g in groups.iter_mut() {
        g.holder.weaken();
        g.items.iter_mut().filter(|i| i.want == Want::Is).filter_map(|i| i.value.as_mut()).for_each(Pin::weaken);
        g.whole.iter_mut().flat_map(|w| &mut w.items).for_each(Pin::weaken);
    }
    for c in &mut e.classes {
        c.class.weaken();
        c.names.iter_mut().filter_map(|(_, had)| had.as_mut()).for_each(Pin::weaken);
    }
    for r in &mut e.reads {
        r.obj.weaken();
        r.value.iter_mut().filter(|_| r.want == Want::Is).for_each(Pin::weaken);
    }
    for f in &mut e.functions {
        f.func.weaken();
        f.code.weaken();
        f.defaults.iter_mut().chain(&mut f.kwdefaults).for_each(Pin::weaken);
    }
    e.mros.iter_mut().for_each(|m| m.class.weaken());
    e.keyed.iter_mut().for_each(|k| k.obj.weaken());
}

// Takes out the entries whose holder died, for the caller to drop.
fn lost(e: &mut Entries) -> Entries {
    fn take<T>(all: &mut Vec<T>, dead: impl Fn(&T) -> bool) -> Vec<T> {
        let (gone, kept) = std::mem::take(all).into_iter().partition(|x| dead(x));
        *all = kept;
        gone
    }
    Entries {
        groups: take(&mut e.groups, |g| g.holder.dead()),
        typed: take(&mut e.typed, |t| t.obj.dead()),
        classes: take(&mut e.classes, |c| c.class.dead()),
        reads: take(&mut e.reads, |r| r.obj.dead()),
        functions: take(&mut e.functions, |f| f.func.dead()),
        dicted: take(&mut e.dicted, |d| d.obj.dead()),
        mros: take(&mut e.mros, |m| m.class.dead()),
        abc: None,
        keyed: take(&mut e.keyed, |k| k.obj.dead()),
    }
}

// The objects an entry is read from: one that died takes its entries with
// it (`lost`).
fn holders(e: &Entries) -> impl Iterator<Item = &Pin> {
    let groups = e.groups.iter().map(|g| &g.holder);
    let objs = e.typed.iter().map(|t| &t.obj).chain(e.reads.iter().map(|r| &r.obj)).chain(e.dicted.iter().map(|d| &d.obj)).chain(e.keyed.iter().map(|k| &k.obj));
    let classes = e.classes.iter().map(|c| &c.class).chain(e.mros.iter().map(|m| &m.class));
    groups.chain(objs).chain(classes).chain(e.functions.iter().map(|f| &f.func))
}

// What the entries expect to find by identity, each with the holder it is
// to be found in.
fn expects(e: &Entries) -> impl Iterator<Item = (&Pin, &Pin)> {
    let groups = e.groups.iter().flat_map(|g| g.items.iter().filter_map(|i| i.value.as_ref()).chain(g.whole.iter().flat_map(|w| &w.items)).map(move |v| (&g.holder, v)));
    let typed = e.typed.iter().map(|t| (&t.obj, &t.class));
    let classes = e.classes.iter().flat_map(|c| c.names.iter().filter_map(|(_, had)| had.as_ref()).map(move |v| (&c.class, v)));
    let reads = e.reads.iter().filter_map(|r| r.value.as_ref().map(|v| (&r.obj, v)));
    let functions = e.functions.iter().flat_map(|f| std::iter::once(&f.code).chain(&f.defaults).chain(&f.kwdefaults).map(move |v| (&f.func, v)));
    groups.chain(typed).chain(classes).chain(reads).chain(functions)
}

// Whether an object the entries expect to find, in a holder that lives,
// died: it is found nowhere again.
fn expects_dead(e: &Entries) -> bool {
    expects(e).any(|(holder, value)| !holder.dead() && value.dead())
}

// Whether abc's counter of registrations is past what the trace read (the
// trace asked about a class with ABCMeta's machinery). The counter only
// grows (asked.rs), so `check` then fails at every later call: the region
// can never be entered again. (u64::MAX: the counter could not be read.)
unsafe fn outgrown(e: &Entries) -> bool {
    e.abc.is_some_and(|was| {
        let now = asked::token();
        was != u64::MAX && now != u64::MAX && now > was
    })
}

impl Reads {
    // What kind of read the last failed check failed on.
    pub fn last(&self) -> &'static str {
        self.last.get()
    }

    // Whether the region is dead because abc's counter of registrations
    // moved past what its trace read (found at a check that failed), and
    // not because an object died: what its place says when it drops it.
    pub fn outgrown(&self) -> bool {
        self.outgrown.get()
    }

    // The region was not entered for `why`, asked where it is entered (see
    // region.rs's Variant::enter): counted with the misses of the reads.
    pub fn missed(&self, why: &'static str) {
        self.misses.set(self.misses.get() + 1);
        MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.last.set(why);
    }

    // Whether an object the entries expect to find died (found at a check
    // that failed): the region can never be entered again.
    pub fn dead(&self) -> bool {
        self.dead.get()
    }

    // The objects the entries lead to as they are now, by address (see led):
    // for exec/identity.rs, which asks once, when the trace is over.
    pub(super) unsafe fn led_now(&self) -> HashSet<usize> {
        led(&*self.entries.get(), Start::Entries)
    }

    // For a place that finds its regions by an index, so that most are not
    // asked (region.rs Table::watched): the pins whose death this region
    // lets go by, each a holder (`lost`) or what an entry expects to find
    // (`expects_dead`); those that live and go by a weak reference, once
    // per object over all the regions of the place (`seen`). Whether one of
    // them is dead already.
    pub unsafe fn watch(&self, seen: &mut HashSet<usize>, out: &mut Vec<Pin>) -> bool {
        let e = &*self.entries.get();
        let mut died = false;
        for pin in holders(e).chain(expects(e).map(|(_, value)| value)) {
            if pin.dead() {
                died = true;
            } else if let Some((at, watcher)) = pin.watcher()
                && seen.insert(at)
            {
                out.push(watcher);
            }
        }
        died
    }

    // For a region of such a place, at the place's first entry after an
    // object that one of its regions watches died: what `check` does about
    // a death, for a region that is not asked. A region that expects to
    // find an object that died is dead (its check holds for no call again:
    // `same`), as a check that failed finds it, and its place drops it
    // whole at its next entry. Of any other the entries of a holder that
    // died are dropped, with what they still count (which may run code of
    // the program's: a finalizer). Nothing is compared, no miss is counted.
    pub unsafe fn sweep(&self) {
        let e = &*self.entries.get();
        if expects_dead(e) {
            self.dead.set(true);
        } else if holders(e).any(Pin::dead) {
            self.lost.set(false);
            *self.rows.get() = None;
            let gone = lost(&mut *self.entries.get());
            self.hot.set(0);
            drop(gone);
        }
    }

    // Whether everything the trace read is as it was. No Python code runs
    // while the entries are compared (dropping the entries of a holder that
    // died, first, lets go of what they still count).
    pub unsafe fn check(&self) -> bool {
        self.release();
        self.compare()
    }

    // The first half of `check`: drops the entries of a holder that the
    // last comparison found dead, with what they still count (which may run
    // code of the program's: a finalizer).
    pub unsafe fn release(&self) {
        if self.lost.replace(false) {
            *self.rows.get() = None;
            let gone = lost(&mut *self.entries.get());
            self.hot.set(0);
            drop(gone);
        }
    }

    // The second half of `check`: every entry against what is there now.
    // Runs no Python code, releases nothing and reads no element of a
    // tensor: what a region whose run was started ahead (region.rs, THE RUN
    // AHEAD) asks while the device computes. The entries of a holder it
    // finds dead stay until the next `release`.
    pub unsafe fn compare(&self) -> bool {
        let e = &*self.entries.get();
        // None: the holder died. No later call comes by it, so what was
        // read from it is nothing to check.
        let live = |p: &Pin| {
            let o = p.live();
            if o.is_none() {
                self.lost.set(true);
            }
            o
        };
        let passes = |g: &Group| {
            let Some(h) = live(&g.holder) else { return true };
            // (The owner of a __dict__ has none now.)
            if h.is_null() {
                return false;
            }
            // The order of an OrderedDict changes under the same version tag.
            let tagged = g.kind == Holder::Dict && !(g.whole.is_some() && tr_ordered(h) != 0);
            let v = if tagged { tr_dict_version(h) } else { 0 };
            if v != 0 && v == g.version.get() {
                return true;
            }
            let ok = g.holds();
            if ok {
                g.version.set(v);
            }
            ok
        };
        let why = if tffi::torch_function_mode_active() {
            // The mode is to see the program's own calls: a region makes none.
            "a torch function mode"
        } else if e.groups.get(self.hot.get()).is_some_and(|g| !passes(g)) {
            "a namespace or a container"
        } else if e.typed.iter().any(|t| live(&t.obj).is_some_and(|o| !t.class.is(ffi::Py_TYPE(o) as *mut PyObject))) {
            "the class of an object"
        } else if !e.classes.iter().all(|c| {
            let Some(class) = live(&c.class) else { return true };
            let tp = class as *mut ffi::PyTypeObject;
            if c.unchanged(tp) {
                return true;
            }
            let ok = c.holds();
            if ok {
                c.tag.set(c.version(tp));
            }
            ok
        }) {
            "a class"
        } else if !e.mros.iter().all(|m| live(&m.class).is_none() || m.holds()) {
            "the bases of a class"
        } else if e.abc.is_some_and(|was| asked::token() != was) {
            "a class registered with an ABC"
        } else if let Some(i) = self.groups_fail(e, &passes) {
            self.hot.set(i);
            "a namespace or a container"
        } else if !e.reads.iter().all(|r| live(&r.obj).is_none() || r.holds()) {
            "a cell or a slot"
        } else if !e.functions.iter().all(|f| live(&f.func).is_none() || f.holds()) {
            "the code or the defaults of a function"
        } else if e.dicted.iter().any(|d| live(&d.obj).is_some_and(|o| !d.dict.is(tr_instance_dict(o)))) {
            "the __dict__ of an object"
        } else if let Some(why) = self.constants_fail() {
            why
        } else if !e.keyed.iter().all(|k| k.constant.get() || live(&k.obj).is_none_or(|o| k.key.holds(o))) {
            // Behind the constants: a tensor that is both is a constant's
            // miss, and one whose constant has the same key was asked there
            // (constants_fail compared every constant before it said None).
            "the class, shape, dtype, device or requires_grad of a tensor read from state"
        } else {
            self.failed.set(0);
            return true;
        };
        self.misses.set(self.misses.get() + 1);
        MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.last.set(why);
        // Whether an expected object died is a walk over every entry, and
        // a region for a state that is gone fails at every entry of its
        // place for as long as the state stays away (a model called in
        // training mode once, and in evaluation mode ever after): asked at
        // the first check that fails, and then where the failed checks in a
        // row have doubled. A region that expects a dead object passes no
        // check either way (the entry that expects it fails); what waits is
        // only that it is told dead and let go of. (The count saturates: a
        // region whose checks failed 2^32 - 1 times in a row is not asked
        // again here; its place's own look for a death still finds it.)
        let failed = self.failed.get().saturating_add(1);
        self.failed.set(failed);
        if failed.is_power_of_two() && expects_dead(e) {
            self.dead.set(true);
        } else if outgrown(e) {
            // No later call finds abc's counter where the trace read it:
            // the region is as dead as one whose object died, and its place
            // drops it at its next entry instead of keeping it among the
            // variants every call is looked up in.
            self.outgrown.set(true);
            self.dead.set(true);
        }
        false
    }

    // THE GATE'S QUESTION of the reads (asked by region::Variant::parted,
    // where the trace has let go of everything it held): what `check`
    // compares (but for abc's counter: see below), in its order, each
    // entry against what is there now. An
    // entry the run itself wrote to since the read is to be what those
    // writes left (see Left); every other is to be as it was read. (The
    // thread's state is the caller's to ask.) None: every one is. Some(what is not), as a refusal says it: the trace is
    // no region. And none either if an object the entries expect to find
    // died: no call enters such a region again. Nothing is dropped and
    // nothing counted here, and what was read from a holder that died is
    // nothing to compare, as in `check`.
    pub unsafe fn parted(&self) -> Option<String> {
        let e = &*self.entries.get();
        let unexplained = |what: String| Some(format!("it read {what}, and no write the run recorded explains it"));
        let class = |c: &Pin| std::ffi::CStr::from_ptr((*(c.as_ptr() as *mut ffi::PyTypeObject)).tp_name).to_string_lossy().into_owned();
        if let Some(t) = e.typed.iter().find(|t| t.obj.live().is_some_and(|o| !t.class.is(ffi::Py_TYPE(o) as *mut PyObject))) {
            return unexplained(format!("the class of a {}, which is another {PARTED}", type_name(t.obj.as_ptr())));
        }
        for c in e.classes.iter().filter(|c| !c.class.dead()) {
            if let Some((i, now)) = c.differing().next() {
                return unexplained(c.differs(i, now, PARTED));
            }
        }
        if let Some(m) = e.mros.iter().find(|m| !m.class.dead() && !m.holds()) {
            return unexplained(format!("the bases of {}, which are others {PARTED}", class(&m.class)));
        }
        // NOT asked here: abc's counter of registrations (e.abc). It only
        // grows, so a region whose trace read it before it moved is entered
        // by no later call (`check` compares it), and it moves under the
        // trace's own work behind the body (a lowering imports modules
        // that register classes): the place is traced again instead.
        for g in &e.groups {
            let Some(h) = g.holder.live() else { continue };
            // (The owner of a __dict__ has none now, or another.)
            let what = if h.is_null() { Some(format!("the __dict__ of an object, which has another {PARTED}")) } else { g.parted(h) };
            if what.is_some() {
                return what.and_then(unexplained);
            }
        }
        for r in e.reads.iter().filter(|r| !r.obj.dead()) {
            if let Some(what) = r.parted() {
                return unexplained(what);
            }
        }
        if let Some(f) = e.functions.iter().find(|f| !f.func.dead() && !f.holds()) {
            return unexplained(format!("the code and the defaults of {}, which are others {PARTED}", text((*(f.func.as_ptr() as *mut ffi::PyFunctionObject)).func_qualname)));
        }
        if let Some(d) = e.dicted.iter().find(|d| d.obj.live().is_some_and(|o| !d.dict.is(tr_instance_dict(o)))) {
            return unexplained(format!("the __dict__ of a {}, which is another dict {PARTED}", type_name(d.obj.as_ptr())));
        }
        for c in &*self.consts.get() {
            let t = tffi::tensor_by_type(c.obj.as_ptr() as usize).as_ref();
            if t.is_none() || !c.key.holds(c.obj.as_ptr()) {
                return unexplained(format!("the class, shape, dtype, device or requires_grad of a constant, which is another {PARTED}"));
            }
            if let (Some(t), Some(version)) = (t, c.unwritten)
                && (tffi::tensor_version(t) != version || !tffi::tensor_is_cow(t))
            {
                return unexplained(format!("a constant that was to stay unwritten, which was written {PARTED}"));
            }
        }
        if let Some(k) = e.keyed.iter().find(|k| k.obj.live().is_some_and(|o| !k.key.holds(o))) {
            return unexplained(format!("the class, shape, dtype, device or requires_grad of a {} read from state, which is another {PARTED}", type_name(k.obj.as_ptr())));
        }
        if expects_dead(e) {
            return Some(format!("an object its reads expect to find is gone {PARTED}: no call enters it again"));
        }
        None
    }

    // The place of the first group that does not pass, in the groups'
    // order: what `e.groups.iter().position(|g| !passes(g))` answers, with
    // the same groups asked in the same order. The dicts that `passes`
    // would pass by their version tag without looking at an item (the
    // holder lives, is a dict, and has the tag it had when the group last
    // held) are passed by one walk in C over rows laid out once, with no
    // call per group; the walk stops at every other group (a list, a set,
    // a dict whose tag is another or whose owner died or has another
    // dict), and `passes` is asked of that one as before. A group that
    // holds has its tag in its row from then on.
    //
    // A dict that the rows find by itself (counted, or by a weak reference
    // to it: the hook and parameter tables of a model's modules, the
    // namespaces of its code) and that the tag speaks for is given to the
    // holders' watcher when its row is made (bit 1 of the row's `whole`).
    // A walk that every group passes notes what the watcher had told of
    // (`quiet`); a later walk at which it has told of nothing more passes
    // those rows unread: none of the watched dicts of the process was
    // changed or freed since, so each of them lives and has the tag its
    // row had when that walk passed it. Anything told (of any region's
    // dicts) and the next walk reads every row again, as before.
    unsafe fn groups_fail(&self, e: &Entries, passes: &dyn Fn(&Group) -> bool) -> Option<usize> {
        if (*self.rows.get()).is_none() {
            self.quiet.set(0);
        }
        let rows = (*self.rows.get()).get_or_insert_with(|| {
            e.groups
                .iter()
                .map(|g| {
                    let (how, held, address) = g.holder.row();
                    let dict = g.kind == Holder::Dict;
                    // (An OrderedDict read whole is never passed by its tag.)
                    let told = dict && how <= 1 && g.holder.live().is_some_and(|d| !d.is_null() && !(g.whole.is_some() && tr_ordered(d) != 0) && tr_holder_watch(d) != 0);
                    HolderRow { held, address, tag: g.version.get(), how: if dict { how } else { 4 }, whole: u32::from(g.whole.is_some()) | (u32::from(told) << 1) }
                })
                .collect()
        });
        let n = rows.len() as isize;
        let told = tr_holders_told();
        // No row is passed unread, and nothing noted, beside a dict watcher
        // the engine does not know to call nothing: such a one may run code
        // between CPython telling of a change and making it (csrc/
        // exec_ops.c, TOLD IS NOT CHANGED).
        let calm = tr_holders_calm() != 0;
        let quiet = calm && told == self.quiet.get();
        let mut i = 0;
        loop {
            i = tr_holders_tagged(rows.as_ptr(), i, n, std::ffi::c_int::from(quiet));
            if i >= n {
                // Every row was read and passed with nothing told meanwhile
                // (no code of the program runs in the walk).
                if !quiet && calm && tr_holders_told() == told {
                    self.quiet.set(told);
                }
                return None;
            }
            let g = &e.groups[i as usize];
            if !passes(g) {
                return Some(i as usize);
            }
            rows[i as usize].tag = g.version.get();
            i += 1;
        }
    }

    // What a constant fails on, if one does: the metadata of the trace, or,
    // under torch.vm.Unwritten, not having been written to. For a lowering
    // bound to the constants, and for the check of how the region's tensors
    // share memory, also notes whether the data of one is somewhere else
    // than at the last look; for that check, also whether it is in another
    // storage.
    unsafe fn constants_fail(&self) -> Option<&'static str> {
        let metadata = "the class, shape, dtype, device or requires_grad of a constant";
        let overlap = (*self.overlap.get()).as_ref();
        let watch = (*self.rebind.get()).is_some() || overlap.is_some();
        let consts = &*self.consts.get();
        // Every constant's key in one call, with its home where that is
        // watched: how many hold, from the first on. What follows is asked
        // of those, in their order, so that a call fails on what it failed
        // on when each constant was asked by itself: the key of the first
        // that does not hold, behind everything of the constants before it.
        let homes = &mut *self.homes.get();
        homes.clear();
        homes.resize(if watch { 2 * consts.len() } else { 0 }, 0);
        let held = (*self.keys.get()).hold(homes);
        for (i, c) in consts.iter().enumerate().take(held) {
            if let Some(version) = c.unwritten {
                let Some(t) = tffi::tensor_by_type(c.obj.as_ptr() as usize).as_ref() else { return Some(metadata) };
                if tffi::tensor_version(t) != version || !tffi::tensor_is_cow(t) {
                    return Some("a constant that was to stay unwritten");
                }
            }
            if watch {
                let now = (homes[2 * i], homes[2 * i + 1]);
                let was = c.home.replace(now);
                if was != now {
                    self.moved.set(self.moved.get() || was.0 != now.0);
                    overlap.iter().for_each(|o| o.get().moved());
                }
            }
        }
        (held < consts.len()).then_some(metadata)
    }

    // Whether the region's function asks for the comparison itself, behind
    // the start of its run (see `ahead`).
    pub fn runs_ahead(&self) -> bool {
        self.ahead.get()
    }

    // Whether a lowering bound to the constants finds the data of each where
    // it is bound to it: where the last comparison found it, every one, with
    // no new binding waiting (`rebind`). Nothing else is asked of a constant
    // (its key is `compare`'s to ask), and no Python code runs.
    pub unsafe fn bound_holds(&self) -> bool {
        !self.moved.get() && (*self.keys.get()).at(&*self.homes.get())
    }

    // Whether the last comparison found the data of a constant somewhere
    // else than the one before it, and the lowering is not bound anew yet.
    pub fn rebind_waits(&self) -> bool {
        self.moved.get()
    }

    // Has the lowering bound anew if a constant's data moved since it was
    // bound. Runs Python code: after the check, before the region's function.
    pub fn rebind(&self, py: Python<'_>) -> PyResult<()> {
        if self.moved.replace(false)
            && let Some(f) = unsafe { &*self.rebind.get() }
        {
            f.bind(py).call0()?;
        }
        Ok(())
    }
}

#[pymethods]
impl Reads {
    fn __len__(&self) -> usize {
        unsafe { &*self.entries.get() }.len()
    }

    /// How often the check failed, and on what kind of read the last time.
    #[getter]
    fn misses(&self) -> (u64, &'static str) {
        (self.misses.get(), self.last.get())
    }

    /// For tests: how many of the dicts the entry walks are given to the
    /// holders' watcher (csrc/exec_ops.c; 0 before the first walk lays the
    /// rows out), and whether a walk now would pass them unread: the watcher
    /// has told of nothing since a walk found each alive and under its tag.
    #[getter]
    fn watched(&self) -> (usize, bool) {
        let rows = unsafe { (*self.rows.get()).as_ref() };
        let given = rows.map_or(0, |rows| rows.iter().filter(|r| r.whole & 2 != 0).count());
        (given, rows.is_some() && unsafe { tr_holders_calm() != 0 && tr_holders_told() == self.quiet.get() })
    }

    /// Adds ``holder[key] is value`` (a dict's item) unless that item is
    /// already checked.
    fn pin(&self, holder: &Bound<'_, PyAny>, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> bool {
        let e = unsafe { &mut *self.entries.get() };
        unsafe { *self.rows.get() = None };
        if unsafe { ffi::PyDict_Check(holder.as_ptr()) == 0 || !key_ok(key.as_ptr()) } {
            return false;
        }
        let i = match e.groups.iter().position(|g| g.holder.is(holder.as_ptr())) {
            Some(i) => i,
            None => {
                e.groups.push(Group { holder: unsafe { Pin::weak(holder.as_ptr()) }, kind: Holder::Dict, version: Cell::new(0), items: vec![], whole: None, len: None, len_after: 0, len_left: None, late: false, late_at: String::new(), root: false, born: super::made::clock() });
                e.groups.len() - 1
            }
        };
        let g = &mut e.groups[i];
        let has = g.items.iter().any(|it| unsafe { exact::same(it.key.as_ptr(), key.as_ptr()) });
        let whole = g.whole.as_ref().is_some_and(|w| w.items.iter().any(|x| x.is(value.as_ptr())));
        if has || whole {
            return false;
        }
        g.items.push(Item { key: key.clone().unbind(), want: Want::Is, value: Some(unsafe { Pin::weak(value.as_ptr()) }), after: 0, left: None });
        g.version.set(0);
        true
    }

    /// The tensors the region's graph reads that are none of its arguments
    /// (weights): the region is entered while each has the key it has now
    /// (exec/tensor_key.rs). ``unwritten`` has, for a constant under
    /// torch.vm.Unwritten, the version counter it is to keep (None for the
    /// others). Returns how many of the constants are checked: those that
    /// have a key.
    fn constants(&self, consts: Vec<Bound<'_, PyAny>>, unwritten: Vec<Option<i64>>) -> usize {
        let list = unsafe { &mut *self.consts.get() };
        let keys = unsafe { &mut *self.keys.get() };
        for (x, unwritten) in consts.into_iter().zip(unwritten) {
            let Some(key) = (unsafe { TensorKey::of(x.as_ptr()) }) else { continue };
            let home = unsafe { tffi::tensor_by_type(x.as_ptr() as usize).as_ref() }.map_or((0, 0), home);
            keys.push(x.as_ptr(), &key);
            list.push(Constant { obj: x.unbind(), key, home: Cell::new(home), unwritten });
        }
        // A tensor the run asked about that is one of the constants, with
        // the key that constant has, is compared once per entry: by the
        // constant. (A pin that died has no address; one that lives at a
        // constant's address is that constant, which is counted here for as
        // long as the entries live.)
        let both: HashSet<(usize, &TensorKey)> = list.iter().map(|c| (c.obj.as_ptr() as usize, &c.key)).collect();
        for k in unsafe { &(*self.entries.get()).keyed } {
            k.constant.set(k.constant.get() || both.contains(&(k.obj.as_ptr() as usize, &k.key)));
        }
        list.len()
    }

    /// For a lowering bound to the constants: from now on ``rebind()`` is
    /// called, before the region's function, on an entry at which the data of
    /// a constant is not where it was at the entry before (or now).
    fn bound(&self, rebind: Bound<'_, PyAny>) {
        for c in unsafe { &*self.consts.get() } {
            if let Some(t) = unsafe { tffi::tensor_by_type(c.obj.as_ptr() as usize).as_ref() } {
                c.home.set(home(t));
            }
        }
        unsafe { *self.rebind.get() = Some(rebind.unbind()) };
        self.moved.set(false);
    }

    /// For a region whose function starts its run ahead of the entry's
    /// comparison (a lowering bound to the constants that names a launch and
    /// its take-back): from now on an entry leaves the comparison of what the
    /// trace read to the function, which asks for it through
    /// ``torch._rust._region_ahead`` before anything else of the region runs
    /// (exec/region.rs, THE RUN AHEAD).
    fn ahead(&self) {
        self.ahead.set(true);
    }

    /// Which of ``objects``, by place, the traced run read as a value: from a
    /// namespace, an attribute, an item or a cell, or in a tuple it read so.
    /// (After ``forget``: what was read from the region's own arguments is
    /// no such read.)
    fn values(&self, objects: Vec<Bound<'_, PyAny>>) -> Vec<usize> {
        let read = unsafe { led(&*self.entries.get(), Start::Entries) };
        (0..objects.len()).filter(|&i| read.contains(&(objects[i].as_ptr() as usize))).collect()
    }

    /// For the check of how the region's tensors share memory: from now on
    /// it is told when the data of a constant is not where it was.
    fn shares(&self, overlap: Py<Overlap>) {
        overlap.get().moved();
        unsafe { *self.overlap.get() = Some(overlap) };
    }

    /// Whether what the trace read leads to ``obj`` from what was there
    /// before the traced run (see led; ``given``: the region's arguments): a
    /// region that holds an object itself (a list it hands back, which was
    /// there before it ran) has the right one for as long as its reads hold.
    fn knows(&self, obj: &Bound<'_, PyAny>, given: Vec<Bound<'_, PyAny>>) -> bool {
        let given: Vec<*mut PyObject> = given.iter().map(|g| g.as_ptr()).collect();
        unsafe { led(&*self.entries.get(), Start::Before(&given)).contains(&(obj.as_ptr() as usize)) }
    }

    /// Drops what was read from these containers and objects: the region
    /// checks them itself (its arguments, by structure), or makes them anew.
    /// Of ``partly`` only what a walk of the structure compares: the items of
    /// a container and which class the object is of. What the entries hold
    /// of such an object's own state (see ``own``) stays.
    /// Returns why the region cannot be, if it can't: a tensor the run asked
    /// about was found only by what is dropped, and is neither an input of
    /// the trace (the guard's to compare) nor a result of it.
    #[pyo3(signature = (holders, partly=vec![]))]
    fn forget(&self, holders: Vec<Bound<'_, PyAny>>, partly: Vec<Bound<'_, PyAny>>) -> Option<&'static str> {
        // (Called before the trace's gate: see foreign.rs.)
        let _releasing = super::foreign::Releasing::start();
        let e = unsafe { &mut *self.entries.get() };
        unsafe { *self.rows.get() = None };
        let given = |o: &Pin| holders.iter().any(|h| o.is(h.as_ptr()));
        let walked = |o: &Pin| given(o) || partly.iter().any(|h| o.is(h.as_ptr()));
        e.groups.retain(|g| !walked(&g.holder));
        e.typed.retain(|t| !walked(&t.obj));
        e.reads.retain(|r| !given(&r.obj));
        e.dicted.retain(|d| !given(&d.obj));
        unsafe { unfound(e) }.then_some(UNLED)
    }

    /// What the entries hold of each of ``objects`` that is the object's own
    /// state and no item of it, by place: of its ``__dict__`` nothing (0),
    /// only which dict it has and names that are not in it (1), or something
    /// that is in it, its content or its length (2); and the names of its
    /// attributes that a descriptor of C gave. Asked before ``forget``: the
    /// tracer hands over whole only the objects of which a region's own
    /// check compares all that is named here
    /// (torch/_rust_inductor/forgotten.py). Nothing of the program runs: the
    /// dict an object has is read where it is.
    fn own(&self, py: Python<'_>, objects: Vec<Bound<'_, PyAny>>) -> Vec<(u8, Vec<Py<PyAny>>)> {
        let e = unsafe { &*self.entries.get() };
        let of = |o: &Bound<'_, PyAny>| {
            let (obj, dict) = (o.as_ptr(), unsafe { tr_instance_dict(o.as_ptr()) });
            let absent = |g: &Group| g.whole.is_none() && g.len.is_none() && g.items.iter().all(|i| i.want == Want::Absent);
            let mut read = e.groups.iter().filter(|g| g.holder.is(dict)).map(|g| if absent(g) { 1 } else { 2 }).max().unwrap_or(0);
            if e.dicted.iter().any(|d| d.obj.is(obj)) {
                read = read.max(1);
            }
            let names = e.reads.iter().filter(|r| r.obj.is(obj)).filter_map(|r| r.name.as_ref().map(|n| n.clone_ref(py)));
            (read, names.collect())
        };
        objects.iter().map(of).collect()
    }

    /// The entries as text, for debugging.
    fn describe(&self, py: Python<'_>) -> Vec<String> {
        let e = unsafe { &*self.entries.get() };
        let shown = |o: &Py<PyAny>| {
            let o = o.bind(py);
            let tp = o.get_type().name().map_or("?".into(), |n| n.to_string());
            if unsafe { exact_scalar(o.as_ptr()) } || o.is_none() || o.is_instance_of::<pyo3::types::PyBool>() { format!("{}", o.repr().map_or("?".into(), |r| r.to_string())) } else { format!("<{tp} at {:p}>", o.as_ptr()) }
        };
        let show = |p: &Pin| unsafe { Bound::from_borrowed_ptr_or_opt(py, p.as_ptr()) }.map_or("<an object that died>".into(), |o| shown(&o.unbind()));
        let mut out = vec![];
        out.extend(unsafe { &*self.consts.get() }.iter().map(|c| format!("{} stays a {}", shown(&c.obj), c.key)));
        out.extend(e.keyed.iter().map(|k| format!("{}, which was asked about, stays a {}{}", show(&k.obj), k.key, if k.constant.get() { " (compared as the constant it is)" } else { "" })));
        out.extend(e.typed.iter().map(|t| format!("type({}) is {}", show(&t.obj), show(&t.class))));
        for c in &e.classes {
            let class = show(&c.class);
            let has = if c.own != 0 { "itself has" } else { "has" };
            out.extend(c.names.iter().map(|(n, had)| format!("class {class} {has} {} for {}", had.as_ref().map_or("nothing".into(), &show), n.bind(py))));
        }
        for g in &e.groups {
            let h = show(&g.holder);
            if let Some(n) = g.len {
                out.push(format!("len({h}) == {n}"));
            }
            if let Some(w) = &g.whole {
                out.push(format!("{h} holds the same {} objects{}", w.items.len(), w.at));
            }
            out.extend(g.items.iter().map(|i| match i.want {
                Want::Absent => format!("{} not in {h}", shown(&i.key)),
                Want::Present => format!("{} in {h}", shown(&i.key)),
                _ => format!("{h}[{}] {} {}", shown(&i.key), if i.want == Want::Is { "is" } else { "==" }, i.value.as_ref().map_or("?".into(), &show)),
            }));
        }
        out.extend(e.functions.iter().map(|f| format!("{} keeps its code and its defaults", show(&f.func))));
        out.extend(e.dicted.iter().map(|d| format!("{}.__dict__ is {}", show(&d.obj), show(&d.dict))));
        out.extend(e.reads.iter().map(|r| match &r.name {
            None => format!("{} holds {}", show(&r.obj), r.value.as_ref().map_or("?".into(), &show)),
            Some(n) => match r.want {
                Want::Absent => format!("{} has no .{}{}", show(&r.obj), n.bind(py), r.at),
                Want::Present => format!("{} has .{}{}", show(&r.obj), n.bind(py), r.at),
                _ => format!("{}.{} {} {}{}", show(&r.obj), n.bind(py), if r.want == Want::Is { "is" } else { "==" }, r.value.as_ref().map_or("?".into(), &show), r.at),
            },
        }));
        out
    }
}

// obj's __dict__ (borrowed), which obj is GIVEN here if it can have one
// and has none yet (writes.rs, for a store into it); NULL if it can have
// none. The walk of the reads (led) asks tr_instance_dict_if_any instead,
// which gives an object nothing.
pub(super) unsafe fn instance_dict(obj: *mut PyObject) -> *mut PyObject {
    let d = ffi::PyObject_GenericGetDict(obj, std::ptr::null_mut());
    if d.is_null() {
        ffi::PyErr_Clear();
        return d;
    }
    // The object holds it.
    ffi::Py_DECREF(d);
    d
}

/// Whether the run of the trace on this thread made ``obj``, a list, dict,
/// set, iterator or an object of a class, in a way a region makes again
/// (see made.rs): a region builds it anew on every call.
#[pyfunction]
pub fn _region_made(obj: &Bound<'_, PyAny>) -> bool {
    super::made::anew(obj.as_ptr())
}

/// What the class ``cls`` has under each of ``names`` decided what the
/// tracer makes of the trace on this thread (whether calling the class
/// with an object's fields makes that object again): reads of the trace,
/// as those of its run. A region is for the class as it is.
#[pyfunction]
pub fn _region_class_has(cls: &Bound<'_, PyAny>, names: Vec<Bound<'_, PyAny>>) {
    if unsafe { ffi::PyType_Check(cls.as_ptr()) } != 0 {
        with(|t| names.iter().for_each(|n| unsafe { t.looked(cls.as_ptr() as *mut ffi::PyTypeObject, n.as_ptr()) }));
    }
}

/// Whether the trace running on this thread came by the container ``obj``
/// through what it read, as far as it has run, from something that was
/// there before it (see led; ``given``: the region's arguments): then
/// ``obj`` was there before the traced run.
#[pyfunction]
pub fn _region_known(obj: &Bound<'_, PyAny>, given: Vec<Bound<'_, PyAny>>) -> bool {
    let given: Vec<*mut PyObject> = given.iter().map(|g| g.as_ptr()).collect();
    TRACE.read(|t| t.as_ref().is_some_and(|t| unsafe { led(&t.entries, Start::Before(&given)).contains(&(obj.as_ptr() as usize)) })).unwrap_or_default()
}

/// The body of the trace on this thread is over and its run stands. First
/// the record of its writes lets go of what its stores replaced
/// (writes.rs), so that every finalizer those stores set off has run. Then,
/// with everything as the run left it (the trace's stand-ins for the floats
/// are where the body found them or wrote them): notes every read that is
/// not as the run left it. That is as it was read, or, where the run itself
/// wrote there since the read (wrote.rs has its recorded writes), what those
/// writes made of it: an item or a cell holds what the last of them to that
/// very item or cell put there; a container read whole holds what was read
/// with each of them made on it in order; a length is the one read and what
/// they added.
/// A write to another item of the same holder says nothing about this
/// one, and neither does a write whose value something else then replaced;
/// a write the log cannot place (wrote.rs) leaves the read unexplained.
/// `_region_reads` refuses the trace for each note, of this moment or of a
/// read the run made again (see Trace::item), whose holder outlives the
/// run. Call it before `_region_writes`, which turns the stand-ins the run
/// wrote into floats and judges the writes by reference counts: the log of
/// the writes counts what it compares, and is dropped here.
/// ``ours``: the tensors that are the trace's inputs or the results of the
/// operators it recorded, as far as they are alive; of the tensors the run
/// asked about, those are the guard's to compare or the graph's to make.
/// ``began``: the tensors the place was entered with, each with the key it
/// had before the body ran. The trace first saw such a tensor THEN, so that
/// is the key it was first asked with, whenever the body first asked it
/// (through a second name, after an operator had changed the key in place).
#[pyfunction]
#[pyo3(signature = (ours, began=vec![]))]
pub fn _region_settled(ours: Vec<Bound<'_, PyAny>>, began: Vec<(Bound<'_, PyAny>, Bound<'_, TensorKey>)>) {
    // WHAT THE COMPARISONS HERE REST ON. This is the one moment every kind
    // of read is compared with what is there, and it is not the last moment
    // code of the program's can run under the trace: behind it the trace
    // lets go of what it still counts (the log of the writes just below,
    // the records of the writes in _region_writes, the entries in
    // _region_reads, what the tracer's Python code holds at the trace's
    // gate), and an object that dies of it runs its finalizer THEN, behind
    // the comparison. They rest on foreign.rs: every such release is under
    // a `Releasing`, what the tracer's Python code holds of the program's
    // is kept until the gate, and a frame entered under any of them makes
    // the trace no region. So a region is made only if no frame of the
    // program's ran between this moment and the gate.
    // WHAT THEY DO NOT REST ON, because nothing gives it: code a death runs
    // that enters no frame (a C callable as the callback of a weak
    // reference, the deallocator of a C type). What such code changes
    // behind this moment is compared by nothing: the entry stays as it was
    // read, and a later call that finds it so enters the region.
    // THE TRACER'S MODES ARE ON HERE and its stand-ins are in place: nothing
    // of the program's may die. What this function lets go of (what the
    // stores replaced, the log of the writes, what it asked the slots for)
    // is parked and dies at the trace's gate (parked.rs); what a finalizer
    // changes there is found by the gate's own comparison (Variant::parted),
    // and a frame it runs makes the trace no region.
    let _releasing = super::foreign::Releasing::start();
    // The run stands: its records no longer count what its stores replaced,
    // nor what the run made (made.rs holds each until here).
    super::writes::let_go();
    super::made::settled();
    parked::settle();
    // A slot, or another attribute a descriptor of C gives, is asked for
    // where the trace is not borrowed (were the descriptor replaced by one
    // of Python, its frame runs here and is seen as any frame under a
    // release), and what it gave is let go of there too.
    let slots: Vec<(Py<PyAny>, Py<PyAny>)> = TRACE.read(|t| t.as_ref().map_or(vec![], |t| t.entries.reads.iter().filter_map(|r| r.name.as_ref().map(|n| unsafe { (own(r.obj.as_ptr()), own(n.as_ptr())) })).collect())).unwrap_or_default();
    let ask = |(obj, name): &(Py<PyAny>, Py<PyAny>)| unsafe {
        let now = generic_get(obj.as_ptr(), name.as_ptr());
        (!now.is_null()).then(|| Py::<PyAny>::from_owned_ptr(Python::assume_attached(), now))
    };
    let given: Vec<Option<Py<PyAny>>> = slots.iter().map(&ask).collect();
    let ptr = |o: &Option<Py<PyAny>>| o.as_ref().map_or(std::ptr::null_mut(), |o| o.as_ptr());
    // The slots that are not as the run left them: the place of each among
    // `slots`, and whether a store of the run was to it since the read.
    let mut unsettled: Vec<(usize, bool)> = vec![];
    let log = TRACE.write(|t| {
        let t = t.as_mut()?;
        for (o, key) in &began {
            if let Some(i) = t.asked_at.get(&(o.as_ptr() as usize))
                && unsafe { ffi::PyWeakref_GetObject(t.asked_of[*i].weak.as_ptr()) } == o.as_ptr()
            {
                t.asked_of[*i].key = Some(key.get().clone());
            }
        }
        unsafe {
            for a in t.asked_of.iter_mut() {
                let o = ffi::PyWeakref_GetObject(a.weak.as_ptr());
                // (One that only parked records hold died with the run:
                // parked::dead says so where the weak reference, which
                // answers for the object as it is until the gate, does
                // not. Pin::live is the same answer as the weak reference:
                // see region_reads for where the two meet.)
                a.changed = o != ffi::Py_None() && !parked::dead(o) && a.key.as_ref().is_some_and(|k| !k.holds(o));
            }
        }
        for o in &ours {
            if let Some(i) = t.asked_at.get(&(o.as_ptr() as usize))
                && unsafe { ffi::PyWeakref_GetObject(t.asked_of[*i].weak.as_ptr()) } == o.as_ptr()
            {
                t.asked_of[*i].ours = true;
            }
        }
        // (Taken: the writes are compared this once, and what the log
        // counts is not to pass for alive when the entries are swept. The
        // caller drops it where the trace is not borrowed.)
        let log = std::mem::take(&mut t.wrote);
        let e = &t.entries;
        let mut stale = vec![];
        let mut restored = vec![];
        unsafe {
            for r in e.reads.iter().filter(|r| r.name.is_none()) {
                let (cell, was) = (r.obj.as_ptr(), r.value.as_ref().map_or(std::ptr::null_mut(), |v| v.as_ptr()));
                let now = PyCell_Get_borrowed(cell);
                if !r.settled(&log, now) {
                    stale.push((Stale::Cell, cell as usize, format!("a cell that held {} and holds {} when the traced run ends", shown(was), shown(now))));
                } else if !r.holds() {
                    // What the cell held before the run's own store is no
                    // check (see _region_reads).
                    restored.push(cell as usize);
                }
            }
            for f in e.functions.iter().filter(|f| !f.holds()) {
                stale.push((Stale::Function, f.func.as_ptr() as usize, format!("the code and the defaults of {}, which are others when the traced run ends", text((*(f.func.as_ptr() as *mut ffi::PyFunctionObject)).func_qualname))));
            }
            for d in e.dicted.iter().filter(|d| tr_instance_dict(d.obj.as_ptr()) != d.dict.as_ptr()) {
                stale.push((Stale::Dict, d.obj.as_ptr() as usize, format!("the __dict__ of a {}, which is another dict when the traced run ends", type_name(d.obj.as_ptr()))));
            }
            for g in &e.groups {
                let (h, kind) = (g.holder.as_ptr(), g.kind);
                let of = type_name(h);
                let item = g.items.iter().find(|i| !i.settled(&log, h, kind)).map(|i| i.differs(&log, h, kind));
                let whole = g.whole.as_ref().filter(|w| !w.settled(&log, h, kind)).map(|w| format!("a {of} whole{}, which holds something else", w.at));
                let len = g.len.filter(|n| size(h, kind) != *n + log.grew(h, g.len_after)).map(|n| format!("the length of a {of}, which was {n} and is {}", size(h, kind)));
                if let Some(what) = item.or(whole).or(len) {
                    stale.push((Stale::Group, h as usize, format!("{what} when the traced run ends")));
                }
            }
            // What a class has under a name it was asked for: what it had
            // then (see class_differs for what the trace itself has there).
            for c in &e.classes {
                if let Some((n, now)) = t.class_differs(c, false) {
                    stale.push((Stale::Class, c.class.as_ptr() as usize, c.differs(n, now, "when the traced run ends")));
                }
            }
            // A slot: as it was read, or what the run's own last store into
            // it put there (Read::settled). The reads are those `slots` was
            // made of, in order: nothing ran in between that records one.
            let named: Vec<&Read> = e.reads.iter().filter(|r| r.name.is_some()).collect();
            if named.len() != slots.len() || named.iter().zip(&slots).any(|(r, (obj, _))| r.obj.as_ptr() != obj.as_ptr()) {
                t.refused.get_or_insert_with(|| "its reads of slots changed while they were compared".into());
            }
            for (i, (r, now)) in named.iter().zip(&given).enumerate() {
                if !r.settled(&log, ptr(now)) {
                    let unwritten = matches!(log.slot(r.obj.as_ptr(), r.after, slots[i].1.as_ptr()), Since::Nothing);
                    unsettled.push((i, unwritten));
                }
            }
            // What is compared for any holder, whether or not it outlives
            // the run: which class an object is of, the order a class
            // resolves its bases in, abc's registrations.
            if t.refused.is_none() {
                if let Some(c) = e.typed.iter().find(|c| ffi::Py_TYPE(c.obj.as_ptr()) as *mut PyObject != c.class.as_ptr()) {
                    t.refused = Some(format!("the class of a {} changed while it was traced", type_name(c.obj.as_ptr())));
                } else if let Some(m) = e.mros.iter().find(|m| !m.holds()) {
                    t.refused = Some(format!("the bases of {} changed while it was traced", std::ffi::CStr::from_ptr((*(m.class.as_ptr() as *mut ffi::PyTypeObject)).tp_name).to_string_lossy()));
                } else if e.abc.is_some_and(|was| asked::token() != was) {
                    t.refused = Some("a class was registered with an ABC while it was traced".into());
                }
            }
        }
        t.restored.extend(restored);
        t.stale.extend(stale);
        // What the run's own writes left where it had read, for the trace's
        // gate, which asks every comparison made here again (Reads::parted).
        unsafe { t.entries.leave(&log) };
        Some(log)
    }).unwrap_or_default();
    if let Some(log) = log {
        parked::park(log);
    }
    // A slot that is not as the run left it is asked once more: one that is
    // another object on every read is one no check can compare, and is
    // named as that.
    let again: Vec<Option<Py<PyAny>>> = unsettled.iter().map(|(i, _)| ask(&slots[*i])).collect();
    TRACE.write(|t| {
        let Some(t) = t else { return };
        for ((i, unwritten), again) in unsettled.iter().zip(&again) {
            let (obj, name) = (slots[*i].0.as_ptr(), slots[*i].1.as_ptr());
            let now = ptr(&given[*i]);
            unsafe {
                let Some(r) = t.entries.reads.iter().filter(|r| r.name.is_some()).nth(*i) else { continue };
                if *unwritten && !left(ptr(again), now) {
                    t.stale.push((Stale::Fresh, obj as usize, format!("it reads .{} of a {}, which is another object on every read{}", text(name), type_name(obj), r.at)));
                } else {
                    let was = r.value.as_ref().map_or(std::ptr::null_mut(), |v| v.as_ptr());
                    t.stale.push((Stale::Slot, obj as usize, format!(".{} of a {}, which was {} and is {} when the traced run ends", text(name), type_name(obj), shown(was), shown(now))));
                }
            }
        }
    });
    parked::park((slots, (given, again)));
}

/// What the trace on this thread has itself bound on classes of the
/// program's for as long as its body runs (``nn.Module.__call__`` and
/// ``__getattr__`` by fx, ``autograd.Function.apply`` and the ``__init__`` of
/// a Function's context by the tracer), by identity: where the run read one
/// of these under a class's name, what the class has there once the trace
/// has taken them off again is what a region checks (see _region_reads).
#[pyfunction]
pub fn _region_bound(objs: Vec<Bound<'_, PyAny>>) {
    TRACE.write(|t| {
        if let Some(t) = t {
            t.bound = objs.into_iter().map(Bound::unbind).collect();
        }
    });
}

// Why a trace that asked about such a tensor is no region (see _region_reads).
const UNLED: &str = "it asks about a tensor that is none of its inputs, that no operator of its run made and that none of its reads leads to";

static MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many times a region wasn't entered because what its trace read had
/// changed, over all regions.
#[pyfunction]
pub fn _region_read_misses() -> u64 {
    MISSES.load(std::sync::atomic::Ordering::Relaxed)
}

/// The reads of the trace running on this thread, once its body is over:
/// ``(Reads, None)``, or ``(None, why)`` when the trace depends on something
/// no check covers. ``(None, None)`` if no trace is running. ``given``: the
/// containers among the region's arguments that it checks whole, by
/// structure, before it is entered.
#[pyfunction]
#[pyo3(signature = (given=vec![]))]
pub fn _region_reads(py: Python<'_>, given: Vec<Bound<'_, PyAny>>) -> PyResult<(Option<Py<Reads>>, Option<String>)> {
    // The call-list recorder's reads are not a trace's to take (see Owner).
    if OWNER.get() == Owner::Recorder {
        return Ok((None, None));
    }
    region_reads(py, given)
}

// What _region_reads answers for the Trace of this thread, whoever owns it
// (the call-list recorder's is settled by the same code: settle_for_recorder).
fn region_reads(py: Python<'_>, given: Vec<Bound<'_, PyAny>>) -> PyResult<(Option<Py<Reads>>, Option<String>)> {
    // The entries that go here (swept, dropped, held weakly from now on)
    // and the rest of the trace's records let go of what they counted: a
    // frame that runs for it is seen (foreign.rs).
    let _releasing = super::foreign::Releasing::start();
    let Some(mut t) = TRACE.out() else { return Ok((None, None)) };
    // This runs inside the tracer (its modes are off, what it set aside of
    // the program's is not back yet): every entry that goes here, however
    // this function is left, is parked and goes at the trace's gate.
    let mut e = parked::Parks(std::mem::take(&mut t.entries));
    if let Some(why) = t.refused {
        return Ok((None, Some(why)));
    }
    if let Some((d, at)) = given.iter().find_map(|x| t.filled.get(&(x.as_ptr() as usize)).map(|at| (x, at))) {
        return Ok((None, Some(format!("it asks a {} it is handed for a key it does not have, which stores the key{at}", unsafe { type_name(d.as_ptr()) }))));
    }
    unsafe {
        // The trace has taken off what it bound on classes (_region_bound):
        // where the run read one of those, what the class has now is what
        // the body's own code sees without a trace, and what a region
        // checks. Any other name is to give what it gave when it was read
        // (see _region_settled for what that rests on). The tags are those
        // of the trace's reads: a region compares the names the first time.
        for c in &mut e.classes {
            let differing: Vec<(usize, *mut PyObject)> = c.differing().collect();
            for (n, now) in differing {
                if c.names[n].1.as_ref().is_some_and(|had| t.bound.iter().any(|b| had.is(b.as_ptr()))) {
                    c.names[n].1 = (!now.is_null()).then(|| counted(now));
                } else {
                    t.stale.push((Stale::Class, c.class.as_ptr() as usize, c.differs(n, now, "when the trace is over")));
                }
            }
            c.tag.set(0);
        }
        // What the run read from a container it made is no entry: every
        // run of the region makes its own, and the trace's is the traced
        // call's result, which its caller may change or keep.
        let made = Entries { groups: parked::part(&mut e.groups, |g| super::made::is(g.holder.as_ptr())), ..Entries::default() };
        parked::park(made);
        // The traced run's own temporaries first: what was read from them
        // is no entry (so a getset that gives another object on every read
        // of one of them is nothing to refuse).
        sweep(&mut e);
        // A container the run read whole after changing it: what it holds
        // on a later call is not what the trace saw, unless the run made it
        // (swept above) or the region checks all of it as it is given (then
        // what was read is that and the run's own writes).
        if let Some(g) = e.groups.iter().find(|g| g.late && !given.iter().any(|x| x.as_ptr() == g.holder.as_ptr())) {
            let why = if ordered_ok(g.holder.as_ptr(), g.kind) { "whole after changing it" } else { "whole, and its keys are not all strs or ints" };
            return Ok((None, Some(format!("it reads a {} {why}{}", type_name(g.holder.as_ptr()), g.late_at))));
        }
        // What was no longer as it was read when the body was over (see
        // _region_settled), in something that outlives the run: a region
        // without that check would run on a state its trace did not see.
        let stale = |what: &str| -> PyResult<(Option<Py<Reads>>, Option<String>)> { Ok((None, Some(format!("it read {what}, and no write the run recorded explains it")))) };
        let at = |o: &Pin| o.as_ptr() as usize;
        if let Some((kind, a, what)) = t.stale.iter().find(|(kind, a, _)| match kind {
            Stale::Cell => e.reads.iter().any(|r| r.name.is_none() && at(&r.obj) == *a),
            Stale::Function => e.functions.iter().any(|f| at(&f.func) == *a),
            Stale::Dict => e.dicted.iter().any(|d| at(&d.obj) == *a),
            Stale::Group => e.groups.iter().any(|g| at(&g.holder) == *a),
            Stale::Class => e.classes.iter().any(|c| at(&c.class) == *a),
            Stale::Slot | Stale::Fresh => e.reads.iter().any(|r| r.name.is_some() && at(&r.obj) == *a),
        }) {
            // (An attribute that is another object on every read is named
            // as that, whichever read found it first.)
            let fresh = |a: &usize| t.stale.iter().find(|(k, b, _)| matches!(k, Stale::Fresh) && b == a).map(|(_, _, what)| what.clone());
            return match (kind, a) {
                (Stale::Fresh, _) => Ok((None, Some(what.clone()))),
                (Stale::Slot, a) if fresh(a).is_some() => Ok((None, fresh(a))),
                _ => stale(what),
            };
        }
        // What a cell held before the run's own store that it still held
        // when the body was over (see _region_settled) is no check.
        // Everything else stays as it was read, whatever is there now: what
        // the run read of a container (or an object's __dict__) it then wrote
        // to is how a later call must find it for the region's writes to be
        // the run's, and what changed since the body ended is a later call's
        // to find changed (the floats the trace puts back into the
        // arguments' containers are the region's own to check: see forget).
        let restored = Entries { reads: parked::part(&mut e.reads, |r| r.name.is_none() && t.restored.contains(&(r.obj.as_ptr() as usize))), ..Entries::default() };
        parked::park(restored);
        sweep(&mut e);
        // The tensors asked about that a read found: each with the key it
        // had when it was first asked. One that no read leads to is the
        // guard's or the graph's if it is the trace's own; any other came
        // from somewhere no entry stands for, and nothing would say on a
        // later call that it is the one, or as it was.
        let found = led(&e, Start::Entries);
        parked::settle();
        for a in t.asked_of {
            // None: it died with the run. So did one that only parked
            // records hold: it dies at the trace's gate. TWO ANSWERS to "is
            // it dead" live side by side until then: parked::dead (it would
            // have died of what the trace let go of) and the weak
            // reference, which is also what Pin::live reads (pin.rs): it
            // says alive until the gate has drained. Behind `weaken` below
            // the walks over the entries (led, Reads.knows) ask Pin::live,
            // so they can pass through an object that dies at the gate;
            // sweep has dropped every entry read FROM such an object
            // before, and Variant::parted compares behind the drain.
            let o = ffi::PyWeakref_GetObject(a.weak.as_ptr());
            if o == ffi::Py_None() || parked::dead(o) || (a.ours && !found.contains(&(o as usize))) {
                continue;
            }
            if !found.contains(&(o as usize)) {
                return Ok((None, Some(UNLED.into())));
            }
            let Some(key) = a.key else {
                return Ok((None, Some(format!("it asks about a {} it read from state that has no key (no plain dense tensor of exactly torch.Tensor or nn.Parameter), which it cannot check", type_name(o)))));
            };
            if a.changed {
                return stale(&format!("the class, dtype, device, shape or requires_grad of a {}, or the names of its own attributes, which is another when the traced run ends", type_name(o)));
            }
            e.keyed.push(Keyed { obj: counted(o), key, ours: a.ours, constant: Cell::new(false) });
        }
        // An object the entries alone held would die where they let go of
        // it: every reference they count is parked first.
        let mut counted_now: Vec<Py<PyAny>> = vec![];
        held(&e, 0, &mut |o: &Py<PyAny>| counted_now.push(o.clone_ref(py)));
        weaken(&mut e);
        parked::park(counted_now);
    }
    let reads = Reads {
        entries: GilCell::new(e.keep()),
        consts: GilCell::new(vec![]),
        keys: GilCell::new(Keys::default()),
        homes: GilCell::new(vec![]),
        rows: GilCell::new(None),
        quiet: Cell::new(0),
        rebind: GilCell::new(None),
        moved: Cell::new(false),
        overlap: GilCell::new(None),
        lost: Cell::new(false),
        dead: Cell::new(false),
        outgrown: Cell::new(false),
        misses: Cell::new(0),
        last: Cell::new(""),
        hot: Cell::new(0),
        failed: Cell::new(0),
        ahead: Cell::new(false),
    };
    Ok((Some(Py::new(py, reads)?), None))
}

// Whether the builtin `callee` reads the containers it is handed (a call
// that enters a Python frame for the callee itself hands them on unread).
// And a class whose objects C code makes or sets up from the operands: one
// whose __new__ or __init__ is a function of C other than object's
// (itertools.chain, a deque, a subclass of list without an __init__ of its
// own). A class whose two are object's or functions of Python hands its
// operands to a frame, or to nothing.
pub unsafe fn reads_args(callee: *mut PyObject) -> bool {
    tr_calls_builtin(callee) != 0 || (ffi::PyType_Check(callee) != 0 && made_in_c(callee as *mut ffi::PyTypeObject))
}

unsafe fn made_in_c(tp: *mut ffi::PyTypeObject) -> bool {
    let object = &raw mut ffi::PyBaseObject_Type;
    let [new, init] = builtins().frames;
    let is = |f: Option<usize>, own: Option<usize>, frame: usize| f == own || (frame != 0 && f == Some(frame));
    !(is((*tp).tp_new.map(|f| f as usize), (*object).tp_new.map(|f| f as usize), new) && is((*tp).tp_init.map(|f| f as usize), (*object).tp_init.map(|f| f as usize), init))
}

// ---- Whose the reads of this thread are -------------------------------------
//
// The one Trace of a thread has one owner, stated here and never worked out
// from what is running: nobody, a trace of today's engine (begin .. end), or
// the call-list recorder (begin_for_recorder .. end_for_recorder; see
// calls/record.rs). The recorder begins only what nobody owns, and a trace
// that begins takes the thread whoever had it: the recorder then finds that
// it is no longer the owner (leads_to, standing) and stops; what it had
// recorded is gone, and a trace never takes a Trace the recorder made
// (_region_reads). ON stays off for the recorder: its activations are told to
// record (Act::reading), and nothing that asks on() (the writes of a trace,
// the refusals of the frame hook) runs for it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Owner {
    Nobody,
    Trace,
    Recorder,
}

thread_local! {
    static OWNER: Cell<Owner> = const { Cell::new(Owner::Nobody) };
}

// False, and nothing begun: somebody owns the reads of this thread.
pub fn begin_for_recorder() -> bool {
    if OWNER.get() != Owner::Nobody {
        return false;
    }
    begin();
    OWNER.set(Owner::Recorder);
    true
}

// The recorder lets go of its reads; of reads that are not its own it lets
// nothing go. What they held is released here, with the thread nobody's and
// its slot free: the Trace is taken out of the slot first and dropped
// behind end(), because a finalizer that runs for what the reads held last
// may begin a recording or a trace, which puts its own Trace into the slot.
pub fn end_for_recorder() {
    if OWNER.get() == Owner::Recorder {
        OWNER.set(Owner::Nobody);
        let held = TRACE.out();
        end();
        drop(held);
    }
}

// How many reads the recorder's Trace holds, or why nothing more is recorded
// into it: a trace took the thread, or a read was met that no check covers.
pub fn standing() -> Result<usize, String> {
    if OWNER.get() != Owner::Recorder {
        return Err("a trace began under the recording".into());
    }
    TRACE.read(|t| match t.as_ref().map(|t| (&t.refused, t.count)) {
        Some((None, count)) => Ok(count),
        Some((Some(why), _)) => Err(format!("a read of the run that no check covers: {why}")),
        None => Err("the reads of the run are gone".into()),
    }).unwrap_or_else(|| Err(super::cells::WHY.into()))
}

// Whether the reads the recorder's Trace holds lead to `o` from what was there
// before its run (see led): the namespaces, the cells, and `given`, which the
// caller holds alive. False for reads that do not stand.
pub unsafe fn leads_to(o: *mut PyObject, given: &[*mut PyObject]) -> bool {
    standing().is_ok() && TRACE.read(|t| t.as_ref().is_some_and(|t| led(&t.entries, Start::Before(given)).contains(&(o as usize)))).unwrap_or_default()
}

// ---- What a read of the recorder's run FOUND --------------------------------
//
// The doors by which the call-list recorder takes the result of an
// instruction for a value its recorded reads stand for (calls/known.rs has
// the list of kinds). Each answers for one read, by where it was read from,
// and answers only if the recorder's Trace HOLDS that read as an entry that
// expects exactly `value` there: Some(true) where the entry expects the same
// OBJECT, Some(false) where it expects (an exact int, float or str) the same
// VALUE: which object a later arrival finds there, such an entry does not
// say. None: no such entry. That the count of reads grew says nothing: only
// the first read of an item is recorded, and a later one may have found
// something else.

impl Trace {
    // Whether item `key` of `holder` is an entry that expects `value`, and
    // whether by identity.
    unsafe fn found(&self, holder: *mut PyObject, key: *mut PyObject, value: *mut PyObject) -> Option<bool> {
        let wanted = |i: &&Item| i.key.as_ptr() == key && matches!(i.want, Want::Is | Want::Equal);
        let item = self.entries.groups[*self.group_of.get(&(holder as usize))?].items.iter().find(wanted)?;
        same(value, item.want, item.value.as_ref()).then_some(item.want == Want::Is)
    }
}

// The item `key` of the dict `holder` was read and gave `value`.
pub unsafe fn item_found(holder: *mut PyObject, key: *mut PyObject, value: *mut PyObject) -> Option<bool> {
    if standing().is_err() || value.is_null() {
        return None;
    }
    TRACE.read(|t| t.as_ref().and_then(|t| t.found(holder, key, value))).unwrap_or_default()
}

// A load of the global `name` in a frame of these namespaces gave `value`:
// the item of the globals, or the item of the builtins with the entry that
// the globals have no such name.
pub unsafe fn global_found(globals: *mut PyObject, builtins: *mut PyObject, name: *mut PyObject, value: *mut PyObject) -> Option<bool> {
    if ffi::PyDict_Check(globals) == 0 || ffi::PyDict_Check(builtins) == 0 || value.is_null() || standing().is_err() {
        return None;
    }
    TRACE.read(|t| {
        t.as_ref().and_then(|t| {
            if !dict_get(globals, name).is_null() {
                return t.found(globals, name, value);
            }
            let absent = |i: &Item| i.key.as_ptr() == name && i.want == Want::Absent;
            t.group_of.get(&(globals as usize)).filter(|g| t.entries.groups[**g].items.iter().any(absent)).and_then(|_| t.found(builtins, name, value))
        })
    }).unwrap_or_default()
}

// Some item that was read is an entry that expects the object `value` by
// identity: for a row that records its own reads and says its result is
// one of the objects it read (the imports).
pub unsafe fn pinned(value: *mut PyObject) -> bool {
    let is = |i: &Item| i.want == Want::Is && i.value.as_ref().is_some_and(|v| v.is(value));
    standing().is_ok() && !value.is_null() && TRACE.read(|t| t.as_ref().is_some_and(|t| t.entries.groups.iter().any(|g| g.items.iter().any(is)))).unwrap_or_default()
}

// How a load hands over what it found on a class (attr_found).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Handed {
    // The result of the load is the object it found.
    AsItIs,
    // A method load handed back what it found and the receiver apart: the
    // call behind it puts them together.
    Apart,
    // The load made an exact bound method of what it found and the receiver.
    Bound,
}

// Whether no class that `tp` resolves a name through can change: itself and
// its bases. (Python code makes no such class and assigns to none; C code
// may make one over a base that can change.)
unsafe fn never_changes(tp: *mut ffi::PyTypeObject) -> bool {
    let mro = (*tp).tp_mro;
    !mro.is_null() && ffi::PyTuple_Check(mro) != 0 && (0..ffi::PyTuple_GET_SIZE(mro)).map(|i| ffi::PyTuple_GET_ITEM(mro, i)).all(|c| ffi::PyType_Check(c) != 0 && tr_type_immutable(c as *mut ffi::PyTypeObject) != 0)
}

// The classes whose `__get__` answers the object itself where a class is
// asked for it (no instance): a Python function, a property, and what C
// code describes a member, a getset, a method and a slot by. The closed
// list; none of them can change.
unsafe fn itself_to_a_class(tp: *mut ffi::PyTypeObject) -> bool {
    [&raw mut ffi::PyFunction_Type, &raw mut ffi::PyProperty_Type, &raw mut ffi::PyMemberDescr_Type, &raw mut ffi::PyGetSetDescr_Type, &raw mut ffi::PyMethodDescr_Type, &raw mut ffi::PyWrapperDescr_Type].contains(&tp)
}

impl Trace {
    // Whether the entries expect the class `tp` to have `value` (NULL:
    // nothing) under `name`: by identity always (Class::differing), through
    // the class's bases as its lookup goes. A class that cannot change, with
    // bases that cannot (never_changes), has no entry (looked): what it has under
    // the name now is what it always has.
    unsafe fn class_holds(&self, tp: *mut ffi::PyTypeObject, name: *mut PyObject, value: *mut PyObject) -> bool {
        if tr_type_immutable(tp) != 0 {
            return never_changes(tp) && tr_names_asks_class(tp) != 0 && tr_type_lookup(tp, name) == value;
        }
        let Some(class) = self.class_of.get(&(tp as usize, false)).map(|i| &self.entries.classes[*i]) else { return false };
        class.names.iter().find(|(n, _)| n.as_ptr() == name).is_some_and(|(_, had)| pin::was(had, value))
    }

    // class_holds, for a name of the interpreter's own.
    unsafe fn class_holds_special(&self, tp: *mut ffi::PyTypeObject, name: &std::ffi::CStr, value: *mut PyObject) -> bool {
        let name = ffi::PyUnicode_InternFromString(name.as_ptr());
        if name.is_null() {
            ffi::PyErr_Clear();
            return false;
        }
        let has = self.class_holds(tp, name, value);
        ffi::Py_DECREF(name);
        has
    }

    // Whether `d`, the object a class has under a name (NULL: nothing), is
    // to every later arrival what it is to a load now: with `get`, an object
    // with no `__get__` (a load hands it over as it is); without, no data
    // descriptor (it does not hide an item of the receiver's dict). Of a
    // class that cannot change: by the class's slots. Of one that can: only
    // if the entries hold which class `d` is of and that this class has
    // nothing under the names that would make `d` one. The hook behind a
    // load records those (Trace::descriptor), and so does the `before` of
    // the load's row (reads::class_of): neither is taken at its word.
    unsafe fn no_descriptor(&self, d: *mut PyObject, get: bool) -> bool {
        if d.is_null() {
            return true;
        }
        let tp = ffi::Py_TYPE(d);
        if tr_type_immutable(tp) != 0 {
            return never_changes(tp) && if get { (*tp).tp_descr_get.is_none() } else { (*tp).tp_descr_set.is_none() };
        }
        let names: &[&std::ffi::CStr] = if get { &[c"__get__"] } else { &[c"__set__", c"__delete__"] };
        self.is_typed(d) && names.iter().all(|name| self.class_holds_special(tp, name, std::ptr::null_mut()))
    }

    // Whether the entries hold which class `obj` is of: the class it is of
    // now (of_class).
    unsafe fn is_typed(&self, obj: *mut PyObject) -> bool {
        self.entries.typed.iter().any(|t| t.obj.is(obj) && t.class.is(ffi::Py_TYPE(obj) as *mut PyObject))
    }

    // Whether the load handed `value`, which the class of its receiver has
    // under the name, over in the way `handed`, and every later load that
    // finds `value` there does: as it is, an object with no `__get__`
    // (no_descriptor); apart, an object of a class that cannot change and
    // that a method load does not bind (the flag the interpreter asks: a
    // Python function, a method of C); bound, an exact Python function,
    // which a load from an instance always binds to the instance.
    unsafe fn hands_over(&self, value: *mut PyObject, handed: Handed) -> Result<(), &'static str> {
        let tp = ffi::Py_TYPE(value);
        let ok = match handed {
            Handed::AsItIs => self.no_descriptor(value, true),
            Handed::Apart => tr_type_immutable(tp) != 0 && never_changes(tp) && ffi::PyType_GetFlags(tp) & ffi::Py_TPFLAGS_METHOD_DESCRIPTOR != 0,
            Handed::Bound => tp == &raw mut ffi::PyFunction_Type,
        };
        if ok { Ok(()) } else { Err("what the class has under the name is not surely handed over the same way by a later load") }
    }

    // attr_found for a name the class `tp` of the receiver answers alone.
    unsafe fn on_class(&self, tp: *mut ffi::PyTypeObject, name: *mut PyObject, value: *mut PyObject, handed: Handed) -> Result<bool, &'static str> {
        if !self.class_holds(tp, name, value) {
            return Err("no entry expects the class of the receiver to have, under the name, what the load found");
        }
        self.hands_over(value, handed).map(|()| true)
    }

    // attr_found for a name the receiver's own dict (a module's) has.
    unsafe fn in_dict(&self, tp: *mut ffi::PyTypeObject, dict: *mut PyObject, name: *mut PyObject, value: *mut PyObject, handed: Handed) -> Result<bool, &'static str> {
        if handed != Handed::AsItIs {
            return Err("an item of a dict is handed over as it is");
        }
        if tr_names_asks_class(tp) == 0 || !self.no_descriptor(tr_type_lookup(tp, name), false) {
            return Err("what the class of the receiver has under the name is not surely no data descriptor on a later arrival");
        }
        self.found(dict, name, value).ok_or("no entry expects the receiver's dict to have, under the name, what the load found")
    }
}

// A load of the attribute `name` from `obj` found `value` where the
// interpreter's own lookup finds a name, and handed it over in the way
// `handed`. Ok: the recorder's Trace holds EVERYTHING that answer depends
// on besides which object `obj` is (the caller's to know), as entries a
// later arrival is held to; true where they expect the same object, false
// where the same value (an item that is an exact int, float or str). Err:
// what is not held. Arm by arm, what the answer depends on and which entry
// holds it. "The hook" is Trace::attr, which ran behind this very load and
// asks where the name is found by the question asked here (tr_attr_home; a
// tensor as there: one with no dict is not asked for one). What only the
// `before` of the load's row records is ASKED FOR here (is_typed,
// no_descriptor): a row is not taken at its word.
//   A TENSOR, the name not among its own attributes (as 1). Which class it
//     is of and the names of its own attributes: its key, which the caller
//     knows it by, so no tensor that has the name of its own arrives (the
//     hook refuses one that has: nothing stands). What the class has under
//     the name: the hook's entry, asked here. What answers in the lookup's
//     place: the hook's entry of the class under `__getattribute__`, which
//     must expect object's own (asked here: the hook records whatever is
//     there). `__getattr__` answers only for a name that is nowhere.
//   0, 1: AN OBJECT WHOSE CLASS ALONE ANSWERS. Which class the object is
//     of, what that class has under `__getattribute__` and `__getattr__`,
//     which dict the object has and that the dict does not have the name:
//     the hook's entries (typed, resolves, dicted, the absent item), for a
//     class that can change; one that cannot (0: and its objects have no
//     dict) needs none: its objects cannot be given another class. What the
//     class has under the name: the hook's entry, asked here, which goes
//     through the bases as the lookup does. How that object is handed over:
//     hands_over. The metaclass of the class is not asked by a load from an
//     instance (object's lookup reads the dicts of the class and its bases).
//   2: THE OBJECT'S OWN DICT HAS THE NAME. The item: the entry asked here.
//     Which class, which dict, `__getattribute__`, `__getattr__` and what
//     the class has under the name (identity): the hook's entries. That
//     this last is no data descriptor, which would answer in the item's
//     place: no_descriptor.
//   4: A MODULE'S DICT HAS THE NAME. The item: the entry asked here. A
//     module has one dict for good. Only an exact module: the class of
//     modules cannot change and answers as the lookup of an object does,
//     then by the dict; that it has no data descriptor under the name is
//     asked here. A module CAN be given another class (`m.__class__ =
//     Sub`), and the hook records nothing of that for an exact module: the
//     entry that the module is of the class of modules (the row's:
//     reads::class_is) is asked for here.
//   5: A CLASS IS THE RECEIVER. What the class and its bases have under the
//     name: the hook's entry, asked here. The rest is the METACLASS's: its
//     `__getattribute__` (which may answer anything), its `__getattr__`, a
//     data descriptor it has under the name, and which metaclass the class
//     is of. The hook records them for a metaclass that can change, and
//     this arm does not ask for those entries: only a metaclass that
//     cannot change, with bases that cannot, that resolves a name by the
//     function `type` does (tp_getattro) and has no data descriptor under
//     the name is taken: all four are then what they always are (a class
//     of such a metaclass cannot be given another: only a class that can
//     change can be assigned). How the object is handed over: a class
//     hands over as it is an object with no `__get__` (no_descriptor) and
//     the closed list of C classes whose `__get__` answers the object
//     itself to a class (itself_to_a_class).
//   3, -1 AND ANY OTHER: a slot, a property, a field of C, a class that
//     resolves names its own way: Err. No entry asked here holds what such
//     a load gives.
pub unsafe fn attr_found(obj: *mut PyObject, name: *mut PyObject, value: *mut PyObject, handed: Handed) -> Result<bool, &'static str> {
    if obj.is_null() || value.is_null() {
        return Err("the load gave nothing");
    }
    if standing().is_err() {
        return Err("the reads of the run do not stand");
    }
    let tp = ffi::Py_TYPE(obj);
    let is_tensor = tensor(obj);
    // No code of the program runs here (the recorder asks behind an
    // instruction, where a frame of the program's would be one that no
    // instruction called): the question looks the name up in the dict of
    // an object, and the dict's own lookup compares a key of a class of
    // the program's by that class's `__eq__`. Only a dict whose every key
    // is a str itself is asked (names.rs); a class is not looked up in by
    // the question at all.
    let has = if ffi::PyType_Check(obj) != 0 || ffi::PyModule_Check(obj) != 0 { std::ptr::null_mut() } else { tr_instance_dict(obj) };
    if !has.is_null() && tr_names_asks(has) == 0 {
        return Err("the receiver's dict has a key that is no str: looking the name up in it may run code of the program");
    }
    let mut dict = std::ptr::null_mut();
    let home = if is_tensor && has.is_null() { 1 } else { tr_attr_home(obj, name, &mut dict, is_tensor as std::ffi::c_int) };
    let found = TRACE.read(|t| {
        let t = t.as_ref().ok_or("the reads of the run are gone")?;
        match home {
            1 if is_tensor => {
                let own = asked::object_getattribute();
                if own.is_null() || !t.class_holds_special(tp, c"__getattribute__", own) {
                    return Err("no entry expects the class of the tensor to resolve a name as object does");
                }
                t.on_class(tp, name, value, handed)
            }
            0 | 1 => t.on_class(tp, name, value, handed),
            2 => t.in_dict(tp, dict, name, value, handed),
            4 if tp != &raw mut ffi::PyModule_Type => Err("the receiver is a module of a class of the program's"),
            4 if !t.is_typed(obj) => Err("no entry expects the module to be of the class of modules"),
            4 => t.in_dict(tp, dict, name, value, handed),
            5 => {
                let meta = tp;
                if tr_type_immutable(meta) == 0 || !never_changes(meta) || (*meta).tp_getattro.map(|f| f as usize) != (*(&raw mut ffi::PyType_Type)).tp_getattro.map(|f| f as usize) {
                    return Err("the receiver is a class whose metaclass can change, or resolves a name its own way: nothing recorded holds what the metaclass answers");
                }
                let by_meta = tr_type_lookup(meta, name);
                if tr_names_asks_class(meta) == 0 || (!by_meta.is_null() && (*ffi::Py_TYPE(by_meta)).tp_descr_set.is_some()) {
                    return Err("the metaclass of the receiver answers the name itself (a data descriptor)");
                }
                if !t.class_holds(obj as *mut ffi::PyTypeObject, name, value) {
                    return Err("no entry expects the class to have, under the name, what the load found");
                }
                if handed != Handed::AsItIs {
                    return Err("a class hands over what it has as it is, or what its `__get__` makes of it");
                }
                if itself_to_a_class(ffi::Py_TYPE(value)) || t.no_descriptor(value, true) { Ok(true) } else { Err("what the class has under the name is not surely handed over the same way by a later load") }
            }
            _ => Err("the name is found where no entry asked here holds it (a slot, a property, a field of C, a class that resolves names its own way)"),
        }
    }).unwrap_or(Err(super::cells::WHY));
    ffi::Py_XDECREF(dict);
    found
}

// The length of the dict, list or set `holder` was read (a truth test): how
// many items it holds now, if an entry stands for that: the length the run
// first read of it (or what it held when it was first read whole), with
// what the run's own recorded writes since added, is what it holds. None:
// no such entry (a container the run made, one measured only after the run
// changed it, one whose length is not what the entry and the writes make).
pub unsafe fn length_found(holder: *mut PyObject) -> Option<isize> {
    // (What was read of a container the run made is no entry when the run
    // is over: region_reads.)
    if standing().is_err() || holder.is_null() || super::made::is(holder) {
        return None;
    }
    TRACE.read(|t| {
        let t = t.as_ref()?;
        let g = &t.entries.groups[*t.group_of.get(&(holder as usize))?];
        let (was, at) = g.measured().filter(|_| !g.late)?;
        let now = was + t.wrote.grew(holder, at);
        (now == size(holder, g.kind)).then_some(now)
    }).unwrap_or_default()
}

// ---- The recorder's reads as the checks of its list ---------------------------
//
// The recorded run is over and stands. Its reads are settled by the code that
// settles a trace's (_region_settled: every read is as the run left it, or
// the run's own recorded writes explain it; then region_reads: what was read
// from the run's own temporaries is no entry, what no check covers is the
// reason), the thread's reads are nobody's again, and the answer is what a
// list recorded of the run is checked against on every later arrival
// (Reads::check), or why the run rests on something no check covers.
//   `ours`: the run's inputs and the results of its entries that live (the
//     list compares the keys of the first and asserts those of the second);
//   `cells`: the cells the body's frame made for this call. A read of one is
//     a read of something every call has its own of: no later arrival finds
//     that cell, so no check of it says anything. Err.
// A frame that ran while the reads were settled (a finalizer of what they
// let go) was called by no instruction of the run: Err (foreign.rs).
pub unsafe fn settle_for_recorder(ours: &[*mut PyObject], cells: &[*mut PyObject]) -> Result<Py<Reads>, String> {
    if OWNER.get() != Owner::Recorder {
        return Err("a trace began under the recording".into());
    }
    let py = Python::assume_attached();
    let own_cell = TRACE.read(|t| t.as_ref().is_some_and(|t| t.entries.reads.iter().any(|r| r.name.is_none() && cells.contains(&r.obj.as_ptr())))).unwrap_or_default();
    let settled = if own_cell {
        Err("it reads a cell that the body's frame made: every call has its own".to_string())
    } else {
        // (A recording says what its entries began with itself: calls/.)
        _region_settled(ours.iter().map(|o| Bound::from_borrowed_ptr(py, *o)).collect(), vec![]);
        match region_reads(py, Vec::new()) {
            Ok((Some(reads), _)) => Ok(reads),
            Ok((None, why)) => Err(why.unwrap_or_else(|| "the reads of the run are gone".into())),
            Err(error) => Err(format!("the reads of the run could not be kept: {error}")),
        }
    };
    end_for_recorder();
    match (settled, super::foreign::gate()) {
        (Ok(reads), None) => Ok(reads),
        (Ok(reads), Some(why)) => {
            let _releasing = super::foreign::Releasing::start();
            drop(reads);
            Err(format!("code that no instruction of the run called ran while its reads were settled: {why}"))
        }
        (Err(why), _) => Err(why),
    }
}

impl Reads {
    // check(), asked for a list of the call-list recorder: Err names the kind
    // of read that is not as it was. The miss is the list's and no region's:
    // the count of the regions' misses is left as it was.
    pub unsafe fn check_for_list(&self) -> Result<(), &'static str> {
        if self.check() {
            return Ok(());
        }
        MISSES.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        Err(self.last())
    }
}

impl Reads {
    // What the entries COUNT (see weaken: an object whose class takes no weak
    // reference and that no owner leads to stays counted for as long as the
    // entries live) and that `plain` does not take: the class of the first
    // such object. For a holder of these entries that must keep nothing of
    // the program's alive (the call-list recorder's lists).
    pub unsafe fn counts_other_than(&self, plain: &dyn Fn(*mut PyObject) -> bool) -> Option<String> {
        let mut found = None;
        held(&*self.entries.get(), 0, &mut |o: &Py<PyAny>| {
            if found.is_none() && !plain(o.as_ptr()) {
                found = Some(type_name(o.as_ptr()).to_string());
            }
        });
        found
    }
}
