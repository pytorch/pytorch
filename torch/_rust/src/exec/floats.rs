// The floats of a traced body under TORCH_RUST_TRACE=log, each with where it
// came from.
//
// A region knows a float argument by its value (the entry compares its bits)
// unless this table shows that the traced body did nothing with the float
// but arithmetic on numbers and handing it to operators. Then the entry
// checks that the argument is an exact float, computes what the body's
// arithmetic computed (torch/_rust_inductor/floats.py: the same operations
// of CPython in the same order) and hands the results to the graph as
// inputs. No object stands in for a float, and the graph holds no
// arithmetic on numbers.
//
// Given: region.rs trace_log opens the table with the place's arguments
// before the body runs and takes it when the body is over; run.rs tells it
// every instruction a traced body or a frame under it runs: its operands
// before (`before`), its results behind (`after`), and what comes into a
// frame in no instruction of those (`came`); mod.rs every frame it leaves
// to CPython (`unseen`).
//
// Guarantees (what `take` hands the tracer):
//   - entries, each an exact float OBJECT the table holds until `take` (an
//     exact float has no finalizer and takes no weak reference: holding it
//     moves no death a program can see, and its address names it while the
//     table lives). An entry is an ARGUMENT (the place's argument i, an
//     exact float that is no other argument) or the RESULT of + - * / // %
//     ** between two exact numbers, of a negation, or of a function of the
//     `math` module that is in MATH called with one or two exact numbers,
//     that the executor ran and of which an operand is an entry. An operand
//     that is no entry is a number of the trace: an exact float, or an
//     exact int of 64 bits.
//   - which entries were TOUCHED: seen in any other way. DEFAULT-DENY, on
//     operands and on results: an instruction that is handed an entry and
//     is not listed below touches it, and an instruction that is no move
//     and whose result IS an entry's object touches it (the object came a
//     second way: a constant the compiler merged with the argument's, a
//     read, a C call's result; which object a float is tells nothing then).
//       moves: the load, store and delete of a local; `is None`; a call of
//       a Python function (its frame's instructions are told one by one; a
//       default of it that is an entry is touched). What such a call packs
//       into a tuple or a dict (*args, **kwargs) no instruction built, and
//       a second call packs the first one's tuple into its own: so every
//       instruction that is no move and is handed a container touches the
//       entries INSIDE it (`inside`: tuples, lists, dicts, sets and
//       frozensets, of a subclass too, as deep as they nest; a container
//       that is not looked through to its end holds every entry).
//       asked of which class it is: `isinstance(entry, classes)` and
//       `type(entry)` by the builtins themselves. The answer is the same
//       for every exact float, and a region's entry checks that much of an
//       argument it does not compare.
//       arithmetic: as above. A result that is no exact float, an operation
//       that raised, an int over 64 bits, a full table: its operands are
//       touched.
//       handed to an operator: a binary operator between an entry and a
//       tensor, or a call of a C callee of torch (rules/torch.rs names it)
//       with entries among its direct operands. `Handed` says which records
//       of the operator log the instruction made; whether a record shows
//       the float is the tracer's to say, and where it does not, the tracer
//       touches the entry. A binary operator under which Python frames ran
//       (a reflected method written in Python) is told by those frames'
//       own instructions; a C callee under which frames ran touches.
//     What the executor itself looks at or brings into a frame without an
//     instruction (`came`) touches the entry whose object it is, and the
//     entries inside it.
//     A FRAME THE EXECUTOR DOES NOT RUN shows none of its instructions:
//     every entry the instruction in flight was handed, directly or inside
//     a container, is touched, whatever the instruction is. (Not the
//     executor's own empty function, by which CPython handles a collection,
//     a signal or a thread switch that is pending while the instruction is
//     in flight: it has no instruction, and mod.rs `enter` counts it
//     nowhere. Which floats a region compares does not depend on when the
//     interpreter has something pending.)
//     Any other object (an instance, a cell, a generator) is not looked
//     into: no move puts an entry there, so an entry's object that sits in
//     one was stored by an instruction that touched it, or sat there
//     before the trace.
//   - BOUND entries at most; over it, see arithmetic.
//
// May not assume: that it sees a float C code comes by without an operand
// (a read: reads.rs compares its value); that an int is an entry (small
// ints are shared objects); that an output of the body is told (region.rs
// touches an entry that is one: `output`); that a frame CPython runs asks
// for a local of a frame above it (sys._getframe: no instruction hands it
// the float).

use std::cell::Cell;
use crate::exec::cells::{Borrows, ThreadCell};
use std::collections::HashMap;
use std::ffi::{CStr, CString};

use pyo3::ffi;
use pyo3::ffi::PyObject;
use pyo3::prelude::*;
use pyo3::types::PyList;

use super::ffi::*;
use crate::bindings::ffi as tffi;
use crate::cfg::ir::{Instr, Op};
use crate::cfg::opcodes;

pub const BOUND: usize = 1024;

// How far `inside` looks: containers nested deeper than DEPTH, or more than
// ITEMS objects in all, are not looked through.
const DEPTH: usize = 16;
const ITEMS: u32 = 65536;

// The BINARY_OP opargs that are arithmetic on numbers (in place: + 13).
const NB_ADD: u32 = 0;
const NB_FLOOR_DIVIDE: u32 = 2;
const NB_MULTIPLY: u32 = 5;
const NB_REMAINDER: u32 = 6;
const NB_POWER: u32 = 8;
const NB_SUBTRACT: u32 = 10;
const NB_TRUE_DIVIDE: u32 = 11;
const NB_INPLACE: u32 = 13;

// The functions of the `math` module that are arithmetic: handed one or two
// exact numbers each returns a float or raises, and does nothing else.
pub const MATH: [&str; 28] = [
    "sqrt", "exp", "expm1", "log", "log1p", "log2", "log10", "pow", "atan2", "hypot", "copysign", "fmod", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh",
    "atanh", "fabs", "degrees", "radians", "erf",
];

#[derive(Clone, Copy)]
enum Operand {
    Entry(u32),
    Float(f64),
    Int(i64),
}

enum From {
    Arg(u32),
    Neg(Operand),
    Binary(u32, Operand, Operand),
    // MATH[.0] of one or two numbers.
    Math(u8, Operand, Option<Operand>),
}

struct Entry {
    // Owned.
    object: *mut PyObject,
    from: From,
    touched: bool,
}

// A binary operator (`name` None, `kind` its oparg) or a call of torch's C
// callee `name` that was handed entries: (where, entry), where a position
// among the operands behind the callable; from `positional` on, the
// keyword of that place among `keywords`.
struct Handed {
    first: usize,
    count: usize,
    kind: u32,
    name: Option<&'static str>,
    // 1: the callee is bound to a tensor (its operands begin at the
    // operator's second parameter).
    offset: u32,
    floats: Vec<(u32, u32)>,
    keywords: Vec<String>,
    positional: u32,
}

#[derive(Default)]
struct Table {
    entries: Vec<Entry>,
    by_object: HashMap<usize, u32>,
    handed: Vec<Handed>,
}

thread_local! {
    static TABLE: ThreadCell<Option<Table>> = const { ThreadCell::new(None) };
    // How many frames the executor left to CPython on this thread.
    static UNSEEN: Cell<u64> = const { Cell::new(0) };
}

enum Kind {
    // Its results are whatever they are.
    Move,
    Arithmetic(From),
    // With how many frames had been entered under the trace before it.
    Operator(Handed, u64),
    // Any other instruction: a result that is an entry's object touches it.
    Other,
}

// What `before` found of an instruction, for `after`.
pub struct Seen {
    kind: Kind,
    // The entries it was handed, directly or inside a container, and UNSEEN
    // in front of it.
    entries: Vec<u32>,
    unseen: u64,
}

impl Table {
    unsafe fn find(&self, o: *mut PyObject) -> Option<u32> {
        if o.is_null() || ffi::PyFloat_CheckExact(o) == 0 {
            return None;
        }
        self.by_object.get(&(o as usize)).copied()
    }
    fn touch(&mut self, k: u32) {
        self.entries[k as usize].touched = true;
    }
    // Appends the entries that are `o` or inside it; `path`: the containers
    // `o` is inside of. False: not looked through to the end (DEPTH, ITEMS).
    // A tuple, a list, a dict (keys and values), a set or a frozenset is
    // read by its C layout, which a subclass shares: none of the program's
    // code runs.
    unsafe fn within(&self, o: *mut PyObject, path: &mut Vec<usize>, left: &mut u32, out: &mut Vec<u32>) -> bool {
        if o.is_null() {
            return true;
        }
        if *left == 0 {
            return false;
        }
        *left -= 1;
        if ffi::PyFloat_CheckExact(o) != 0 {
            out.extend(self.find(o));
            return true;
        }
        let (tuple, list, dict, set) = (ffi::PyTuple_Check(o) != 0, ffi::PyList_Check(o) != 0, ffi::PyDict_Check(o) != 0, ffi::PyAnySet_Check(o) != 0);
        if !(tuple || list || dict || set) || path.contains(&(o as usize)) {
            return true;
        }
        if path.len() >= DEPTH {
            return false;
        }
        path.push(o as usize);
        let mut whole = true;
        if tuple {
            whole = (0..ffi::PyTuple_GET_SIZE(o)).all(|i| self.within(ffi::PyTuple_GET_ITEM(o, i), path, left, out));
        } else if list {
            whole = (0..ffi::PyList_GET_SIZE(o)).all(|i| self.within(ffi::PyList_GET_ITEM(o, i), path, left, out));
        } else if dict {
            let (mut pos, mut k, mut v) = (0, std::ptr::null_mut(), std::ptr::null_mut());
            while whole && ffi::PyDict_Next(o, &mut pos, &mut k, &mut v) != 0 {
                whole = self.within(k, path, left, out) && self.within(v, path, left, out);
            }
        } else {
            let (mut pos, mut k, mut hash) = (0, std::ptr::null_mut(), 0);
            while whole && ffi::_PySet_NextEntry(o, &mut pos, &mut k, &mut hash) != 0 {
                whole = self.within(k, path, left, out);
            }
        }
        path.pop();
        whole
    }
    // Appends the entries inside the container `o` (`o` itself is none of
    // them): every entry where `o` is not looked through to its end.
    unsafe fn inside(&self, o: *mut PyObject, out: &mut Vec<u32>) {
        if self.entries.is_empty() || o.is_null() || ffi::PyFloat_CheckExact(o) != 0 {
            return;
        }
        let (start, mut left) = (out.len(), ITEMS);
        if !self.within(o, &mut Vec::new(), &mut left, out) {
            out.truncate(start);
            out.extend(0..self.entries.len() as u32);
        }
    }
    unsafe fn touch_inside(&mut self, o: *mut PyObject) {
        let mut found = Vec::new();
        self.inside(o, &mut found);
        found.into_iter().for_each(|k| self.touch(k));
    }
    unsafe fn add(&mut self, o: *mut PyObject, from: From) {
        ffi::Py_INCREF(o);
        self.by_object.insert(o as usize, self.entries.len() as u32);
        self.entries.push(Entry { object: o, from, touched: false });
    }
    // An operand of arithmetic: an entry, or a number of the trace.
    unsafe fn operand(&self, o: *mut PyObject) -> Option<Operand> {
        if let Some(k) = self.find(o) {
            return Some(Operand::Entry(k));
        }
        if o.is_null() {
            return None;
        }
        if ffi::PyFloat_CheckExact(o) != 0 {
            return Some(Operand::Float(ffi::PyFloat_AS_DOUBLE(o)));
        }
        if ffi::PyLong_CheckExact(o) != 0 {
            let mut overflow = 0;
            let n = ffi::PyLong_AsLongLongAndOverflow(o, &mut overflow);
            return (overflow == 0).then_some(Operand::Int(n));
        }
        None
    }
    fn touch_operands(&mut self, from: &From) {
        let (a, b) = match from {
            From::Arg(_) => (None, None),
            From::Neg(a) => (Some(*a), None),
            From::Binary(_, a, b) => (Some(*a), Some(*b)),
            From::Math(_, a, b) => (Some(*a), *b),
        };
        for x in [a, b].into_iter().flatten() {
            if let Operand::Entry(k) = x {
                self.touch(k);
            }
        }
    }
    unsafe fn touch_results(&mut self, results: &[*mut PyObject]) {
        for r in results {
            if let Some(k) = self.find(*r) {
                self.touch(k);
            }
        }
    }
}

// Opens the thread's table with a place's arguments (NULL: none there).
pub fn open(args: &[*mut PyObject]) {
    close();
    let mut table = Table::default();
    unsafe {
        for (i, a) in args.iter().enumerate() {
            if a.is_null() || ffi::PyFloat_CheckExact(*a) == 0 {
                continue;
            }
            match table.by_object.get(&(*a as usize)).copied() {
                // One object for two arguments: which one a use is of is
                // not told.
                Some(k) => table.touch(k),
                None => table.add(*a, From::Arg(i as u32)),
            }
        }
    }
    TABLE.put(Some(table));
}

// Lets go of the table, if one is open.
pub fn close() {
    if let Some(table) = TABLE.out() {
        for e in table.entries {
            unsafe { ffi::Py_DECREF(e.object) };
        }
    }
}

// From mod.rs: a frame is left to CPython (see the head).
#[inline]
pub fn unseen() {
    UNSEEN.set(UNSEEN.get().wrapping_add(1));
}

// An output of the body: an entry that is one, or is inside one, is touched
// (what a region hands on of a float is the tracer's, by value).
pub unsafe fn output(o: *mut PyObject) {
    TABLE.write(|t| {
        if let Some(table) = t.as_mut() {
            table.touch_results(&[o]);
            table.touch_inside(o);
        }
    }).unwrap_or_default()
}

// `o` came into a frame under the trace, or was looked at there, in no
// instruction that `before` is told: a constant loaded; what a version's
// guard read is handed and leaves (`if momentum != 0` at the head of a
// block is such a read: the executor runs the comparison to choose the
// block's version, and the version's code holds none); what a version's
// guard checks. An entry's object that is met so is touched, and so are the
// entries inside `o`: a guard read compares the tuple a call packed its
// arguments into (`rates == (0.1,)` at the head of a callee's block) as it
// compares the float itself.
#[inline]
pub unsafe fn came(o: *mut PyObject) {
    if o.is_null() {
        return;
    }
    TABLE.write(|t| {
        if let Some(table) = t.as_mut() {
            table.touch_results(&[o]);
            table.touch_inside(o);
        }
    }).unwrap_or_default()
}

// Whether the callee's own code is Python code the executor runs frame by
// frame. An entry that is a default of it comes into its frame a second
// way: touched.
unsafe fn moved_into(table: &mut Table, callee: *mut PyObject) -> bool {
    let f = if ffi::Py_TYPE(callee) == &raw mut PyMethod_Type { tr_bound_function(callee) } else { callee };
    if f.is_null() || ffi::PyFunction_Check(f) == 0 {
        return false;
    }
    let f = f as *mut ffi::PyFunctionObject;
    table.touch_inside((*f).func_defaults);
    table.touch_inside((*f).func_kwdefaults);
    true
}

// The name of the builtin function `f` if it is a function of the C module
// `module` (by the name of the module's definition; the method table that
// holds the name lives as long as the module). Nothing of the program is
// asked.
unsafe fn builtin(f: *mut PyObject, module: &[u8]) -> Option<&'static [u8]> {
    if f.is_null() || ffi::Py_TYPE(f) != &raw mut ffi::PyCFunction_Type {
        return None;
    }
    let f = f as *mut ffi::PyCFunctionObject;
    let of = (*f).m_self;
    if of.is_null() || ffi::Py_TYPE(of) != &raw mut ffi::PyModule_Type {
        return None;
    }
    let def = ffi::PyModule_GetDef(of);
    if def.is_null() || (*def).m_name.is_null() || CStr::from_ptr((*def).m_name).to_bytes() != module {
        return None;
    }
    Some(CStr::from_ptr((*(*f).m_ml).ml_name).to_bytes())
}

// Which of MATH the callable `f` is.
unsafe fn math(f: *mut PyObject) -> Option<u8> {
    let name = builtin(f, b"math")?;
    MATH.iter().position(|m| m.as_bytes() == name).map(|i| i as u8)
}

// Whether the call of `f` with the operands `given` behind it, of which
// those at `held` are entries, only asks of which class its first operand
// is: the builtin `isinstance` with two operands, `type` with one.
unsafe fn class_asked(f: *mut PyObject, given: usize, skip: usize, held: &[(usize, u32)]) -> bool {
    if skip != 2 || held.iter().any(|(i, _)| *i != skip) {
        return false;
    }
    (given == 1 && f == (&raw mut ffi::PyType_Type) as *mut PyObject) || (given == 2 && builtin(f, b"builtins") == Some(b"isinstance"))
}

// In front of an instruction of a traced body or of a frame under it:
// `operands` as run.rs guarded has them, `kwnames` a call's keyword names
// or NULL. None: no table is open.
pub unsafe fn before(ins: &Instr, callee: Option<*mut PyObject>, operands: &[*mut PyObject], kwnames: *mut PyObject) -> Option<Seen> {
    TABLE.write(|t| {
        let table = t.as_mut()?;
        let unseen = UNSEEN.get();
        if matches!(ins.op, Op::LoadLocal { .. } | Op::LoadLocalChecked { .. } | Op::StoreLocal { .. } | Op::DeleteLocal { .. } | Op::IsNone) {
            return Some(Seen { kind: Kind::Move, entries: Vec::new(), unseen });
        }
        let held: Vec<(usize, u32)> = operands.iter().enumerate().filter_map(|(i, o)| table.find(*o).map(|k| (i, k))).collect();
        let mut entries: Vec<u32> = held.iter().map(|h| h.1).collect();
        for o in operands {
            table.inside(*o, &mut entries);
        }
        let f = callee.unwrap_or(std::ptr::null_mut());
        let call = matches!(ins.op, Op::Call { .. } | Op::Bytecode { opcode: opcodes::CALL_FUNCTION_EX, .. });
        if call && !f.is_null() && moved_into(table, f) {
            return Some(Seen { kind: Kind::Move, entries, unseen });
        }
        // The operands behind the callable of a call (CPython's two shapes:
        // NULL and the callable, or the callable and what it is bound to,
        // which is the first operand then).
        let skip = if operands.first().is_some_and(|o| o.is_null()) { 2 } else { 1 };
        let given = &operands[skip.min(operands.len())..];
        if matches!(ins.op, Op::Call { .. }) && !f.is_null() && kwnames.is_null() && !held.is_empty() && class_asked(f, given.len(), skip, &held) {
            return Some(Seen { kind: Kind::Move, entries, unseen });
        }
        for k in &entries[held.len()..] {
            table.touch(*k);
        }
        if held.is_empty() {
            return Some(Seen { kind: Kind::Other, entries, unseen });
        }
        let frames = super::reads::frames();
        let kind = match ins.op {
            Op::Binary(kind) if operands.len() == 2 => {
                let base = if kind >= NB_INPLACE { kind - NB_INPLACE } else { kind };
                let arithmetic = matches!(base, NB_ADD | NB_FLOOR_DIVIDE | NB_MULTIPLY | NB_REMAINDER | NB_POWER | NB_SUBTRACT | NB_TRUE_DIVIDE);
                let other = operands[if held[0].0 == 0 { 1 } else { 0 }];
                match (table.operand(operands[0]), table.operand(operands[1])) {
                    (Some(a), Some(b)) if arithmetic => Some(Kind::Arithmetic(From::Binary(base, a, b))),
                    _ if arithmetic && held.len() == 1 && !other.is_null() && !tffi::tensor_by_type(other as usize).is_null() => {
                        let floats = vec![(held[0].0 as u32, held[0].1)];
                        Some(Kind::Operator(Handed { first: super::oplog::count(), count: 0, kind, name: None, offset: 0, floats, keywords: Vec::new(), positional: 2 }, frames))
                    }
                    _ => None,
                }
            }
            Op::Bytecode { opcode: opcodes::UNARY_NEGATIVE, .. } if operands.len() == 1 => Some(Kind::Arithmetic(From::Neg(Operand::Entry(held[0].1)))),
            Op::Call { .. } if !f.is_null() => {
                match (math(f), super::rules::torch::name(f)) {
                    (Some(m), _) if kwnames.is_null() && skip == 2 && (given.len() == 1 || given.len() == 2) => {
                        let a = table.operand(given[0]);
                        let b = given.get(1).map(|o| table.operand(*o));
                        match (a, b) {
                            (Some(a), None) => Some(Kind::Arithmetic(From::Math(m, a, None))),
                            (Some(a), Some(Some(b))) => Some(Kind::Arithmetic(From::Math(m, a, Some(b)))),
                            _ => None,
                        }
                    }
                    (None, Some(name)) if held.iter().all(|(i, _)| *i >= skip) => {
                        let bound = ffi::Py_TYPE(f) == &raw mut ffi::PyCFunction_Type && {
                            let this = (*(f as *mut ffi::PyCFunctionObject)).m_self;
                            !this.is_null() && !tffi::tensor_by_type(this as usize).is_null()
                        };
                        let mut keywords = Vec::new();
                        if !kwnames.is_null() && ffi::PyTuple_CheckExact(kwnames) != 0 {
                            for i in 0..ffi::PyTuple_GET_SIZE(kwnames) {
                                keywords.push(super::reads::text(ffi::PyTuple_GET_ITEM(kwnames, i)));
                            }
                        }
                        let positional = given.len().saturating_sub(keywords.len()) as u32;
                        let floats = held.iter().map(|(i, k)| ((*i - skip) as u32, *k)).collect();
                        Some(Kind::Operator(Handed { first: super::oplog::count(), count: 0, kind: u32::MAX, name: Some(name), offset: bound as u32, floats, keywords, positional }, frames))
                    }
                    _ => None,
                }
            }
            _ => None,
        };
        let kind = kind.unwrap_or_else(|| {
            held.iter().for_each(|(_, k)| table.touch(*k));
            Kind::Other
        });
        Some(Seen { kind, entries, unseen })
    }).unwrap_or_default()
}

// Behind the instruction: `results` what it left (NULL where nothing),
// `ok` whether it ended without an exception.
pub unsafe fn after(seen: Option<Seen>, results: &[*mut PyObject], ok: bool) {
    let Some(seen) = seen else { return };
    TABLE.write(|t| {
        let Some(table) = t.as_mut() else { return };
        // A frame ran under it that showed none of its instructions.
        let blind = UNSEEN.get() != seen.unseen;
        if blind {
            seen.entries.iter().for_each(|k| table.touch(*k));
        }
        match seen.kind {
            Kind::Move => {}
            Kind::Arithmetic(from) => {
                let made = results.first().copied().unwrap_or(std::ptr::null_mut());
                let float = ok && !blind && results.len() == 1 && !made.is_null() && ffi::PyFloat_CheckExact(made) != 0;
                if float && table.find(made).is_none() && table.entries.len() < BOUND {
                    table.add(made, from);
                } else {
                    // No float, an exception, a full table, or an object
                    // that is an entry already: what it was made from is
                    // known by value from here on.
                    table.touch_operands(&from);
                    table.touch_results(results);
                }
            }
            Kind::Operator(mut handed, frames) => {
                let python = super::reads::frames() != frames;
                if !ok || blind || (python && handed.name.is_some()) {
                    handed.floats.iter().for_each(|(_, k)| table.touch(*k));
                } else if !python {
                    handed.count = super::oplog::count().saturating_sub(handed.first);
                    table.handed.push(handed);
                }
                table.touch_results(results);
            }
            Kind::Other => table.touch_results(results),
        }
    }).unwrap_or_default()
}

fn operand<'py>(py: Python<'py>, x: &Operand) -> PyResult<Bound<'py, PyAny>> {
    Ok(match x {
        Operand::Entry(k) => ("entry", *k).into_pyobject(py)?.into_any(),
        Operand::Float(v) => ("float", *v).into_pyobject(py)?.into_any(),
        Operand::Int(v) => ("int", *v).into_pyobject(py)?.into_any(),
    })
}

// The table as plain data (entries, handed), and the table is let go of.
// An entry: (touched, value, "arg", i) | (touched, value, "neg", operand) |
// (touched, value, "binary", oparg, operand, operand) | (touched, value,
// "math", function or None, operand, operand or None); an operand:
// ("entry", k) | ("float", v) | ("int", v). A handed: (first record,
// records, oparg or None, the callee's name or None, offset, [(where,
// entry)], keywords, positional). None: no table was open.
// A "math" entry's function is the C function of the `math` module that the
// module's definition has under the name the body's callee has, taken here
// as interp.rs takes a function of a module: a region's entry calls that
// object, whatever the module's namespace names so by then. Where the
// namespace no longer holds it at the end of the trace: None, and the entry
// is touched (its value is the trace's on every call the region takes).
#[allow(clippy::type_complexity)]
pub fn take(py: Python<'_>) -> PyResult<Option<(Bound<'_, PyList>, Bound<'_, PyList>)>> {
    let Some(table) = TABLE.out() else { return Ok(None) };
    let made = (|| {
        let entries = PyList::empty(py);
        for e in &table.entries {
            let value = unsafe { ffi::PyFloat_AS_DOUBLE(e.object) };
            let row = match &e.from {
                From::Arg(i) => (e.touched, value, "arg", *i).into_pyobject(py)?.into_any(),
                From::Neg(a) => (e.touched, value, "neg", operand(py, a)?).into_pyobject(py)?.into_any(),
                From::Binary(kind, a, b) => (e.touched, value, "binary", *kind, operand(py, a)?, operand(py, b)?).into_pyobject(py)?.into_any(),
                From::Math(m, a, b) => {
                    let path = CString::new(format!("__import__('math').{}", MATH[*m as usize]));
                    let function = path.ok().and_then(|path| super::interp::at(py, &path).ok());
                    let b = b.as_ref().map(|b| operand(py, b)).transpose()?;
                    (e.touched || function.is_none(), value, "math", function, operand(py, a)?, b).into_pyobject(py)?.into_any()
                }
            };
            entries.append(row)?;
        }
        let handed = PyList::empty(py);
        for h in &table.handed {
            let kind = (h.kind != u32::MAX).then_some(h.kind);
            handed.append((h.first, h.count, kind, h.name, h.offset, h.floats.clone(), h.keywords.clone(), h.positional))?;
        }
        Ok((entries, handed))
    })();
    for e in table.entries {
        unsafe { ffi::Py_DECREF(e.object) };
    }
    made.map(Some)
}
