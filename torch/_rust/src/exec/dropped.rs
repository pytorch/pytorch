//! An object that a run makes and drops is no state of the program.
//!
//! A region is the tensor ops of one traced run, made again; a store into
//! something that outlives the run is a write, and ends a region unless a
//! pass asked for the write to be carried (writes.rs). A store into an
//! object that the run made itself and let go of before it was over writes
//! nothing a later instruction of the program can read: `self.layers[:n]`
//! builds a new nn.ModuleList on every call (Module.__init__ stores its
//! tables with `object.__setattr__`, add_module fills `self._modules`),
//! iterates it and drops it.
//!
//! THE RULE, in two halves.
//! THE OPTIMIZER takes three forms of store, in a function under the body
//! whose first parameter (`self` below) nothing rebinds, for a store into
//! such an object:
//!   - `self.name = value`;
//!   - `self.name[key] = value`, where every observed call found a dict or
//!     a list there;
//!   - `object.__setattr__(self, name, value)`, also as
//!     `super().__setattr__(name, value)`: a plain call, no keywords.
//! And one call that makes such an object: `collections.OrderedDict()`,
//! the class itself with no argument (C code that makes an empty dict and
//! runs nothing of the program; made.rs takes the result for a container
//! the run made, as a call of any class that gives an object of exactly
//! that class).
//! Every other store is what it was: a store through another name than the
//! first parameter, in the body's own frame, a deletion, a method of a
//! container (`append`, `update`), a subclass of OrderedDict or a call of
//! it with arguments.
//! THE TRACE holds each such store to it. Before one runs, `note` keeps
//! which object it stores into (made.rs), and when the body is over that
//! object is one of:
//!   - gone: nothing but the trace's records refers to it, and the run
//!     made it (made.rs saw the instruction). Nothing is checked at an
//!     entry and nothing is made again;
//!   - anything else: an object that was there before the run, or one the
//!     run made that outlives it (returned, stored into something older,
//!     held by a closure or an iterator that is handed on), whether or
//!     not a region could build it anew for its result (a dataclass
//!     instance, a container): an object that a call makes and hands back
//!     is not one it made and dropped. A region carries such a store only
//!     where a pass asked for it (writes::wanted), and then this rule says
//!     nothing of the instruction. Then
//!     `_region_own` is true for it: the trace is no region, the
//!     instructions that stored into it are kept (UNLICENSED: the code
//!     whose place was traced, and the store by code and code unit), and
//!     the code that ran the trace is planned again. From then on those
//!     instructions are stores like any other in every place of that
//!     code: it is cut where it was cut before this rule. In the places of
//!     another code they are what they were: a block of a callee that is
//!     traced on its own finds the object its caller made there before
//!     its run, and that says nothing of the caller's place, whose run
//!     makes the object and drops it.
//! THE BOUND: as built.rs. The code that runs a trace is planned again for
//! an instruction once (value_reads::plan_again); UNLICENSED holds the
//! newest REMEMBERED instructions (mod.rs), and one that went is taken for
//! a store into the run's own object again by the next plan, whose trace
//! finds out as the first did.
//! Where a pass takes the write of an instruction (writes::wanted), this
//! rule says nothing of it: the region makes the write again.
//!
//! Interface. `form` and `licensed` are asked by the optimizer
//! (pure_instr), `makes` too; `note` by covered.rs before an instruction
//! that a verdict passed by this rule runs under a traced body; `kept` by
//! writes.rs where it lets go of the writes nothing can see; `_region_own`
//! by the tracer of each target of a write that is still there.
//! What it may not assume: that the object a store goes into at a trace is
//! what the form suggests (`self` may be any object: the trace decides);
//! that an object with one reference was made by the run.

use pyo3::ffi::PyObject;
use pyo3::prelude::*;

use super::ffi::{tr_builtin_self, PyODict_Type};
use super::locks::Mutex;
use super::types::Kind;
use super::{effects, made, shown, value_reads, writes, Prepared};
use crate::cfg::ir::{Instr, Op, ValueId};
use crate::cfg::opcodes;

// The instructions, by (code, code unit), whose store a trace found to go
// into an object that was there before its run, or that outlived it, each
// with the code whose place that trace was of (in front).
static UNLICENSED: Mutex<Vec<(usize, usize, u32)>> = Mutex::new(Vec::new());

// Whether instr v of `prep`'s Cfg is a store of one of the three forms (see
// the head). Nothing else is.
pub(super) fn form(py: Python<'_>, prep: &Prepared, v: ValueId) -> bool {
    let cfg = &prep.cfg;
    let ins = &cfg[v];
    let first = |x: ValueId| {
        !x.is_reserved()
            && matches!(cfg[x].op, Op::LoadLocal { slot: 0 } | Op::LoadLocalChecked { slot: 0 })
            && !cfg.instrs.iter().any(|i| matches!(i.op, Op::StoreLocal { slot: 0 } | Op::DeleteLocal { slot: 0 } | Op::StoreDeref { slot: 0 } | Op::DeleteDeref { slot: 0 }))
    };
    // The receiver a method load hands on: of `super().name` and `self.name`.
    let receiver = |x: ValueId| {
        if x.is_reserved() || !matches!(cfg[x].op, Op::Project(1)) {
            return false;
        }
        let load = &cfg[cfg[x].args[0]];
        match load.op {
            Op::Bytecode { opcode: opcodes::LOAD_SUPER_ATTR, .. } => load.args.get(2).is_some_and(|s| first(*s)),
            Op::LoadMethod(_) => load.args.first().is_some_and(|s| first(*s)),
            _ => false,
        }
    };
    match ins.op {
        Op::StoreAttr(_) => ins.args.get(1).is_some_and(|x| first(*x)),
        Op::Bytecode { opcode: opcodes::STORE_SUBSCR, .. } => {
            let Some(c) = ins.args.get(1).copied().filter(|c| !c.is_reserved()) else { return false };
            let types = unsafe { &*prep.types.get() };
            let held = types.get(c.idx()).and_then(|t| t.ty.as_ref()).and_then(|ty| ty.kinds());
            matches!(cfg[c].op, Op::LoadAttr(_)) && cfg[c].args.first().is_some_and(|x| first(*x)) && held.is_some_and(|ks| !ks.is_empty() && ks.iter().all(|k| matches!(k, Kind::Dict(_) | Kind::List(_))))
        }
        Op::Call { kw_names: None, .. } => {
            let callees = unsafe { &*prep.callees.get() };
            let setattr = callees.get(&v).is_some_and(|c| c.via() == Some(effects::Via::Callable) && c.get(py).is_some_and(|f| writes::is_setattr(f.as_ptr())));
            // The object is the first of what the call hands over, (object,
            // name, value); or what the callable was loaded from, where the
            // load gave the wrapper bound to it, or the wrapper and it.
            let given = shown::handed(prep, v);
            let loaded = ins.args.len() == 4 && receiver(ins.args[1]);
            setattr && ((given.len() == 3 && first(given[0])) || loaded)
        }
        _ => false,
    }
}

// Whether the store at code unit `unit` of the code at `code` may be taken
// for one into an object the run made, in a place of the code at `body`: no
// trace of such a place found otherwise there.
pub(super) fn licensed(body: usize, code: usize, unit: u32) -> bool {
    !UNLICENSED.locked(|sites| sites.contains(&(body, code, unit)))
}

// Whether a call `op` of `f` makes a container that is the run's own:
// exactly collections.OrderedDict, called with nothing.
pub(super) fn makes(f: *mut PyObject, op: &Op) -> bool {
    f == (&raw mut PyODict_Type) as *mut PyObject && matches!(op, Op::Call { argc: 0, kw_names: None })
}

// Instruction `ins` at code unit `ins.origin` of the code at `code`, which
// a verdict passed as a store of one of the forms, is about to run under a
// traced body: `callee` what it calls if it is a call, `operands` as
// rules::Site has them. What it stores into is kept until the body is over.
pub(super) unsafe fn note(code: usize, ins: &Instr, callee: Option<*mut PyObject>, operands: &[*mut PyObject]) {
    if writes::wanted(code, ins.origin) {
        return;
    }
    let target = match ins.op {
        // (value, object) and (value, container, key).
        Op::StoreAttr(_) | Op::Bytecode { opcode: opcodes::STORE_SUBSCR, .. } => operands.get(1).copied(),
        // As writes::write_call finds the receiver: what the builtin is
        // bound to, else the first of what it is handed.
        Op::Call { .. } => callee.filter(|f| !f.is_null()).and_then(|f| {
            let bound = tr_builtin_self(f);
            if bound.is_null() { operands.get(if operands.first().is_some_and(|x| x.is_null()) { 2 } else { 1 }).copied() } else { Some(bound) }
        }),
        _ => None,
    };
    if let Some(target) = target.filter(|t| !t.is_null()) {
        made::stored(target, (code, ins.origin));
    }
}

// A trace of a place found that the instruction at `site` (a code and a
// code unit), which the optimizer took at a guess that only a trace can
// hold it to (a store of one of the forms above; ambient.rs: a call that
// sets the grad mode), is not what it was taken for: it is kept, with the
// code whose place was traced, and that code is planned again.
pub(super) fn found(site: (usize, u32)) {
    let body = value_reads::traced();
    UNLICENSED.locked(|kept| super::remember(kept, (body, site.0, site.1)));
    // (Once per body and instruction: see the head.)
    value_reads::plan_again(site);
}

// Whether a write into `target`, which nothing but the trace's records
// refers to any more, stays in the list the tracer is handed: a store of
// one of the forms went into it, and the run did not make it.
pub(super) fn kept(target: *mut PyObject) -> bool {
    !made::is(target) && !made::stores(target).is_empty()
}

// How many instructions UNLICENSED holds.
pub(super) fn remembered() -> usize {
    UNLICENSED.locked(|sites| sites.len())
}

/// Whether a store that the optimizer took for one into an object the run
/// made and dropped (exec/dropped.rs) went into ``obj`` on the trace that
/// just ended on this thread. Asked by the tracer of every object a
/// recorded write went into that is still there: the instructions
/// that stored into it are no part of a region from now on, and the code
/// that ran the trace is planned again.
#[pyfunction]
pub fn _region_own(obj: &Bound<'_, PyAny>) -> bool {
    let sites = made::stores(obj.as_ptr());
    sites.iter().for_each(|site| found(*site));
    !sites.is_empty()
}
