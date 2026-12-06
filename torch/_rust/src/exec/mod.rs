// CFG executor: a PEP 523 eval-frame hook that runs each Python frame by
// converting its code object to a CFG (see cfg/) and interpreting that, instead
// of CPython's bytecode loop. A frame that is not the executor's to run is
// handed to CPython as it arrived (see who_runs and own.rs).

mod alone;
pub mod ambient;
mod asked;
pub mod autograd;
mod backward;
pub mod cells;
pub mod clock;
pub mod built;
pub mod cold;
pub mod calls;
mod compilers;
pub(crate) mod covered;
pub mod dropped;
pub mod effects;
pub mod exact;
pub mod ffi;
mod first_seen;
pub mod floats;
pub mod foreign;
pub mod graph;
pub mod hist;
pub mod identity;
pub mod interp;
pub mod joint;
mod keys;
mod kinds;
pub mod left;
pub mod live;
pub mod locks;
pub mod made;
pub mod names;
pub mod oplog;
pub mod oplog_door;
pub mod order;
pub mod overlap;
pub mod own;
pub mod parked;
pub mod pin;
pub mod program;
mod raises;
pub mod reads;
pub mod region;
mod router;
mod rows;
pub mod rules;
mod run;
mod shown;
mod spans;
mod special;
pub mod tensor_key;
pub mod trace_switch;
pub mod torch_ops;
mod trampoline;
pub mod types;
pub mod unlogged;
pub mod value_reads;
mod which;
mod wrote;
pub mod writes;

use crate::exec::cells::{Borrows, ThreadCell};
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::os::raw::{c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicUsize, Ordering};
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::cfg::ir::{Annotations, BlockId, Cfg, Check, Exit, Lit, Op, Site, Terminator, Training, ValueId};
use crate::cfg::opcodes::{self, Out};
use crate::cfg::outline::Outline;

use ffi::*;
use locks::{Mutex, Once, Table};

// Threads running the executor (ACTIVE > 0, not inside outside_executor).
// The eval-frame hook is installed only while there are any: CPython doesn't
// inline Python-to-Python calls while one is, which slows the code it runs.
static INSTALLED: Mutex<usize> = Mutex::new(0);
static PREV_EVAL_FRAME: AtomicUsize = AtomicUsize::new(0);

fn live(enter: bool) {
    // The count is the lock's. The hook is set behind the lock, by the
    // thread whose count made it the first or left it the last: it holds
    // the GIL (the interpreter's state is asked for), and setting the hook
    // is a store into that state, so no thread runs between its count and
    // its store.
    let edge = INSTALLED.locked(|n| {
        *n = if enter { *n + 1 } else { *n - 1 };
        *n == enter as usize
    });
    if !edge {
        return;
    }
    unsafe {
        let interp = pyo3::ffi::PyInterpreterState_Get();
        if enter {
            PREV_EVAL_FRAME.store(_PyInterpreterState_GetEvalFrameFunc(interp) as usize, Ordering::Release);
            _PyInterpreterState_SetEvalFrameFunc(interp, eval_frame);
        } else {
            // Resumes are not seen from here on (see own.rs).
            own::forget_all();
            _PyInterpreterState_SetEvalFrameFunc(interp, std::mem::transmute::<usize, EvalFrameFn>(PREV_EVAL_FRAME.load(Ordering::Acquire)));
        }
    }
}

thread_local! {
    static ACTIVE: Cell<usize> = const { Cell::new(0) };
    // Set around an instr that has a clone (see Prepared::clones): (code,
    // calling frame, Compiled). The frame the instr enters for that code,
    // called from that frame, runs the clone; taken by the first match.
    pub(crate) static NEXT_CLONE: Cell<(usize, usize, usize)> = const { Cell::new((0, 0, 0)) };
}

// TORCH_RUST_TRACE_PLAIN (read once; unset, empty or 0: off): a frame under a
// traced body runs the first plan of its code, the instructions as written,
// and never a clone made for its call site. So a trace meets nothing the
// optimizer rewrote (a constant, a pinned object, a guarded read, an inlined
// callee) but in the body itself.
static TRACE_PLAIN: Once<bool> = Once::plain();

fn trace_plain() -> bool {
    *TRACE_PLAIN.get_or_init(|| std::env::var_os("TORCH_RUST_TRACE_PLAIN").is_some_and(|v| !v.is_empty() && v != "0"))
}

thread_local! {
    // Why the last elision attempt was refused (see TORCH_RUST_ELIDE_DEBUG).
    static ELIDE_WHY: ThreadCell<Option<String>> = const { ThreadCell::new(None) };
}

fn why(s: String) {
    ELIDE_WHY.put(Some(s));
}

// How deep clones nest (a clone's instrs get clones of their own).
const MAX_CLONE_DEPTH: u32 = 32;

// How many entries a list of the process holds that keeps what the executor
// met by address (a code, its Compiled, an instruction of one): the newest.
// A program can make code on every call, so such a list would grow for as
// long as the process runs. An entry that went is met again as if for the
// first time: each list says what that costs (built.rs UNLICENSED,
// value_reads.rs REPLANNED, covered.rs REFUSED_FOR).
pub(super) const REMEMBERED: usize = 1024;

// Puts `x` behind what `list` holds unless it is there (the oldest goes for
// it where the list is full); whether it did.
pub(super) fn remember<T: PartialEq>(list: &mut Vec<T>, x: T) -> bool {
    if list.contains(&x) {
        return false;
    }
    if list.len() >= REMEMBERED {
        list.remove(0);
    }
    list.push(x);
    true
}

// A copy of a callee's Compiled that only frames entered from one site run,
// so its observations are that site's (see Prepared::clones).
pub struct SiteClone {
    // Held so that the address the hand-off compares can't be reused.
    pub code: Py<PyAny>,
    pub compiled: Arc<Compiled>,
}

// Runs f with no executor active on this thread: frames it runs are left to
// CPython, and no effects are recorded. The hook stays installed meanwhile
// if the executor has suspended generator frames (see own.rs): what f
// resumes of them is seen, and the others stay the executor's.
pub(crate) fn outside_executor<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(usize, *mut effects::Recorder);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE.set(self.0);
            effects::set_current(self.1);
        }
    }
    struct Live;
    impl Drop for Live {
        fn drop(&mut self) {
            live(true);
        }
    }
    let _restore = Restore(ACTIVE.replace(0), effects::set_current(std::ptr::null_mut()));
    let _live = (_restore.0 > 0 && !own::any()).then(|| {
        live(false);
        Live
    });
    f()
}

const CO_GENERATOR: u32 = 0x20;
const CO_COROUTINE: u32 = 0x80;
const CO_ITERABLE_COROUTINE: u32 = 0x100;
const CO_ASYNC_GENERATOR: u32 = 0x200;
const GENERATOR_FLAGS: u32 = CO_GENERATOR | CO_COROUTINE | CO_ITERABLE_COROUTINE | CO_ASYNC_GENERATOR;

// Objects something else keeps alive, only touched with the GIL held.
pub struct Borrowed(pub Vec<*mut pyo3::ffi::PyObject>);
unsafe impl Send for Borrowed {}
unsafe impl Sync for Borrowed {}

// A Cfg with what the executor precomputes for it, and the same for the
// origins of its blocks.
pub struct Prepared {
    pub cfg: Arc<Cfg>,
    // For an instr with several outputs, the Project instr receiving each
    // (by output position).
    pub projects: Vec<Vec<Option<ValueId>>>,
    // For each of a block's reads (Block::reads), its position there.
    pub read_pos: Vec<u32>,
    // Number of new outputs of each Op::Bytecode instr.
    pub nouts: Vec<u32>,
    // By block, then version: the body as run_blocks steps through it.
    pub code: Vec<Vec<run::Code>>,
    // Each LoadGlobal's cache, at its index in `global_slot` (by instr).
    pub globals: Box<[ffi::GilCell<ffi::GlobalCache>]>,
    pub global_slot: Vec<u32>,
    pub live: live::Liveness,
    // By block.
    pub origins: Vec<Option<Prepared>>,
    // What has been observed running the Cfg. Shared with the Prepared of an
    // optimized copy of it, whose values keep their ids.
    pub effects: Arc<ffi::GilCell<effects::Table>>,
    // By value: the join of every object seen there. Observed once per
    // value an instr makes, so not behind a lock.
    pub types: Arc<ffi::GilCell<Vec<types::Slot>>>,
    pub callees: Arc<ffi::GilCell<effects::Callees>>,
    // For each Op::Aten instr, the operator overload's C++ binding and its
    // kwnames (None for none).
    pub aten: HashMap<ValueId, (Py<PyAny>, Option<Py<PyTuple>>)>,
    // Cfg::literals as Python objects.
    pub literals: Vec<Py<PyAny>>,
    // By block: how many times no version's guard held (see _cfg_misses).
    pub misses: Box<[AtomicU32]>,
    // By block: whether it may get its own autograd node (see autograd.rs);
    // cleared when it can't, with why.
    pub autograd: Box<[AtomicBool]>,
    pub autograd_why: Box<[ffi::GilCell<Option<String>>]>,
    // Cfg::trainings, prepared.
    pub trainings: Vec<Arc<autograd::TrainingPrep>>,
    // By block: how many times its last version ran since it was last
    // traced into a region, and whether it can't be (see region.rs).
    pub region_runs: Box<[AtomicU32]>,
    pub region_off: Box<[AtomicBool]>,
    // By block: how many of its traces were refused for code no call ran
    // before and left it to be traced again (see covered.rs).
    pub region_later: Box<[AtomicU32]>,
    // By block, under TORCH_RUST_TRACE=log: the observed arrival it is owed
    // behind a trace that was abandoned for such code (covered.rs).
    pub region_owed: Box<[covered::Owed]>,
    // By block: the types of its last version's params then inputs over its
    // runs while observing (see Program::observing; torch.vm's input_types).
    pub region_types: Box<[ffi::GilCell<Vec<types::Slot>>]>,
    // The Prepareds (by address) whose Cfgs this one's derives from by adding
    // regions only. A frame that runs one of them is what keeps it (see
    // Compiled::plans): an address here is only compared with a running
    // frame's.
    pub region_lineage: ffi::GilCell<Vec<usize>>,
    // Something refers to it by address for longer than a frame runs it (an
    // autograd node: see autograd.rs's Where): its Plan is never freed.
    pub kept: AtomicBool,
    // A number no other Prepared of the process has or will have: what the
    // call-list recorder knows a place by (calls/record.rs). An address
    // would name another plan once this one is freed.
    pub serial: u64,
    // Whether running it records (see run.rs's recording): until every block
    // of the Cfg has been offered to the optimizer, which reads nothing
    // recorded after that. Optimized versions never record, and origins always
    // do, so guard misses are still seen.
    pub record: bool,
    // What each of Cfg::pins was pinned to.
    pub pins: Vec<Py<PyAny>>,
    // What Op::Const and name indices refer to: the code's co_consts and
    // co_names, then the Cfg's own (see Cfg::const_pins), borrowed from the
    // Compiled, `pins` and `extra_names`. Empty for an origin (it uses its
    // owner's).
    pub consts: Borrowed,
    pub names: Borrowed,
    pub extra_names: Vec<Py<PyAny>>,
    // By instr (a call, or an attribute load whose class runs __getattr__):
    // the clone the callee's frame runs when entered from it. Made when the
    // code is optimized, for Python functions every visit entered directly,
    // and carried over to later Plans.
    pub clones: HashMap<ValueId, SiteClone>,
}

impl Prepared {
    // `prev`: the Prepared of the Cfg this one replaces (with the same value
    // ids), whose observations carry over.
    fn new(cfg: Arc<Cfg>, prev: Option<&Prepared>) -> PyResult<Self> {
        let n = cfg.instrs.len();
        let mut projects: Vec<Vec<Option<ValueId>>> = vec![vec![]; n];
        let mut nouts = vec![0u32; n];
        let mut flags = vec![0u8; n];
        let mut read_pos = vec![u32::MAX; n];
        for b in &cfg.blocks {
            for (i, r) in b.reads.iter().enumerate() {
                read_pos[r.idx()] = i as u32;
            }
        }
        let body = || cfg.blocks.iter().flat_map(|b| b.reads.iter().chain(b.versions.iter().flat_map(|ver| &ver.body)));
        for v in body() {
            let ins = &cfg[*v];
            match &ins.op {
                Op::Project(k) => {
                    let ps = &mut projects[ins.args[0].idx()];
                    if ps.len() <= *k as usize {
                        ps.resize(*k as usize + 1, None);
                    }
                    ps[*k as usize] = Some(*v);
                }
                Op::Bytecode { opcode, arg } => {
                    let sig = opcodes::signature(*opcode, *arg, false).expect("converted op has a signature");
                    nouts[v.idx()] = sig.outputs.iter().filter(|o| **o == Out::New).count() as u32;
                }
                _ => {}
            }
            flags[v.idx()] = match ins.op {
                Op::Yield => run::FLAG_YIELD,
                Op::Call { .. } => run::FLAG_CALL,
                Op::Bytecode {
                    opcode: opcodes::CALL_FUNCTION_EX,
                    ..
                } => run::FLAG_CALL_EX,
                _ => 0,
            } | if ins.op.can_raise() { run::FLAG_RAISE } else { 0 }
                | if order::owns(&ins.op) { run::FLAG_OWNS } else { 0 };
        }
        // A multi-output instr's values are its Projects'.
        for v in body() {
            if cfg[*v].op.produces_value() && projects[v.idx()].is_empty() {
                flags[v.idx()] |= run::FLAG_VALUE;
            }
        }
        let mut aten = HashMap::new();
        for v in cfg.blocks.iter().flat_map(|b| &b.versions).flat_map(|ver| &ver.body) {
            if let Op::Aten { name, kwnames } = &cfg[*v].op {
                let kw = Python::attach(|py| (!kwnames.is_empty()).then(|| PyTuple::new(py, kwnames).map(|t| t.unbind())).transpose())?;
                aten.insert(*v, (resolve_aten(name)?, kw));
            }
        }
        let literals = Python::attach(|py| cfg.literals.iter().map(|l| lit_object(py, l)).collect::<PyResult<Vec<_>>>())?;
        let live = live::compute(&cfg);
        let code = run::Code::build(&cfg, &live, &flags);
        let mut global_slot = vec![u32::MAX; n];
        let mut nglobals = 0;
        for v in body() {
            if let Op::LoadGlobal(_) = cfg[*v].op {
                global_slot[v.idx()] = nglobals;
                nglobals += 1;
            }
        }
        let globals = (0..nglobals).map(|_| ffi::GilCell::new(ffi::GlobalCache::default())).collect();
        if let Some(v) = live.no_order {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
                "CFG executor: no order in which the instruction at offset {} lets go of its operands ({:?})",
                cfg[v].origin * 2,
                cfg[v].op
            )));
        }
        if let Some(v) = live.takes_read {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
                "CFG executor: the instruction at offset {} would take with it an operand that is read behind it ({:?})",
                cfg[v].origin * 2,
                cfg[v].op
            )));
        }
        if let Some(y) = live.bad_yield {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
                "CFG executor: a value not on the stack is live across the yield at offset {}",
                cfg[y].origin * 2
            )));
        }
        // An origin the previous Cfg already had is the same Cfg.
        let origins = cfg
            .blocks
            .iter()
            .map(|b| {
                b.origin
                    .clone()
                    .map(|o| {
                        let same = prev.and_then(|p| p.find(&o));
                        Prepared::new(o, same)
                    })
                    .transpose()
            })
            .collect::<PyResult<_>>()?;
        // (What `prev` shares it shares as it is: the table of types
        // grows to this Cfg where the Cfg replaces `prev`'s, see swap_plan.
        // An origin `prev` has is the same Cfg.)
        let (effects, types, callees) = match prev {
            Some(p) => (p.effects.clone(), p.types.clone(), p.callees.clone()),
            None => (
                Arc::new(ffi::GilCell::new(effects::Table::default())),
                Arc::new(ffi::GilCell::new(vec![types::Slot::default(); n])),
                Arc::new(ffi::GilCell::new(effects::Callees::default())),
            ),
        };
        let cfg_blocks = cfg.blocks.len();
        let autograd = (0..cfg_blocks).map(|b| AtomicBool::new(autograd::ineligible(&cfg, BlockId(b as u32)).is_none())).collect();
        let trainings = cfg
            .trainings
            .iter()
            .map(|t| match prev.and_then(|p| p.trainings.iter().find(|q| Arc::ptr_eq(&q.training, t))) {
                Some(q) => Ok(q.clone()),
                None => autograd::TrainingPrep::new(t.clone()).map(Arc::new),
            })
            .collect::<PyResult<_>>()?;
        Ok(Prepared {
            cfg,
            projects,
            read_pos,
            nouts,
            code,
            globals,
            global_slot,
            live,
            origins,
            effects,
            types,
            callees,
            aten,
            literals,
            misses: (0..cfg_blocks).map(|_| AtomicU32::new(0)).collect(),
            autograd,
            autograd_why: (0..cfg_blocks).map(|_| ffi::GilCell::new(None)).collect(),
            trainings,
            region_runs: (0..cfg_blocks).map(|_| AtomicU32::new(0)).collect(),
            region_off: (0..cfg_blocks).map(|_| AtomicBool::new(false)).collect(),
            region_later: (0..cfg_blocks).map(|_| AtomicU32::new(0)).collect(),
            region_owed: (0..cfg_blocks).map(|_| covered::Owed::default()).collect(),
            region_types: (0..cfg_blocks).map(|_| ffi::GilCell::new(vec![])).collect(),
            region_lineage: ffi::GilCell::new(vec![]),
            kept: AtomicBool::new(false),
            serial: {
                static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            record: true,
            // The pins the previous Cfg already had (pins are only added).
            pins: Python::attach(|py| prev.map_or(vec![], |p| p.pins.iter().map(|o| o.clone_ref(py)).collect())),
            clones: HashMap::new(),
            consts: Borrowed(vec![]),
            names: Borrowed(vec![]),
            extra_names: vec![],
        })
    }

    // The Prepared of `cfg` here or among the origins.
    fn find(&self, cfg: &Arc<Cfg>) -> Option<&Prepared> {
        if Arc::ptr_eq(&self.cfg, cfg) {
            return Some(self);
        }
        self.origins.iter().flatten().find_map(|o| o.find(cfg))
    }
}

pub(crate) fn lit_object(py: Python<'_>, l: &Lit) -> PyResult<Py<PyAny>> {
    let torch = || crate::exec::interp::module(py, "torch");
    Ok(match l {
        Lit::None => py.None(),
        Lit::Bool(b) => pyo3::types::PyBool::new(py, *b).to_owned().into_any().unbind(),
        Lit::Int(i) => i.into_pyobject(py)?.into_any().unbind(),
        Lit::Float(bits) => f64::from_bits(*bits).into_pyobject(py)?.into_any().unbind(),
        Lit::Str(x) => x.into_pyobject(py)?.into_any().unbind(),
        Lit::IntList(xs) => pyo3::types::PyList::new(py, xs)?.into_any().unbind(),
        Lit::FloatList(xs) => pyo3::types::PyList::new(py, xs.iter().map(|b| f64::from_bits(*b)))?.into_any().unbind(),
        Lit::BoolList(xs) => pyo3::types::PyList::new(py, xs)?.into_any().unbind(),
        Lit::Dtype(x) | Lit::Layout(x) | Lit::MemoryFormat(x) => torch()?.getattr(x.as_str())?.unbind(),
        Lit::Device(x) => torch()?.getattr("device")?.call1((x.as_str(),))?.unbind(),
    })
}

// torch.ops.<ns>.<op>.<overload>._op for "ns::op.overload" (or "ns::op").
pub(crate) fn resolve_aten(name: &str) -> PyResult<Py<PyAny>> {
    let err = || pyo3::exceptions::PyValueError::new_err(format!("not an operator name: {name}"));
    let (ns, rest) = name.split_once("::").ok_or_else(err)?;
    let (op, overload) = rest.split_once('.').unwrap_or((rest, "default"));
    Python::attach(|py| {
        let ops = crate::exec::interp::module(py, "torch")?.getattr("ops")?;
        Ok(ops.getattr(ns)?.getattr(op)?.getattr(overload)?.getattr("_op")?.unbind())
    })
}

// The classes whose Python operators run as plain aten ops: torch.Tensor and
// nn.Parameter (whose __torch_function__ is disabled), by address: found
// where a function goes onto the executor.
static PLAIN_TENSOR_TYPES: Table<[usize; 2]> = Table::new(|py| {
    let get = |m: &str, n: &str| crate::exec::interp::module(py, m)?.getattr(n).map(|t| t.as_ptr() as usize);
    Ok([get("torch", "Tensor")?, get("torch.nn", "Parameter")?])
});

// The two classes as the engine first saw them (first_seen.rs): the first
// look is the first call of plain_tensors. The classes are found before
// the look (that runs Python code where no function went onto the executor
// yet); the look itself runs none, so that there is one in the process.
static PLAIN_TENSORS: Once<first_seen::Seen> = Once::plain();

fn plain_tensors() -> &'static first_seen::Seen {
    if let Some(seen) = PLAIN_TENSORS.get() {
        return seen;
    }
    let classes = *PLAIN_TENSOR_TYPES.get_or_make();
    PLAIN_TENSORS.get_or_init(|| unsafe { first_seen::Seen::look(classes) })
}

// The two classes, by address: which class an object is OF (the tensor
// key, the rule table's group). Whether the operators of such an object
// are torch's own is plain_tensor_class's to say.
fn plain_tensor_types() -> [usize; 2] {
    plain_tensors().classes
}

// WHETHER A TENSOR'S OPERATORS ARE TORCH'S OWN, the one answer for both
// askers (the guard of a version whose operators the optimizer made aten
// ops: Check::PlainTensor; what a region is traced and entered under:
// ambient.rs region_state): which of the two classes `tp` is (0:
// torch.Tensor, 1: nn.Parameter), and only while that class is as the
// engine first saw it (first_seen.rs says what that is, what it costs and
// what it does not cover).
pub(crate) unsafe fn plain_tensor_class(tp: *mut pyo3::ffi::PyTypeObject) -> Option<usize> {
    plain_tensors().class(tp)
}

// Why the two classes are not as first seen, if they are not: asked where
// a region is traced and where it is entered (ambient.rs region_state),
// and where a visit of an instruction is recorded (effects.rs).
pub(crate) fn plain_tensors_changed() -> Option<&'static str> {
    unsafe { plain_tensors().changed() }
}

/// Why no tensor is in a region for the rest of the process, once a class
/// of plain tensors was changed in a way that ends it (first_seen.rs), or
/// None: what vm.regions says in one row. (Asking is no look.)
#[pyfunction]
pub fn _tensor_classes_changed() -> Option<&'static str> {
    PLAIN_TENSORS.get().and_then(|seen| unsafe { seen.ended() })
}

// The classes of torch that live as long as the process, by address.
fn torch_types<const N: usize>(py: Python<'_>, names: [&str; N]) -> PyResult<[usize; N]> {
    let torch = crate::exec::interp::module(py, "torch")?;
    let mut out = [0; N];
    for (at, name) in out.iter_mut().zip(names) {
        *at = torch.getattr(name)?.as_ptr() as usize;
    }
    Ok(out)
}

// torch.dtype, device, layout, memory_format and Size, by address: the
// classes of rules::Group::TorchConstant.
static TORCH_CONSTANT_TYPES: Table<[usize; 5]> = Table::new(|py| torch_types(py, ["dtype", "device", "layout", "memory_format", "Size"]));

fn torch_constant_types() -> [usize; 5] {
    *TORCH_CONSTANT_TYPES.get_or_make()
}

// torch.Size and torch.device, by address: the two classes of torch whose
// instances a check compares by value (exact.rs).
static TORCH_VALUE_TYPES: Table<[usize; 2]> = Table::new(|py| torch_types(py, ["Size", "device"]));

fn torch_value_types() -> [usize; 2] {
    *TORCH_VALUE_TYPES.get_or_make()
}

pub(crate) unsafe fn is_plain_tensor(obj: *mut pyo3::ffi::PyObject) -> bool {
    plain_tensor_class(pyo3::ffi::Py_TYPE(obj)).is_some()
}

// What a frame of the code runs: the current Cfg, prepared.
pub struct Plan {
    pub prep: Prepared,
    // Where a generator frame resumes, by the code unit its prev_instr points
    // at: each Yield, and RETURN_GENERATOR for a just-created generator. The
    // instr after it is the RESUME's Op::Resume. (block, version, index).
    // Outlining and optimization keep the blocks holding them, so they are all
    // in the top-level Cfg, and a generator suspended under one Plan resumes
    // at the same place under its replacement.
    pub resume: HashMap<u32, (BlockId, usize, usize)>,
    // How many frames are running it, and how many callers are reading it
    // while they build its replacement (see Compiled::plans).
    users: AtomicU32,
}

// Keeps a Plan from being freed while it is read: by the frame that runs
// it, and by a caller across Python code that may let another thread
// replace it and sweep.
struct Using<'a>(&'a Plan);

impl<'a> Using<'a> {
    fn new(plan: &'a Plan) -> Self {
        plan.users.fetch_add(1, Ordering::Relaxed);
        Using(plan)
    }
}

impl Drop for Using<'_> {
    fn drop(&mut self) {
        self.0.users.fetch_sub(1, Ordering::Relaxed);
    }
}

impl Plan {
    // `consts` and `names`: the code's co_consts and co_names.
    fn new(cfg: Cfg, prev: Option<&Plan>, record: bool, pins: Vec<Py<PyAny>>, consts: &Py<PyTuple>, names: &Py<PyTuple>) -> PyResult<Self> {
        let mut resume = HashMap::new();
        let bodies = cfg.block_ids().flat_map(|b| cfg[b].versions.iter().enumerate().map(move |(vi, ver)| (b, vi, ver)));
        for (b, vi, ver) in bodies {
            for (i, v) in ver.body.iter().enumerate() {
                if let Op::Yield
                | Op::Bytecode {
                    opcode: opcodes::RETURN_GENERATOR,
                    ..
                } = &cfg[*v].op
                {
                    if ver.body.get(i + 1).map(|r| &cfg[*r].op) != Some(&Op::Resume) {
                        return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
                            "CFG executor: no RESUME after the resume point at offset {}",
                            cfg[*v].origin * 2
                        )));
                    }
                    resume.insert(cfg[*v].origin, (b, vi, i));
                }
            }
        }
        let mut prep = Prepared::new(Arc::new(cfg), prev.map(|p| &p.prep))?;
        prep.record = record;
        prep.pins.extend(pins);
        if prep.pins.len() != prep.cfg.pins.len() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("CFG executor: a pin has no object"));
        }
        Python::attach(|py| -> PyResult<()> {
            let (consts, names) = (consts.bind(py), names.bind(py));
            prep.consts.0 = consts.iter().map(|o| o.as_ptr()).collect();
            prep.consts.0.extend(prep.cfg.const_pins.iter().map(|p| prep.pins[*p as usize].as_ptr()));
            for n in &prep.cfg.names[names.len()..] {
                prep.extra_names.push(pyo3::types::PyString::intern(py, n).into_any().unbind());
            }
            prep.names.0 = names.iter().map(|o| o.as_ptr()).collect();
            prep.names.0.extend(prep.extra_names.iter().map(|o| o.as_ptr()));
            Ok(())
        })?;
        Ok(Plan { resume, prep, users: AtomicU32::new(0) })
    }
}

// Per-code-object data, cached in co_extra and freed with the code object.
pub struct Compiled {
    // The current Plan, the last of `plans`. Replaced when the Cfg is
    // optimized or a block gets its first region; frames already running
    // keep the Plan they started with. A Plan is freed (see Compiled::sweep)
    // once it is neither the current one nor the first (optimizing again
    // starts from that one), no frame runs it and nothing refers to it by
    // address. Stored under `plans` only, with the push that makes it the
    // last: who frees or replaces a Plan asks `plans` which one is current
    // and never this (what was loaded before the lock may be stale behind
    // it); who runs a frame loads this and counts itself a user of the Plan
    // before anything lets another thread run.
    plan: AtomicPtr<Plan>,
    // The first Plan, the first of `plans`: set once, and no sweep takes
    // it, so it is read under no lock (see Compiled::first).
    first: AtomicPtr<Plan>,
    // Boxed so a Plan doesn't move when the Vec grows or shrinks.
    #[allow(clippy::vec_box)]
    plans: Mutex<Vec<Box<Plan>>>,
    // Whether the code was optimized after its first run (see OPTIMIZE), and
    // how many times its frames returned since.
    auto_optimized: AtomicBool,
    returns: AtomicU32,
    // Whether its frames run on CPython (see _cfg_bypass_cold), and what
    // was seen of them since: whether every frame they run does too
    // (outside the executor), see cold.rs.
    cold: AtomicBool,
    seen: cold::Seen,
    // 0 for a code's own Compiled; one more than its caller's for a clone.
    pub depth: u32,
    pub flags: u32,
    pub consts: Py<PyTuple>,
    pub names: Py<PyTuple>,
    pub qualname: String,
    pub filename: String,
    // (start, end, line) of the code's units, from co_lines.
    pub lines: Vec<(u32, u32, i32)>,
    // The code object's address: with an instr's origin, a call site (see
    // _cfg_opaque_site).
    pub code: usize,
    // For a clone, the call sites that lead to it, outermost first: (the
    // caller's qualname, the call's line). Empty for a code's own Compiled.
    pub path: Vec<(String, i32)>,
    // The origins of the calls a cfg pass made movable when this was last
    // optimized: pure for its callers too (see pure_compiled).
    declared: Mutex<HashSet<u32>>,
    // What a verdict of the optimizer covered of the code (see covered.rs).
    covered: covered::Units,
    // The program that entered the code (see program.rs): whose schedule it
    // is observed, traced, planned and switched cold by. A clone's is its
    // caller's.
    pub program: Arc<program::Program>,
    // For the Compiled co_extra holds: those of the other programs that
    // entered the code (see program::further). Only touched with the GIL held.
    others: ffi::GilCell<Vec<Arc<Compiled>>>,
}

fn code_lines(code: &Bound<'_, PyAny>) -> PyResult<Vec<(u32, u32, i32)>> {
    let mut out = vec![];
    for item in code.call_method0("co_lines")?.try_iter()? {
        let (start, end, line): (u32, u32, Option<i32>) = item?.extract()?;
        out.push((start / 2, end / 2, line.unwrap_or(0)));
    }
    Ok(out)
}

// Every Compiled made (codes' own and clones), for whole-process reports
// (see _cfg_region_stats).
static REGISTRY: Mutex<Vec<std::sync::Weak<Compiled>>> = Mutex::new(Vec::new());

pub(crate) fn register(c: &Arc<Compiled>) {
    let weak = Arc::downgrade(c);
    REGISTRY.locked(|reg| reg.push(weak));
}

pub(crate) fn registered() -> Vec<Arc<Compiled>> {
    REGISTRY.locked(|reg| {
        reg.retain(|w| w.strong_count() > 0);
        reg.iter().filter_map(|w| w.upgrade()).collect()
    })
}

impl Compiled {
    fn new(code: &Bound<'_, PyAny>) -> PyResult<Self> {
        let info = crate::cfg::python::code_info(code)?;
        let outline = OUTLINE.locked(|o| *o);
        let cfg = crate::cfg::build(info, true, outline).map_err(crate::cfg::python::to_pyerr)?;
        left::asked_to_fail(true, || code.getattr("co_qualname")?.extract::<String>())?;
        let consts = code.getattr("co_consts")?.cast_into::<PyTuple>()?.unbind();
        let names = code.getattr("co_names")?.cast_into::<PyTuple>()?.unbind();
        let mut plan = Box::new(Plan::new(cfg, None, true, vec![], &consts, &names)?);
        Ok(Compiled {
            plan: AtomicPtr::new(&mut *plan),
            first: AtomicPtr::new(&mut *plan),
            plans: Mutex::new(vec![plan]),
            auto_optimized: AtomicBool::new(false),
            returns: AtomicU32::new(0),
            cold: AtomicBool::new(false),
            seen: cold::Seen::new(),
            depth: 0,
            flags: code.getattr("co_flags")?.extract()?,
            consts,
            names,
            qualname: code.getattr("co_qualname")?.extract()?,
            filename: code.getattr("co_filename")?.extract()?,
            lines: code_lines(code)?,
            code: code.as_ptr() as usize,
            path: vec![],
            declared: Mutex::new(HashSet::new()),
            covered: covered::Units::default(),
            program: program::current(),
            others: ffi::GilCell::new(vec![]),
        })
    }

    // The source line of code unit `unit` (0 if none).
    pub fn line(&self, unit: u32) -> i32 {
        self.lines.iter().find(|(s, e, _)| *s <= unit && unit < *e).map_or(0, |x| x.2)
    }

    pub fn plan(&self) -> &Plan {
        unsafe { &*self.plan.load(Ordering::Acquire) }
    }

    // The Plan the code was converted to: it lives as long as `self`.
    pub fn first(&self) -> &Plan {
        unsafe { &*self.first.load(Ordering::Relaxed) }
    }

    // Frees the Plans nothing uses any more (see `plan`).
    fn sweep(&self) {
        // What goes is dropped behind the lock: a Plan lets go of objects of
        // the program (locks.rs, rule 1).
        let gone = self.plans.locked(take_out);
        drop(gone);
    }
}

// Takes out of `plans` the Plans nothing uses any more, in order, for the
// caller to drop when it is under the lock no more: every one but the first,
// the last (the current one, as the lock has it: see Compiled::plan), those
// a frame runs or a caller counted itself a user of (see Using), and those
// something refers to by address.
#[allow(clippy::vec_box)]
fn take_out(plans: &mut Vec<Box<Plan>>) -> Vec<Box<Plan>> {
    let last = plans.len() - 1;
    let keeps = |i: usize, p: &Plan| i == 0 || i == last || p.users.load(Ordering::Relaxed) > 0 || p.prep.kept.load(Ordering::Relaxed);
    let (kept, gone) = std::mem::take(plans).into_iter().enumerate().partition::<Vec<_>, _>(|(i, p)| keeps(*i, p));
    *plans = kept.into_iter().map(|(_, p)| p).collect();
    gone.into_iter().map(|(_, p)| p).collect()
}

// How the executor outlines the CFGs it builds (for testing outlining).
static OUTLINE: Mutex<Option<Outline>> = Mutex::new(None);

/// Outline chains of blocks in the CFGs built from now on: None, "merge" or
/// "origin" (see cfg/outline.rs). Code already run keeps its CFG.
#[pyfunction]
#[pyo3(signature = (mode))]
pub fn _set_cfg_outline(mode: Option<&str>) -> PyResult<()> {
    let outline = crate::cfg::python::outline_mode(mode)?;
    OUTLINE.locked(|o| *o = outline);
    Ok(())
}

// Whether optimizing elides calls whose clones' paths can be copied into the
// caller (see cfg/inline.rs). With OPTIMIZE, a code with clones is also
// optimized again (eliding) when its frames have returned ELIDE_AFTER times
// since its first optimization, enough for clones nested MAX_CLONE_DEPTH
// deep to have been made and to have observed.
static ELIDE: AtomicBool = AtomicBool::new(false);
static ELIDE_AFTER: AtomicU32 = AtomicU32::new(10);

/// How many returns after its first optimization a code with clones is
/// optimized again (with elision or regions on).
#[pyfunction]
pub fn _set_cfg_reoptimize_after(n: u32) {
    ELIDE_AFTER.store(n.max(1), Ordering::Relaxed);
}

/// Elide calls of Python functions when optimizing, from what their clones
/// observed (see cfg/inline.rs).
#[pyfunction]
pub fn _set_cfg_elide(on: bool) {
    ELIDE.store(on, Ordering::Relaxed);
}

// Whether the executor optimizes every block of a code's CFG after the first
// time a frame of it returns (for testing the optimizer).
static OPTIMIZE: AtomicBool = AtomicBool::new(false);

/// Optimize every block of each code's CFG after a frame of it first returns.
#[pyfunction]
pub fn _set_cfg_optimize(on: bool) {
    OPTIMIZE.store(on, Ordering::Relaxed);
}

// Whether the executor records side effects and value types (see
// cfg_observed). The optimizer works from them.
pub static RECORD: AtomicBool = AtomicBool::new(true);

/// Turn recording of side effects and value types on or off for executor
/// calls started from now on.
#[pyfunction]
pub fn _set_cfg_record(on: bool) {
    RECORD.store(on, Ordering::Relaxed);
}

unsafe extern "C" fn free_compiled(p: *mut c_void) {
    if !p.is_null() && p != trampoline::mark() && p != compilers::mark() && p != left::mark() {
        drop(Arc::from_raw(p as *const Compiled));
    }
}

// Every Compiled is held by an Arc: co_extra's, or a caller's (a clone).
pub(crate) unsafe fn shared(c: &Compiled) -> Arc<Compiled> {
    Arc::increment_strong_count(c);
    Arc::from_raw(c)
}

pub(crate) fn extra_index() -> isize {
    static INDEX: Once<isize> = Once::plain();
    *INDEX.get_or_init(|| unsafe { PyUnstable_Eval_RequestCodeExtraIndex(free_compiled) })
}

enum Lookup<'a> {
    Compiled(&'a Compiled),
    // A trampoline (see trampoline.rs), run by CPython's evaluator.
    Trampoline,
    // A compiler's code (see compilers.rs), run by CPython's evaluator with
    // every frame it enters.
    Outside,
    // No plan could be made for it (see left.rs), or none can be kept: run
    // by CPython's evaluator. Nothing is pending.
    Left,
    // An error that says nothing of the code (see left::of_the_code) came
    // while its first plan was made: a Python exception is set.
    Error,
}

// The row of a code the executor has no plan for (see left.rs).
fn left_row(code: &Bound<'_, PyAny>, making: bool, why: String) {
    let name = code.getattr("co_qualname").and_then(|n| n.extract::<String>()).unwrap_or_else(|_| "?".into());
    let line = code.getattr("co_firstlineno").and_then(|n| n.extract::<i32>()).unwrap_or(0);
    left::code(name, line, making, why);
}

// The Compiled of the thread's program that `code`'s slot holds or keeps,
// if there is one: nothing is made.
pub(crate) unsafe fn own_compiled<'a>(code: *mut pyo3::ffi::PyObject) -> Option<&'a Compiled> {
    let mut p: *mut c_void = std::ptr::null_mut();
    if PyUnstable_Code_GetExtra(code, extra_index(), &mut p) < 0 {
        pyo3::ffi::PyErr_Clear();
        return None;
    }
    if p.is_null() || p == left::mark() || p == trampoline::mark() || p == compilers::mark() {
        return None;
    }
    let c = program::shown(&*(p as *const Compiled));
    program::is_current(&c.program).then_some(c)
}

// What a code's slot holds, as who_runs is to take it. None: nothing yet.
// A Compiled in the slot is the first program's that entered the code. For
// the thread's program, if that is another, it is the head that keeps that
// program's own (program::further finds or makes it there): a further
// program's Compiled is never put into the slot.
unsafe fn held<'a>(code: *mut pyo3::ffi::PyObject, p: *mut c_void) -> Option<Lookup<'a>> {
    if p.is_null() {
        None
    } else if p == left::mark() {
        Some(Lookup::Left)
    } else if p == trampoline::mark() {
        Some(Lookup::Trampoline)
    } else if p == compilers::mark() {
        Some(Lookup::Outside)
    } else {
        let head = &*(p as *const Compiled);
        Some(if program::is_current(&head.program) { Lookup::Compiled(head) } else { program::further(code, head) })
    }
}

// THE ONE WRITER of a slot that a conversion fills: puts `made` (a Compiled,
// or a mark) into the code's slot if the slot is empty, and gives back what
// the slot holds then. A slot that holds something is never written again:
// CPython frees what a store replaces (free_compiled), and what is there may
// be the Compiled a frame is running. So a Compiled in a slot is freed with
// its code object and at no other time, and a frame holds its code object.
// Nothing runs between the read and the store (two calls of C that run no
// Python code and keep the GIL). Err: the store failed, an exception is set.
unsafe fn settle(code: *mut pyo3::ffi::PyObject, index: isize, made: *mut c_void) -> Result<*mut c_void, ()> {
    let mut there: *mut c_void = std::ptr::null_mut();
    if PyUnstable_Code_GetExtra(code, index, &mut there) < 0 {
        return Err(());
    }
    if !there.is_null() {
        return Ok(there);
    }
    if PyUnstable_Code_SetExtra(code, index, made) < 0 {
        return Err(());
    }
    Ok(made)
}

// The cached Compiled for `code`, converting it on first use. The result lives
// as long as the code object.
// The conversion runs Python code (the repr of each constant: PyObject_Repr
// runs the signal handlers that are pending on the main thread, and the
// collection that is due on any thread, with the finalizers and callbacks of
// the program), so a second conversion of the same code can run to its end
// inside the first: started by that Python code on the same thread, or by
// another thread that got the GIL from it. The slot then holds the second's
// Compiled, frames run it, and the first, which finishes last, takes that one
// and drops its own (see settle).
unsafe fn compiled<'a>(code: *mut pyo3::ffi::PyObject) -> Lookup<'a> {
    let index = extra_index();
    let mut p: *mut c_void = std::ptr::null_mut();
    if index < 0 || PyUnstable_Code_GetExtra(code, index, &mut p) < 0 {
        // Nowhere to keep a plan with the code (the interpreter gave out
        // no slot, or does not hand out what is in it).
        return Python::attach(|py| {
            let why = PyErr::take(py).map_or("the interpreter has no slot left to keep a plan in".to_string(), |e| e.to_string());
            left_row(&Bound::from_borrowed_ptr(py, code), false, why);
            Lookup::Left
        });
    }
    if let Some(found) = held(code, p) {
        return found;
    }
    Python::attach(|py| {
        let code_obj = Bound::from_borrowed_ptr(py, code);
        // Decided before anything is made for the code.
        if compilers::is(&code_obj) {
            if settle(code, index, compilers::mark()).is_err() {
                pyo3::ffi::PyErr_Clear();
            }
            return Lookup::Outside;
        }
        match Compiled::new(&code_obj) {
            Ok(c) => {
                let c = Arc::new(c);
                let mine = Arc::as_ptr(&c) as *mut c_void;
                match settle(code, index, mine) {
                    Ok(there) if there == mine => {
                        register(&c);
                        // The slot's, until the code object dies.
                        std::mem::forget(c);
                        Lookup::Compiled(&*(mine as *const Compiled))
                    }
                    // Another conversion of this code ended first: what it
                    // left is the code's (and, where that is another
                    // program's, the head this thread's program keeps its
                    // own by: see held). This one ran no frame and nothing
                    // else has its address: it goes.
                    Ok(there) => {
                        drop(c);
                        held(code, there).unwrap_or(Lookup::Left)
                    }
                    Err(()) => {
                        drop(c);
                        let e = PyErr::fetch(py);
                        if !left::of_the_code(py, &e) {
                            e.restore(py);
                            return Lookup::Error;
                        }
                        left_row(&code_obj, false, e.to_string());
                        Lookup::Left
                    }
                }
            }
            Err(e) if !left::of_the_code(py, &e) => {
                e.restore(py);
                Lookup::Error
            }
            // Said once, and not tried again for this code (if the mark
            // cannot be kept, it is tried at every entry: the row is one).
            // Not said where another conversion of the code made a plan
            // meanwhile: the code runs that.
            Err(e) => match settle(code, index, left::mark()) {
                Ok(there) if there != left::mark() => held(code, there).unwrap_or(Lookup::Left),
                kept => {
                    if kept.is_err() {
                        pyo3::ffi::PyErr_Clear();
                    }
                    left_row(&code_obj, true, e.to_string());
                    Lookup::Left
                }
            },
        }
    })
}

unsafe fn fail(msg: &str, exc: *mut pyo3::ffi::PyObject) {
    let msg = std::ffi::CString::new(msg).unwrap();
    pyo3::ffi::PyErr_SetString(exc, msg.as_ptr());
}

// Codes (by address) whose frames, and every frame they run, run on CPython
// (see _cfg_skip).
static SKIPPED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static SKIP_ANY: AtomicBool = AtomicBool::new(false);
// Those of SKIPPED that are the region tracer's own (its mode handlers, its
// float subclass): a trace through one of the others is refused.
static SKIPPED_OWN: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Run `f`'s frames, and every frame they run, on CPython, like
/// `torch.compiler.disable`.
#[pyfunction]
#[pyo3(signature = (f, own=false))]
pub fn _cfg_skip(f: &Bound<'_, PyAny>, own: bool) -> PyResult<()> {
    let code = f.getattr("__code__")?;
    let at = code.as_ptr() as usize;
    SKIPPED.locked(|s| s.push(at));
    if own {
        SKIPPED_OWN.locked(|s| s.push(at));
    }
    // Kept alive so the address isn't reused.
    std::mem::forget(code.unbind());
    SKIP_ANY.store(true, Ordering::Relaxed);
    Ok(())
}

// gc.callbacks (the same list object for the process's life), once looked up.
static GC_CALLBACKS: AtomicPtr<pyo3::ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());

// Whether `frame` runs one of gc.callbacks. The collector calls them from
// whatever allocation set it off, so they run outside the executor: neither
// recorded as an effect of the instr that allocated, nor traced into a region.
unsafe fn gc_callback(frame: *mut Frame) -> bool {
    let mut list = GC_CALLBACKS.load(Ordering::Relaxed);
    if list.is_null() {
        // (This is the hook that enters frames: the list is taken from the
        // namespace of the gc module as it is loaded, without an import and
        // without a lookup that could run code. Not loaded, or no list
        // there: no frame is taken for the collector's, and it is asked
        // again at the next frame.)
        let l = crate::exec::interp::loaded_item(c"gc", c"callbacks");
        if l.is_null() || pyo3::ffi::PyList_CheckExact(l) == 0 {
            return false;
        }
        pyo3::ffi::Py_INCREF(l);
        list = l;
        GC_CALLBACKS.store(list, Ordering::Relaxed);
    }
    let n = pyo3::ffi::PyList_GET_SIZE(list);
    if n == 0 {
        return false;
    }
    let func = tr_frame_func(frame);
    (0..n).any(|i| tr_bound_function(pyo3::ffi::PyList_GET_ITEM(list, i)) == func)
}

// Who runs a frame that arrived at the hook.
enum Runs<'a> {
    // _PyEval_EvalFrameDefault, the frame as it arrived; `deep`: with every
    // frame it enters (outside the executor), else those are the
    // executor's again.
    CPython { deep: bool },
    // As CPython { deep: false }, a frame of cold code that is watched
    // (cold.rs).
    Cold(&'a Compiled),
    // A hook the interpreter calls for the events it reports, entered while
    // a region's body is traced: as CPython { deep: true }, and the window
    // of the operator log is paused while it runs.
    Hook,
    // The kernel that PyTorch itself wrote in Python for an operator, while
    // no body is traced (router.rs): _PyEval_EvalFrameDefault, and the
    // frames it enters are asked whether they are PyTorch's own.
    Kernel,
    // An exception is set that came while its code's first plan was made
    // and says nothing of the code (Lookup::Error): the frame raises it.
    Failed,
    Executor { c: &'a Compiled, plan: &'a Plan, start: run::Start, observed: bool },
}

// Lives while a thread is under a frame of a hook of this extension (this
// one, the bytecode printer's), or makes the tables where a function goes
// onto the executor (`ready`); `leave` ends it.
// CPython 3.12 ends a thread that comes back for the GIL after the
// interpreter's finalization began (a daemon thread that slept, waited or
// was switched out under the frame) with pthread_exit, which unwinds the
// thread's stack. The frames of this crate cannot be unwound that way:
// their destructors would let go of references without the GIL, and an
// unwind that left an `extern "C"` function of the crate would end the
// whole process ("panic in a function that cannot unwind"), where plain
// CPython ends the thread alone. So the thread parks for good instead, as
// every such thread does from CPython 3.14 on: it holds nothing of the
// interpreter (take_gil gives the GIL back before it ends the thread) and
// touches nothing of it again, and the process ends without it.
//   - Where the C library runs a thread's cleanup records before it unwinds
//     (glibc: frame_shim.c tr_ends_push), the outermost guard of a thread
//     holds such a record and the thread parks before any frame is unwound.
//   - Else, and for an unwind that is neither a panic of this crate nor the
//     interpreter's (another exit of the thread), the guard's own drop parks
//     it where the unwind reaches the hook's frame; the frames beneath are
//     unwound first.
// A panic of this crate is no such unwind: it goes on and ends the process
// as before.
pub(crate) struct ThreadEnds(*mut c_void);

thread_local! {
    // How many ThreadEnds live on this thread.
    static ENDS: Cell<u32> = const { Cell::new(0) };
}

impl ThreadEnds {
    pub(crate) unsafe fn enter() -> ThreadEnds {
        let depth = ENDS.get();
        ENDS.set(depth + 1);
        ThreadEnds(if depth == 0 { tr_ends_push() } else { std::ptr::null_mut() })
    }

    pub(crate) unsafe fn leave(self) {
        ENDS.set(ENDS.get() - 1);
        tr_ends_pop(self.0);
        std::mem::forget(self);
    }
}

impl Drop for ThreadEnds {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            loop {
                std::thread::park();
            }
        }
    }
}

unsafe extern "C" fn eval_frame(
    tstate: *mut pyo3::ffi::PyThreadState,
    frame: *mut Frame,
    throwflag: c_int,
) -> *mut pyo3::ffi::PyObject {
    let ends = ThreadEnds::enter();
    let result = enter(tstate, frame, throwflag);
    ends.leave();
    result
}

#[inline]
unsafe fn enter(tstate: *mut pyo3::ffi::PyThreadState, frame: *mut Frame, throwflag: c_int) -> *mut pyo3::ffi::PyObject {
    let cpython: EvalFrameFn = std::mem::transmute(PREV_EVAL_FRAME.load(Ordering::Acquire));
    // An exception thrown into the frame (a generator's throw or close) is
    // put aside while the entry decides: what the entry asks must find
    // nothing pending (a question that fails and is forgiven would take the
    // thrown exception with it). It is pending again for whoever runs the
    // frame: `prev` puts it back in front of CPython's loop, and so does
    // the entry where it has decided.
    let thrown = Cell::new(if throwflag != 0 { pyo3::ffi::PyErr_GetRaisedException() } else { std::ptr::null_mut() });
    let throw = || {
        let thrown = thrown.replace(std::ptr::null_mut());
        if !thrown.is_null() {
            pyo3::ffi::PyErr_SetRaisedException(thrown);
        }
    };
    let prev = |tstate, frame, throwflag| {
        throw();
        cpython(tstate, frame, throwflag)
    };
    locks::entering_python();
    // Code of the program entered under a borrow of one of the engine's own
    // cells (cells.rs): it runs as written, with every frame it enters,
    // and the trace in flight gives up. Asked before anything here asks a
    // cell.
    if cells::under() {
        if tr_frame_owned_by_generator(frame) != 0 {
            own::take(frame);
        }
        // (Under a kernel that runs as its operator's own it is the frame
        // that is not PyTorch's own: router.rs.)
        if router::in_flight() {
            router::ended();
        }
        cells::cross();
        return outside_executor(|| prev(tstate, frame, throwflag));
    }
    // A frame entered while the hook decides who runs another (names.rs):
    // one of the hook's own questions ran code. It runs as written too, and
    // the trace in flight gives up, whatever the question was.
    if names::deciding() {
        if tr_frame_owned_by_generator(frame) != 0 {
            own::take(frame);
        }
        if router::in_flight() {
            router::ended();
        }
        names::entered();
        return outside_executor(|| prev(tstate, frame, throwflag));
    }
    // The executor's own empty function, by which CPython's loop handles
    // what the interpreter has pending where the executor looks
    // (trampoline.rs): a collection that is due, a signal, another
    // thread's request for the lock. WHEN something is pending is nothing
    // a run decides, so this frame is told to NOTHING that counts or
    // judges the frames of a run (the witness and the operator log below,
    // foreign.rs, reads.rs FRAMES and floats.rs UNSEEN through who_runs):
    // no instruction entered it and it has no instruction to show. What
    // runs UNDER it (a signal's handler, the finalizer of garbage the
    // collector found, a collection's callback) arrives here as a frame
    // of its own and is asked like any.
    if trampoline::is_breaker(tr_frame_func(frame)) {
        // (The call-list recorder counts how often it was looked.)
        if calls::record::recording() {
            calls::record::frame(frame, true);
        }
        let _under = foreign::InFlight::unjudged();
        return prev(tstate, frame, throwflag);
    }
    let deciding = names::Deciding::start();
    calls::witness::frame_entered();
    oplog::frame_entered();
    // A generator's frame, resumed. The executor's mark on it (see own.rs)
    // is taken whoever runs the frame now.
    let gen_frame = tr_frame_owned_by_generator(frame) != 0;
    let own = gen_frame && own::take(frame);
    // A frame under a trace that no instruction of the traced body called
    // (foreign.rs): the trace is no region.
    if foreign::judged(ACTIVE.get() != 0) {
        foreign::entered(frame);
    }
    if ACTIVE.get() == 0 {
        drop(deciding);
        return prev(tstate, frame, throwflag);
    }
    // A frame entered while a kernel that PyTorch itself wrote in Python
    // runs as its operator's own (router.rs): PyTorch's own too, or the
    // first that is not, which ends that: a traced body's window is
    // abandoned before it runs, and from here every frame is judged as
    // without the kernel. (A hook the interpreter calls for an event while
    // a body is traced is asked of nothing, as under an instruction:
    // who_runs.)
    if router::in_flight() {
        if router::frame_own(frame) {
            drop(deciding);
            let _under = foreign::InFlight::unjudged();
            return prev(tstate, frame, throwflag);
        }
        if gen_frame || !region::tracing() || tr_event_hook(tr_frame_func(frame)) == 0 {
            router::ended();
            if foreign::in_flight(true) {
                foreign::uncalled(frame);
            }
        }
    }
    // A frame inside an instruction in flight that the instruction does
    // not name, and that is neither the executor's own function nor a hook
    // the interpreter itself calls for an event (who_runs), abandons the
    // window before it runs (foreign.rs). Whatever file its code was
    // written in: no code is the trace's own by its name.
    if foreign::in_flight(true) && !foreign::called(frame, gen_frame) && !trampoline::is_own(tr_frame_func(frame)) && (gen_frame || tr_event_hook(tr_frame_func(frame)) == 0) {
        // Not the kernel that torch._native's registry gives an operator,
        // where the dispatcher runs it for an operator of the body's own
        // log and it holds nothing but PyTorch's own (router.rs): that is
        // the operator's. CPython runs it, it is told to no recorder of
        // the trace, and every frame it enters is asked above.
        if router::of_logged_operator(frame) {
            drop(deciding);
            let _kernel = router::kernel(true);
            let _under = foreign::InFlight::unjudged();
            return prev(tstate, frame, throwflag);
        }
        foreign::uncalled(frame);
    }
    let runs = who_runs(tstate, frame, gen_frame, own, throwflag != 0);
    // (A decision that failed raised its own error in the thrown one's
    // place.)
    if matches!(runs, Runs::Failed) {
        pyo3::ffi::Py_XDECREF(thrown.replace(std::ptr::null_mut()));
    } else {
        throw();
    }
    // None of its instructions is told to a traced body's table of floats.
    if matches!(runs, Runs::CPython { .. } | Runs::Cold(_) | Runs::Hook) {
        floats::unseen();
    }
    drop(deciding);
    match runs {
        Runs::CPython { deep: false } => {
            // What this frame enters is its own to call (foreign.rs).
            let _under = foreign::InFlight::unjudged();
            prev(tstate, frame, throwflag)
        }
        Runs::CPython { deep: true } => outside_executor(|| prev(tstate, frame, throwflag)),
        Runs::Cold(c) => {
            // (Held: the frame's end may be the end of its code, and so of
            // the code's own Compiled. A clone is its caller's plan's, and
            // the caller's frame runs that.)
            let held = if c.depth == 0 { c.code as *mut pyo3::ffi::PyObject } else { std::ptr::null_mut() };
            pyo3::ffi::Py_XINCREF(held);
            let before = cold::mark();
            let _under = foreign::InFlight::unjudged();
            // What runs under it is no effect of the instr that entered it.
            let result = effects::unrecorded(|| prev(tstate, frame, throwflag));
            cold::watched(c, before);
            pyo3::ffi::Py_XDECREF(held);
            result
        }
        Runs::Kernel => {
            let _kernel = router::kernel(false);
            let _under = foreign::InFlight::unjudged();
            prev(tstate, frame, throwflag)
        }
        Runs::Hook => {
            // What it runs is none of a traced body's operators.
            let _paused = oplog::pause();
            outside_executor(|| prev(tstate, frame, throwflag))
        }
        Runs::Failed if gen_frame => {
            tr_frame_enter(tstate, frame);
            leave(tstate, frame, gen_frame, run::Outcome::Error)
        }
        Runs::Failed => {
            tr_frame_clear_and_pop(tstate, frame);
            std::ptr::null_mut()
        }
        Runs::Executor { c, plan, start, observed } => {
            if !c.cold.load(Ordering::Relaxed) {
                cold::ran();
                return run_frame(tstate, frame, gen_frame, c, plan, start, observed);
            }
            // Cold code that an audit runs here, or a trace: it is loud as a
            // watched frame is. (Held: see Runs::Cold.)
            let held = shared(c);
            let before = cold::mark();
            let result = run_frame(tstate, frame, gen_frame, c, plan, start, observed);
            cold::watched(&held, before);
            result
        }
    }
}

// Decides who runs `frame` and touches nothing of it. `own`: the executor
// suspended it and nothing has resumed it since; `thrown`: it is resumed
// with an exception. The case nobody listed is CPython's.
unsafe fn who_runs<'a>(tstate: *mut pyo3::ffi::PyThreadState, frame: *mut Frame, gen_frame: bool, own: bool, thrown: bool) -> Runs<'a> {
    let code = tr_frame_code(frame);
    cold::asked();
    // While a region's body is traced the executor runs every frame under
    // it, cold code too, so that what the frames read is recorded (see
    // reads.rs); it neither observes nor optimizes then.
    let tracing = region::tracing();
    if tracing {
        reads::frame_entered();
    }
    // TORCH_RUST_CALLS=shadow, under a run the call-list recorder looks on:
    // a frame runs the first plan of its code on the executor, as under a
    // trace with TORCH_RUST_TRACE_PLAIN, and one that is left to CPython
    // ends the recording (calls/record.rs).
    let shadow = calls::record::recording();
    if shadow {
        calls::record::frame(frame, true);
    }
    // A frame the executor could run is left to CPython for `why`: nothing
    // of what it does is seen, so no trace goes through it.
    let cpython = |why: &str| {
        if shadow {
            calls::record::frame(frame, false);
        }
        if reads::on() {
            let name = Bound::from_borrowed_ptr(Python::assume_attached(), tr_frame_qualname(frame)).to_string();
            reads::refuse(format!("it runs {name}, {why}, which runs on CPython"));
        }
        Runs::CPython { deep: false }
    };
    let at = code as usize;
    if !gen_frame && SKIP_ANY.load(Ordering::Relaxed) && SKIPPED.locked(|s| s.contains(&at)) {
        if shadow {
            calls::record::frame(frame, false);
        }
        if NEXT_CLONE.get().0 == code as usize {
            NEXT_CLONE.set((0, 0, 0));
        }
        if reads::on() && !SKIPPED_OWN.locked(|s| s.contains(&at)) {
            let name = Bound::from_borrowed_ptr(Python::assume_attached(), tr_frame_qualname(frame)).to_string();
            reads::refuse(format!("it runs {name}, which the VM was told to skip"));
        }
        return Runs::CPython { deep: true };
    }
    // The kernel that torch._native's registry gives an operator, where it
    // holds nothing but PyTorch's own, is no code of the program's
    // (router.rs): while no body is traced, CPython runs it and it is no
    // place of its own; every frame it enters is asked in `enter`.
    if !tracing && router::begins(frame) {
        if shadow {
            calls::record::frame(frame, false);
        }
        return Runs::Kernel;
    }
    // What the interpreter runs from wherever something happens is no code
    // of the instr running then: a collection's callback, and, while a
    // region's body is traced, a hook for the events the interpreter
    // reports (the trace's own machinery raises some: it compiles code).
    let hook = !gen_frame && tracing && tr_event_hook(tr_frame_func(frame)) != 0;
    if hook || (!gen_frame && gc_callback(frame)) {
        if shadow {
            calls::record::frame(frame, false);
        }
        // A hook for the interpreter's events (sys.addaudithook) is called
        // by the interpreter, as a profiler or a trace function is: a
        // region runs no instruction, so it raises none of the events its
        // body's instructions raised, under either way of tracing. The
        // trace goes on; what the hook runs is not logged (Runs::Hook).
        if hook {
            return Runs::Hook;
        }
        // What a collection's callback runs is no
        // operator of the traced body's: the body's window is abandoned
        // before it runs.
        if tracing && reads::on() {
            trace_switch::abandon("a callback of the collector ran while its body ran: its operators are none of the body's", false);
        }
        return Runs::CPython { deep: true };
    }
    // A tool set through sys.settrace, sys.setprofile or sys.monitoring is
    // told of what CPython's evaluator runs, and the executor emits no
    // events: a frame that arrives while one is set is CPython's, so the
    // tool is told of it as in eager. (A frame the executor is running when
    // a tool is set runs on to its end; the frames it enters come here.)
    if tr_tracing_active(tstate, frame) != 0 {
        left::tool();
        // The instr that entered it did enter a frame.
        effects::frame_entered(frame, gen_frame);
        return cpython("while a tool is set through sys.settrace, sys.setprofile or sys.monitoring");
    }
    // See own.rs: a generator's frame is the executor's to start with a
    // value sent, and to resume only where the executor itself suspended
    // it. Every other is CPython's, as it arrived.
    if gen_frame && !(if tr_frame_unstarted(frame) != 0 { !thrown } else { own }) {
        // The instr that resumed it did enter a frame.
        effects::frame_entered(frame, gen_frame);
        return cpython("a generator's frame the executor did not suspend");
    }
    let plain = (tracing && trace_plain()) || shadow;
    let pending = NEXT_CLONE.get();
    let cloned = !gen_frame && pending.2 != 0 && pending.0 == code as usize && tr_current_frame(tstate) as usize == pending.1;
    if cloned {
        NEXT_CLONE.set((0, 0, 0));
    }
    let c = if cloned && !plain {
        let clone = &*(pending.2 as *const Compiled);
        // (cold.rs: a full audit runs what the code's own plan holds.)
        let audited = clone.cold.load(Ordering::Relaxed) && clone.program.full_auditing();
        audited.then(|| own_compiled(code)).flatten().filter(|own| !own.cold.load(Ordering::Relaxed)).unwrap_or(clone)
    } else {
        match compiled(code) {
            Lookup::Compiled(c) => c,
            Lookup::Trampoline => {
                if shadow {
                    calls::record::frame(frame, false);
                }
                return Runs::CPython { deep: false };
            }
            Lookup::Outside => {
                if shadow {
                    calls::record::frame(frame, false);
                }
                // A region is no place for what a compiler made or does:
                // its kernels are no operators a trace would see.
                if reads::on() {
                    let name = Bound::from_borrowed_ptr(Python::assume_attached(), tr_frame_qualname(frame)).to_string();
                    reads::refuse(format!("it runs {name}, code of a compiler or of a function transform, which runs on CPython"));
                }
                // The instr that entered it did enter a frame.
                effects::frame_entered(frame, gen_frame);
                return Runs::CPython { deep: true };
            }
            Lookup::Left => {
                // The instr that entered it did enter a frame.
                effects::frame_entered(frame, gen_frame);
                return cpython("code the executor has no plan for");
            }
            Lookup::Error => {
                effects::frame_entered(frame, gen_frame);
                return Runs::Failed;
            }
        }
    };
    // A cold generator's frame resumes on CPython too (the executor suspends
    // frames as CPython does).
    // Once a program's cold code is bypassed, code it first runs after (a
    // bypassed frame's callee, run by its own Compiled) is looked at, and
    // cold too once the program has no look left (cold.rs).
    if !c.cold.load(Ordering::Relaxed) && c.program.bypassed() && !c.auto_optimized.load(Ordering::Relaxed) && !cold::look(c) {
        c.cold.store(true, Ordering::Relaxed);
    }
    // The instr that entered it did enter a frame, whoever runs it.
    effects::frame_entered(frame, gen_frame);
    // (Cold with a look owed: cold no more, the executor's from here.)
    if c.cold.load(Ordering::Relaxed) && !tracing && !shadow && !(!gen_frame && covered::observes(c)) && !cold::owed(c) {
        let deep = cold::deep(c);
        if !cold::audited(c) {
            return if deep { Runs::CPython { deep: true } } else { Runs::Cold(c) };
        }
    }
    if !gen_frame && c.flags & GENERATOR_FLAGS != 0 {
        // Calling a generator function runs only its prologue, up to
        // RETURN_GENERATOR, which creates the generator object (from
        // CPython internals that aren't exported). The executor runs the
        // body when the generator is resumed.
        return Runs::CPython { deep: false };
    }
    // A frame of code that a trace was refused for runs the first plan,
    // which records, so that the next trace finds what it ran judged (see
    // covered.rs).
    // Under TRACE_PLAIN every frame under a traced body runs it too.
    let observed = !tracing && !shadow && !gen_frame && covered::observes(c);
    let plan = if observed || plain { c.first() } else { c.plan() };
    let start = if gen_frame {
        let unit = tr_frame_get_instr(frame) as u32;
        let Some(&(b, ver, i)) = plan.resume.get(&unit) else {
            return cpython("resumed at a place its plan does not resume at");
        };
        run::Start::Resume { b, ver, i, throw: thrown }
    } else {
        run::Start::Entry
    };
    Runs::Executor { c, plan, start, observed }
}

// Runs a frame that is the executor's (see who_runs) on its plan.
unsafe fn run_frame(
    tstate: *mut pyo3::ffi::PyThreadState,
    frame: *mut Frame,
    gen_frame: bool,
    c: &Compiled,
    plan: &Plan,
    start: run::Start,
    observed: bool,
) -> *mut pyo3::ffi::PyObject {
    let (tracing, shadow) = (region::tracing(), calls::record::recording());
    if tr_frame_enter(tstate, frame) < 0 {
        return leave(tstate, frame, gen_frame, run::Outcome::Error);
    }
    let in_instr = tracing && reads::in_instr();
    let mut outcome = {
        let _using = Using::new(plan);
        // (What the frame gives whatever called or resumed it: C code
        // that reads it is asked about it, see reads::frame_gives.)
        reads::frame_begins();
        let outcome = run::run(c, &plan.prep, frame, start);
        reads::frame_gives(match &outcome {
            run::Outcome::Return(v) | run::Outcome::Yield { value: v, .. } => *v,
            _ => std::ptr::null_mut(),
        });
        if !tracing && !shadow {
            cold::ran_traced(c);
        }
        outcome
    };
    // The plan was replaced while the frame ran it (the function was
    // optimized, or a block of it got its first region): it goes with the
    // last frame that runs it.
    if !std::ptr::eq(plan, c.plan()) {
        c.sweep();
    }
    if matches!(outcome, run::Outcome::Return(_)) && OPTIMIZE.load(Ordering::Relaxed) && !OPTIMIZING.get() && !tracing && !shadow {
        let py = Python::assume_attached();
        let mut interrupt = None;
        if !c.auto_optimized.swap(true, Ordering::Relaxed) {
            if let Some(e) = optimize(py, c, None).err().and_then(|e| left::compiled(py, c, e)) {
                interrupt = not_planned(py, e);
            }
            c.sweep();
        } else if (ELIDE.load(Ordering::Relaxed) || c.program.enabled() || PURE_CALLS.load(Ordering::Relaxed))
            && c.returns.fetch_add(1, Ordering::Relaxed) + 1 == ELIDE_AFTER.load(Ordering::Relaxed)
            && !c.plan().prep.clones.is_empty()
        {
            // By now its clones (and theirs) have been optimized and have
            // observed: optimize again, eliding what they allow.
            if let Some(e) = outside_executor(|| optimize_now(py, c, None, true)).err().and_then(|e| left::compiled(py, c, e)) {
                interrupt = not_planned(py, e);
            }
            c.sweep();
        } else if value_reads::again(c) {
            // A trace of its code found an instruction that no region
            // holds after all (value_reads.rs): planned again, its regions
            // end at that instruction. The regions of the plan that goes
            // are told (their places are no part of the new plan), and a
            // bypass of the program's cold code is taken back.
            let before = Using::new(c.plan());
            if let Some(e) = outside_executor(|| optimize_now(py, c, None, true)).err().and_then(|e| left::compiled(py, c, e)) {
                interrupt = not_planned(py, e);
            }
            if !std::ptr::eq(before.0, c.plan()) {
                let cfg = &before.0.prep.cfg;
                cfg.regions.iter().map(|place| &place.variants).chain(cfg.spans.iter().map(|span| &span.state.regions)).for_each(|variants| variants.went());
            }
            warm(&c.program);
            drop(before);
            c.sweep();
        }
        // The program's own exception, taken while its code was planned:
        // the call raises it in place of its result.
        if let (Some(e), run::Outcome::Return(result)) = (interrupt, &outcome) {
            pyo3::ffi::Py_DECREF(*result);
            e.restore(py);
            outcome = run::Outcome::Error;
        }
    }
    if observed {
        covered::observed(c, matches!(outcome, run::Outcome::Return(_)));
    }
    if tracing && matches!(outcome, run::Outcome::Error) {
        raises::left(c);
    }
    cold::frame_over(c);
    // What the frame held is dropped with no instr of the body running
    // (see reads.rs); then the caller's instr goes on.
    let result = leave(tstate, frame, gen_frame, outcome);
    if tracing {
        reads::set_in_instr(in_instr);
    }
    result
}

unsafe fn leave(
    tstate: *mut pyo3::ffi::PyThreadState,
    frame: *mut Frame,
    gen_frame: bool,
    outcome: run::Outcome,
) -> *mut pyo3::ffi::PyObject {
    let result = match outcome {
        run::Outcome::Yield { value, unit } => {
            tr_gen_suspend(tstate, frame, unit as c_int);
            // The executor's to resume, until something else does (own.rs).
            own::suspended(frame);
            return value;
        }
        run::Outcome::Return(v) => v,
        run::Outcome::Error => std::ptr::null_mut(),
        run::Outcome::Leave(_) | run::Outcome::Outer(..) | run::Outcome::Stopped(_) => unreachable!("only an outlined Cfg leaves"),
    };
    if gen_frame {
        tr_gen_exit(tstate, frame);
    } else {
        tr_frame_exit(tstate, frame);
    }
    result
}

// Whether every Python frame entered in this interpreter now comes through
// eval_frame. Needs the GIL.
pub(crate) fn frames_hooked() -> bool {
    unsafe { _PyInterpreterState_GetEvalFrameFunc(pyo3::ffi::PyInterpreterState_Get()) as usize == eval_frame as *const () as usize }
}

// Keeps the eval-frame hook installed without making this thread run its
// frames on the executor.
pub(crate) struct FramesHooked;

impl FramesHooked {
    pub(crate) fn new() -> Self {
        live(true);
        FramesHooked
    }
}

impl Drop for FramesHooked {
    fn drop(&mut self) {
        live(false);
    }
}

pub(crate) struct ExecGuard;

impl ExecGuard {
    pub(crate) fn new() -> Self {
        if ACTIVE.get() == 0 {
            live(true);
        }
        ACTIVE.set(ACTIVE.get() + 1);
        ExecGuard
    }
}

impl Drop for ExecGuard {
    fn drop(&mut self) {
        ACTIVE.set(ACTIVE.get() - 1);
        if ACTIVE.get() == 0 {
            live(false);
        }
    }
}

/// For every block version of every Cfg the executor runs (codes' own and
/// clones, current Plans only) that the optimizer made (blocks with an
/// origin): (qualname, clone depth, block, version, aten
/// ops, pinned calls, other calls, Autograd ops, body length).
#[pyfunction]
pub fn _cfg_region_stats() -> Vec<(String, u32, u32, u32, u32, u32, u32, u32, u32)> {
    let mut out = vec![];
    for c in registered() {
        let cfg = &c.plan().prep.cfg;
        for (b, blk) in cfg.blocks.iter().enumerate() {
            if blk.origin.is_none() {
                continue;
            }
            for (vi, ver) in blk.versions.iter().enumerate() {
                let (mut aten, mut pinned, mut calls, mut ag) = (0, 0, 0, 0);
                for v in &ver.body {
                    match &cfg[*v].op {
                        Op::Aten { .. } => aten += 1,
                        Op::Pinned(_) => pinned += 1,
                        Op::Call { .. } => calls += 1,
                        Op::Autograd(_) | Op::Region(_) => ag += 1,
                        _ => {}
                    }
                }
                out.push((c.qualname.clone(), c.depth, b as u32, vi as u32, aten, pinned, calls, ag, ver.body.len() as u32));
            }
        }
    }
    out
}

/// The CFG the executor runs for `code` (a code object, or a function via
/// `__code__`), with what was observed running it so far: the side effects at
/// each site (Python frames entered, torch ops run) and the type of each value.
/// `clone`: a path of instrs, each with a clone in the one before it (see
/// _cfg_clones), to show that clone's instead.
#[pyfunction]
#[pyo3(signature = (code, effects=true, types=true, clone=vec![]))]
pub fn cfg_observed(code: &Bound<'_, PyAny>, effects: bool, types: bool, clone: Vec<u32>) -> PyResult<String> {
    let c = unsafe { resolve(code, &clone)? };
    let plan = c.plan();
    let mut by_cfg = HashMap::new();
    let mut work = vec![&plan.prep];
    while let Some(p) = work.pop() {
        by_cfg.insert(Arc::as_ptr(&p.cfg), p);
        work.extend(p.origins.iter().flatten());
    }
    let observed = Observed { by_cfg, effects, types };
    Ok(plan.prep.cfg.render_with(false, false, &observed))
}

/// Optimize block `block` of the CFG the executor runs for `code` (a code
/// object, or a function via `__code__`); later calls run the result. See
/// cfg/optimize.rs.
#[pyfunction]
pub fn optimize_block(code: &Bound<'_, PyAny>, block: u32) -> PyResult<()> {
    let c = unsafe { lookup(code)? };
    optimize(code.py(), c, Some(BlockId(block)))
}

/// Specialize the region of the CFG the executor runs for `code` (of the
/// clone at `clone`) that starts at block `block`, along the directions its
/// branches were always seen to go (see cfg/specialize.rs).
#[pyfunction]
#[pyo3(signature = (code, block, clone=vec![]))]
pub fn _specialize(code: &Bound<'_, PyAny>, block: u32, clone: Vec<u32>) -> PyResult<()> {
    use crate::cfg::ir::Builtin;
    use types::{Kind, Konst, Ty};
    let c = unsafe { resolve(code, &clone)? };
    let plan = c.plan();
    let cfg = &plan.prep.cfg;
    let types = unsafe { &*plan.prep.types.get() };
    let mut dirs = HashMap::new();
    for b in cfg.block_ids() {
        if let (Terminator::Branch { cond, .. }, Some(ver)) = (&cfg[b].term, cfg[b].versions.first()) {
            let v = ver.outputs[*cond as usize];
            if let Some([Kind::Bool(Konst::Is(d))]) = types.get(v.idx()).and_then(|s| s.ty.as_ref()).and_then(Ty::kinds) {
                dirs.insert(b, *d);
            }
        }
    }
    // ToBools and Compares of values always seen an exact bool, int, float,
    // str or None.
    let exact_check = |v: ValueId| match types.get(v.idx()).and_then(|s| s.ty.as_ref()).and_then(Ty::kinds) {
        Some([Kind::Bool(_)]) => Some(Check::Exact(Builtin::Bool)),
        Some([Kind::Int(_)]) => Some(Check::Exact(Builtin::Int)),
        Some([Kind::Float]) => Some(Check::Exact(Builtin::Float)),
        Some([Kind::Str(_)]) => Some(Check::Exact(Builtin::Str)),
        Some([Kind::None]) => Some(Check::Value(Lit::None)),
        _ => None,
    };
    let mut exact = HashMap::new();
    for v in cfg.blocks.iter().filter_map(|b| b.versions.first()).flat_map(|ver| &ver.body) {
        // A compare of exact builtins is a bool.
        let compare_of_exact = |a: ValueId| matches!(cfg[a].op, Op::Compare(_)) && cfg[a].args.iter().all(|x| exact_check(*x).is_some());
        if matches!(cfg[*v].op, Op::ToBool) && compare_of_exact(cfg[*v].args[0]) {
            exact.insert(*v, vec![]);
        } else if matches!(cfg[*v].op, Op::ToBool | Op::Compare(_)) {
            if let Some(checks) = cfg[*v].args.iter().map(|a| exact_check(*a)).collect::<Option<Vec<_>>>() {
                exact.insert(*v, checks);
            }
        }
    }
    let mut new = (**cfg).clone();
    let renumbered = crate::cfg::specialize::specialize(&mut new, BlockId(block), &dirs, &exact).map_err(pyo3::exceptions::PyValueError::new_err)?;
    crate::cfg::verify::verify(&new).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("CFG verification failed: {e}")))?;
    swap_plan(c, plan, plan, new, plan.prep.record, vec![], HashMap::new(), |p| unsafe { &mut *p.effects.get() }.renumber_blocks(&renumbered))
}

thread_local! {
    // Set while optimizing, which runs Python code (see in_graph) that
    // mustn't be optimized itself meanwhile.
    static OPTIMIZING: Cell<bool> = const { Cell::new(false) };
}

// Optimizes `block` of c's Cfg, or every block it can (others are left as
// they are), and swaps in the result. Blocks are renumbered, so block-site
// effects move with their blocks.
// Runs outside the executor: the Python code it runs (see is_in_graph) would
// otherwise be recorded as effects of whatever site is running (the call
// whose callee just returned, for the optimization after a first run).
// A plan could not be made, for `e`, which is not of the code. An exception
// that is no Exception (KeyboardInterrupt: a Ctrl-C the interpreter handed
// to Python code that a pass of the plan ran; SystemExit) is the program's:
// it is handed back, to be raised where the program is. Anything else is
// the planner's own failure: it is reported and the program goes on with
// the plan it has.
fn not_planned(py: Python<'_>, e: PyErr) -> Option<PyErr> {
    if e.is_instance_of::<pyo3::exceptions::PyException>(py) {
        e.write_unraisable(py, None);
        return None;
    }
    Some(e)
}

fn optimize(py: Python<'_>, c: &Compiled, block: Option<BlockId>) -> PyResult<()> {
    outside_executor(|| optimize_now(py, c, block, false))
}

/// What the executor holds for the code it ran, as (what, how many): code
/// objects; clones of them (one per call site that entered a Python
/// function, see Prepared::clones); those among both whose frames run on
/// CPython (see _cfg_bypass_cold); the plans of all of these; the instrs of
/// the plans' CFGs, and of the CFGs of their blocks' origins; the bytes of
/// the text every CFG carries (the reprs of the code's constants, its
/// names); and how many entries the lists hold that keep what the executor
/// met by address (see REMEMBERED): the calls of torch.tensor no region
/// makes again, the plans asked for again for one, the codes a trace was
/// refused for.
#[pyfunction]
pub fn _cfg_plan_stats() -> Vec<(&'static str, usize)> {
    fn origins(p: &Prepared) -> usize {
        p.origins.iter().flatten().map(|o| o.cfg.instrs.len() + origins(o)).sum()
    }
    fn text(cfg: &Cfg) -> usize {
        cfg.const_reprs.iter().chain(&cfg.names).chain(&cfg.slot_names).map(|s| s.len() + std::mem::size_of::<String>()).sum()
    }
    let (mut codes, mut clones, mut cold, mut plans, mut instrs, mut in_origins, mut bytes) = (0, 0, 0, 0, 0, 0, 0);
    for c in registered() {
        if c.depth == 0 {
            codes += 1;
        } else {
            clones += 1;
        }
        if c.cold.load(Ordering::Relaxed) {
            cold += 1;
        }
        let (n, i, o, b) = c.plans.locked(|ps| {
            let (mut instrs, mut in_origins, mut bytes) = (0, 0, 0);
            for p in ps.iter() {
                instrs += p.prep.cfg.instrs.len();
                in_origins += origins(&p.prep);
                bytes += text(&p.prep.cfg) + p.prep.origins.iter().flatten().map(|o| text(&o.cfg)).sum::<usize>();
            }
            (ps.len(), instrs, in_origins, bytes)
        });
        plans += n;
        instrs += i;
        in_origins += o;
        bytes += b;
    }
    vec![
        ("code objects", codes),
        ("clones", clones),
        ("cold", cold),
        ("plans", plans),
        ("instrs", instrs),
        ("instrs of origins", in_origins),
        ("bytes of text", bytes),
        ("unlicensed calls", built::remembered()),
        ("unlicensed stores", dropped::remembered()),
        ("plans asked again", value_reads::remembered()),
        ("codes refused for", covered::remembered()),
    ]
}

/// Optimize every code the executor ran (and every clone) again, from what
/// they observed (see _reoptimize). Returns how many were. An exception that
/// is no Exception (KeyboardInterrupt), raised by Python code a pass ran,
/// ends the round and is raised.
#[pyfunction]
pub fn _reoptimize_all(py: Python<'_>) -> PyResult<usize> {
    reoptimize(py, &program::unnamed())
}

// _reoptimize_all for the codes program `of` entered (and their clones):
// a program's round plans no code of another.
pub(crate) fn reoptimize(py: Python<'_>, of: &Arc<program::Program>) -> PyResult<usize> {
    let mut n = 0;
    for c in registered().into_iter().filter(|c| Arc::ptr_eq(&c.program, of)) {
        if !c.auto_optimized.load(Ordering::Relaxed) {
            continue;
        }
        let planned = outside_executor(|| optimize_now(py, &c, None, true));
        // A round doesn't keep the round before.
        c.sweep();
        match planned {
            Ok(()) => n += 1,
            Err(e) => {
                if let Some(e) = left::compiled(py, &c, e) {
                    if !e.is_instance_of::<pyo3::exceptions::PyException>(py) {
                        return Err(e);
                    }
                    if std::env::var_os("TORCH_RUST_REGION_DEBUG").is_some() {
                        eprintln!("reoptimize {}: {e}", c.qualname);
                    }
                }
            }
        }
    }
    Ok(n)
}

/// Run the frames of every code (and clone) the executor ran whose Cfg has no
/// region (of a block or a span) or training version, nor any of its clones'
/// (recursively), on CPython from now on, and of code it hadn't run yet: the
/// executor alone runs Python slower. Returns how many there are. (What is
/// cold is seen again later, and code that was not judged is looked at:
/// cold.rs.)
#[pyfunction]
pub fn _cfg_bypass_cold() -> usize {
    bypass_cold(&program::unnamed())
}

// _cfg_bypass_cold for the codes program `of` entered, and those it first
// enters from now on: no code of another program goes cold by it.
pub(crate) fn bypass_cold(of: &Arc<program::Program>) -> usize {
    of.set_bypassed();
    let codes: Vec<_> = registered().into_iter().filter(|c| Arc::ptr_eq(&c.program, of)).collect();
    cold::judge(&codes, of.enabled())
}

// A plan of a code of program `of` was made again for what a trace found:
// if the program's cold code was bypassed, every code of it is warm again
// (see program.rs `warm`; the bypass is done again by call_with_cfg_execution).
fn warm(of: &Arc<program::Program>) {
    if of.warm() {
        registered().into_iter().filter(|c| Arc::ptr_eq(&c.program, of)).for_each(|c| c.cold.store(false, Ordering::Relaxed));
    }
}

/// Optimize every block of the CFG the executor runs for `code` again, from
/// its unoptimized CFG, with everything observed so far (see reoptimize).
#[pyfunction]
#[pyo3(signature = (code, clone=vec![]))]
pub fn _reoptimize(code: &Bound<'_, PyAny>, clone: Vec<u32>) -> PyResult<()> {
    let c = unsafe { resolve(code, &clone)? };
    let r = outside_executor(|| optimize_now(code.py(), c, None, true));
    c.sweep();
    r
}

// With `again`, starts from the Cfg the code was converted to (the first
// Plan's) instead of the current one, so blocks optimized before can be
// optimized differently. Its value ids are the ones observations are kept
// by; values only later Cfgs had lose theirs, and so do blocks (block sites
// aren't kept in the first Plan's numbering), and the swap drops what the
// current Plan built since (training versions, origins' observations).
fn optimize_now(py: Python<'_>, c: &Compiled, block: Option<BlockId>, again: bool) -> PyResult<()> {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            OPTIMIZING.set(self.0);
        }
    }
    let _reset = Reset(OPTIMIZING.replace(true));
    // A plan is made as the program of its code, wherever the making was
    // asked from (a round of the program runs in front of its door): what
    // it looks up by code is that program's.
    let _as = program::Entered::new(&c.program);
    let current = c.plan();
    // Read until the swap, across Python code that may let another thread
    // replace it.
    let _using = Using::new(current);
    // Plans are boxed, and the first lives as long as c.
    let plan: &Plan = if again { c.first() } else { current };
    if again {
        let n = plan.prep.cfg.instrs.len();
        unsafe {
            (*plan.prep.types.get()).truncate(n);
            (*plan.prep.callees.get()).retain(|v, _| v.idx() < n);
            (*plan.prep.effects.get()).retain(|s| matches!(s, Site::Instr(v) if v.idx() < n));
        }
    }
    let blocks: Vec<BlockId> = match block {
        Some(b) => vec![b],
        None => plan.prep.cfg.block_ids().collect(),
    };
    PURE_DEBUG_CODE.write(|q| *q = format!("{}@{}", c.qualname, c.depth));
    TOP_NARGS.set(arg_slots(&unsafe { Bound::from_borrowed_ptr(py, c.code as *mut pyo3::ffi::PyObject) }));
    TOP_CODE.set(c.code);
    PURE_DEBUG_LINES.write(|l| l.clone_from(&c.lines));
    IMPURE_NOW.write(|m| m.clear());
    let (mut movable, aten, pinnable, nulls) = observed_ops(py, &plan.prep, c.code, &blocks, Some(&current.prep.clones));
    let mut cfg = (*plan.prep.cfg).clone();
    let (mut objects, mut calls) = (HashMap::new(), HashMap::new());
    for (v, (f, call)) in pinnable {
        objects.insert(v, f);
        calls.insert(v, call);
    }
    // Calls whose clone's path can be copied in (only with ELIDE on).
    let mut inlines = HashMap::new();
    let mut el = Elisions { py, cfg: &mut cfg, pins: vec![], objects: HashMap::new(), next_id: 0 };
    if ELIDE.load(Ordering::Relaxed) {
        let consts = c.consts.bind(py).clone();
        let mut sites: Vec<ValueId> = current.prep.clones.keys().copied().filter(|v| v.idx() < plan.prep.cfg.instrs.len()).collect();
        sites.sort();
        for v in sites {
            if let Some(i) = el.inlinee(&plan.prep, &consts, v, &current.prep.clones[&v]) {
                if let Ok(d) = std::env::var("TORCH_RUST_ELIDE_DEBUG") {
                    let q = current.prep.clones[&v].code.bind(py).getattr("co_qualname").map_or("?".into(), |q| q.to_string());
                    if !d.is_empty() && d != "1" && !d.split(',').any(|x| x == q) {
                        continue;
                    }
                    eprintln!("elide: %{} ({q}) elided", v.0);
                }
                movable.insert(v);
                inlines.insert(v, i);
            }
        }
    }
    let (mut pins, inline_objects) = (std::mem::take(&mut el.pins), std::mem::take(&mut el.objects));
    // Generators suspend in their frames, which a region can't replay.
    let spannable = block.is_none() && c.flags & (0x20 | 0x80 | 0x200) == 0;
    let none = HashSet::new();
    let mut found = if SPANS.load(Ordering::Relaxed) && spannable { spans::find(py, &plan.prep, c.code, &movable, &current.prep.clones, &c.qualname, &[], &none) } else { vec![] };
    let hook = CFG_HOOK.locked(|h| h.clone());
    let mut declared = HashSet::new();
    if let Some(hook) = hook.filter(|_| block.is_none()) {
        let view = cfg_view(py, c, &plan.prep, &movable, &found)?;
        let (more, forced, split, writes_said) = cfg_edits(&hook.call1(py, (view,))?.into_bound(py))?;
        if writes_said {
            // A pass spoke of a write of this code (see writes.rs): what
            // may sit in a region is judged again, with that.
            movable = observed_ops(py, &plan.prep, c.code, &blocks, Some(&current.prep.clones)).0;
            movable.extend(inlines.keys().copied());
        }
        let changed = writes_said || !more.is_empty() || !forced.is_empty() || !split.is_empty();
        declared = more.iter().filter_map(|v| plan.prep.cfg.instrs.get(v.idx())).filter(|i| is_call(&i.op)).map(|i| i.origin).collect();
        movable.extend(more);
        if changed && spannable {
            found = spans::find(py, &plan.prep, c.code, &movable, &current.prep.clones, &c.qualname, &forced, &split);
            if !SPANS.load(Ordering::Relaxed) {
                let entries: HashSet<BlockId> = forced.iter().map(|(e, _)| *e).collect();
                found.retain(|f| entries.contains(&f.entry));
            }
        }
    }
    if block.is_none() {
        c.declared.locked(|d| *d = declared);
    }
    // The rows of torch.vm.regions for what this plan leaves not movable.
    IMPURE_NOW.read(|refused| rows::planned(c, &plan.prep, &blocks, &movable, refused, block.is_none()));
    let obs = crate::cfg::optimize::Observed { movable, aten, calls, nulls };
    let (mut pinned, mut elided) = (vec![], vec![]);
    let renumbered = crate::cfg::optimize::optimize_blocks(&mut cfg, &blocks, &obs, &inlines, &mut pinned, &mut elided, block.is_some())
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    cfg.spans = spans::place(&cfg, found, &renumbered, &c.qualname);
    for (id, x, new) in elided {
        if let Some(o) = inline_objects.get(&(id, x)) {
            objects.insert(new, o.clone_ref(py));
        }
    }
    pins.extend(pinned.iter().map(|v| objects[v].clone_ref(py)));
    crate::cfg::verify::verify(&cfg).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("CFG verification failed: {e}")))?;
    left::asked_to_fail(false, || Ok(c.qualname.clone()))?;
    let record = block.is_some() && plan.prep.record;
    let clones = new_clones(py, c, plan, current);
    swap_plan(c, current, plan, cfg, record, pins, clones, |p| unsafe { &mut *p.effects.get() }.renumber_blocks(&renumbered))
}

// Clones for the instrs of `plan`'s top-level blocks that entered a Python
// function directly on every visit (see Prepared::clones), other than those
// `current` has. Generators aren't cloned (a resumed generator frame finds its
// Compiled by code object).
fn new_clones(py: Python<'_>, c: &Compiled, plan: &Plan, current: &Plan) -> HashMap<ValueId, SiteClone> {
    let mut out = HashMap::new();
    if c.depth >= MAX_CLONE_DEPTH {
        return out;
    }
    let prep = &plan.prep;
    let (callees, effects) = unsafe { (&*prep.callees.get(), &*prep.effects.get()) };
    for v in prep.cfg.blocks.iter().flat_map(|b| &b.versions).flat_map(|ver| &ver.body) {
        if current.prep.clones.contains_key(v) {
            continue;
        }
        let Some(f) = callees.get(v).and_then(|c| c.get(py)) else { continue };
        let site = Site::Instr(*v);
        let seqs = effects.get(site);
        let entered = !effects.varies(site)
            && !seqs.is_empty()
            && seqs.iter().all(|(seq, _)| {
                seq.iter().filter(|e| matches!(e, effects::Effect::Frame { how: effects::How::Direct, .. })).count() == 1
            });
        if !entered || unsafe { pyo3::ffi::PyFunction_Check(f.as_ptr()) } == 0 {
            continue;
        }
        let Ok(code) = f.getattr("__code__") else { continue };
        if compilers::is(&code) {
            continue;
        }
        let Ok(mut clone) = Compiled::new(&code) else { continue };
        if clone.flags & GENERATOR_FLAGS != 0 {
            continue;
        }
        clone.depth = c.depth + 1;
        clone.program = c.program.clone();
        clone.path = c.path.iter().cloned().chain([(c.qualname.clone(), c.line(prep.cfg[*v].origin))]).collect();
        let clone = Arc::new(clone);
        register(&clone);
        out.insert(*v, SiteClone { code: code.unbind(), compiled: clone });
    }
    out
}

// Builds the elisions of calls in `cfg` (see cfg/inline.rs): for each call
// with a clone whose observed path can be copied into the caller, its
// Inlinee, with the objects it pins appended to cfg.pins and to `pins`, and
// what the callee's pinned calls pin, by (inlinee id, callee instr), added to
// `objects`. The calls are made movable.
struct Elisions<'a> {
    py: Python<'a>,
    cfg: &'a mut Cfg,
    pins: Vec<Py<PyAny>>,
    objects: HashMap<(usize, ValueId), Py<PyAny>>,
    next_id: usize,
}

impl Elisions<'_> {
    // An object pinned before (by identity) keeps its pin, so reads of it
    // are the same read (see cfg/guard.rs).
    fn pin(&mut self, name: String, obj: Bound<'_, PyAny>) -> u32 {
        let base = self.cfg.pins.len() - self.pins.len();
        if let Some(k) = self.pins.iter().position(|p| p.is(&obj)) {
            return (base + k) as u32;
        }
        self.cfg.pins.push(crate::cfg::ir::Pin { name, path: None });
        self.pins.push(obj.unbind());
        self.cfg.pins.len() as u32 - 1
    }

    fn name(&mut self, n: &str) -> u32 {
        match self.cfg.names.iter().position(|x| x == n) {
            Some(i) => i as u32,
            None => {
                self.cfg.names.push(n.to_string());
                self.cfg.names.len() as u32 - 1
            }
        }
    }

    // `prep`: the caller's (its unoptimized Plan's, whose ids `v` is in);
    // `consts`: its code's co_consts.
    fn inlinee(&mut self, prep: &Prepared, consts: &Bound<'_, PyTuple>, v: ValueId, clone: &SiteClone) -> Option<crate::cfg::inline::Inlinee> {
        let r = self.try_inlinee(prep, consts, v, clone);
        if r.is_none() && std::env::var_os("TORCH_RUST_ELIDE_DEBUG").is_some() {
            let q = clone.code.bind(self.py).getattr("co_qualname").map_or("?".into(), |q| q.to_string());
            eprintln!("elide: %{} ({q}) refused: {}", v.0, ELIDE_WHY.out().unwrap_or_default());
        }
        r
    }

    fn try_inlinee(&mut self, prep: &Prepared, consts: &Bound<'_, PyTuple>, v: ValueId, clone: &SiteClone) -> Option<crate::cfg::inline::Inlinee> {
        use crate::cfg::inline::{Bind, Callable, Inlinee, Site as How};
        use types::{Kind, Konst, Ty};
        let py = self.py;
        let ins = prep.cfg[v].clone();
        let callee = unsafe { &*prep.callees.get() }.get(&v)?;
        let f = callee.get(py)?;
        let code = asked_attr(&f, "__code__")?;
        if !code.is(clone.code.bind(py)) {
            return None;
        }
        let types = unsafe { &*prep.types.get() };
        let kinds = |x: ValueId| types.get(x.idx()).and_then(|s| s.ty.as_ref()).and_then(Ty::kinds);
        let is_class = |x: ValueId, tp: *const pyo3::ffi::PyTypeObject| matches!(kinds(x), Some([Kind::Object(c)]) if c.is(tp));
        // How the instr calls f, how many positional args (counting self) it
        // passes, and the keyword names.
        let (site, npos, kw): (How, usize, Vec<String>) = match (&ins.op, callee.via()?) {
            (Op::Call { kw_names, .. }, via) => {
                let kw: Vec<String> = match kw_names {
                    Some(k) => consts.get_item(*k as usize).ok()?.extract().ok()?,
                    None => vec![],
                };
                let method = ins.args[0] != crate::cfg::ir::NULL && !matches!(kinds(ins.args[0]), Some([Kind::Null]));
                let n = ins.args.len() - 2 + method as usize;
                let callable = match via {
                    effects::Via::Call => Callable::Instance,
                    effects::Via::Callable if method => Callable::Function,
                    effects::Via::Callable if is_class(ins.args[1], &raw const ffi::PyMethod_Type) => Callable::BoundMethod,
                    effects::Via::Callable => Callable::Function,
                    effects::Via::Getattr | effects::Via::Partial => return None,
                };
                let n = n + matches!(callable, Callable::Instance | Callable::BoundMethod) as usize;
                (How::Call { ex: false, method, callable }, n.checked_sub(kw.len())?, kw)
            }
            (Op::Bytecode { opcode: opcodes::CALL_FUNCTION_EX, .. }, via) => {
                let n = match kinds(ins.args[1]) {
                    Some([Kind::Tuple(items)]) => items.len(),
                    _ => return None,
                };
                if ins.args.len() == 3 && !matches!(kinds(ins.args[2]), Some([Kind::Dict(len)]) if *len == types::Interval::exact(0)) {
                    return None;
                }
                let callable = match via {
                    effects::Via::Call => Callable::Instance,
                    effects::Via::Callable if is_class(ins.args[0], &raw const ffi::PyMethod_Type) => Callable::BoundMethod,
                    effects::Via::Callable => Callable::Function,
                    effects::Via::Getattr | effects::Via::Partial => return None,
                };
                let n = n + matches!(callable, Callable::Instance | Callable::BoundMethod) as usize;
                (How::Call { ex: true, method: false, callable }, n, vec![])
            }
            (Op::LoadAttr(n) | Op::LoadMethod(n), effects::Via::Getattr) => {
                let attr = prep.cfg.names[*n as usize].clone();
                let s = pyo3::types::PyString::intern(py, &attr).into_any();
                let site = How::Getattr { name: self.name(&attr), str: self.pin(format!("{attr:?}"), s) };
                (site, 2, vec![])
            }
            _ => return None,
        };
        let attr = |n: &str| code.getattr(n).ok();
        let int = |n: &str| attr(n).and_then(|x| x.extract::<usize>().ok());
        let (argcount, posonly, kwonly) = (int("co_argcount")?, int("co_posonlyargcount")?, int("co_kwonlyargcount")?);
        let flags = int("co_flags")?;
        let (varargs, varkw) = (flags & 0x04 != 0, flags & 0x08 != 0);
        // Cells are fine (they become values); free variables aren't.
        if attr("co_freevars").and_then(|x| x.len().ok()) != Some(0) {
            return None;
        }
        let varnames: Vec<String> = attr("co_varnames")?.extract().ok()?;
        let named = argcount + kwonly;
        if npos > argcount && !varargs {
            return None;
        }
        let mut bind: Vec<Option<Bind>> = (0..named).map(|i| (i < npos).then_some(Bind::Arg(i))).collect();
        for (j, name) in kw.iter().enumerate() {
            let i = varnames[..named].iter().position(|n| n == name).filter(|i| *i >= posonly)?;
            if bind[i].is_some() {
                return None;
            }
            bind[i] = Some(Bind::Arg(npos + j));
        }
        let defaults = f.getattr("__defaults__").ok().filter(|d| !d.is_none());
        let nd = defaults.as_ref().map_or(0, |d| d.len().unwrap_or(0));
        let mut used_defaults = false;
        for (i, slot) in bind.iter_mut().enumerate() {
            if slot.is_none() {
                if !(i < argcount && i + nd >= argcount) {
                    return None;
                }
                let d = defaults.as_ref()?.get_item(i + nd - argcount).ok()?;
                let name = d.repr().map_or("?".into(), |r| r.to_string());
                *slot = Some(Bind::Pin(self.pin(name, d)));
                used_defaults = true;
            }
        }
        let mut bind: Vec<Bind> = bind.into_iter().map(|b| b.expect("bound")).collect();
        if varargs {
            bind.push(Bind::VarArgs(argcount.min(npos)));
        }
        if varkw {
            bind.push(Bind::VarKw);
        }
        let nslots = bind.len() as u32;

        // The callee's path, from what its clone observed.
        let base = clone.compiled.first();
        let bprep = &base.prep;
        let blocks: Vec<BlockId> = bprep.cfg.block_ids().collect();
        let (movable, aten, pinnable, nulls) = observed_ops(py, bprep, clone.compiled.code, &blocks, None);
        let (btypes, beffects) = unsafe { (&*bprep.types.get(), &*bprep.effects.get()) };
        // Reads that ran no Python code and no torch op when observed (an
        // instance's attribute, a dict lookup): fine to copy in, since the
        // copy still does the read (nothing guards the class yet).
        let quiet = |x: ValueId| {
            let site = Site::Instr(x);
            !beffects.varies(site) && beffects.get(site).iter().all(|(seq, _)| seq.is_empty())
        };
        let cfg = bprep.cfg.clone();
        // What a load chain in the callee (a global, then module attributes)
        // gives now, read through f's globals; and the in-graph calls of such
        // a chain that ran nothing observable, which the caller may pin.
        let fglobals = asked_attr(&f, "__globals__")?;
        let fbuiltins = asked_attr(&f, "__builtins__")?;
        // (A global is found for the plan as a load finds it, and only
        // where the engine looks a name up: names.rs.)
        if unsafe { tr_names_asks(fglobals.as_ptr()) == 0 || tr_names_asks(fbuiltins.as_ptr()) == 0 } {
            return None;
        }
        fn resolve<'py>(cfg: &Cfg, x: ValueId, g: &Bound<'py, PyAny>, bi: &Bound<'py, PyAny>) -> Option<Bound<'py, PyAny>> {
            let ins = &cfg[x];
            match ins.op {
                Op::LoadGlobal(n) => {
                    let name = &cfg.names[n as usize];
                    g.get_item(name).ok().or_else(|| bi.get_item(name).ok())
                }
                Op::LoadAttr(n) | Op::LoadMethod(n) => {
                    let m = resolve(cfg, ins.args[0], g, bi)?;
                    m.is_exact_instance_of::<pyo3::types::PyModule>().then_some(())?;
                    asked_attr(&m, cfg.names[n as usize].as_str())
                }
                Op::Project(1) => resolve(cfg, ins.args[0], g, bi),
                _ => None,
            }
        }
        let mut quiet_calls: HashMap<ValueId, crate::cfg::optimize::PinnedCall> = HashMap::new();
        let mut quiet_objects: Vec<(ValueId, Py<PyAny>)> = vec![];
        // Read across the Python code below (see Using).
        let cplan = clone.compiled.plan();
        let _using = Using::new(cplan);
        let cprep = &cplan.prep;
        let deeper = clone.compiled.depth < MAX_CLONE_DEPTH;
        let mut dirs = HashMap::new();
        let mut nested = HashMap::new();
        let mut defined: HashSet<u32> = (0..nslots).collect();
        let mut seen = HashSet::new();
        let mut b = crate::cfg::ir::ENTRY;
        let cconsts = clone.compiled.consts.bind(py).clone();
        loop {
            if !seen.insert(b) {
                return None;
            }
            let blk = &cfg[b];
            let [ver] = &blk.versions[..] else { return None };
            for x in &ver.body {
                let op = &cfg[*x].op;
                let mut nest = |me: &mut Self| match cprep.clones.get(x).filter(|_| deeper) {
                    Some(sub) => match me.inlinee(bprep, &cconsts, *x, sub) {
                        Some(i) => {
                            nested.insert(*x, i);
                            true
                        }
                        None => false,
                    },
                    None => false,
                };
                let ok = match op {
                    Op::Resume | Op::Project(_) | Op::MakeCell { .. } => true,
                    Op::LoadLocal { slot } | Op::LoadLocalChecked { slot } | Op::LoadDeref { slot } => defined.contains(slot),
                    Op::StoreLocal { slot } | Op::StoreDeref { slot } => {
                        defined.insert(*slot);
                        true
                    }
                    Op::Bytecode { opcode: opcodes::BUILD_MAP, arg: 0 } | Op::Bytecode { opcode: opcodes::DICT_MERGE, arg: 1 } => true,
                    Op::LoadAttr(_) | Op::LoadMethod(_) => movable.contains(x) || quiet(*x) || nest(self),
                    Op::LoadGlobal(_) | Op::Const(_) | Op::Binary(_) | Op::Compare(_) | Op::BuildTuple(_) | Op::StoreAttr(_) => movable.contains(x),
                    Op::ToBool | Op::IsNone => movable.contains(x) || quiet(*x),
                    Op::Bytecode { opcode, .. } => {
                        matches!(
                            *opcode,
                            opcodes::UNARY_NEGATIVE | opcodes::UNARY_NOT | opcodes::UNARY_INVERT | opcodes::BINARY_SUBSCR | opcodes::IS_OP | opcodes::CONTAINS_OP | opcodes::BUILD_LIST
                        ) && (movable.contains(x) || quiet(*x))
                            || *opcode == opcodes::CALL_FUNCTION_EX && (movable.contains(x) || nest(self))
                    }
                    Op::Call { .. } => {
                        let a = &cfg[*x].args;
                        let target = resolve(&cfg, a[1], &fglobals, &fbuiltins).filter(|_| a[0] == crate::cfg::ir::NULL || matches!(cfg[a[0]].op, Op::Project(0)));
                        match target {
                            Some(t) if quiet(*x) && is_in_graph(&t) => {
                                let name = asked_attr(&t, "__qualname__").map_or("?".into(), |q| q.to_string());
                                let has_torch_function = is_has_torch_function(&t);
                                quiet_calls.insert(*x, crate::cfg::optimize::PinnedCall { name, args: None, has_torch_function });
                                quiet_objects.push((*x, t.unbind()));
                                true
                            }
                            _ => movable.contains(x) || nest(self),
                        }
                    }
                    _ => false,
                };
                if !ok {
                    if ELIDE_WHY.read(|w| w.is_none()).unwrap_or_default() {
                        why(format!("{:?} %{} in bb{}", op, x.0, b.0));
                    }
                    return None;
                }
            }
            let next = match &blk.term {
                Terminator::Jump(e) => e,
                Terminator::Branch { cond, then, else_ } => {
                    let c = ver.outputs[*cond as usize];
                    let dir = match btypes.get(c.idx()).and_then(|s| s.ty.as_ref()).and_then(Ty::kinds) {
                        Some([Kind::Bool(Konst::Is(d))]) => *d,
                        _ => {
                            why(format!("bb{}'s branch went both ways", b.0));
                            return None;
                        }
                    };
                    dirs.insert(b, dir);
                    if dir { then } else { else_ }
                }
                _ => return None,
            };
            match next {
                Exit::Return(_) => break,
                Exit::Block(e) => b = e.target,
                Exit::Leave(_) => return None,
            }
        }

        let id = self.next_id;
        self.next_id += 1;
        let mut calls = HashMap::new();
        for (x, (obj, call)) in pinnable {
            self.objects.insert((id, x), obj);
            calls.insert(x, call);
        }
        for (x, obj) in quiet_objects {
            self.objects.insert((id, x), obj);
        }
        calls.extend(quiet_calls);
        let function = self.pin(callee.describe(py), f.clone());
        let defaults = if used_defaults {
            let d = defaults.expect("defaults were bound");
            let pin = self.pin("__defaults__".into(), d);
            Some((pin, self.name("__defaults__")))
        } else {
            None
        };
        let globals = self.pin("globals".into(), f.getattr("__globals__").ok()?);
        let builtins = self.pin("builtins".into(), f.getattr("__builtins__").ok()?);
        let mut cs = vec![];
        for k in cconsts.iter() {
            let name = k.repr().map_or("?".into(), |r| r.to_string());
            cs.push(self.pin(name, k));
        }
        let names = [self.name("__func__"), self.name("__self__"), self.name("__call__")];
        let obs = crate::cfg::optimize::Observed { movable: Default::default(), aten, calls, nulls };
        Some(Inlinee { id, obs, cfg, dirs, site, bind, function, defaults, globals, builtins, consts: cs, nested, names })
    }
}

// Makes `cfg`, a changed copy of `base`'s, the Cfg new frames of c run in
// place of `current`'s (usually base). `pins`: what the Cfg's pins beyond
// base's resolve to.
// In two steps. The new Plan is made under no lock: its making runs Python
// code (torch.ops resolves an overload it has not met by Python code, a
// literal imports torch), so other threads run meanwhile, and `current` and
// `base` are counted as used until the end. Then, under the lock, where no
// Python code runs and so nothing comes between: if `current` is still the
// current Plan, `before` changes what the Plans of the code share (it
// renumbers the block sites of `base`'s effects; the table of types grows
// to the new Cfg) and the new Plan becomes the current one; if another
// thread replaced `current` meanwhile, nothing of the code changes: the new
// Plan is dropped (behind the lock) and the caller has the error, as for
// any plan that could not be made.
#[allow(clippy::too_many_arguments)]
fn swap_plan(
    c: &Compiled,
    current: &Plan,
    base: &Plan,
    cfg: Cfg,
    record: bool,
    pins: Vec<Py<PyAny>>,
    clones: HashMap<ValueId, SiteClone>,
    before: impl FnOnce(&Prepared) + Send,
) -> PyResult<()> {
    let _using = (Using::new(current), Using::new(base));
    let mut new = Box::new(Plan::new(cfg, Some(base), record, pins, &c.consts, &c.names)?);
    Python::attach(|py| {
        for (v, cl) in &current.prep.clones {
            new.prep.clones.insert(*v, SiteClone { code: cl.code.clone_ref(py), compiled: cl.compiled.clone() });
        }
    });
    new.prep.clones.extend(clones);
    let (gone, cut, lost) = c.plans.locked(|plans| {
        if !plans.last().is_some_and(|last| std::ptr::eq(&**last, current)) {
            return (vec![], vec![], Some(new));
        }
        before(&base.prep);
        let (types, n) = (unsafe { &mut *new.prep.types.get() }, new.prep.cfg.instrs.len());
        let cut = if types.len() > n { types.split_off(n) } else { vec![] };
        types.resize(n, types::Slot::default());
        c.plan.store(&mut *new, Ordering::Release);
        plans.push(new);
        // The Plans replaced before this one that no frame runs go (see
        // Compiled::plan). The one being replaced stays until the next
        // sweep: the caller still reads it, and so may `base` (both are
        // counted as used here).
        (take_out(plans), cut, None)
    });
    // Dropped behind the lock, as in Compiled::sweep.
    drop((gone, cut));
    match lost {
        None => Ok(()),
        Some(new) => {
            drop(new);
            Err(pyo3::exceptions::PyRuntimeError::new_err("the CFG was optimized concurrently"))
        }
    }
}

// Gives block b of code's Cfg a version running `t` (see autograd.rs), if
// the Cfg is still the one whose Prepared is at `prep`.
pub(crate) fn add_training(c: &Compiled, prep: usize, b: BlockId, checks: Vec<(Option<u32>, Check)>, t: Training) -> PyResult<()> {
    let plan = c.plan();
    // Read again behind the swap (see Using).
    let _using = Using::new(plan);
    if &plan.prep as *const Prepared as usize != prep {
        return Err(pyo3::exceptions::PyRuntimeError::new_err("the CFG changed since the block ran"));
    }
    let mut cfg = (*plan.prep.cfg).clone();
    crate::cfg::partition::add_training_version(&mut cfg, b, checks, t)
        .map_err(|e| pyo3::exceptions::PyNotImplementedError::new_err(format!("no training version for bb{}: {e}", b.0)))?;
    crate::cfg::verify::verify(&cfg).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("CFG verification failed: {e}")))?;
    swap_plan(c, plan, plan, cfg, plan.prep.record, vec![], HashMap::new(), |_| {})?;
    // The blocks keep their ids: those that gave up stay given up.
    let new = &c.plan().prep;
    for (i, flag) in plan.prep.autograd.iter().enumerate() {
        if !flag.load(Ordering::Relaxed) && new.autograd[i].swap(false, Ordering::Relaxed) {
            unsafe { *new.autograd_why[i].get() = (*plan.prep.autograd_why[i].get()).clone() };
        }
    }
    Ok(())
}

// Stops block b of code's Cfg from bootstrapping (it can't get a training
// version), if the Cfg is still the one whose Prepared is at `prep`.
pub(crate) fn no_training(c: &Compiled, prep: usize, b: BlockId, why: String) {
    let plan = c.plan();
    if &plan.prep as *const Prepared as usize == prep {
        plan.prep.autograd[b.idx()].store(false, Ordering::Relaxed);
        unsafe { *plan.prep.autograd_why[b.idx()].get() = Some(why) };
    }
}

// The Cfg whose regions a frame running `prep`'s sees or adds to: c's
// current one, if it is `prep`'s or derives from it by adding regions (which
// leaves the blocks and their other versions as they were).
pub(crate) fn region_cfg(c: &Compiled, prep: usize) -> Option<&Cfg> {
    let plan = c.plan();
    let here = &plan.prep as *const Prepared as usize;
    let lineage = unsafe { &*plan.prep.region_lineage.get() };
    (here == prep || lineage.contains(&prep)).then(|| &*plan.prep.cfg)
}

// The regions of block b of `cfg`, if it has any: what its region version
// (the first) runs.
pub(crate) fn place_of(cfg: &Cfg, b: BlockId) -> Option<&Arc<crate::cfg::ir::Place>> {
    let head = cfg[b].versions.first()?.body.first()?;
    match cfg[*head].op {
        Op::Region(r) => cfg.regions.get(r as usize),
        _ => None,
    }
}

// Gives block b of code's Cfg a region (see region.rs) made from a trace of
// its last version, if the Cfg is the one whose Prepared is at `prep` or
// derives from it by adding regions. The block's first region comes with a
// region version in front of its others, with the guard of the version the
// trace was made from; later ones are added to that version's place, which
// changes no Cfg. Ok(false): the Cfg is another. Then, and with an error,
// the trace is told that it is no region (its row says why); the caller
// switches the block off for an error and not for Ok(false), so a later
// arrival of the block is traced against the plan there is then.
pub(crate) fn add_region(c: &Compiled, prep: usize, b: BlockId, traced: region::Traced) -> PyResult<bool> {
    let func = Python::attach(|py| traced.variant.spec.func.clone_ref(py));
    let added = add_region_to(c, prep, b, traced);
    // A region the plan could not take is none: its trace says so, with
    // why (torch.vm.regions), and lets go of what it read.
    let why = match &added {
        Ok(true) => return added,
        Ok(false) => "the plan changed while the region was traced".to_string(),
        Err(e) => e.to_string(),
    };
    Python::attach(|py| {
        if let Err(e) = outside_executor(|| crate::exec::interp::module(py, "torch._rust_inductor").and_then(|m| m.call_method1("_not_added", (func, why)))) {
            e.write_unraisable(py, None);
        }
    });
    added
}

fn add_region_to(c: &Compiled, prep: usize, b: BlockId, traced: region::Traced) -> PyResult<bool> {
    let plan = c.plan();
    // Read again behind the swap (see Using).
    let _using = Using::new(plan);
    let here = &plan.prep as *const Prepared as usize;
    let lineage = unsafe { &*plan.prep.region_lineage.get() };
    if here != prep && !lineage.contains(&prep) {
        return Ok(false);
    }
    let n = traced.variant.spec.outputs.len();
    if let Some(place) = place_of(&plan.prep.cfg, b) {
        if place.outputs != n {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!("a region of {} has {n} outputs, not {}", place.name, place.outputs)));
        }
        place.variants.push(traced.variant);
        return Ok(true);
    }
    let mut cfg = (*plan.prep.cfg).clone();
    let vi = cfg[b].versions.len() - 1;
    let handler = region_handler(&cfg, b, vi, &|x| listed_manager(&plan.prep, x)).map_err(pyo3::exceptions::PyNotImplementedError::new_err)?;
    let blk = &cfg[b];
    let from = &blk.versions[vi];
    let guard = from.guard.clone();
    let inputs = from.inputs.clone();
    let args: Vec<ValueId> = blk.params.iter().chain(&inputs).copied().collect();
    let origin = from.body.first().map_or(0, |v| cfg[*v].origin);
    let place = crate::cfg::ir::Place { name: traced.variant.spec.name.clone(), outputs: n, variants: Default::default() };
    place.variants.push(traced.variant);
    cfg.regions.push(Arc::new(place));
    let v = cfg.add(Op::Region(cfg.regions.len() as u32 - 1), args, origin);
    let outputs: Vec<ValueId> = (0..n).map(|k| cfg.add(Op::Project(k as u32), vec![v], origin)).collect();
    let mut body = vec![v];
    body.extend(outputs.iter().copied());
    let unwind = match handler {
        crate::cfg::ir::Handler::Propagate => vec![],
        handler => vec![crate::cfg::ir::UnwindSegment { from: 0, handler }],
    };
    cfg[b].versions.insert(0, crate::cfg::ir::Version { guard, body, outputs, unwind, inputs, swapped: vec![] });
    crate::cfg::verify::verify(&cfg).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("CFG verification failed: {e}")))?;
    swap_plan(c, plan, plan, cfg, plan.prep.record, vec![], HashMap::new(), |_| {})?;
    let new = &c.plan().prep;
    for (i, flag) in plan.prep.region_off.iter().enumerate() {
        new.region_off[i].store(flag.load(Ordering::Relaxed), Ordering::Relaxed);
        new.region_later[i].store(plan.prep.region_later[i].load(Ordering::Relaxed), Ordering::Relaxed);
        new.region_owed[i].follow(&plan.prep.region_owed[i]);
        unsafe { *new.region_types[i].get() = (*plan.prep.region_types[i].get()).clone() };
    }
    unsafe { *new.region_lineage.get() = lineage.iter().copied().chain([here]).collect() };
    Ok(true)
}

// Where a raise in a region version of block b (made from version vi) goes:
// the one handler vi's ops raise into, taking only what the block was given.
// A landing block that only stores pending locals and re-raises out of the
// frame counts as propagating (a region's raise leaves those locals stale).
// So does the handler a `with` of the block's own has for its body, where
// the manager is of a listed class (`listed`, of the BEFORE_WITH) and what
// the handler does not suppress leaves the frame (with_exit): it calls the
// manager's __exit__ with the exception and raises it again. The region
// makes no manager and enters none; its trace ran the two functions of the
// manager's class under the rules, as code that leaves nothing behind which
// the region does not leave (rules/managers.rs).
fn region_handler(cfg: &Cfg, b: BlockId, vi: usize, listed: &dyn Fn(ValueId) -> bool) -> Result<crate::cfg::ir::Handler, String> {
    use crate::cfg::ir::{Handler, TermUnwind};
    let blk = &cfg[b];
    let from = &blk.versions[vi];
    let landing = |k: usize| {
        let h = &cfg[blk.handlers[k]];
        h.versions.len() == 1
            && h.versions[0].body.iter().all(|v| matches!(cfg[*v].op, Op::StoreLocal { .. }))
            && matches!(&h.term, Terminator::Reraise { unwind: TermUnwind::Propagate, .. })
    };
    let given = |args: &[ValueId]| args.iter().all(|a| blk.params.contains(a) || from.inputs.contains(a) || a.is_reserved());
    // The bound __exit__ the handler is handed is the one a BEFORE_WITH of
    // this version made, on a manager of a listed class.
    let own_with = |k: usize, args: &[ValueId]| {
        with_exit(cfg, blk.handlers[k]).and_then(|at| args.get(at)).is_some_and(|exit| {
            let made = &cfg[*exit];
            matches!(made.op, Op::Project(0)) && made.args.first().is_some_and(|x| from.body.contains(x) && matches!(cfg[*x].op, Op::Bytecode { opcode: opcodes::BEFORE_WITH, .. }) && listed(*x))
        })
    };
    let mut out: Option<Handler> = None;
    for seg in &from.unwind {
        let h = match &seg.handler {
            Handler::Propagate => Handler::Propagate,
            Handler::Block(k, _) if landing(*k) => Handler::Propagate,
            Handler::Block(k, args) if own_with(*k, args) => Handler::Propagate,
            Handler::Block(_, args) | Handler::Outer(_, args) if given(args) => seg.handler.clone(),
            _ => return Err("it raises into a handler taking values it made".into()),
        };
        match &out {
            Some(o) if *o != h => return Err(format!("its ops raise into several handlers: {o:?} and {h:?}")),
            _ => out = Some(h),
        }
    }
    Ok(out.unwrap_or(Handler::Propagate))
}

// Whether block h is the handler the compiler gives the body of a `with`,
// and what that handler does not suppress leaves the frame. Some(the
// position, among h's explicit params, of the bound __exit__ it calls).
// The handler proper begins with PUSH_EXC_INFO and WITH_EXCEPT_START on one
// of its explicit params; h is that block, or a landing block in front of
// it (stores of pending locals, then the exception raised again into it).
// "Leaves the frame": every block the exception can come to from there,
// by a jump, by the branch not taken when __exit__ returns something true,
// by a raise of the handler's own or by the exception raised again, only
// tests that result, pops the handled exception or stores pending locals,
// and ends by raising out of the frame. None for any other block: a `with`
// inside a `try` or inside another `with` of the frame among them, whose
// handler hands the exception to more code of the frame.
fn with_exit(cfg: &Cfg, h: BlockId) -> Option<usize> {
    use crate::cfg::ir::{Handler, TermUnwind};
    let blk = &cfg[h];
    let [ver] = blk.versions.as_slice() else { return None };
    let explicit = cfg.explicit_params(h);
    let ops: Vec<&Op> = ver.body.iter().map(|v| &cfg[*v].op).collect();
    if let [Op::Bytecode { opcode: opcodes::PUSH_EXC_INFO, .. }, Op::Bytecode { opcode: opcodes::WITH_EXCEPT_START, .. }, ..] = ops.as_slice() {
        let exit = cfg[ver.body[1]].args.first()?;
        let at = explicit.iter().position(|p| p == exit)?;
        // Every block behind the two instructions, each once.
        let (mut seen, mut work) = (HashSet::from([h]), vec![h]);
        while let Some(b) = work.pop() {
            let blk = &cfg[b];
            let [ver] = blk.versions.as_slice() else { return None };
            let own = if b == h { &ver.body[2..] } else { &ver.body[..] };
            let only_leaves = own.iter().all(|v| matches!(cfg[*v].op, Op::ToBool | Op::StoreLocal { .. } | Op::Project(_) | Op::Bytecode { opcode: opcodes::POP_EXCEPT, .. }));
            if !only_leaves || seen.len() > 16 {
                return None;
            }
            let mut next: Vec<BlockId> = ver.unwind.iter().filter_map(|seg| if let Handler::Block(k, _) = &seg.handler { Some(blk.handlers[*k]) } else { None }).collect();
            if ver.unwind.iter().any(|seg| matches!(seg.handler, Handler::Outer(..))) {
                return None;
            }
            match &blk.term {
                Terminator::Jump(Exit::Block(edge)) => next.push(edge.target),
                // (What __exit__ returns is tested once: the branch taken
                // for something true is the one way that stays.)
                Terminator::Branch { else_: Exit::Block(edge), .. } => next.push(edge.target),
                Terminator::Reraise { unwind: TermUnwind::Propagate, .. } => {}
                Terminator::Reraise { unwind: TermUnwind::Block(k, _), .. } => next.push(blk.handlers[*k]),
                _ => return None,
            }
            work.extend(next.into_iter().filter(|b| seen.insert(*b)));
        }
        return Some(at);
    }
    // A landing block in front of the handler proper.
    let Terminator::Reraise { unwind: TermUnwind::Block(k, outs), .. } = &blk.term else { return None };
    if !ops.iter().all(|op| matches!(op, Op::StoreLocal { .. })) || !ver.unwind.is_empty() {
        return None;
    }
    let proper = blk.handlers[*k];
    let begins = cfg[proper].versions.first().and_then(|v| v.body.first()).is_some_and(|v| matches!(cfg[*v].op, Op::Bytecode { opcode: opcodes::PUSH_EXC_INFO, .. }));
    let handed = ver.outputs.get(*outs.get(if begins { with_exit(cfg, proper)? } else { return None })? as usize)?;
    explicit.iter().position(|p| p == handed)
}

// A check a region's trace asks for (torch._rust_inductor._plan), given as a
// tuple (kind, position among the place's args (or a value for global
// checks), ...): the position with the check, or with the object the arg is
// to be.
pub(crate) enum Parsed {
    Check(Option<usize>, Check),
    Is(usize, Py<PyAny>),
}

pub(crate) fn parse_check_tuple(t: &Bound<'_, PyTuple>) -> PyResult<Parsed> {
    let bad = || pyo3::exceptions::PyValueError::new_err(format!("bad check {t}"));
    let kind: String = t.get_item(0)?.extract()?;
    let arg = || -> PyResult<Option<usize>> { Ok(Some(t.get_item(1)?.extract()?)) };
    let (at, check) = match kind.as_str() {
        "grad_enabled" => (None, Check::GradEnabled(t.get_item(1)?.extract()?)),
        "no_torch_function_mode" => (None, Check::NoTorchFunctionMode),
        "no_forward_ad" => (None, Check::NoForwardAD),
        "no_saved_tensor_hooks" => (None, Check::NoSavedTensorHooks),
        "plain_tensor" => (arg()?, Check::PlainTensor),
        "null" => (arg()?, Check::Null),
        // The key the tracer took of the tensor before the body ran: never
        // the tensor's key now (the trace is over, and its body may have
        // changed the key in place). A check without one is no check.
        "tensor" => (arg()?, Check::Tensor(Box::new(t.get_item(3)?.cast::<tensor_key::TensorKey>().map_err(|_| bad())?.get().clone()))),
        "value" => (arg()?, Check::Value(lit(&t.get_item(2)?).ok_or_else(bad)?)),
        "ints" => (arg()?, Check::Ints(t.get_item(2)?.extract()?, t.get_item(3)?.extract()?)),
        "is" => return Ok(Parsed::Is(t.get_item(1)?.extract()?, t.get_item(2)?.unbind())),
        _ => return Err(bad()),
    };
    Ok(Parsed::Check(at, check))
}

/// For coverage reports: what became of each pure block of the CFG the
/// executor runs for `code` with autograd on, as (block, guard misses,
/// status). The status is "trained" (it has a training version), "eligible"
/// (it bootstraps when next run with grad needed), "gave up: why" (its
/// backward couldn't be compiled) or "ineligible: why".
#[pyfunction]
#[pyo3(signature = (code, clone=vec![]))]
pub fn _cfg_autograd_blocks(code: &Bound<'_, PyAny>, clone: Vec<u32>) -> PyResult<Vec<(u32, u32, String)>> {
    let c = unsafe { resolve(code, &clone)? };
    let prep = &c.plan().prep;
    let cfg = &prep.cfg;
    let mut out = vec![];
    for (i, blk) in cfg.blocks.iter().enumerate() {
        if blk.origin.is_none() {
            continue;
        }
        let b = BlockId(i as u32);
        let trained = blk.versions.iter().any(|v| v.body.iter().any(|x| matches!(cfg[*x].op, crate::cfg::ir::Op::Autograd(_))));
        let status = if trained {
            "trained".to_string()
        } else if let Some(why) = autograd::ineligible(cfg, b) {
            format!("ineligible: {why}")
        } else if prep.autograd[i].load(Ordering::Relaxed) {
            "eligible".to_string()
        } else {
            format!("gave up: {}", unsafe { &*prep.autograd_why[i].get() }.as_deref().unwrap_or("?"))
        };
        out.push((i as u32, prep.misses[i].load(Ordering::Relaxed), status));
    }
    Ok(out)
}

/// For testing guards: add checks to the first version of block `block` (which
/// must have an origin to fall back to) of the CFG the executor runs for
/// `code`. Each check is a tuple: ("grad_enabled", bool),
/// ("requires_grad", param, bool), ("tensor", param, example tensor),
/// ("value", param, None | bool | int | float), ("no_forward_ad",),
/// ("no_saved_tensor_hooks",), ("expect", param, bool) (the param is True
/// or False) and ("expect_is", param, object).
#[pyfunction]
pub fn _add_block_checks(code: &Bound<'_, PyAny>, block: u32, checks: Vec<Bound<'_, PyTuple>>) -> PyResult<()> {
    let c = unsafe { lookup(code)? };
    let plan = c.plan();
    let mut cfg = (*plan.prep.cfg).clone();
    let mut pins: Vec<Py<PyAny>> = vec![];
    let b = BlockId(block);
    if b.idx() >= cfg.blocks.len() || cfg[b].origin.is_none() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!("bb{block} has no origin")));
    }
    let bad = |c: &Bound<'_, PyTuple>| pyo3::exceptions::PyValueError::new_err(format!("bad check {c}"));
    for t in &checks {
        let kind: String = t.get_item(0)?.extract()?;
        let params = cfg[b].params.clone();
        let param = || -> PyResult<Option<ValueId>> {
            let i: usize = t.get_item(1)?.extract()?;
            params.get(i).copied().map(Some).ok_or_else(|| bad(t))
        };
        let check = match kind.as_str() {
            "grad_enabled" => (None, Check::GradEnabled(t.get_item(1)?.extract()?)),
            "requires_grad" => (param()?, Check::RequiresGrad(t.get_item(2)?.extract()?)),
            "tensor" => (param()?, Check::Tensor(Box::new(unsafe { tensor_key::TensorKey::of(t.get_item(2)?.as_ptr()) }.ok_or_else(|| bad(t))?))),
            "value" => (param()?, Check::Value(lit(&t.get_item(2)?).ok_or_else(|| bad(t))?)),
            "no_forward_ad" => (None, Check::NoForwardAD),
            "no_saved_tensor_hooks" => (None, Check::NoSavedTensorHooks),
            "expect" => (param()?, Check::Value(Lit::Bool(t.get_item(2)?.extract()?))),
            "expect_is" => {
                let obj = t.get_item(2)?;
                cfg.pins.push(crate::cfg::ir::Pin { name: obj.repr()?.to_string(), path: None });
                pins.push(obj.unbind());
                (param()?, Check::Is(cfg.pins.len() as u32 - 1))
            }
            _ => return Err(bad(t)),
        };
        cfg[b].versions[0].guard.checks.push(check);
    }
    crate::cfg::verify::verify(&cfg).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("CFG verification failed: {e}")))?;
    swap_plan(c, plan, plan, cfg, plan.prep.record, pins, HashMap::new(), |_| {})
}

// A scalar as a Lit (bool before int: bool is an int subclass).
pub(crate) fn lit(o: &Bound<'_, PyAny>) -> Option<Lit> {
    if o.is_none() {
        Some(Lit::None)
    } else if o.is_exact_instance_of::<pyo3::types::PyBool>() {
        Some(Lit::Bool(o.is_truthy().ok()?))
    } else if o.is_exact_instance_of::<pyo3::types::PyInt>() {
        Some(Lit::Int(o.extract().ok()?))
    } else if o.is_exact_instance_of::<pyo3::types::PyFloat>() {
        Some(Lit::Float(o.extract::<f64>().ok()?.to_bits()))
    } else {
        None
    }
}

/// How many times each block of the CFG the executor runs for `code` found
/// no version whose guard held (and ran its origin), since the CFG last
/// changed.
#[pyfunction]
#[pyo3(signature = (code, clone=vec![]))]
pub fn _cfg_misses(code: &Bound<'_, PyAny>, clone: Vec<u32>) -> PyResult<Vec<u32>> {
    let c = unsafe { resolve(code, &clone)? };
    Ok(c.plan().prep.misses.iter().map(|m| m.load(Ordering::Relaxed)).collect())
}

// The instrs of `blocks` that, as observed, run no code that could look at
// the frame or care when a local's old value is released, so they may sit in
// a pure block (see cfg/optimize.rs): roughly what Dynamo would put in a
// graph. Arithmetic, attribute and subscript ops count when their operands
// were only ever builtin scalars, strings, tensors, tuples or lists (or, for
// attributes, modules) and no Python frame was entered there; calls when they
// always called the same function, one Dynamo puts in its graphs. Also returns
// the operators that may be replaced by the aten op they ran: every visit ran
// that one op, the left operand was always a plain tensor (a reflected
// operator's aten args don't follow the operand order) and each operand was
// always a plain tensor or one builtin scalar type. And the movable calls
// whose callee may be pinned, with it: every visit ran one torch op, the same
// one (so a pinned call is like an aten op to autograd). And the values only
// ever seen NULL.
#[allow(clippy::type_complexity)]
fn observed_ops(
    py: Python<'_>,
    prep: &Prepared,
    code: usize,
    blocks: &[BlockId],
    clones: Option<&HashMap<ValueId, SiteClone>>,
) -> (
    HashSet<ValueId>,
    HashMap<ValueId, crate::cfg::optimize::AtenOp>,
    HashMap<ValueId, (Py<PyAny>, crate::cfg::optimize::PinnedCall)>,
    HashSet<ValueId>,
) {
    use crate::cfg::ir::Builtin;
    use crate::cfg::optimize::{Arg, AtenOp, PinnedCall};
    use types::{Kind, Ty};
    let mut aten = HashMap::new();
    let cfg = &prep.cfg;
    // Calls to judge with is_in_graph, which runs Python code (observed by the
    // executor, so not while holding the tables' locks).
    // The last field: whether the call entered the callee's frame (and no
    // other), so the callee must be a leaf (see leaf_ops).
    let mut calls: Vec<(ValueId, Py<PyAny>, Option<Option<Vec<Option<Arg>>>>, bool)> = vec![];
    let mut out = HashSet::new();
    let mut nulls = HashSet::new();
    {
        let types = unsafe { &*prep.types.get() };
        let effects = unsafe { &*prep.effects.get() };
        let callees = unsafe { &*prep.callees.get() };
        let plain = |v: &ValueId, module_ok: bool| match types[v.idx()].ty.as_ref().and_then(Ty::kinds) {
            Some(ks) => ks.iter().all(|k| match k {
                Kind::None
                | Kind::Bool(_)
                | Kind::Int(_)
                | Kind::Float
                | Kind::Str(_)
                | Kind::Tensor(_)
                | Kind::Tuple(_)
                | Kind::VarTuple(_)
                | Kind::List(_) => true,
                Kind::Object(c) => module_ok && c.is(&raw const pyo3::ffi::PyModule_Type),
                _ => false,
            }),
            _ => false,
        };
        let in_range = || blocks.iter().filter(|b| b.idx() < cfg.blocks.len());
        for v in in_range().flat_map(|b| cfg[*b].params.iter().chain(cfg[*b].versions.iter().flat_map(|ver| &ver.body))) {
            if matches!(types[v.idx()].ty.as_ref().and_then(Ty::kinds), Some([Kind::Null])) {
                nulls.insert(*v);
            }
        }
        let bodies = in_range().flat_map(|b| cfg[*b].versions.first());
        let mut memo = HashMap::new();
        for v in bodies.flat_map(|ver| &ver.body) {
            let ins = &cfg[*v];
            let arg = |a: &ValueId| match types[a.idx()].ty.as_ref().and_then(Ty::kinds) {
                Some(ks) => match ks {
                    [Kind::Tensor(t)] if plain_tensor_types().iter().any(|p| t.class().is(*p as *const _) && unsafe { plain_tensor_class(*p as *mut pyo3::ffi::PyTypeObject) }.is_some()) => {
                        Some(Arg::PlainTensor)
                    }
                    [Kind::Int(_)] => Some(Arg::Scalar(Builtin::Int)),
                    [Kind::Float] => Some(Arg::Scalar(Builtin::Float)),
                    [Kind::Bool(_)] => Some(Arg::Scalar(Builtin::Bool)),
                    _ => None,
                },
                _ => None,
            };
            let no_frames = || {
                let site = Site::Instr(*v);
                !effects.varies(site) && effects.get(site).iter().all(|(seq, _)| !seq.iter().any(|e| matches!(e, effects::Effect::Frame { .. })))
            };
            // With pure calls on: a site whose every visit ran only torch ops
            // and frames of pure callees (see pure_site) is movable whatever
            // it is, as long as it writes nothing itself.
            let pure = clones.filter(|_| PURE_CALLS.load(Ordering::Relaxed)).is_some_and(|clones| {
                ins.op.can_raise() && pure_site(py, prep, code, *v, clones, &mut memo)
            });
            // What reads a tensor's value is movable by no rule.
            let ok = pure || value_reads::seen(py, prep, code, *v).is_none() && match &ins.op {
                Op::LoadLocal { .. }
                | Op::LoadLocalChecked { .. }
                | Op::StoreLocal { .. }
                | Op::DeleteLocal { .. }
                | Op::Resume
                | Op::EvalBreaker
                | Op::LoadGlobal(_) => true,
                _ if callees.get(v).is_some_and(|c| c.via() == Some(effects::Via::Callable)) => {
                    let site = Site::Instr(*v);
                    let seqs = effects.get(site);
                    // Every visit entered the callee's frame and nothing else
                    // (what ran inside it is recorded in the callee's own Cfg).
                    let direct = !effects.varies(site)
                        && !seqs.is_empty()
                        && seqs.iter().all(|(seq, _)| matches!(seq.as_slice(), [effects::Effect::Frame { how: effects::How::Direct, .. }]));
                    let tensor_out = arg(v) == Some(Arg::PlainTensor);
                    let args = || tensor_out.then(|| ins.args.iter().skip(2).map(arg).collect());
                    if let (Some(f), true) = (callees[v].get(py), direct) {
                        calls.push((*v, f.unbind(), Some(args()), true));
                    } else if let (Some(f), true) = (callees[v].get(py), no_frames()) {
                        let seqs = effects.get(Site::Instr(*v));
                        let op = |seq: &[effects::Effect]| match seq {
                            [effects::Effect::TorchOp { op, .. }] => Some(op.clone()),
                            _ => None,
                        };
                        let first = seqs.first().and_then(|(seq, _)| op(seq));
                        let one_op = first.is_some() && seqs.iter().all(|(seq, _)| op(seq) == first);
                        // Or ran nothing observable (a predicate): pinnable
                        // too, though its result isn't a tensor.
                        let quiet = !seqs.is_empty() && seqs.iter().all(|(seq, _)| seq.is_empty());
                        // A call is one only of a callable the engine's
                        // own tables have, whatever it ran (see shown.rs).
                        let listed = if one_op { shown::runs_operators(prep, *v, &f) } else { shown::computes(&f) };
                        if !listed || rules::advice_callee(f.as_ptr()).is_err() || first.as_deref().is_some_and(sets_tensor_state) {
                            continue;
                        }
                        calls.push((*v, f.unbind(), (one_op || quiet).then(|| if one_op { args() } else { None }), false));
                    }
                    false
                }
                op if !op.can_raise() => true,
                Op::LoadAttr(_) | Op::LoadMethod(_) => no_frames() && plain(&ins.args[0], true) && shown::asks_unchecked(prep, *v).is_none(),
                // On plain objects, running no Python code.
                Op::StoreAttr(_) => {
                    let objects = matches!(types[ins.args[1].idx()].ty.as_ref().and_then(Ty::kinds), Some(ks) if ks.iter().all(|k| matches!(k, Kind::Object(_))));
                    no_frames() && objects
                }
                Op::Binary(_) | Op::Compare(_) | Op::ToBool | Op::GetIter | Op::Bytecode { .. } => {
                    no_frames() && ins.args.iter().all(|a| plain(a, false)) && !changes_operand(prep, *v)
                }
                _ => false,
            };
            // What a cfg pass left as a boundary sits in no region, nor does
            // what the rule table stops under a trace.
            if ok && rules::advice(&ins.op).is_ok() && !writes::left(code, ins.origin) {
                out.insert(*v);
            }
            let replaceable = matches!(
                ins.op,
                Op::Binary(_)
                    | Op::Compare(_)
                    | Op::Bytecode {
                        opcode: opcodes::UNARY_NEGATIVE | opcodes::UNARY_INVERT,
                        ..
                    }
            );
            if let (true, false, [(seq, _)]) = (replaceable, effects.varies(Site::Instr(*v)), effects.get(Site::Instr(*v))) {
                if let [effects::Effect::TorchOp { op, .. }] = seq.as_slice() {
                    let args: Option<Vec<Arg>> = ins.args.iter().map(arg).collect();
                    if let Some(args) = args.filter(|a| a.first() == Some(&Arg::PlainTensor)) {
                        aten.insert(*v, AtenOp { name: op.clone(), args });
                    }
                }
            }
        }
    }
    let mut in_graph: HashMap<*mut pyo3::ffi::PyObject, bool> = HashMap::new();
    let mut pinnable = HashMap::new();
    for (v, f, pin, entered) in calls {
        if entered && !is_leaf(f.bind(py)) {
            continue;
        }
        if *in_graph.entry(f.as_ptr()).or_insert_with(|| is_in_graph(f.bind(py))) {
            out.insert(v);
            if let Some(args) = pin {
                let attr = |n: &str| f.bind(py).getattr(n).and_then(|a| a.extract::<String>()).ok();
                let name = match (attr("__module__"), attr("__qualname__")) {
                    (Some(m), Some(q)) => format!("{m}.{q}"),
                    (_, q) => q.unwrap_or_else(|| "?".into()),
                };
                let has_torch_function = is_has_torch_function(f.bind(py));
                pinnable.insert(v, (f, PinnedCall { name, args, has_torch_function }));
            }
        }
    }
    (out, aten, pinnable, nulls)
}

// Whether optimizing treats calls (and attribute reads, subscripts, ...)
// whose callees were only ever seen running torch ops (see pure_compiled) as
// movable, so pure blocks span them; their runs are what regions trace.
static PURE_CALLS: AtomicBool = AtomicBool::new(false);
static SPANS: AtomicBool = AtomicBool::new(false);

// torch.vm's cfg passes: called (see cfg_view) on each Cfg about to be
// optimized, returning edits. (Shared: who calls it takes a second holder
// of it under the lock, where no reference count of an object is touched.)
static CFG_HOOK: Mutex<Option<Arc<Py<PyAny>>>> = Mutex::new(None);

/// Call `hook(view)` on each function's CFG before it's optimized (see
/// torch.vm.Cfg); None stops.
#[pyfunction]
#[pyo3(signature = (hook=None))]
pub fn _set_cfg_pass_hook(hook: Option<Py<PyAny>>) {
    // The hook it replaces is let go of behind the lock (locks.rs, rule 1).
    let hook = hook.map(Arc::new);
    let before = CFG_HOOK.locked(|h| std::mem::replace(h, hook));
    drop(before);
}

// Callables a region trace records as one graph node calling them, rather
// than tracing what they do (see torch.vm.Cfg.merge_across), by address.
static OPAQUE: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static OPAQUE_ANY: AtomicBool = AtomicBool::new(false);

/// Record calls of `f` in region traces as one node calling it (`on`), or
/// stop.
#[pyfunction]
pub fn _cfg_opaque(f: &Bound<'_, PyAny>, on: bool) {
    let p = f.as_ptr() as usize;
    OPAQUE.locked(|o| {
        o.retain(|x| *x != p);
        if on {
            o.push(p);
        }
        OPAQUE_ANY.store(!o.is_empty(), Ordering::Relaxed);
    });
}

#[inline]
pub(crate) fn opaque(f: *mut pyo3::ffi::PyObject) -> bool {
    let at = f as usize;
    OPAQUE_ANY.load(Ordering::Relaxed) && OPAQUE.locked(|o| o.contains(&at))
}

// Call sites a region trace records as one node calling their callee, by
// (code object address, code unit): only that call, not every call of the
// same callee.
static OPAQUE_SITES: Mutex<Vec<(usize, u32)>> = Mutex::new(Vec::new());
static OPAQUE_SITES_ANY: AtomicBool = AtomicBool::new(false);

/// Record the call at code unit `origin` of code object `code` (the `code`
/// and an instr's `origin` in a cfg view) in region traces as one node
/// calling its callee (`on`), or stop.
#[pyfunction]
pub fn _cfg_opaque_site(code: usize, origin: u32, on: bool) {
    OPAQUE_SITES.locked(|o| {
        o.retain(|x| *x != (code, origin));
        if on {
            o.push((code, origin));
        }
        OPAQUE_SITES_ANY.store(!o.is_empty(), Ordering::Relaxed);
    });
}

#[inline]
pub(crate) fn opaque_site(code: usize, origin: u32) -> bool {
    OPAQUE_SITES_ANY.load(Ordering::Relaxed) && OPAQUE_SITES.locked(|o| o.contains(&(code, origin)))
}

// What a cfg pass sees of c's Cfg as observed (see torch.vm.Cfg): its
// blocks, their instrs (op, args, line, effects, type, callee, whether
// movable) and the spans found.
fn cfg_view<'py>(py: Python<'py>, c: &Compiled, prep: &Prepared, movable: &HashSet<ValueId>, found: &[spans::Found]) -> PyResult<Bound<'py, PyDict>> {
    use pyo3::types::PyList;
    let cfg = &prep.cfg;
    let effects = unsafe { &*prep.effects.get() };
    let types = unsafe { &*prep.types.get() };
    let callees = unsafe { &*prep.callees.get() };
    let view = PyDict::new(py);
    view.set_item("qualname", &c.qualname)?;
    view.set_item("filename", &c.filename)?;
    view.set_item("code", c.code)?;
    view.set_item("path", c.path.clone())?;
    let blocks = PyList::empty(py);
    let instrs = PyDict::new(py);
    for b in cfg.block_ids() {
        let blk = &cfg[b];
        if blk.removed {
            continue;
        }
        let body: Vec<ValueId> = blk.versions.first().map_or(vec![], |v| v.body.clone());
        let seen = body.iter().any(|v| types.get(v.idx()).is_some_and(|t| t.ty.is_some()));
        let d = PyDict::new(py);
        d.set_item("id", b.0)?;
        d.set_item("params", cfg.explicit_params(b).iter().map(|p| p.0).collect::<Vec<_>>())?;
        d.set_item("instrs", body.iter().map(|v| v.0).collect::<Vec<_>>())?;
        d.set_item("succs", blk.term.successors().iter().map(|s| s.0).collect::<Vec<_>>())?;
        let term = match &blk.term {
            Terminator::Jump(Exit::Return(_)) => "return",
            Terminator::Jump(_) => "jump",
            Terminator::Branch { .. } => "branch",
            Terminator::Raise { .. } | Terminator::Reraise { .. } => "raise",
            Terminator::Unreachable => "unreachable",
        };
        d.set_item("term", term)?;
        d.set_item("seen", seen || body.is_empty())?;
        blocks.append(d)?;
        for v in &body {
            let ins = &cfg[*v];
            let i = PyDict::new(py);
            i.set_item("block", b.0)?;
            i.set_item("op", cfg.op_text(*v))?;
            i.set_item("kind", format!("{:?}", ins.op).split([' ', '(', '{']).next().unwrap_or(""))?;
            i.set_item("args", ins.args.iter().map(|a| a.0).collect::<Vec<_>>())?;
            i.set_item("line", c.line(ins.origin))?;
            i.set_item("origin", ins.origin)?;
            i.set_item("movable", movable.contains(v))?;
            i.set_item("why", IMPURE_NOW.read(|m| m.get(&(prep as *const Prepared as usize, v.0)).cloned()).unwrap_or_default())?;
            let mut seq: Vec<String> = vec![];
            for (visit, _) in effects.get(Site::Instr(*v)) {
                for e in visit {
                    let e = e.to_string();
                    if !seq.contains(&e) {
                        seq.push(e);
                    }
                }
            }
            i.set_item("effects", seq)?;
            i.set_item("varies", effects.varies(Site::Instr(*v)))?;
            i.set_item("type", types.get(v.idx()).and_then(|t| t.ty.as_ref()).map(|t| t.to_string()))?;
            i.set_item("callee", callees.get(v).and_then(|f| f.get(py)))?;
            let write = writes::view(py, prep, c.code, *v);
            i.set_item("write", write.map(|w| w.0))?;
            i.set_item("taken", write.is_some_and(|w| w.1))?;
            instrs.set_item(v.0, i)?;
        }
    }
    view.set_item("blocks", blocks)?;
    view.set_item("instrs", instrs)?;
    let spans = PyList::empty(py);
    for f in found {
        spans.append((f.entry.0, f.exit.map(|x| x.0)))?;
    }
    view.set_item("spans", spans)?;
    Ok(view)
}

// The edits a cfg pass returned: instrs to make movable, spans to make
// (entry, exit), blocks no span may hold, and whether it spoke of a write
// (which it has told writes.rs).
#[allow(clippy::type_complexity)]
fn cfg_edits(edits: &Bound<'_, PyAny>) -> PyResult<(Vec<ValueId>, Vec<(BlockId, Option<BlockId>)>, HashSet<BlockId>, bool)> {
    if edits.is_none() {
        return Ok((vec![], vec![], HashSet::new(), false));
    }
    let movable: Vec<u32> = edits.get_item("movable")?.extract()?;
    let spans: Vec<(u32, Option<u32>)> = edits.get_item("spans")?.extract()?;
    let split: Vec<u32> = edits.get_item("split")?.extract()?;
    let writes = edits.get_item("writes").is_ok_and(|w| w.len().is_ok_and(|n| n > 0));
    Ok((
        movable.into_iter().map(ValueId).collect(),
        spans.into_iter().map(|(e, x)| (BlockId(e), x.map(BlockId))).collect(),
        split.into_iter().map(BlockId).collect(),
        writes,
    ))
}

/// Find spans when optimizing (see cfg::ir::Span): stretches of blocks, across
/// branches and loops, run as one region.
#[pyfunction]
pub fn _set_cfg_spans(on: bool) {
    SPANS.store(on, Ordering::Relaxed);
}

/// Treat calls of pure Python code as movable when optimizing (see
/// pure_compiled), so pure blocks (and regions) span them.
#[pyfunction]
pub fn _set_cfg_pure_calls(on: bool) {
    PURE_CALLS.store(on, Ordering::Relaxed);
}

// Callables whose calls are taken as pure whatever they were seen doing (see
// vm.passes.PureCalls's `pure`). Held, so that an address stays its callable's.
static USER_PURE: Mutex<Vec<Py<PyAny>>> = Mutex::new(Vec::new());
static USER_PURE_ANY: AtomicBool = AtomicBool::new(false);

/// Take every call of these callables (functions, builtins, classes) as one
/// that only computes: movable, and pure for the callers of the code it is
/// in, without looking at what its runs did.
#[pyfunction]
pub fn _set_cfg_pure_callables(fs: Vec<Py<PyAny>>) {
    // What it replaces is let go of behind the lock (locks.rs, rule 1).
    let before = USER_PURE.locked(|held| {
        USER_PURE_ANY.store(!fs.is_empty(), Ordering::Relaxed);
        std::mem::replace(held, fs)
    });
    drop(before);
}

pub(crate) fn user_pure(f: *mut pyo3::ffi::PyObject) -> bool {
    let at = f as usize;
    USER_PURE_ANY.load(Ordering::Relaxed) && USER_PURE.locked(|held| held.iter().any(|x| x.as_ptr() as usize == at))
}

// Whether reading a CPU tensor's value (.item() of a step count) may sit in a
// region: torch.vm's traces make the value a graph node, and refuse a trace
// that branches on it.
static SCALAR_READS: AtomicBool = AtomicBool::new(false);

/// Let reads of CPU tensors' values sit in regions (see impure_op).
#[pyfunction]
pub fn _set_cfg_scalar_reads(on: bool) {
    SCALAR_READS.store(on, Ordering::Relaxed);
}

/// A tree arg a region reads (exact lists, tuples and dicts, and registered
/// pytree nodes, of tensors and immutable values), checked as the guard
/// checks a tensor arg: the same structure, dict keys and pytree contexts,
/// each tensor's key (exec/tensor_key.rs), and each value, key and context
/// by exec/exact.rs (the same object, or exactly its class and its bits).
#[pyclass(frozen)]
pub struct TreeChecks {
    root: TreeNode,
    keys: Vec<tensor_key::TensorKey>,
}

enum TreeNode {
    List(Vec<TreeNode>),
    Tuple(Vec<TreeNode>),
    Dict(Vec<(Py<PyAny>, TreeNode)>),
    Tensor(usize),
    // An int, bool, str, bytes, None or torch.Size: by exact::same.
    Value(Py<PyAny>),
    // A registered pytree node of exactly this type, flattened by its
    // flatten_fn to children and a context equal to this one.
    Pytree { ty: Py<pyo3::types::PyType>, flatten: Py<PyAny>, context: Py<PyAny>, kids: Vec<TreeNode> },
}

impl TreeChecks {
    fn build(&mut self, x: &Bound<'_, PyAny>) -> PyResult<TreeNode> {
        use pyo3::types::{PyList, PyTuple};
        if let Ok(l) = x.cast_exact::<PyList>() {
            return Ok(TreeNode::List(l.iter().map(|y| self.build(&y)).collect::<PyResult<_>>()?));
        }
        if let Ok(t) = x.cast_exact::<PyTuple>() {
            return Ok(TreeNode::Tuple(t.iter().map(|y| self.build(&y)).collect::<PyResult<_>>()?));
        }
        if let Ok(d) = x.cast_exact::<PyDict>() {
            return Ok(TreeNode::Dict(d.iter().map(|(k, v)| Ok((k.unbind(), self.build(&v)?))).collect::<PyResult<_>>()?));
        }
        if x.is_none() || is_value_type(x) {
            return Ok(TreeNode::Value(x.clone().unbind()));
        }
        if x.extract::<&crate::bindings::ffi::Tensor>().is_err() {
            let py = x.py();
            let nodes = crate::exec::interp::module(py, "torch.utils._pytree")?.getattr("SUPPORTED_NODES")?;
            if let Some(node) = nodes.cast::<PyDict>()?.get_item(x.get_type())? {
                let flatten = node.getattr("flatten_fn")?;
                let (children, context): (Bound<'_, PyAny>, Bound<'_, PyAny>) = flatten.call1((x,))?.extract()?;
                let kids = children.try_iter()?.map(|y| self.build(&y?)).collect::<PyResult<_>>()?;
                return Ok(TreeNode::Pytree { ty: x.get_type().unbind(), flatten: flatten.unbind(), context: context.unbind(), kids });
            }
        }
        // Anything else has no key: no TreeChecks, and the Python walk decides.
        let key = unsafe { tensor_key::TensorKey::of(x.as_ptr()) };
        self.keys.push(key.ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("a leaf that is no plain strided tensor"))?);
        Ok(TreeNode::Tensor(self.keys.len() - 1))
    }

    fn walk<'py>(&self, node: &TreeNode, x: &Bound<'py, PyAny>, out: &mut Vec<Bound<'py, PyAny>>) -> bool {
        use pyo3::types::{PyList, PyTuple};
        match node {
            TreeNode::List(kids) => x.cast_exact::<PyList>().is_ok_and(|l| l.len() == kids.len() && l.iter().zip(kids).all(|(y, k)| self.walk(k, &y, out))),
            TreeNode::Tuple(kids) => x.cast_exact::<PyTuple>().is_ok_and(|t| t.len() == kids.len() && t.iter().zip(kids).all(|(y, k)| self.walk(k, &y, out))),
            TreeNode::Dict(kids) => x.cast_exact::<PyDict>().is_ok_and(|d| {
                d.len() == kids.len() && d.iter().zip(kids).all(|((k, v), (want, kid))| (unsafe { exact::same(k.as_ptr(), want.as_ptr()) }) && self.walk(kid, &v, out))
            }),
            TreeNode::Tensor(i) => {
                let ok = unsafe { self.keys[*i].holds(x.as_ptr()) };
                if ok {
                    out.push(x.clone());
                }
                ok
            }
            TreeNode::Value(want) => unsafe { exact::same(x.as_ptr(), want.as_ptr()) },
            TreeNode::Pytree { ty, flatten, context, kids } => {
                x.get_type().is(ty)
                    && flatten.bind(x.py()).call1((x,)).and_then(|r| r.extract::<(Bound<'py, PyAny>, Bound<'py, PyAny>)>()).is_ok_and(|(children, ctx)| {
                        (unsafe { exact::same(ctx.as_ptr(), context.as_ptr()) })
                            && children.len().is_ok_and(|n| n == kids.len())
                            && children.try_iter().is_ok_and(|it| it.zip(kids).all(|(y, k)| y.is_ok_and(|y| self.walk(k, &y, out))))
                    })
            }
        }
    }
}

// Whether x's type is exactly one TreeNode::Value takes (not a subclass).
fn is_value_type(x: &Bound<'_, PyAny>) -> bool {
    use pyo3::types::{PyBool, PyBytes, PyInt, PyString};
    x.is_exact_instance_of::<PyInt>()
        || x.is_exact_instance_of::<PyBool>()
        || x.is_exact_instance_of::<PyString>()
        || x.is_exact_instance_of::<PyBytes>()
        || x.get_type().qualname().is_ok_and(|q| q == "Size") && x.get_type().module().is_ok_and(|m| m == "torch")
}

#[pymethods]
impl TreeChecks {
    #[new]
    fn new(example: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut c = TreeChecks { root: TreeNode::Tuple(vec![]), keys: vec![] };
        c.root = c.build(example)?;
        Ok(c)
    }

    /// Whether matching runs no Python code: no registered pytree node (its
    /// flatten function is Python), and no dict key that isn't a plain
    /// value. Such a check can be asked before a region is entered (see
    /// region.rs's Quick).
    #[getter]
    fn quick(&self, py: Python<'_>) -> bool {
        fn plain(py: Python<'_>, node: &TreeNode) -> bool {
            match node {
                TreeNode::List(kids) | TreeNode::Tuple(kids) => kids.iter().all(|k| plain(py, k)),
                TreeNode::Dict(kids) => kids.iter().all(|(key, k)| (key.bind(py).is_none() || is_value_type(key.bind(py))) && plain(py, k)),
                TreeNode::Tensor(_) | TreeNode::Value(_) => true,
                TreeNode::Pytree { .. } => false,
            }
        }
        plain(py, &self.root)
    }

    /// The tensors in `x`, in order, if it matches; else None.
    fn leaves<'py>(&self, py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, pyo3::types::PyList>>> {
        let mut out = Vec::with_capacity(self.keys.len());
        if !self.walk(&self.root, x, &mut out) {
            return Ok(None);
        }
        Ok(Some(pyo3::types::PyList::new(py, out)?))
    }
}

impl TreeChecks {
    // Whether `x` matches (see leaves).
    pub(crate) fn passes(&self, x: &Bound<'_, PyAny>) -> bool {
        self.walk(&self.root, x, &mut Vec::with_capacity(self.keys.len()))
    }
}

// Torch ops a pure callee mustn't run: they read a tensor's value into
// Python (so the path taken may depend on it; with SCALAR_READS, only a
// GPU tensor's, which also syncs), or are collectives. `args` as recorded:
// a tensor not on the CPU shows its device after an @.
fn impure_op(op: &str, args: &str) -> bool {
    if SCALAR_READS.load(Ordering::Relaxed) && matches!(op, "aten::_local_scalar_dense" | "aten::item") && !args.contains('@') {
        return false;
    }
    matches!(
        op,
        "aten::_local_scalar_dense" | "aten::is_nonzero" | "aten::item" | "aten::equal" | "aten::allclose" | "aten::_assert_async" | "aten::_assert_async.msg"
    ) || op.starts_with("c10d::")
        || sets_tensor_state(op)
        || op.starts_with("_c10d_functional::")
        || op.starts_with("aten::_local_scalar_dense")
        || op.starts_with("aten::is_nonzero")
}

// Torch ops that change of a tensor what no graph computes: where autograd
// stops, which memory it is on.
fn sets_tensor_state(op: &str) -> bool {
    matches!(op, "aten::detach_" | "aten::set_" | "aten::resize_" | "aten::resize_as_") || op.starts_with("aten::set_.")
}

// Whether instr v of `body` writes to something that outlives the code it is
// in: an attribute, a global, a name, a cell, or an item of a container that
// `body` didn't build. A region replays tensor ops, what its trace's outputs
// hold and the stores and deletions of attributes and items that it takes
// with it (see writes.rs); a block of `code` with another such write must
// not become one: the write would be made on the traced call alone.
pub(crate) fn escaping_write(cfg: &crate::cfg::ir::Cfg, code: usize, body: &[ValueId], v: ValueId) -> bool {
    let ins = &cfg[v];
    if !writes(&ins.op) || writes::taken_op(code, ins) {
        return false;
    }
    let built = |x: Option<&ValueId>| {
        x.is_some_and(|x| body.contains(x) && matches!(cfg[*x].op, Op::Bytecode { opcode: opcodes::BUILD_LIST | opcodes::BUILD_MAP | opcodes::BUILD_SET, .. }))
    };
    match ins.op {
        Op::Bytecode { opcode: opcodes::STORE_SUBSCR | opcodes::STORE_SLICE, .. } => !built(ins.args.get(1)),
        Op::Bytecode { opcode: opcodes::DELETE_SUBSCR, .. } => !built(ins.args.first()),
        _ => true,
    }
}

// As escaping_write, for a span, which may change the containers it makes
// (see spans.rs): a write to an attribute, a global or a name.
pub(crate) fn escaping_store(code: usize, ins: &crate::cfg::ir::Instr) -> bool {
    (matches!(ins.op, Op::StoreAttr(_) | Op::Bytecode { opcode: opcodes::DELETE_ATTR, .. }) && !writes::taken_op(code, ins))
        || matches!(
            ins.op,
            Op::Bytecode {
                opcode: opcodes::STORE_GLOBAL | opcodes::DELETE_GLOBAL | opcodes::STORE_NAME | opcodes::DELETE_NAME,
                ..
            }
        )
}

// Whether instr v is an in-place operator (`x += y`, `x |= y`, ...) that may
// change its left operand itself: a list, a dict or a set is changed (the
// result is the operand), and so may be an object whose class implements the
// operator in C. A number, a string and a tuple are not (the result is
// another object); a tensor is changed by a torch op, which a region runs
// again; what the operator method of a Python class does is judged from the
// frame it enters.
pub(crate) fn changes_operand(prep: &Prepared, v: ValueId) -> bool {
    use types::{Kind, Ty};
    let ins = &prep.cfg[v];
    // BINARY_OP's in-place operators start at NB_INPLACE_ADD.
    if !matches!(ins.op, Op::Binary(k) if k >= 13) {
        return false;
    }
    let types = unsafe { &*prep.types.get() };
    let Some(kinds) = ins.args.first().and_then(|a| types.get(a.idx())).and_then(|t| t.ty.as_ref()).and_then(Ty::kinds) else { return true };
    let effects = unsafe { &*prep.effects.get() };
    let entered = || effects.get(Site::Instr(v)).iter().any(|(seq, _)| seq.iter().any(|e| matches!(e, effects::Effect::Frame { .. })));
    kinds.iter().any(|k| match k {
        Kind::List(_) | Kind::Set(_) | Kind::Dict(_) => true,
        Kind::Object(_) => !entered(),
        _ => false,
    })
}

fn writes(op: &Op) -> bool {
    match op {
        Op::StoreAttr(_) | Op::StoreDeref { .. } | Op::DeleteDeref { .. } => true,
        Op::Bytecode { opcode, .. } => matches!(
            *opcode,
            opcodes::STORE_GLOBAL
                | opcodes::DELETE_GLOBAL
                | opcodes::STORE_SUBSCR
                | opcodes::DELETE_SUBSCR
                | opcodes::DELETE_ATTR
                | opcodes::STORE_NAME
                | opcodes::DELETE_NAME
                | opcodes::STORE_SLICE
        ),
        _ => false,
    }
}

const MAX_PURE_DEPTH: u32 = 40;

// What a frame being judged owns besides its locals: from slot `nargs` on
// (not its arguments'), what each free var's cell holds if the frame is of a
// closure its caller made, and with `fresh_self`, its first argument (an
// __init__'s self, which the type call made).
#[derive(Clone, Default, PartialEq, Eq, Hash)]
struct Own {
    nargs: usize,
    free: Vec<Free>,
    fresh_self: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Free {
    Opaque,
    // A container the defining frame made.
    Fresh,
    // The closure itself (it calls itself).
    SelfFn,
}

type Memo = HashMap<(usize, Own), Result<(), String>>;

fn nfree(cfg: &crate::cfg::ir::Cfg) -> usize {
    cfg.instrs.iter().find_map(|i| if let Op::CopyFreeVars(n) = i.op { Some(n as usize) } else { None }).unwrap_or(0)
}

// The free var `slot` is, if it is one.
fn free_index(cfg: &crate::cfg::ir::Cfg, slot: u32) -> Option<usize> {
    (slot as usize).checked_sub(cfg.slot_names.len() - nfree(cfg))
}

// The values every store to cell `slot` stores (none for an argument's).
fn cell_stores(cfg: &crate::cfg::ir::Cfg, slot: u32, own: &Own) -> Option<Vec<ValueId>> {
    if (slot as usize) < own.nargs || free_index(cfg, slot).is_some() {
        return None;
    }
    Some(cfg.instrs.iter().filter(|i| matches!(i.op, Op::StoreDeref { slot: s } if s == slot)).map(|i| i.args[0]).collect())
}

// The call in this frame that made the generator site v resumed as `func`,
// found from v's args: what the generator's cells hold are that call's
// (see Own).
fn resumed_maker(prep: &Prepared, v: ValueId, func: &str) -> Option<ValueId> {
    let cfg = &prep.cfg;
    let effects = unsafe { &*prep.effects.get() };
    let mut todo: Vec<(ValueId, u32)> = cfg[v].args.iter().map(|a| (*a, 0)).collect();
    while let Some((x, d)) = todo.pop() {
        if d > 4 || x.is_reserved() {
            continue;
        }
        match cfg[x].op {
            Op::Call { .. } => {
                let made = effects.get(Site::Instr(x)).iter().any(|(seq, _)| {
                    seq.iter().any(|e| matches!(e, effects::Effect::Frame { func: f, how: effects::How::Direct } if &**f == func))
                });
                if made {
                    return Some(x);
                }
            }
            Op::GetIter => todo.push((cfg[x].args[0], d + 1)),
            Op::LoadLocal { slot } | Op::LoadLocalChecked { slot } => {
                for i in &cfg.instrs {
                    if matches!(i.op, Op::StoreLocal { slot: s } if s == slot) {
                        todo.push((i.args[0], d + 1));
                    }
                }
            }
            _ => {}
        }
    }
    None
}

// What the cells of the callee of call v hold (see Own), if it's a closure
// the frame made (or the closure itself, calling itself).
fn callee_free(py: Python<'_>, prep: &Prepared, v: ValueId, own: &Own) -> Vec<Free> {
    let cfg = &prep.cfg;
    let ins = &cfg[v];
    if !matches!(ins.op, Op::Call { .. }) || ins.args.len() < 2 {
        return vec![];
    }
    // CALL's [NULL, callable, ...] or [callable, self, ...].
    let f = if ins.args[0] == crate::cfg::ir::NULL { ins.args[1] } else { ins.args[0] };
    let made = match cfg[f].op {
        Op::MakeFunction(_) => Some(f),
        Op::LoadDeref { slot } => {
            if let Some(i) = free_index(cfg, slot) {
                return if own.free.get(i) == Some(&Free::SelfFn) { own.free.clone() } else { vec![] };
            }
            match cell_stores(cfg, slot, own).as_deref() {
                Some(&[x]) if matches!(cfg[x].op, Op::MakeFunction(_)) => Some(x),
                _ => None,
            }
        }
        _ => None,
    };
    let Some(m) = made else { return vec![] };
    let Op::MakeFunction(flags) = cfg[m].op else { unreachable!() };
    if flags & 0x08 == 0 {
        return vec![];
    }
    let closure = cfg[m].args[(flags & 0x07).count_ones() as usize];
    if !matches!(cfg[closure].op, Op::BuildTuple(_)) {
        return vec![];
    }
    cfg[closure]
        .args
        .iter()
        .map(|c| {
            let Op::LoadLocal { slot } = cfg[*c].op else { return Free::Opaque };
            if let Some(i) = free_index(cfg, slot) {
                return if own.free.get(i) == Some(&Free::Fresh) { Free::Fresh } else { Free::Opaque };
            }
            match cell_stores(cfg, slot, own) {
                Some(xs) if !xs.is_empty() && xs.iter().all(|x| *x == m) => Free::SelfFn,
                Some(xs) if !xs.is_empty() && xs.iter().all(|x| fresh_container(py, prep, *x, own, &mut HashSet::new())) => Free::Fresh,
                _ => Free::Opaque,
            }
        })
        .collect()
}

// How many of a code's frame slots its arguments take.
fn arg_slots(code: &Bound<'_, PyAny>) -> usize {
    let n = |a: &str| code.getattr(a).and_then(|x| x.extract::<usize>()).unwrap_or(usize::MAX / 4);
    let flags = n("co_flags");
    // Not **kwargs, the last: a call makes that dict anew (see fresh_container).
    n("co_argcount") + n("co_kwonlyargcount") + usize::from(flags & 0x04 != 0)
}

// Whether value x of `prep`'s Cfg is a list, dict or set its frame made
// (a display, or a call of the type), directly, from a local slot (not an
// argument's) every store to which is one, or as a block's stack param every
// edge into it passes one for.
fn fresh_container(py: Python<'_>, prep: &Prepared, x: ValueId, own: &Own, seen: &mut HashSet<ValueId>) -> bool {
    let cfg = &prep.cfg;
    if !seen.insert(x) {
        return true;
    }
    match cfg[x].op {
        Op::Bytecode { opcode: opcodes::BUILD_LIST | opcodes::BUILD_MAP | opcodes::BUILD_SET, .. } => true,
        // A method call's self (LoadMethod's second output): the object.
        Op::Project(1) if matches!(cfg[cfg[x].args[0]].op, Op::LoadMethod(_)) => fresh_container(py, prep, cfg[cfg[x].args[0]].args[0], own, seen),
        // Stores of values never computed are on paths never taken.
        Op::LoadLocal { slot } | Op::LoadLocalChecked { slot } => {
            let types = unsafe { &*prep.types.get() };
            (slot as usize) >= own.nargs
                && cfg.instrs.iter().all(|i| match i.op {
                    Op::StoreLocal { slot: s } if s == slot && types.get(i.args[0].idx()).is_some_and(|t| t.ty.is_some()) => {
                        fresh_container(py, prep, i.args[0], own, seen)
                    }
                    _ => true,
                })
        }
        Op::LoadDeref { slot } => match free_index(cfg, slot) {
            Some(i) => own.free.get(i) == Some(&Free::Fresh),
            None => cell_stores(cfg, slot, own).is_some_and(|xs| !xs.is_empty() && xs.iter().all(|x| fresh_container(py, prep, *x, own, seen))),
        },
        Op::Param(crate::cfg::ir::ParamKind::Stack(_)) => {
            let Some((b, pos)) = cfg.block_ids().find_map(|b| {
                let explicit = cfg[b].params.iter().filter(|p| !matches!(cfg[**p].op, Op::Param(k) if k.is_implicit()));
                explicit.clone().position(|p| *p == x).map(|i| (b, i))
            }) else {
                return false;
            };
            if cfg.block_ids().any(|p| cfg[p].handlers.contains(&b)) {
                return false;
            }
            let mut edges = 0;
            for p in cfg.block_ids() {
                for exit in cfg[p].term.exits() {
                    let crate::cfg::ir::Exit::Block(e) = exit else { continue };
                    if e.target != b {
                        continue;
                    }
                    for ver in &cfg[p].versions {
                        edges += 1;
                        if !fresh_container(py, prep, ver.outputs[e.args[pos] as usize], own, seen) {
                            return false;
                        }
                    }
                }
            }
            edges > 0
        }
        Op::Call { .. } => {
            let callees = unsafe { &*prep.callees.get() };
            callees.get(&x).and_then(|c| c.get(py)).is_some_and(|f| makers().contains(&(f.as_ptr() as usize)) || dropped::makes(f.as_ptr(), &cfg[x].op))
        }
        // What an in-place operator gives back is its left operand.
        Op::Binary(k) if k >= 13 => fresh_container(py, prep, cfg[x].args[0], own, seen),
        _ => false,
    }
}

// Methods of builtin containers that change their self, by address.
static MUTATORS: Table<HashSet<usize>> = Table::new(|py| {
    addresses(
        py,
        &[],
        c"
out = [list.append, list.extend, list.insert, list.pop, list.remove, list.clear, list.reverse, list.__setitem__,
       dict.update, dict.__setitem__, dict.setdefault, dict.pop, dict.popitem, dict.clear,
       set.add, set.update, set.discard, set.remove, set.clear]
",
    )
});

fn mutators() -> &'static HashSet<usize> {
    MUTATORS.get_or_make()
}

// Callables that return a new list, dict or set, by address.
static MAKERS: Table<HashSet<usize>> = Table::new(|py| {
    addresses(
        py,
        &[],
        c"
out = [list, dict, set, sorted, str.split, str.rsplit, str.splitlines, bytes.split, list.copy, dict.copy, set.copy,
       vars(dict)['fromkeys'], set.union, set.intersection, set.difference, set.symmetric_difference]
",
    )
});

fn makers() -> &'static HashSet<usize> {
    MAKERS.get_or_make()
}

// The addresses of the objects Python `code` puts in list `out` (builtins
// and members of torch: they live as long as the process). An error of the
// code is the caller's: a set that came out short is no table.
fn addresses(py: Python<'_>, modules: &[&str], code: &std::ffi::CStr) -> PyResult<HashSet<usize>> {
    let globals = pyo3::types::PyDict::new(py);
    interp::run(py, code, modules, &globals)?;
    let out = globals.get_item("out")?.ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("CFG executor: a table's code made no list"))?;
    out.try_iter()?.map(|x| x.map(|x| x.as_ptr() as usize)).collect()
}

// Builtins and methods of builtin types that only compute a result from
// their args (no state of their own or anyone else's changes), by address.
fn pure_builtins() -> &'static HashSet<usize> {
    PURE_BUILTINS.get_or_make()
}

static PURE_BUILTINS: Table<HashSet<usize>> = Table::new(|py| {
    addresses(
        py,
        &["builtins", "torch", "math", "operator", "_abc", "types", "bisect", "itertools", "functools", "decimal", "fractions", "collections"],
        c"
out = [builtins[n] for n in (
    'len', 'isinstance', 'issubclass', 'getattr', 'hasattr', 'type', 'tuple', 'list', 'dict', 'set',
    'frozenset', 'int', 'float', 'bool', 'str', 'min', 'max', 'abs', 'sum', 'range', 'zip', 'enumerate',
    'reversed', 'sorted', 'map', 'filter', 'any', 'all', 'iter', 'id', 'hash', 'divmod', 'round',
    'repr', 'callable', 'slice', 'pow') if n in builtins]
out += [dict.get, dict.items, dict.keys, dict.values, dict.__getitem__, dict.__contains__, dict.copy,
        *[vars(collections.OrderedDict)[n] for n in ('items', 'keys', 'values')],
        list.__getitem__, list.copy, list.index, list.count, tuple.index, tuple.count,
        str.format, str.join, str.split, str.startswith, str.endswith, str.replace, str.lower,
        str.upper, str.strip, str.rsplit, str.partition, str.rpartition]
out += [getattr(math, n) for n in ('sqrt', 'log', 'exp', 'ceil', 'floor', 'prod', 'isfinite', 'isnan', 'log2', 'pow')]
out += [getattr(operator, n) for n in ('getitem', 'add', 'mul', 'sub', 'truediv', 'floordiv', 'matmul', 'index', 'neg')]
# Every method of the immutable builtin types, and the reads of the others.
for t in (str, bytes, tuple, frozenset, int, float, complex, bool, range, slice):
    out += [v for k, v in vars(t).items() if callable(v) and k not in ('__new__', '__init__', '__init_subclass__', '__subclasshook__', '__getattribute__', '__setattr__', '__delattr__', '__reduce__', '__reduce_ex__', '__sizeof__', '__dir__')]
out += [list.__len__, list.__contains__, list.__iter__, list.__reversed__, list.__add__, list.__mul__, list.__eq__,
        dict.__len__, dict.__iter__, dict.__or__, dict.__eq__,
        set.union, set.intersection, set.difference, set.symmetric_difference, set.issubset, set.issuperset,
        set.isdisjoint, set.copy, set.__contains__, set.__len__, set.__iter__, set.__or__, set.__and__, set.__sub__, set.__xor__]
out += [getattr(itertools, n) for n in ('chain', 'combinations', 'combinations_with_replacement', 'permutations', 'product',
        'islice', 'accumulate', 'repeat', 'zip_longest', 'starmap', 'compress', 'takewhile', 'dropwhile', 'filterfalse')]
out += [vars(itertools.chain)['from_iterable'], vars(dict)['fromkeys'], bisect.bisect_left, bisect.bisect_right, functools.partial, decimal.Decimal, fractions.Fraction]
out += [builtins[n] for n in ('ord', 'chr', 'format', 'bin', 'hex', 'oct') if n in builtins]
out += [getattr(math, n) for n in ('gcd', 'lcm', 'comb', 'perm', 'factorial', 'log10', 'fabs', 'isinf', 'trunc', 'fsum')]
out += [getattr(operator, n) for n in ('itemgetter', 'attrgetter', 'eq', 'ne', 'lt', 'le', 'gt', 'ge', 'not_', 'truth',
        'contains', 'mod', 'and_', 'or_', 'xor', 'invert', 'lshift', 'rshift', 'pos', 'abs')]
out += [_abc._abc_instancecheck, _abc._abc_subclasscheck, types.ModuleType.__getattribute__]
out += [getattr(torch._C, n) for n in (
    '_get_native_aot_enabled', '_is_tracing', '_get_tracing_state', '_has_torch_function',
    '_has_torch_function_unary', '_has_torch_function_variadic', '_is_torch_function_enabled',
    '_is_torch_function_mode_enabled', '_get_cudnn_enabled', '_get_privateuse1_backend_name',
    '_are_functorch_transforms_active', '_get_deterministic_algorithms') if hasattr(torch._C, n)]
out += [torch.is_tensor, torch.is_floating_point, torch.is_grad_enabled, torch.is_autocast_enabled,
        torch.get_default_dtype, torch.Size, torch.device, torch._C._get_tracing_state,
        torch.Tensor.size, torch.Tensor.dim, torch.Tensor.numel, torch.Tensor.stride,
        torch.Tensor.is_contiguous, torch.Tensor.element_size, torch.Tensor.get_device]
",
    )
});

// Whether instr v of `prep`'s Cfg, as observed, only computed (Err: why
// not): it writes nothing, every visit ran only torch ops pure code may run
// and frames of its pure clone, and a call that entered no frame and ran no
// torch op called a pure builtin or an in-graph torch function. memo: by
// Compiled address and what the frame owns.
fn pure_instr(py: Python<'_>, prep: &Prepared, code: usize, v: ValueId, clones: &HashMap<ValueId, SiteClone>, depth: u32, own: &Own, memo: &mut Memo) -> Result<(), String> {
    let ins = &prep.cfg[v];
    let here = || format!("%{} {:?}", v.0, ins.op);
    // What the rule table stops under a trace sits in no region.
    rules::advice(&ins.op).map_err(|why| format!("{}: {why}", here()))?;
    if let Some(f) = unsafe { &*prep.callees.get() }.get(&v).and_then(|c| c.get(py)) {
        rules::advice_callee(f.as_ptr()).map_err(|why| format!("{}: {why}", here()))?;
    }
    // In a callee (depth > 0), its own cells, and containers it made, die
    // with its frame (unless it returns them, as a region rebuilds them).
    let own_cell = |slot: u32| free_index(&prep.cfg, slot).is_none();
    let is_self = |x: ValueId| {
        matches!(prep.cfg[x].op, Op::LoadLocal { slot: 0 } | Op::LoadLocalChecked { slot: 0 })
            && !prep.cfg.instrs.iter().any(|i| matches!(i.op, Op::StoreLocal { slot: 0 } | Op::StoreDeref { slot: 0 }))
    };
    let own_container = |x: ValueId| fresh_container(py, prep, x, own, &mut HashSet::new());
    let local = depth > 0
        && match ins.op {
            Op::StoreDeref { slot } | Op::DeleteDeref { slot } => own_cell(slot),
            Op::StoreAttr(_) => own.fresh_self && is_self(ins.args[1]),
            Op::Bytecode { opcode: opcodes::STORE_SUBSCR | opcodes::STORE_SLICE, .. } => own_container(ins.args[1]),
            Op::Bytecode {
                opcode:
                    opcodes::DELETE_SUBSCR
                    | opcodes::LIST_APPEND
                    | opcodes::SET_ADD
                    | opcodes::MAP_ADD
                    | opcodes::LIST_EXTEND
                    | opcodes::SET_UPDATE
                    | opcodes::DICT_UPDATE
                    | opcodes::DICT_MERGE,
                ..
            } => own_container(ins.args[0]),
            _ => false,
        };
    // A store that is taken for one into an object the run made and dropped
    // (dropped.rs: three forms and nothing else), until a trace finds that
    // it is not: the trace is told of each, and decides.
    let dropped = depth > 0 && dropped::form(py, prep, v) && dropped::licensed(TOP_CODE.get(), code, ins.origin);
    if writes::left(code, ins.origin) {
        return Err(format!("{} is left as a boundary by a cfg pass", here()));
    }
    if writes(&ins.op) && !local && !dropped && !writes::taken(prep, code, ins) {
        return Err(format!("{} writes", here()));
    }
    // An in-place operator on a container is a change to it, as a method of
    // it is (see mutators): pure only on one this frame made.
    if changes_operand(prep, v) && !(depth > 0 && own_container(ins.args[0])) {
        return Err(format!("{} changes its left operand in place", here()));
    }
    // The entry of a `with` has a row for a manager of a listed class and
    // for no other (rules/managers.rs): the verdict goes by the classes the
    // manager was seen to be of. What the instruction entered is judged
    // below, as the frames of any instruction are.
    let with = matches!(ins.op, Op::Bytecode { opcode: opcodes::BEFORE_WITH, .. });
    if with && !listed_manager(prep, v) {
        return Err(format!("{}: BEFORE_WITH stops a trace: {}", here(), rules::managers::UNLISTED));
    }
    // CALL_INTRINSIC_1's unary + (5) and list-to-tuple (6) only compute.
    if let Op::Bytecode { opcode, arg } = ins.op
        && (matches!(opcode, opcodes::BEFORE_ASYNC_WITH | opcodes::WITH_EXCEPT_START | opcodes::SETUP_ANNOTATIONS | opcodes::LOAD_BUILD_CLASS | opcodes::CALL_INTRINSIC_2)
            || (opcode == opcodes::CALL_INTRINSIC_1 && arg != 5 && arg != 6))
    {
        return Err(format!("{} isn't pure", here()));
    }
    // A callee's own functions (closures over its cells) die with its frame
    // unless returned, and a region refuses to return those; a callee that's
    // a generator yields to the frame consuming it.
    if matches!(ins.op, Op::Send | Op::Region(_) | Op::Autograd(_)) || (depth == 0 && matches!(ins.op, Op::MakeFunction(_) | Op::Yield)) {
        return Err(format!("{} isn't pure", here()));
    }
    if !ins.op.can_raise() {
        return Ok(());
    }
    // A tensor's value handed to Python is where a region ends, whatever
    // the tables say of the call that reads it (see value_reads.rs).
    if let Some(why) = value_reads::seen(py, prep, code, v) {
        return Err(format!("{} {why}", here()));
    }
    let callees = unsafe { &*prep.callees.get() };
    // The autograd engine (see backward.rs): the named case of the rule at
    // the end of this function, that a C callee in none of the tables ends
    // the region whatever it ran. Asked first for its reason, and so that
    // no pass list declares it pure; the tables answer the same.
    if is_call(&ins.op) && callees.get(&v).and_then(|c| c.get(py)).is_some_and(|f| unsafe { backward::is(f.as_ptr()) }) {
        return Err(format!("{} runs a backward, which writes .grad and frees the graph it went through", here()));
    }
    if is_call(&ins.op) && callees.get(&v).and_then(|c| c.get(py)).is_some_and(|f| user_pure(f.as_ptr())) {
        return Ok(());
    }
    // A function behind functools.lru_cache answers from its cache, which no
    // region checks (cache_clear, an entry pushed out): hit or miss, the
    // call is made where the code makes it.
    if is_call(&ins.op) && callees.get(&v).and_then(|c| c.get(py)).is_some_and(|f| unsafe { effects::lru_cache_wrapper(f.as_ptr()) }) {
        return Err(format!("{} called a function behind functools.lru_cache, whose cache no region checks", here()));
    }
    let effects = unsafe { &*prep.effects.get() };
    // torch.tensor ends with `detach_` on the tensor it just made, which is
    // no state of a tensor the program had. By the callee alone, of a plain
    // call of the function itself: what the call is handed is asked when a
    // trace runs it (built.rs).
    let itself = matches!(ins.op, Op::Call { .. }) && callees.get(&v).and_then(|c| c.via()) == Some(effects::Via::Callable);
    let fills = itself && callees.get(&v).and_then(|c| c.get(py)).is_some_and(|f| built::licensed(f.as_ptr(), code, ins.origin));
    let (mut frames, mut torch_ops, mut indirect) = (None, false, false);
    for (seq, _) in effects.get(Site::Instr(v)) {
        for e in seq {
            match e {
                effects::Effect::TorchOp { op, args } if impure_op(op, args) && !(fills && op == "aten::detach_") => return Err(format!("{} ran {op}", here())),
                effects::Effect::TorchOp { .. } => torch_ops = true,
                effects::Effect::Frame { func, how: effects::How::Direct } => frames = Some(func.clone()),
                effects::Effect::Frame { func, how: effects::How::Indirect } => {
                    // The hash of a key the region's reads lead to is that
                    // object's on every call (see shown.rs).
                    if !(func.ends_with("Tensor.__hash__") && shown::key_read(py, prep, v, own)) {
                        pure_indirect(py, prep, v, func, depth, memo).map_err(|e| format!("{} entered {func} indirectly: {e}", here()))?;
                    }
                    indirect = true;
                }
                // A generator's frame (one the site made, if pure).
                effects::Effect::Frame { func, how: effects::How::Resume } => {
                    let code = effects::code_named(py, func).ok_or_else(|| format!("{} resumed {func}: its code is unknown", here()))?;
                    let made = resumed_maker(prep, v, func);
                    let free = made.map_or(vec![], |x| callee_free(py, prep, x, own));
                    let first = made.is_some_and(|x| shown::genexpr_over_made(py, prep, x, func, own));
                    pure_code_as(py, &code, free, first, depth, memo).map_err(|e| format!("{} resumed {func}: {e}", here()))?;
                }
            }
        }
    }
    if let Some(func) = frames {
        // A clone that hasn't run (its caller stopped running it), or none
        // (too deep, a generator, or a closure the caller made): judged from
        // the code's own Compiled, which runs the other frames.
        return match clones.get(&v) {
            Some(cl) if cl.compiled.auto_optimized.load(Ordering::Relaxed) => {
                let first = shown::genexpr_over_made(py, prep, v, &func, own);
                let own = Own { nargs: arg_slots(cl.code.bind(py)), free: callee_free(py, prep, v, own), fresh_self: first };
                pure_compiled(py, &cl.compiled, own, depth + 1, memo).map_err(|e| format!("{} -> {}: {e}", here(), cl.compiled.qualname))
            }
            Some(cl) => {
                let first = shown::genexpr_over_made(py, prep, v, &func, own);
                pure_code_as(py, cl.code.bind(py), callee_free(py, prep, v, own), first, depth, memo).map_err(|e| format!("{} -> {} (own): {e}", here(), cl.compiled.qualname))
            }
            None => {
                let callees = unsafe { &*prep.callees.get() };
                let code = callees.get(&v).and_then(|c| c.get(py)).and_then(|f| asked_attr(&f, "__code__")).or_else(|| effects::code_named(py, &func));
                let code = code.ok_or_else(|| format!("{} entered {func} but has no clone", here()))?;
                let first = shown::genexpr_over_made(py, prep, v, &func, own);
                pure_code_as(py, &code, callee_free(py, prep, v, own), first, depth, memo).map_err(|e| format!("{} -> {func} (own): {e}", here()))
            }
        };
    }
    // C code reads nothing of a listed manager but what its class has
    // under two names, which the row records.
    if with {
        return Ok(());
    }
    // What C code did to the operands (see shown.rs): of an instruction
    // that is no call, and of a builtin whether or not torch ops ran in it.
    if !is_call(&ins.op) {
        return shown::instr(py, prep, v, own).map_err(|e| format!("{} has for an operand {e}", here()));
    }
    let via_partial = callees.get(&v).and_then(|c| c.via()) == Some(effects::Via::Partial);
    if let Some(f) = callees.get(&v).and_then(|c| c.get(py))
        && shown::is_builtin(&f)
    {
        return shown::builtin(py, prep, v, &f, via_partial, own).map_err(|e| format!("{} called {}: {e}", here(), unsafe { reads::said(f.as_ptr()) }));
    }
    let Some(f) = callees.get(&v).and_then(|c| c.get(py)) else {
        let ran = unsafe { &*prep.types.get() }.get(v.idx()).is_some_and(|t| t.ty.is_some());
        let what = match callees.get(&v) {
            None if !ran => "never ran",
            None => "no callee recorded",
            Some(effects::Callee::Many) => "several callees",
            Some(_) => "a callee that's gone",
        };
        let types = unsafe { &*prep.types.get() };
        let ty = |k: usize| ins.args.get(k).and_then(|a| types.get(a.idx())).and_then(|t| t.ty.as_ref()).map_or("?".into(), |t| t.to_string());
        return Err(format!("{} called something unknown ({what}; a {} or {})", here(), ty(1), ty(0)));
    };
    // Through a functools.partial, `f` is what the partial calls, and the
    // instr's args aren't f's alone.
    let partial = callees.get(&v).and_then(|c| c.via()) == Some(effects::Via::Partial);
    if shown::torch_computes(&f) {
        // One of torch's own functions that only compute, which returned
        // without running an operator (a dropout in eval mode, a cast to
        // the dtype the tensor has).
        Ok(())
    } else if torch_ops && shown::runs_operators(prep, v, &f) {
        // The dispatcher's own way to the operators that ran, which were
        // judged above: the call did what they say.
        Ok(())
    } else if partial && indirect && f.is_instance_of::<pyo3::types::PyFunction>() {
        // A Python function, whose frames were judged above.
        Ok(())
    } else if plain_class(py, &f) || (itself && python_new_class(py, &f)) {
        // A new object, whose __init__ (if Python's) entered a frame judged
        // above; or what a __new__ written in Python gave, a frame judged
        // above too.
        Ok(())
    } else if depth > 0 && !partial && raises::made(prep, v, f.as_ptr()) {
        // An exception that the frame is left with at once: where C code
        // catches it, the frame has only computed (see raises.rs).
        Ok(())
    } else if !partial && (writes::taken_call(code, ins.origin, &f) || writes::type_question(f.as_ptr())) {
        // A write the region makes again, or what a module's store asks
        // of a class on the way to it.
        Ok(())
    } else if depth > 0 && !partial && mutators().contains(&(f.as_ptr() as usize)) && ins.args.len() > 1 && own_container(ins.args[1]) {
        // A method changing a container this frame made (CALL's [method, self, ...]).
        Ok(())
    } else if !partial && dropped {
        // object.__setattr__ on the function's first parameter (dropped.rs).
        Ok(())
    } else if itself && sets_grad(f.as_ptr()) && ambient::form(prep, v) && dropped::licensed(TOP_CODE.get(), code, ins.origin) {
        // The grad mode set to what it is (ambient.rs): the trace is asked
        // before the call runs, and decides.
        Ok(())
    } else if itself && dropped::makes(f.as_ptr(), &ins.op) {
        // An empty OrderedDict: a container the run made (dropped.rs).
        Ok(())
    } else {
        Err(format!("{} called {}", here(), unsafe { reads::said(f.as_ptr()) }))
    }
}

// Whether the manager of the `with` that instr v of `prep` (a BEFORE_WITH)
// enters was seen, and only ever seen to be of a class on the list of
// context managers (rules/groups.rs).
fn listed_manager(prep: &Prepared, v: ValueId) -> bool {
    let types = unsafe { &*prep.types.get() };
    let seen = prep.cfg[v].args.first().and_then(|a| types.get(a.idx())).and_then(|t| t.ty.as_ref()).and_then(types::Ty::kinds);
    seen.is_some_and(|ks| !ks.is_empty() && ks.iter().all(|k| matches!(k, types::Kind::Object(c) if rules::groups::listed_manager(|tp| c.is(tp)))))
}

thread_local! {
    // How many frame slots the arguments of the code being optimized take:
    // what is in them is not its own (see Own).
    static TOP_NARGS: Cell<usize> = const { Cell::new(0) };
}

thread_local! {
    // The code whose places the verdicts being made are for (dropped.rs
    // keeps what a trace found by it): the code being optimized, or the
    // code whose place is traced where a verdict is asked again (judge).
    static TOP_CODE: Cell<usize> = const { Cell::new(0) };
}

thread_local! {
    // The code being optimized, for TORCH_RUST_PURE_DEBUG, and its lines.
    static PURE_DEBUG_CODE: ThreadCell<String> = const { ThreadCell::new(String::new()) };
    static PURE_DEBUG_LINES: ThreadCell<Vec<(u32, u32, i32)>> = const { ThreadCell::new(Vec::new()) };
}

thread_local! {
    // Why the sites judged in the optimizing run in progress aren't pure,
    // by (Prepared, instr): what the view of a cfg pass says (see cfg_view).
    static IMPURE_NOW: ThreadCell<HashMap<(usize, u32), String>> = ThreadCell::new(HashMap::new());
}

const MAX_IMPURE: usize = 4096;

/// Why the instructions that end a region are not movable: (qualname@depth,
/// line, why) for each one the last plan of its code left where it is (see
/// rows.rs).
#[pyfunction]
pub fn _cfg_impure() -> Vec<(String, i32, String)> {
    rows::all(&registered().iter().map(|c| Arc::as_ptr(c) as usize).collect())
}

// Whether the frames of `code` were only seen computing, judged from its own
// Compiled (which must have run).
fn pure_code_as(py: Python<'_>, code: &Bound<'_, PyAny>, free: Vec<Free>, fresh_self: bool, depth: u32, memo: &mut Memo) -> Result<(), String> {
    let c = unsafe { lookup(code) }.map_err(|e| e.to_string())?;
    // (What another program saw of the code's frames says nothing here: a
    // plan is made as its program, see optimize_now.)
    if !c.auto_optimized.load(Ordering::Relaxed) || !program::is_current(&c.program) {
        return Err("it hasn't run".into());
    }
    pure_compiled(py, c, Own { nargs: arg_slots(code), free, fresh_self }, depth + 1, memo)
}

// Whether a function a C caller (a type slot like __getitem__ or __iter__,
// a builtin) ran for site v was only seen computing: judged from its code's
// own Compiled, which every such frame runs. An autograd.Function's forward
// isn't (a region would lose its backward).
fn pure_indirect(py: Python<'_>, prep: &Prepared, v: ValueId, func: &str, depth: u32, memo: &mut Memo) -> Result<(), String> {
    let callees = unsafe { &*prep.callees.get() };
    // torch._native's Python kernels, which the dispatcher runs for an aten
    // op the site called: part of the op.
    if func.starts_with("torch._native.") {
        return Ok(());
    }
    let code = effects::code_named(py, func).ok_or("its code is unknown")?;
    let callee = callees.get(&v).and_then(|c| c.get(py));
    // The __init__ a class call ran, on the object its __new__ (object's)
    // just made; or an autograd.Function's forward(ctx, ...), on the ctx its
    // apply just made (a region traces the apply whole, with its backward).
    let fresh_self = if callee.as_ref().is_some_and(|f| is_function_apply(f)) {
        let ctx_first = code.getattr("co_varnames").and_then(|n| n.get_item(0)).is_ok_and(|n| n.to_string() == "ctx");
        if !func.ends_with(".forward") || !ctx_first {
            return Err("an autograd.Function's".into());
        }
        true
    } else {
        func.ends_with(".__init__") && callee.is_some_and(|f| plain_class(py, &f))
    };
    pure_code_as(py, &code, vec![], fresh_self, depth, memo)
}

// Whether `f` is torch._C._FunctionBase.apply, which runs an autograd.Function.
fn is_function_apply(f: &Bound<'_, PyAny>) -> bool {
    f.as_ptr() as usize == *FUNCTION_APPLY.get_or_make()
}

// torch.autograd.Function's `apply`, as its C base class has it.
static FUNCTION_APPLY: Table<usize> = Table::new(|py| Ok(crate::exec::interp::module(py, "torch._C")?.getattr("_FunctionBase")?.getattr("__dict__")?.get_item("apply")?.as_ptr() as usize));

// What a load of `name` from `o`, an object of the program's, gives, where
// the engine asks for itself (a plan, a judgment before an instruction): only
// where it looks a name up at all (names.rs: every namespace the load reads
// holds str keys alone); None also for what the load does not find.
fn asked_attr<'py>(o: &Bound<'py, PyAny>, name: &str) -> Option<Bound<'py, PyAny>> {
    if unsafe { !reads::asks(o.as_ptr()) } {
        return None;
    }
    o.getattr(name).ok()
}

// Whether `f` is a class, called by `type` itself, whose __new__ is a Python
// function and whose __init__ is object's or a Python function: a call of
// it does what those two frames do, which are judged as frames, and nothing
// else. (Whether the object it gives is new is not said here: made.rs sees
// the call of object.__new__ in the __new__, and dropped.rs holds the
// stores of the __init__ to it.)
fn python_new_class(py: Python<'_>, f: &Bound<'_, PyAny>) -> bool {
    let object = py.get_type::<pyo3::types::PyAny>();
    let function = |name: &str| asked_attr(f, name).is_some_and(|m| m.is_instance_of::<pyo3::types::PyFunction>());
    f.is_instance_of::<pyo3::types::PyType>()
        && f.get_type().is(py.get_type::<pyo3::types::PyType>())
        && function("__new__")
        && (function("__init__") || asked_attr(f, "__init__").is_some_and(|m| object.getattr("__init__").is_ok_and(|n| m.is(&n))))
}

// torch._C._set_grad_enabled, by address: the one setter of the thread's
// state that a region may hold a call of (ambient.rs: where it sets what is
// set).
static SET_GRAD: Table<usize> = Table::new(|py| Ok(crate::exec::interp::module(py, "torch._C")?.getattr("_set_grad_enabled")?.as_ptr() as usize));

pub(crate) fn sets_grad(f: *mut pyo3::ffi::PyObject) -> bool {
    SET_GRAD.made().is_some_and(|at| *at == f as usize)
}

// Whether `f` is a class whose objects object.__new__ makes and object's or
// a Python function's __init__ initializes.
fn plain_class(py: Python<'_>, f: &Bound<'_, PyAny>) -> bool {
    let object = py.get_type::<pyo3::types::PyAny>();
    let same = |name: &str| asked_attr(f, name).is_some_and(|m| object.getattr(name).is_ok_and(|n| m.is(&n)));
    f.is_instance_of::<pyo3::types::PyType>() && same("__new__") && (same("__init__") || asked_attr(f, "__init__").is_some_and(|i| i.is_instance_of::<pyo3::types::PyFunction>()))
}

// The torch ops instr v of `prep` ran on its busiest visit: one per op it
// ran itself and per frame it entered, and for a frame of its clone the ops
// that clone's frames ran (at least one).
pub(crate) fn site_ops(prep: &Prepared, v: ValueId, clones: &HashMap<ValueId, SiteClone>, depth: u32) -> usize {
    let effects = unsafe { &*prep.effects.get() };
    let of = |e: &effects::Effect| match e {
        effects::Effect::Frame { how: effects::How::Direct, .. } if depth < MAX_PURE_DEPTH => clones.get(&v).map_or(1, |cl| ops_ran(&cl.compiled, depth + 1).max(1)),
        _ => 1,
    };
    effects.get(Site::Instr(v)).iter().map(|(seq, _)| seq.iter().map(of).sum::<usize>()).max().unwrap_or(0)
}

// The torch ops the frames of `c` ran, as its first Plan observed them.
fn ops_ran(c: &Compiled, depth: u32) -> usize {
    let first = c.first();
    let clones = &c.plan().prep.clones;
    let cfg = &first.prep.cfg;
    cfg.block_ids().filter_map(|b| cfg[b].versions.first()).flat_map(|ver| ver.body.iter()).map(|v| site_ops(&first.prep, *v, clones, depth)).sum()
}

// Pure blocks that aren't traced, and why (see Act::region_worthy), as
// (name, state, why): for torch.vm.regions. Each once.
static UNTRACED: Mutex<Vec<(String, String, String)>> = Mutex::new(Vec::new());

pub(crate) fn note_untraced(name: String, state: &str, why: String) {
    if std::env::var("TORCH_RUST_REGION_DEBUG").is_ok_and(|d| d == "2") {
        eprintln!("region {name}: not traced: {why}");
    }
    UNTRACED.locked(|seen| {
        if seen.len() < MAX_IMPURE && !seen.iter().any(|(n, _, _)| *n == name) {
            seen.push((name, state.to_string(), why));
        }
    });
}

/// The blocks that only compute and still aren't traced into a region, as
/// (name, state, why): too little work, or a store that outlives the block.
#[pyfunction]
pub fn _cfg_untraced() -> Vec<(String, String, String)> {
    UNTRACED.locked(|seen| seen.clone())
}

/// What the crate's locks counted since the process began (locks.rs): the
/// sites where a Python frame was entered by a thread under a lock, where a
/// thread found a lock taken, and of the tables whose making runs Python
/// code that were made on the executor. Empty lists: the rules held.
/// With `watch`, the frame hook stays installed for the rest of the
/// process, so that a frame entered under a lock is counted wherever it is
/// entered: off the executor no hook is installed otherwise, and such a
/// frame is then not seen. `probe` is for the tests of the count: it is
/// called under a lock of its own, as no code of the crate may be.
#[pyfunction]
#[pyo3(signature = (watch=false, probe=None))]
pub fn _locks(watch: bool, probe: Option<Py<PyAny>>) -> PyResult<HashMap<&'static str, Vec<String>>> {
    if watch {
        static WATCH: locks::First = locks::First::new();
        WATCH.call_once(|| live(true));
    }
    if let Some(probe) = probe {
        locks::probe(|| Python::attach(|py| probe.call0(py).map(drop)))?;
    }
    Ok(locks::report().into_iter().collect())
}

fn is_call(op: &Op) -> bool {
    matches!(op, Op::Call { .. } | Op::Bytecode { opcode: opcodes::CALL_FUNCTION_EX, .. })
}

// Whether a site of the caller (instr v of `prep`) is pure (see pure_instr).
fn pure_site(py: Python<'_>, prep: &Prepared, code: usize, v: ValueId, clones: &HashMap<ValueId, SiteClone>, memo: &mut Memo) -> bool {
    match pure_instr(py, prep, code, v, clones, 0, &Own { nargs: TOP_NARGS.get(), ..Own::default() }, memo) {
        Ok(()) => true,
        Err(why) => {
            if std::env::var_os("TORCH_RUST_PURE_DEBUG").is_some() && !effects_empty(prep, v) {
                PURE_DEBUG_CODE.read(|q| eprintln!("impure: {q}: {why}"));
            }
            IMPURE_NOW.write(|m| m.insert((prep as *const Prepared as usize, v.0), why));
            false
        }
    }
}

fn effects_empty(prep: &Prepared, v: ValueId) -> bool {
    unsafe { &*prep.effects.get() }.get(Site::Instr(v)).iter().all(|(seq, _)| seq.is_empty())
}

// Whether the code a Compiled runs (a clone: one call site's frames) was only
// seen computing (see pure_instr): every instr of the blocks it ran.
fn pure_compiled(py: Python<'_>, c: &Compiled, own: Own, depth: u32, memo: &mut Memo) -> Result<(), String> {
    let key = (c as *const Compiled as usize, own.clone());
    if let Some(r) = memo.get(&key) {
        return r.clone();
    }
    if depth > MAX_PURE_DEPTH {
        return Err("too deep".into());
    }
    // Assume pure while looking (recursion through the same Compiled).
    memo.insert(key.clone(), Ok(()));
    let first = c.first();
    // Read across pure_instr, which runs Python code: counted as used, so
    // that no sweep takes the plan meanwhile (see Using).
    let current = c.plan();
    let _using = Using::new(current);
    let clones = &current.prep.clones;
    let prep = &first.prep;
    let cfg = &prep.cfg;
    let types = unsafe { &*prep.types.get() };
    let effects = unsafe { &*prep.effects.get() };
    let ran = |v: &ValueId| types.get(v.idx()).is_some_and(|t| t.ty.is_some());
    // A call a cfg pass made movable in this code (Cfg.merge_across) is
    // taken as the pass said, here as in the code's own blocks.
    let declared = c.declared.locked(|d| d.clone());
    let said = |v: &ValueId| is_call(&cfg[*v].op) && declared.contains(&cfg[*v].origin);
    let mut judged = vec![];
    let r = cfg.block_ids().try_for_each(|b| {
        let blk = &cfg[b];
        let body = blk.versions.first().map_or(&[][..], |ver| &ver.body[..]);
        let entered = b == crate::cfg::ir::ENTRY || blk.params.iter().any(ran) || body.iter().any(ran);
        if !entered {
            return Ok(());
        }
        judged.push(b);
        body.iter().filter(|v| !said(v)).try_for_each(|v| pure_instr(py, prep, c.code, *v, clones, depth, &own, memo))?;
        let ok = effects.get(Site::Block(b)).iter().all(|(seq, _)| seq.iter().all(|e| matches!(e, effects::Effect::TorchOp { op, args } if !impure_op(op, args))));
        if ok { Ok(()) } else { Err(format!("bb{} has effects", b.0)) }
    });
    if let Err(e) = &r
        && e.ends_with("(never ran)")
        && std::env::var_os("TORCH_RUST_PURE_DEBUG").is_some()
    {
        let typed = types.iter().filter(|t| t.ty.is_some()).count();
        eprintln!(
            "never-ran: {} depth {} plans {} auto_optimized {} returns {} typed {}/{} instrs",
            c.qualname,
            c.depth,
            c.plans.locked(|ps| ps.len()),
            c.auto_optimized.load(Ordering::Relaxed),
            c.returns.load(Ordering::Relaxed),
            typed,
            cfg.instrs.len()
        );
    }
    if r.is_ok() {
        // What a traced body may run of this code (see covered.rs).
        let callees = unsafe { &*prep.callees.get() };
        let callee = |v: &ValueId| callees.get(v).and_then(|k| k.get(py)).map(|f| f.unbind());
        let unit = |v: &ValueId| {
            let f = callee(v);
            let taker = f.as_ref().is_some_and(|f| shown::takes(f.as_ptr()));
            (cfg[*v].origin, kinds::seen(prep, *v, taker), f)
        };
        covered::judged(py, c, judged.iter().flat_map(|b| cfg[*b].versions.first()).flat_map(|ver| ver.body.iter()).map(unit));
        // The stores among them that passed as stores into what the run
        // made and dropped (dropped.rs): a trace is told of each before it
        // runs. (An __init__'s store into the object its class call made
        // passed by that, and is none of them.)
        let by_rule = |v: &&ValueId| !(own.fresh_self && matches!(cfg[**v].op, Op::StoreAttr(_))) && dropped::form(py, prep, **v);
        covered::dropped(c, judged.iter().flat_map(|b| cfg[*b].versions.first()).flat_map(|ver| ver.body.iter()).filter(by_rule).map(|v| cfg[*v].origin).collect());
    }
    memo.insert(key, r.clone());
    r
}

// Judges the code `c` runs from what its frames did until now, for a traced
// body that comes to it (see covered.rs): whether they only computed, or
// None if none has run to its end.
fn judge(py: Python<'_>, c: &Compiled) -> Option<bool> {
    if !c.auto_optimized.load(Ordering::Relaxed) {
        return None;
    }
    let code = unsafe { Bound::from_borrowed_ptr(py, c.code as *mut pyo3::ffi::PyObject) };
    let own = Own { nargs: arg_slots(&code), free: vec![], fresh_self: false };
    TOP_CODE.set(value_reads::traced());
    Some(pure_compiled(py, c, own, 1, &mut HashMap::new()).is_ok())
}

// Judges the instruction of `c`'s code that the one at code unit `unit` with
// op `op` was lowered to, as the optimizer judges a site of the code it
// optimizes (see pure_site), from what the frames did until now. Ok tells
// covered.rs the kinds its operands were seen to have.
fn judge_site(py: Python<'_>, c: &Compiled, unit: u32, op: &Op) -> Result<(), String> {
    let first = c.first();
    let prep = &first.prep;
    let cfg = &prep.cfg;
    let body = cfg.block_ids().filter_map(|b| cfg[b].versions.first()).flat_map(|ver| ver.body.iter().copied());
    let v = body.into_iter().find(|v| cfg[*v].origin == unit && cfg[*v].op == *op).ok_or("it is no instruction of the code as written")?;
    let code = unsafe { Bound::from_borrowed_ptr(py, c.code as *mut pyo3::ffi::PyObject) };
    let own = Own { nargs: arg_slots(&code), ..Own::default() };
    let current = c.plan();
    let _using = Using::new(current);
    TOP_CODE.set(value_reads::traced());
    pure_instr(py, prep, c.code, v, &current.prep.clones, 0, &own, &mut HashMap::new())?;
    let callees = unsafe { &*prep.callees.get() };
    let taker = callees.get(&v).and_then(|k| k.get(py)).is_some_and(|f| shown::takes(f.as_ptr()));
    if let Some(operands) = kinds::seen(prep, v, taker) {
        covered::shown(c, unit, operands);
    }
    Ok(())
}

// The block of the Cfg a code was converted to (its first Plan's) that holds
// the instruction at code unit `unit`, and whether a frame was seen in it.
fn block_at(first: &Plan, unit: u32) -> Option<(BlockId, bool)> {
    let cfg = &first.prep.cfg;
    let types = unsafe { &*first.prep.types.get() };
    let ran = |v: &ValueId| types.get(v.idx()).is_some_and(|t| t.ty.is_some());
    let b = cfg.block_ids().find(|b| cfg[*b].versions.first().is_some_and(|ver| ver.body.iter().any(|v| cfg[*v].origin == unit)))?;
    let body = cfg[b].versions.first().map_or(&[][..], |ver| &ver.body[..]);
    Some((b, b == crate::cfg::ir::ENTRY || cfg[b].params.iter().any(ran) || body.iter().any(ran)))
}

// Whether a frame of `c` was seen in the block that holds the instruction
// at code unit `unit` (as pure_compiled takes a block for entered).
fn entered(c: &Compiled, unit: u32) -> bool {
    let first = c.first();
    block_at(first, unit).is_some_and(|(_, entered)| entered)
}

// Whether the instruction at code unit `unit` of c's code is in a block by
// which torch's own library hands a call over to the function modes: a
// block no frame of `c` was seen in, whose only calls are of the global
// `handle_torch_function`, and that writes nothing outside its frame.
// Some(the code units of the block). Such a block runs when
// `has_torch_function` is true for the call: under a region's trace that is
// the trace's own mode, which calls the function again with itself off (see
// covered.rs).
fn hand_over(c: &Compiled, unit: u32) -> Option<Vec<u32>> {
    if !c.filename.contains("/torch/") {
        return None;
    }
    let first = c.first();
    let cfg = &first.prep.cfg;
    let (b, entered) = block_at(first, unit)?;
    if entered {
        return None;
    }
    let body = &cfg[b].versions.first()?.body;
    let handler: Vec<ValueId> = body.iter().copied().filter(|v| matches!(cfg[*v].op, Op::LoadGlobal(n) if cfg.names[n as usize] == "handle_torch_function")).collect();
    let mut calls = 0;
    for v in body {
        let ins = &cfg[*v];
        match ins.op {
            Op::Call { .. } if ins.args.first().is_some_and(|f| handler.contains(f)) || ins.args.get(1).is_some_and(|f| handler.contains(f)) => calls += 1,
            Op::Bytecode { opcode: opcodes::CALL_FUNCTION_EX, .. } if ins.args.first().is_some_and(|f| handler.contains(f)) => calls += 1,
            Op::Call { .. } | Op::Bytecode { opcode: opcodes::CALL_FUNCTION_EX, .. } => return None,
            Op::StoreAttr(_) | Op::StoreDeref { .. } | Op::DeleteDeref { .. } => return None,
            Op::Bytecode { opcode, .. }
                if matches!(
                    opcode,
                    opcodes::STORE_GLOBAL | opcodes::DELETE_GLOBAL | opcodes::STORE_SUBSCR | opcodes::DELETE_SUBSCR | opcodes::DELETE_ATTR | opcodes::STORE_NAME | opcodes::DELETE_NAME
                ) =>
            {
                return None;
            }
            _ => {}
        }
    }
    (calls > 0).then(|| body.iter().map(|v| cfg[*v].origin).collect())
}

// Whether Python function `f` ran its torch ops in its own frame, entering
// no other Python frame, and writes nothing but its own locals: then f is a
// leaf, which Dynamo's in-graph functions (`F.relu`, `F.layer_norm`) usually
// are, and a call of it can be treated like a call of a builtin.
fn is_leaf(f: &Bound<'_, PyAny>) -> bool {
    let Some(code) = asked_attr(f, "__code__") else { return false };
    let Ok(c) = (unsafe { lookup(&code) }) else { return false };
    let first = c.first();
    let writes = first.prep.cfg.instrs.iter().any(|i| match i.op {
        Op::StoreAttr(_) | Op::StoreDeref { .. } | Op::DeleteDeref { .. } => true,
        Op::Bytecode { opcode, .. } => matches!(
            opcode,
            opcodes::STORE_GLOBAL | opcodes::DELETE_GLOBAL | opcodes::STORE_SUBSCR | opcodes::DELETE_SUBSCR | opcodes::DELETE_ATTR | opcodes::STORE_NAME | opcodes::DELETE_NAME
        ),
        _ => false,
    });
    let effects = unsafe { &*first.prep.effects.get() };
    // A call in it that ran nothing is one of a callable the engine's own
    // tables have: no operator is no sign of no effect (see shown.rs).
    let callees = unsafe { &*first.prep.callees.get() };
    let quiet_known = first.prep.cfg.instrs.iter().enumerate().all(|(i, ins)| {
        let v = ValueId(i as u32);
        let ran_nothing = effects.get(Site::Instr(v)).iter().all(|(seq, _)| seq.is_empty());
        !is_call(&ins.op) || !ran_nothing || callees.get(&v).is_none() || callees.get(&v).and_then(|c| c.get(f.py())).is_some_and(|g| shown::computes(&g) && rules::advice_callee(g.as_ptr()).is_ok())
    });
    !writes && quiet_known && effects.sites().all(|(seqs, varies)| !varies && seqs.iter().flat_map(|(seq, _)| seq).all(|e| matches!(e, effects::Effect::TorchOp { .. })))
}

// Whether `f` is torch._C._has_torch_function{,_unary,_variadic}.
fn is_has_torch_function(f: &Bound<'_, PyAny>) -> bool {
    let Ok(c) = crate::exec::interp::module(f.py(), "torch._C") else { return false };
    ["_has_torch_function", "_has_torch_function_unary", "_has_torch_function_variadic"]
        .iter()
        .any(|n| c.getattr(*n).is_ok_and(|g| g.is(f)))
}

// Whether Dynamo puts calls to `f` in its graphs.
fn is_in_graph(f: &Bound<'_, PyAny>) -> bool {
    crate::exec::interp::module(f.py(), "torch._dynamo.trace_rules")
        .and_then(|m| m.call_method1("lookup", (f,)))
        .and_then(|r| r.getattr("__name__"))
        .and_then(|n| n.extract::<String>())
        .is_ok_and(|n| n == "TorchInGraphFunctionVariable")
}

// The Compiled of `code` (or of a function's `__code__`), which lives as long
// as the code object.
unsafe fn lookup<'a>(code: &Bound<'_, PyAny>) -> PyResult<&'a Compiled> {
    let code = asked_attr(code, "__code__").unwrap_or_else(|| code.clone());
    let mut p: *mut c_void = std::ptr::null_mut();
    let index = extra_index();
    if index < 0 || PyUnstable_Code_GetExtra(code.as_ptr(), index, &mut p) < 0 {
        return Err(PyErr::fetch(code.py()));
    }
    if p == compilers::mark() {
        return Err(pyo3::exceptions::PyValueError::new_err("it is code of a compiler or of a function transform, which runs on CPython"));
    }
    if p == left::mark() {
        return Err(pyo3::exceptions::PyValueError::new_err("no plan could be made for its code, which runs on CPython"));
    }
    if p.is_null() || p == trampoline::mark() {
        return Err(pyo3::exceptions::PyValueError::new_err("the CFG executor hasn't run this code"));
    }
    Ok(program::shown(&*(p as *const Compiled)))
}

// The Compiled of `code` (see lookup), or of the clone `path` leads to: each
// instr has a clone in the Compiled before it. Clones live as long as the
// Plans holding them, so as long as `code`'s Compiled.
unsafe fn resolve<'a>(code: &Bound<'_, PyAny>, path: &[u32]) -> PyResult<&'a Compiled> {
    let mut c: &Compiled = lookup(code)?;
    for v in path {
        let Some(cl) = c.plan().prep.clones.get(&ValueId(*v)) else {
            return Err(pyo3::exceptions::PyValueError::new_err(format!("%{v} has no clone")));
        };
        c = &*Arc::as_ptr(&cl.compiled);
    }
    Ok(c)
}

/// For coverage reports: the clones the CFG the executor runs for `code` has
/// (or the clone `clone` leads to, see cfg_observed), as (instr, the cloned
/// function's qualname).
#[pyfunction]
#[pyo3(signature = (code, clone=vec![]))]
pub fn _cfg_clones(code: &Bound<'_, PyAny>, clone: Vec<u32>) -> PyResult<Vec<(u32, String)>> {
    let c = unsafe { resolve(code, &clone)? };
    let mut out: Vec<(u32, String)> = c
        .plan()
        .prep
        .clones
        .iter()
        .map(|(v, cl)| (v.0, cl.code.bind(code.py()).getattr("co_qualname").and_then(|q| q.extract()).unwrap_or_default()))
        .collect();
    out.sort();
    Ok(out)
}

struct Observed<'a> {
    by_cfg: HashMap<*const Cfg, &'a Prepared>,
    effects: bool,
    types: bool,
}

impl Annotations for Observed<'_> {
    fn notes(&self, cfg: &Cfg, site: Site) -> Vec<String> {
        if !self.effects {
            return vec![];
        }
        let prep = self.by_cfg[&(cfg as *const Cfg)];
        let mut lines = vec![];
        if let Site::Instr(v) = site {
            // Describing runs Python code, which may record, so not holding
            // the table.
            let py = unsafe { Python::assume_attached() };
            let callee = unsafe { &*prep.callees.get() }.get(&v).map(|c| c.clone_ref(py));
            if prep.clones.contains_key(&v) {
                lines.push("cloned".into());
            }
            if let Some(c) = callee {
                let via = match c.via() {
                    Some(effects::Via::Call) => " (via __call__)",
                    Some(effects::Via::Getattr) => " (via __getattr__)",
                    _ => "",
                };
                lines.push(format!("callee {}{via}", c.describe(py)));
            }
        }
        let table = unsafe { &*prep.effects.get() };
        for (seq, n) in table.get(site) {
            let s = if *n == 1 { "" } else { "s" };
            lines.push(format!("effects [{n} visit{s}]:"));
            lines.extend(seq.iter().map(|e| format!("  {e}")));
        }
        if table.varies(site) {
            lines.push("effects vary (more sequences than kept)".into());
        }
        lines
    }

    fn value(&self, cfg: &Cfg, v: ValueId) -> Option<String> {
        if !self.types {
            return None;
        }
        let table = unsafe { &*self.by_cfg[&(cfg as *const Cfg)].types.get() };
        table[v.idx()].ty.as_ref().map(|t| t.to_string())
    }
}

// Whether this thread is on the executor: inside a call of
// call_with_cfg_execution and not in outside_executor.
pub(crate) fn on_executor() -> bool {
    ACTIVE.get() != 0
}

// Makes every table of the crate whose making runs Python code (locks.rs,
// rule 4): called where a function goes onto the executor, before the
// thread is on it. Threads that arrive together each make them; a thread
// that is past this line finds every one made. A table that is not listed
// in `make_tables` is made where it is first asked for, and counted if
// that is on the executor.
// Ok(false): the tables are not there and the call runs on CPython, for one
// of two reasons.
//   - This thread is in the middle of making them, and the Python code of
//     the making ran code of the program that came to the door again (a
//     signal handler, a finalizer, a collection's callback). That call does
//     not start the making again: a handler that runs every few
//     milliseconds would nest until the interpreter's recursion limit, and
//     nothing would ever be made.
//   - The making failed with an Exception (a module it needs is in the
//     middle of its own import on this thread, the recursion limit is
//     near, memory is short). Nothing of the table that failed is kept, no
//     table of defaults stands in for it, the report says why
//     (left::tables), and the next call makes it again.
// Err: an exception that is no Exception came out of the making (the
// program's interrupt arrived in it): it is the program's, and the call
// raises it.
fn ready(py: Python<'_>) -> PyResult<bool> {
    static MADE: AtomicBool = AtomicBool::new(false);
    thread_local! {
        static MAKING: Cell<bool> = const { Cell::new(false) };
    }
    struct Made;
    impl Drop for Made {
        fn drop(&mut self) {
            MAKING.set(false);
        }
    }
    if MADE.load(Ordering::Acquire) {
        return Ok(true);
    }
    if MAKING.replace(true) {
        return Ok(false);
    }
    let _made = Made;
    match make_tables(py) {
        Ok(()) => {
            MADE.store(true, Ordering::Release);
            Ok(true)
        }
        Err(e) if e.is_instance_of::<pyo3::exceptions::PyException>(py) => {
            left::tables(&e);
            Ok(false)
        }
        Err(e) => Err(e),
    }
}

fn make_tables(py: Python<'_>) -> PyResult<()> {
    trampoline::init(py)?;
    shown::ready(py)?;
    rules::ready(py)?;
    MAKERS.ready(py)?;
    MUTATORS.ready(py)?;
    PURE_BUILTINS.ready(py)?;
    TORCH_VALUE_TYPES.ready(py)?;
    FUNCTION_APPLY.ready(py)?;
    SET_GRAD.ready(py)?;
    reads::ready(py)?;
    writes::ready(py)?;
    value_reads::ready(py)?;
    unlogged::ready(py)?;
    built::ready(py)?;
    backward::ready(py)
}

/// Call `func(*args, **kwargs)`, running every Python frame entered on this
/// thread during the call through the CFG executor.
#[pyfunction]
#[pyo3(signature = (func, /, *args, **kwargs))]
pub fn call_with_cfg_execution<'py>(
    func: &Bound<'py, PyAny>,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    // (A thread that CPython ends in the Python code of the tables' making
    // is parked, as under the frame hook: no hook is installed yet when
    // the first thread arrives.)
    let ends = unsafe { ThreadEnds::enter() };
    let made = ready(func.py());
    unsafe { ends.leave() };
    if !made? {
        return func.call(args, kwargs);
    }
    if let Some(program) = program::bypass_due() {
        bypass_cold(&program);
    }
    region::next_call();
    let _guard = ExecGuard::new();
    let _ops = (RECORD.load(Ordering::Relaxed) || torch_ops::printing()).then(torch_ops::OpHookGuard::new);
    func.call(args, kwargs)
}
