// The operator log: what the dispatcher ran on this thread while a WINDOW was
// open, kept so that a graph can be built from it afterwards. The run under
// a window is the program's ordinary run: no mode is pushed, nothing of the
// program is patched or stood in for, and every operator runs the kernel it
// runs without the window (csrc/op_hook.cpp continues it at the keys below
// PreDispatch). Nothing here calls the program, takes a reference to one of
// its objects or needs the GIL, apart from `open` and `Window::close`, which
// read the ambient word (exec/ambient.rs).
//
// What a window is given: every operator that reaches the PreDispatch key on
// this thread with no reported operator above it that the window did not see
// begin (csrc/op_hook.h `op_hook_log`: the depth at `open` marks the top
// level; an operator that runs inside a logged one is part of it: it gets
// no record, is counted in the record's `below` and adds its tags to the
// record's flags), and every Python frame entered (exec::enter).
//
// What a record holds: the operator's name and overload; each argument as it
// was BEFORE the kernel ran and each result: a tensor by two weak counts
// (its TensorImpl and its storage: an identity that no other object can take
// while the log lives) with its sizes, dtype, device, layout, storage
// offset, version and a few bits; everything else by value (see LogKind in
// bindings/ffi.rs: a dtype, a layout, a memory format and a device by c10's
// enumerators, a generator by the address of its state, which is not held);
// the thread's word in front of the kernel (`oplog_word`: grad mode,
// inference mode, forward grad, autocast per device type, the default
// dtype); which arguments its schema says it writes; its tags; whether it
// raised; whether the autograd engine ran it; whether a Python frame was
// entered while it ran (not a frame of a kernel that is the operator's own,
// nor one entered under such a frame: `Kernel`).
//
// What it guarantees
//   - THE LOG HOLDS NOTHING OF THE PROGRAM: a tensor the program lets go of
//     under a window dies where it dies without one (its memory is freed, its
//     weak references are called, its `__del__` runs there). A dead tensor's
//     record keeps its identity and what was read of it;
//   - with no window open nothing is recorded and the hook is not installed
//     for the log's sake; one window per thread: a second `open` is refused;
//   - a window never outlives the Rust scope that opened it: `open` hands
//     out a `Window`, a value of that scope that cannot be sent to another
//     thread; closing it gives the log, and dropping it any other way (an
//     early return, an error passed on, a panic) ends the window and lets go
//     of what was logged;
//   - `abandon(why)` from anywhere on the thread: the records go at once,
//     nothing more is logged, and the `Window` then closes to a log that
//     says why. The program's run is not touched by any of this.
//   - A CALL THAT IS NO OPERATOR is one record where its caller says so
//     (`call`: a callable that a pass merged into a region to be run as it
//     is). Its caller pauses the window around the call (`pause`): nothing
//     the call runs is logged and no Python frame it enters is looked at.
//     The record holds the tensors the call was handed and returned as an
//     operator's record holds its own, and LogFlag::Call.
// What it cannot see, so a consumer must not take the log for the whole run
//   - what is no operator: a tensor filled through `numpy()` or a buffer,
//     `requires_grad_`, `.grad` set, `.data` assigned, a tensor made by
//     `torch.from_numpy` or `torch.tensor(...)` (it appears as an argument
//     that no record returned), the outputs of a torch.autograd.Function
//     being given their node (LogBit::PyGradFn says so where such a tensor is
//     seen again);
//   - a write no schema declares (batch norm's running statistics);
//   - operators on other threads (the backward of a CUDA graph);
//   - operators run while the key was taken out of the thread's include set
//     and put back between two looks of the log (`open`, `close`, every
//     Python frame): the hole witness.rs describes.
//
// THE DEFAULT: what cannot be read is flagged on its record (Unreadable, a
// value of kind Unknown), a thread whose operators cannot be seen at a look
// abandons the window, and so does a window with more than LIMIT records.
// An abandoned log has no records: nothing can be built from it.

use std::cell::Cell;
use crate::exec::cells::{Borrows, ThreadCell};
use std::marker::PhantomData;
use std::ops::Range;

use crate::bindings::ffi::oplog::{op_hook_log, op_hook_log_pause, oplog_call, oplog_let_go, oplog_word, LogBit, LogFlag, LogHead, LogTensor, LogValue};
use crate::bindings::ffi::op_hook::{op_hook_depth, op_hook_seeing};
use crate::bindings::ffi::Word;

// The records of one window at most: a loop that runs longer under one is
// abandoned rather than kept in memory.
pub const LIMIT: usize = 1 << 17;

// One logged operator; its values, tensors, sizes and text are ranges of the
// log's (read them through `Log`).
pub struct Op {
    pub head: LogHead,
    name: Range<usize>,
    overload: Range<usize>,
    values: Range<usize>,
    tensors: usize,
    sizes: usize,
    text: usize,
}

pub struct Log {
    pub ops: Vec<Op>,
    values: Vec<LogValue>,
    tensors: Vec<LogTensor>,
    sizes: Vec<i64>,
    text: Vec<u8>,
    // The ambient word at `open` (None: it could not be read), and the
    // operators' word at `open` and at `close`.
    pub ambient: Option<Word>,
    pub word: u64,
    pub word_closed: u64,
    // Python frames entered while the window was open.
    pub frames: u32,
    // Why it has no records.
    pub abandoned: Option<String>,
    // op_hook_depth() at `open`.
    base: u32,
    // A frame was entered under the operator in flight.
    python: bool,
    // The counts in `tensors` are given back on the thread that took them.
    here: PhantomData<*const ()>,
}

impl Log {
    fn new(why: Option<&str>) -> Log {
        Log {
            ops: Vec::new(),
            values: Vec::new(),
            tensors: Vec::new(),
            sizes: Vec::new(),
            text: Vec::new(),
            ambient: None,
            word: 0,
            word_closed: 0,
            frames: 0,
            abandoned: why.map(str::to_string),
            base: 0,
            python: false,
            here: PhantomData,
        }
    }
    fn forget(&mut self, why: &str) {
        if self.abandoned.is_none() {
            self.abandoned = Some(why.to_string());
        }
        self.tensors.iter().for_each(oplog_let_go);
        self.tensors.clear();
        self.ops.clear();
        self.values.clear();
        self.sizes.clear();
        self.text.clear();
    }
    pub fn name(&self, op: &Op) -> &str {
        std::str::from_utf8(&self.text[op.name.clone()]).unwrap_or("")
    }
    pub fn overload(&self, op: &Op) -> &str {
        std::str::from_utf8(&self.text[op.overload.clone()]).unwrap_or("")
    }
    // The values of its arguments, then of its results (LogKind::List: its
    // members follow it).
    pub fn values(&self, op: &Op) -> (&[LogValue], &[LogValue]) {
        self.values[op.values.clone()].split_at(op.head.args as usize)
    }
    // The tensor a value of kind Tensor of `op` names.
    pub fn tensor(&self, op: &Op, value: &LogValue) -> &LogTensor {
        &self.tensors[op.tensors + value.n as usize]
    }
    pub fn sizes(&self, op: &Op, tensor: &LogTensor) -> &[i64] {
        let at = op.sizes + tensor.at as usize;
        &self.sizes[at..at + tensor.dims as usize]
    }
    // A strided tensor's strides.
    pub fn strides(&self, op: &Op, tensor: &LogTensor) -> Option<&[i64]> {
        let at = op.sizes + (tensor.at + tensor.dims) as usize;
        (tensor.bits & LogBit::Strides.repr != 0).then(|| &self.sizes[at..at + tensor.dims as usize])
    }
    // The bytes of a value of kind Str or Unknown of `op`.
    pub fn text(&self, op: &Op, value: &LogValue) -> &[u8] {
        let at = op.text + value.i as usize;
        &self.text[at..at + value.n as usize]
    }
}

impl Drop for Log {
    fn drop(&mut self) {
        self.tensors.iter().for_each(oplog_let_go);
    }
}

thread_local! {
    static OPEN: ThreadCell<Option<Log>> = const { ThreadCell::new(None) };
    // Whether a window on this thread collects.
    static LIVE: Cell<bool> = const { Cell::new(false) };
    // How many `Paused` live on this thread.
    static PAUSES: Cell<u32> = const { Cell::new(0) };
    // How many `Kernel` live on this thread.
    static KERNELS: Cell<u32> = const { Cell::new(0) };
    // Whether the frame this thread entered last is what flagged the
    // operator in flight (`Log.python`): `kernel` takes that flag back.
    static FLAGGED: Cell<bool> = const { Cell::new(false) };
}

// An open window: a value of the scope that opened it (see the head).
pub struct Window {
    here: PhantomData<*const ()>,
}

// How many records the thread's open window holds (0: none is open).
pub fn count() -> usize {
    OPEN.read(|o| o.as_ref().map_or(0, |log| log.ops.len())).unwrap_or_default()
}

// Opens the thread's window. Needs the GIL (the ambient word is read).
pub fn open() -> Result<Window, &'static str> {
    if OPEN.read(|o| o.is_some()).unwrap_or(true) {
        return Err("a window is already open on this thread");
    }
    let mut log = Log::new(None);
    log.ambient = super::ambient::word();
    log.word = oplog_word();
    log.base = op_hook_depth();
    let seeing = op_hook_log(true);
    if !seeing || log.word == u64::MAX {
        op_hook_log(false);
        log.abandoned = Some("the thread's operators cannot be seen".into());
    }
    LIVE.set(log.abandoned.is_none());
    if LIVE.get() && PAUSES.get() != 0 {
        op_hook_log_pause(true);
    }
    OPEN.write(|o| *o = Some(log));
    Ok(Window { here: PhantomData })
}

// Ends the window, if one is open.
fn end() -> Option<Log> {
    let seeing = !LIVE.get() || op_hook_seeing();
    if LIVE.replace(false) {
        op_hook_log(false);
    }
    let mut log = OPEN.write(|o| o.take()).unwrap_or_default()?;
    log.word_closed = oplog_word();
    if !seeing {
        log.forget("the thread's operators could not be seen at the close");
    }
    Some(log)
}

impl Window {
    pub fn close(self) -> Log {
        end().unwrap_or_else(|| Log::new(Some("the window was closed before")))
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        end();
    }
}

// The window of this thread, if one is open, logs nothing from here and
// forgets what it logged. A second reason does not replace the first.
pub fn abandon(why: &str) {
    if LIVE.replace(false) {
        op_hook_log(false);
    }
    // Taken out before it lets go: giving back a count runs no code of the
    // program, but nothing is borrowed while C++ runs.
    if let Some(mut log) = OPEN.write(|o| o.take()).unwrap_or_default() {
        log.forget(why);
        OPEN.write(|o| *o = Some(log));
    }
}

// While it lives, the window of this thread logs nothing: for operators the
// engine runs itself, and for a call that gets one record of its own
// (`call`). A value of the scope that paused, like `Window`. Where the last
// one ends, the window looks whether it sees the thread's operators again,
// as it does at a Python frame.
pub struct Paused {
    here: PhantomData<*const ()>,
}

pub fn pause() -> Paused {
    PAUSES.set(PAUSES.get() + 1);
    if LIVE.get() {
        op_hook_log_pause(true);
    }
    Paused { here: PhantomData }
}

impl Drop for Paused {
    fn drop(&mut self) {
        PAUSES.set(PAUSES.get() - 1);
        if PAUSES.get() == 0 && LIVE.get() {
            op_hook_log_pause(false);
            let depth = op_hook_depth();
            let under = OPEN.read(|o| o.as_ref().is_some_and(|log| depth > log.base)).unwrap_or_default();
            if !under && !op_hook_seeing() {
                abandon("the thread's operators could not be seen behind a pause");
            }
        }
    }
}

// Whether an operator that the window of this thread logs is in flight: one
// that began under the window, while it collected, and has not returned.
pub fn under() -> bool {
    // (The cell refused: not known, so no.)
    LIVE.get() && PAUSES.get() == 0 && OPEN.read(|o| o.as_ref().is_some_and(|log| op_hook_depth() > log.base)).unwrap_or(false)
}

// Lives while the dispatcher runs a kernel written in Python that is the
// operator's own (router.rs says which is): its frame and the frames
// entered meanwhile are inside the operator, as the operators they run are,
// and flag no record. A value of the scope that runs the kernel's frame.
pub struct Kernel {
    here: PhantomData<*const ()>,
}

// For the frame that `frame_entered` was told of last: the hook calls it
// before it runs that frame, with no frame entered in between.
pub fn kernel() -> Kernel {
    if FLAGGED.take() {
        // (The cell refused: the flag stays, and the record says a frame
        // was entered.)
        OPEN.write(|o| {
            if let Some(log) = o.as_mut() {
                log.python = false;
            }
        });
    }
    KERNELS.set(KERNELS.get() + 1);
    Kernel { here: PhantomData }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        KERNELS.set(KERNELS.get() - 1);
    }
}

// One record for a call that is no operator (see the head): `index` names
// it for the consumer, `args` and `outs` are the tensors it was handed and
// returned (Python objects, borrowed; an object that is no tensor makes the
// record Unreadable). Needs the GIL. A window that collects and does not
// take the record is abandoned; with no window nothing is done.
pub fn call(index: i64, args: &[usize], outs: &[usize]) {
    if LIVE.get() && !unsafe { oplog_call(index, args.as_ptr(), args.len(), outs.as_ptr(), outs.len()) } {
        abandon("a call that is no operator could not be put into the log");
    }
}

// From exec::enter, for every Python frame entered on this thread.
pub fn frame_entered() {
    FLAGGED.set(false);
    // (Paused: what runs is not the window's to see; `Paused` looks again.
    // Under a kernel that is its operator's own: the operator's.)
    if !LIVE.get() || PAUSES.get() != 0 || KERNELS.get() != 0 {
        return;
    }
    let depth = op_hook_depth();
    let under = OPEN.write(|o| {
        o.as_mut().is_some_and(|log| {
            log.frames += 1;
            let under = depth > log.base;
            FLAGGED.set(under && !log.python);
            log.python |= under;
            under
        })
    }).unwrap_or_default();
    // Under a logged operator the key is out for that operator's sake.
    if !under && !op_hook_seeing() {
        abandon("the thread's operators could not be seen at a Python frame");
    }
}

// From the PreDispatch hook, maybe without the GIL: an operator of the top
// level returned (or raised). False: no window took the record, and the
// counts of its tensors stay the caller's to give back.
pub fn on_oplog_op(name: &str, overload: &str, head: &LogHead, values: &[LogValue], tensors: &[LogTensor], sizes: &[i64], text: &[u8]) -> bool {
    let taken = OPEN.write(|open| {
        let Some(log) = open.as_mut().filter(|log| log.abandoned.is_none()) else { return false };
        if log.ops.len() >= LIMIT {
            log.forget("more operators than a window keeps");
            return false;
        }
        let mut head = *head;
        if std::mem::take(&mut log.python) {
            head.flags |= LogFlag::Python.repr;
        }
        let at = log.text.len();
        log.text.extend_from_slice(name.as_bytes());
        log.text.extend_from_slice(overload.as_bytes());
        let op = Op {
            head,
            name: at..at + name.len(),
            overload: at + name.len()..log.text.len(),
            values: log.values.len()..log.values.len() + values.len(),
            tensors: log.tensors.len(),
            sizes: log.sizes.len(),
            text: log.text.len(),
        };
        log.values.extend_from_slice(values);
        log.tensors.extend_from_slice(tensors);
        log.sizes.extend_from_slice(sizes);
        log.text.extend_from_slice(text);
        log.ops.push(op);
        true
    });
    taken.unwrap_or(false)
}
