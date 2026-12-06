// The operator log (oplog.rs) as plain Python data, for the code that builds
// a graph from it (torch/_rust_inductor/build.py) and for tests. Apart from
// oplog.rs because the test entry calls a function of the program.
//
// The data: {"ops": [...], "word": int, "word_closed": int, "ambient":
// (int, int) | None, "frames": int, "abandoned": str | None}; an operator is
// {"name": "aten::add", "overload": "Tensor", "serial": int, "word": int,
// "flags": (str, ...), "below": int, "writes": (argument position, ...),
// "args": [value, ...], "outs": [value, ...]}; a call that is no operator
// (oplog.rs `call`) is {"name": "vm::call", "flags": ("call", ...), "args":
// [("int", its index), the tensors it was handed], "outs": [the tensors it
// returned]}; a value is a tuple whose first member is its kind:
//   ("none",)  ("undefined",)  ("int", 3)  ("float", 2.0)  ("bool", True)
//   ("complex", 1j)  ("str", "mean")  ("generator", address)
//   ("number", 2.0)       a Python number the argument parser wrapped
//   ("dtype", torch.float32, 6)  ("layout", torch.strided, 0)
//   ("memory_format", torch.channels_last, 2)
//   ("device", device(type='cpu'), 0, -1)
//   ("list", [value, ...])
//   ("unknown", "what the stack held")
//   ("tensor", {"id": int, "obj": the tensor or None if it died, "storage":
//     int, "offset": int, "version": int, "sizes" and "strides": tuple or
//     None, "dtype", "device" and "layout": torch's objects or None,
//     "requires_grad", "grad_fn", "py_grad_fn", "inference", "conj", "neg":
//     bool})
// Taking the data is what makes references: to the tensors that are alive
// then, and from then on. The log itself holds none.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyDict, PyList, PyTuple};

use super::oplog::{self, Log, Op};
use crate::bindings::ffi::op_hook::{tensor_ident, TensorIdent};
use crate::bindings::ffi::oplog::{oplog_alive, oplog_object, LogBit, LogFlag, LogKind, LogTensor, LogValue};

const FLAGS: [(LogFlag, &str); 9] = [
    (LogFlag::Unreadable, "unreadable"),
    (LogFlag::Draws, "draws"),
    (LogFlag::ReadsValue, "reads_value"),
    (LogFlag::DataSized, "data_sized"),
    (LogFlag::Unknown, "unknown"),
    (LogFlag::Raised, "raised"),
    (LogFlag::Backward, "backward"),
    (LogFlag::Python, "python"),
    (LogFlag::Call, "call"),
];

const BITS: [(LogBit, &str); 6] = [
    (LogBit::RequiresGrad, "requires_grad"),
    (LogBit::GradFn, "grad_fn"),
    (LogBit::PyGradFn, "py_grad_fn"),
    (LogBit::Inference, "inference"),
    (LogBit::Conj, "conj"),
    (LogBit::Neg, "neg"),
];

// The object C++ made for a value (a new reference), None where it made none.
fn object(py: Python<'_>, made: usize) -> Bound<'_, PyAny> {
    if made == 0 {
        return py.None().into_bound(py);
    }
    unsafe { Bound::from_owned_ptr(py, made as *mut pyo3::ffi::PyObject) }
}

fn tensor<'py>(py: Python<'py>, log: &Log, op: &Op, t: &LogTensor) -> PyResult<Bound<'py, PyDict>> {
    let fields = t.bits & LogBit::NoFields.repr == 0;
    let of = |kind: LogKind, n: i8, value: i8| if fields { object(py, oplog_object(kind.repr, n as u32, value as i64)) } else { py.None().into_bound(py) };
    let d = PyDict::new(py);
    d.set_item("id", t.weak)?;
    d.set_item("obj", object(py, oplog_alive(t.weak)))?;
    d.set_item("storage", t.storage)?;
    d.set_item("offset", t.offset)?;
    d.set_item("version", t.version)?;
    d.set_item("sizes", if fields { PyTuple::new(py, log.sizes(op, t))?.into_any() } else { py.None().into_bound(py) })?;
    d.set_item("strides", log.strides(op, t).map(|s| PyTuple::new(py, s)).transpose()?)?;
    d.set_item("dtype", object(py, oplog_object(LogKind::Dtype.repr, 0, t.dtype as i64)))?;
    d.set_item("device", of(LogKind::Device, t.device_type, t.device_index))?;
    d.set_item("layout", of(LogKind::Layout, 0, t.layout))?;
    for (bit, name) in BITS {
        d.set_item(name, t.bits & bit.repr != 0)?;
    }
    Ok(d)
}

// The value at `at` of `values`, which is moved behind it and its members.
fn value<'py>(py: Python<'py>, log: &Log, op: &Op, values: &[LogValue], at: &mut usize) -> PyResult<Bound<'py, PyAny>> {
    let Some(v) = values.get(*at) else {
        return Err(PyRuntimeError::new_err("torch.vm: an operator's record ends inside a list"));
    };
    *at += 1;
    let number = |plain: &'static str| if v.n == 1 { "number" } else { plain };
    let made = || object(py, oplog_object(v.kind.repr, v.n, v.i));
    let text = || String::from_utf8_lossy(log.text(op, v)).into_owned();
    Ok(match v.kind {
        LogKind::None => ("none",).into_pyobject(py)?.into_any(),
        LogKind::Undefined => ("undefined",).into_pyobject(py)?.into_any(),
        LogKind::Tensor => ("tensor", tensor(py, log, op, log.tensor(op, v))?).into_pyobject(py)?.into_any(),
        LogKind::Int => (number("int"), v.i).into_pyobject(py)?.into_any(),
        LogKind::Double => (number("float"), v.f).into_pyobject(py)?.into_any(),
        LogKind::Bool => (number("bool"), v.i != 0).into_pyobject(py)?.into_any(),
        LogKind::Complex => (number("complex"), PyComplex::from_doubles(py, v.f, f64::from_bits(v.i as u64))).into_pyobject(py)?.into_any(),
        LogKind::Str => ("str", text()).into_pyobject(py)?.into_any(),
        LogKind::Dtype => ("dtype", made(), v.i).into_pyobject(py)?.into_any(),
        LogKind::Layout => ("layout", made(), v.i).into_pyobject(py)?.into_any(),
        LogKind::MemoryFormat => ("memory_format", made(), v.i).into_pyobject(py)?.into_any(),
        LogKind::Device => ("device", made(), v.n, v.i).into_pyobject(py)?.into_any(),
        LogKind::Generator => ("generator", v.i as usize).into_pyobject(py)?.into_any(),
        LogKind::List => {
            let members = PyList::empty(py);
            for _ in 0..v.n {
                members.append(value(py, log, op, values, at)?)?;
            }
            ("list", members).into_pyobject(py)?.into_any()
        }
        _ => ("unknown", text()).into_pyobject(py)?.into_any(),
    })
}

fn values<'py>(py: Python<'py>, log: &Log, op: &Op, values: &[LogValue]) -> PyResult<Bound<'py, PyList>> {
    let (out, mut at) = (PyList::empty(py), 0);
    while at < values.len() {
        out.append(value(py, log, op, values, &mut at)?)?;
    }
    Ok(out)
}

// See the head. Needs no error pending.
pub fn plain<'py>(py: Python<'py>, log: &Log) -> PyResult<Bound<'py, PyDict>> {
    let ops = PyList::empty(py);
    for op in &log.ops {
        let (args, outs) = log.values(op);
        let head = &op.head;
        let d = PyDict::new(py);
        d.set_item("name", log.name(op))?;
        d.set_item("overload", log.overload(op))?;
        d.set_item("serial", head.serial)?;
        d.set_item("word", head.word)?;
        d.set_item("flags", PyTuple::new(py, FLAGS.iter().filter(|(f, _)| head.flags & f.repr != 0).map(|(_, name)| *name).collect::<Vec<_>>())?)?;
        d.set_item("below", head.below)?;
        d.set_item("writes", PyTuple::new(py, (0..64usize).filter(|k| head.writes >> k & 1 != 0).collect::<Vec<_>>())?)?;
        d.set_item("args", values(py, log, op, args)?)?;
        d.set_item("outs", values(py, log, op, outs)?)?;
        ops.append(d)?;
    }
    let d = PyDict::new(py);
    d.set_item("ops", ops)?;
    d.set_item("word", log.word)?;
    d.set_item("word_closed", log.word_closed)?;
    d.set_item("ambient", log.ambient.map(|w| (w.a, w.b)))?;
    d.set_item("frames", log.frames)?;
    d.set_item("abandoned", log.abandoned.as_deref())?;
    Ok(d)
}

/// For tests: `func(*args, **kwargs)` on CPython under a window of the
/// operator log. Returns (result, the log as plain data: see the head of
/// this file). An error of `func` is raised, with no log.
#[pyfunction]
#[pyo3(signature = (func, /, *args, **kwargs))]
pub fn _oplog<'py>(
    func: &Bound<'py, PyAny>,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyDict>)> {
    let py = func.py();
    let _frames = crate::exec::FramesHooked::new();
    let window = oplog::open().map_err(PyRuntimeError::new_err)?;
    let result = func.call(args, kwargs);
    let log = window.close();
    Ok((result?, plain(py, &log)?))
}

/// The identity the log has for a tensor (0: `tensor` is none): the "id" of
/// its records while a window that saw it is open, and of the plain data
/// while the tensor lives.
#[pyfunction]
pub fn _oplog_id(tensor: &Bound<'_, PyAny>) -> usize {
    let mut ident = TensorIdent::default();
    tensor_ident(tensor.as_ptr() as usize, &mut ident);
    ident.tensor
}

/// `func(*args, **kwargs)` with the thread's window paused: what it runs is
/// not logged.
#[pyfunction]
#[pyo3(signature = (func, /, *args, **kwargs))]
pub fn _oplog_paused<'py>(func: &Bound<'py, PyAny>, args: &Bound<'py, PyTuple>, kwargs: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
    let _paused = oplog::pause();
    func.call(args, kwargs)
}

/// One record of the thread's open window for a call that is no operator
/// (oplog.rs `call`): `args` and `outs` are lists of the tensors it was
/// handed and returned.
#[pyfunction]
pub fn _oplog_call(index: i64, args: &Bound<'_, PyList>, outs: &Bound<'_, PyList>) {
    let of = |xs: &Bound<'_, PyList>| xs.iter().map(|x| x.as_ptr() as usize).collect::<Vec<_>>();
    oplog::call(index, &of(args), &of(outs));
}

/// The window of this thread is given up for `why` (`oplog::abandon`).
#[pyfunction]
pub fn _oplog_abandon(why: &str) {
    oplog::abandon(why);
}
