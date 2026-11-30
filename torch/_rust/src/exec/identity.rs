//! Which objects of a call are one object: a region is recorded for what its
//! trace found of that, and entered only by a call of which it holds again.
//!
//! A trace knows an object by its identity. A region finds some of what its
//! trace was handed by where it is, not by which object it is: a tensor by
//! its key (exec/overlap.rs holds how those stand to one another), and a
//! list, a dict or another holder inside its arguments by the structure of
//! the argument. The body may have come by the same holder another way (a
//! global, an attribute, an item of something else: what the recorded reads
//! lead to, exec/reads.rs), and a later call may bring two objects where the
//! trace had one, or one where it had two. The same of two places inside the
//! arguments: what a region writes to the holder at one of them (or hands on
//! from it) is the other's too only on a call that brings one object to both.
//!
//! Given: `same`, for any objects by address. For `Identity`: the holders
//! of the traced call that have a place inside the arguments, each with its
//! place, and the trace's reads once what was read from those holders is
//! forgotten.
//!
//! A place is `arg i`, then any number of steps, each read by C code that
//! runs nothing of the program:
//!   - item n of an exact list or an exact tuple;
//!   - the n-th value, in the dict's own order, of an exact dict (never a
//!     look-up by key: no `__hash__`, no `__eq__`).
//! What is inside anything else (a pytree node, a namedtuple, a function
//! made of parts, a cell) has no place and is not given.
//!
//! Guarantees:
//!   - `same(n, obj)` is the one answer to "which of these n objects are one
//!     object": for each that is not the first of its object, (it, the
//!     first); and the firsts, in order.
//!   - `holds(args)` is true only on a call whose arguments have an object
//!     at every place, and of which, for every place: a holder that the
//!     reads led to in the trace is that very object (held as a region holds
//!     an argument it compares by identity: weakly where the class takes a
//!     weak reference); any other is none of the objects the reads led to in
//!     the trace, of the exact classes of the holders; and two places
//!     hold one object exactly where the trace's two did.
//!   - Those other objects are known by address alone and nothing holds
//!     them: one that died leaves its address behind, and a holder of a later
//!     call that was made at it is turned away (a miss), never let in.
//!   - No Python code runs in `holds`.
//!
//! May not assume: that a call for which `holds` is true has the structure
//! of the trace (the region's own check of its arguments comes first); that
//! a holder with no place (see above) is none of the holders at the places.

use std::collections::{HashMap, HashSet};

use pyo3::ffi;
use pyo3::ffi::PyObject;
use pyo3::prelude::*;

use super::pin::Pin;
use super::reads::Reads;

/// For each of `n` objects, by address, that is not the first of its
/// object: (it, the first). And the firsts.
pub(super) fn same(n: usize, obj: impl Fn(usize) -> usize) -> (Vec<(u32, u32)>, Vec<u32>) {
    let mut first: HashMap<usize, u32> = HashMap::with_capacity(n);
    let (mut pairs, mut firsts) = (vec![], Vec::with_capacity(n));
    for i in 0..n as u32 {
        let k = *first.entry(obj(i as usize)).or_insert(i);
        if k != i {
            pairs.push((i, k));
        } else {
            firsts.push(i);
        }
    }
    (pairs, firsts)
}

enum Step {
    Item(usize),
    Value(usize),
}

struct Place {
    arg: usize,
    steps: Vec<Step>,
    // The object the reads led to that the trace had here.
    is: Option<Pin>,
    // The first place that had the object the trace had here, if another.
    first: Option<usize>,
}

impl Place {
    // What `args` (an exact list) has here (borrowed), or NULL.
    unsafe fn of(&self, args: *mut PyObject) -> *mut PyObject {
        if self.arg as ffi::Py_ssize_t >= ffi::PyList_GET_SIZE(args) {
            return std::ptr::null_mut();
        }
        let mut x = ffi::PyList_GET_ITEM(args, self.arg as ffi::Py_ssize_t);
        for step in &self.steps {
            x = match *step {
                Step::Item(n) if ffi::PyList_CheckExact(x) != 0 && (n as ffi::Py_ssize_t) < ffi::PyList_GET_SIZE(x) => ffi::PyList_GET_ITEM(x, n as ffi::Py_ssize_t),
                Step::Item(n) if ffi::PyTuple_CheckExact(x) != 0 && (n as ffi::Py_ssize_t) < ffi::PyTuple_GET_SIZE(x) => ffi::PyTuple_GET_ITEM(x, n as ffi::Py_ssize_t),
                Step::Value(n) if ffi::PyDict_CheckExact(x) != 0 => {
                    let (mut at, mut value) = (0, std::ptr::null_mut());
                    let mut left = n + 1;
                    while left > 0 && ffi::PyDict_Next(x, &mut at, std::ptr::null_mut(), &mut value) != 0 {
                        left -= 1;
                    }
                    if left > 0 {
                        return std::ptr::null_mut();
                    }
                    value
                }
                _ => return std::ptr::null_mut(),
            };
        }
        x
    }
}

/// See the top of exec/identity.rs. Made by torch._rust_inductor.trace_region.
#[pyclass(frozen, module = "torch._rust")]
pub struct Identity {
    places: Vec<Place>,
    // The objects the reads led to in the trace that no place had, of the
    // exact classes of the holders at the places: by address, sorted.
    apart: Vec<usize>,
    // Two of the places had holders of one exact class: a call can bring
    // one object where the trace had two, or two where it had one.
    alike: bool,
}

unsafe impl Sync for Identity {}

#[pymethods]
impl Identity {
    /// ``holders``: the traced call's, each with its place ``(arg, steps)``;
    /// a step is ``(0, n)`` for item n of an exact list or tuple and
    /// ``(1, n)`` for the n-th value of an exact dict. ``reads``: the
    /// trace's, after ``forget``.
    #[new]
    fn new(holders: Vec<(Bound<'_, PyAny>, usize, Vec<(u8, usize)>)>, reads: &Bound<'_, Reads>) -> PyResult<Self> {
        let led: Vec<usize> = unsafe { reads.get().led_now() }.into_iter().collect();
        let n = holders.len();
        // The holders, then what the reads led to: a holder is the first of
        // its object, so what a read led to is paired with the holder it is.
        let obj = |i: usize| if i < n { holders[i].0.as_ptr() as usize } else { led[i - n] };
        let (pairs, firsts) = same(n + led.len(), obj);
        let read: HashSet<usize> = pairs.iter().filter(|(i, _)| *i as usize >= n).map(|(_, k)| obj(*k as usize)).collect();
        let class = |o: usize| unsafe { ffi::Py_TYPE(o as *mut PyObject) } as usize;
        let classes: HashSet<usize> = (0..n).map(|i| class(obj(i))).collect();
        let first: HashMap<usize, usize> = pairs.iter().filter(|(i, _)| (*i as usize) < n).map(|(i, k)| (*i as usize, *k as usize)).collect();
        let mut apart: Vec<usize> = firsts.iter().map(|i| *i as usize).filter(|i| *i >= n).map(obj).filter(|o| classes.contains(&class(*o))).collect();
        apart.sort_unstable();
        let mut places = Vec::with_capacity(n);
        for (at, (holder, arg, steps)) in holders.iter().enumerate() {
            let steps = steps.iter().map(|(kind, n)| match kind {
                0 => Ok(Step::Item(*n)),
                1 => Ok(Step::Value(*n)),
                _ => Err(pyo3::exceptions::PyValueError::new_err(format!("bad step {kind}"))),
            });
            let is = read.contains(&(holder.as_ptr() as usize)).then(|| unsafe { Pin::weak(holder.as_ptr()) });
            places.push(Place { arg: *arg, steps: steps.collect::<PyResult<_>>()?, is, first: first.get(&at).copied() });
        }
        Ok(Identity { places, apart, alike: classes.len() < n })
    }

    /// Whether there is anything to ask ``holds`` for: a holder that the
    /// reads led to, an object they led to that a holder could be, or two
    /// holders that could be one object.
    #[getter]
    fn needed(&self) -> bool {
        self.alike || !self.apart.is_empty() || self.places.iter().any(|p| p.is.is_some())
    }

    /// How many of the holders the reads led to in the trace.
    #[getter]
    fn read(&self) -> usize {
        self.places.iter().filter(|p| p.is.is_some()).count()
    }

    /// Whether the holders of this call are the objects the reads lead to
    /// exactly where the trace's were, and one object exactly where the
    /// trace's were one. ``args``: the region's arguments.
    fn holds(&self, args: &Bound<'_, pyo3::types::PyList>) -> bool {
        let mut now: Vec<usize> = Vec::with_capacity(self.places.len());
        for p in &self.places {
            let here = unsafe { p.of(args.as_ptr()) };
            let led = match &p.is {
                Some(was) => was.is(here),
                None => self.apart.binary_search(&(here as usize)).is_err(),
            };
            if here.is_null() || !led {
                return false;
            }
            now.push(here as usize);
        }
        if !self.alike {
            return true;
        }
        // Each place has the object of the first place that had its object
        // in the trace, and the firsts are as many objects as they are
        // places.
        let mut firsts = Vec::with_capacity(now.len());
        for (p, here) in self.places.iter().zip(&now) {
            match p.first {
                Some(k) if now[k] != *here => return false,
                Some(_) => {}
                None => firsts.push(*here),
            }
        }
        firsts.sort_unstable();
        firsts.windows(2).all(|w| w[0] != w[1])
    }
}
