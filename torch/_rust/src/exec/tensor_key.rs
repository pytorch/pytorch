//! What a region compares of a tensor it is entered with: the one
//! definition, for an argument (the guard's check), a leaf of a container
//! argument and a span's input (TreeChecks), a tensor the graph reads from
//! state (reads.rs's constants) and the Python side (`_meta` of
//! torch/_rust_inductor.py, through the class of the same name).
//!
//! Given: a Python object.
//!
//! Guarantees: `TensorKey::of(o)` is Some only for an object whose class is
//! exactly torch.Tensor or nn.Parameter and whose tensor is plain, dense and
//! strided with concrete sizes (tensor_key of csrc/tensor_ffi.h): every
//! other object has no key, so no region is traced for it and none is
//! entered with it. `key.holds(o)` is true only if `o` has a key now and it
//! is `key` in every field: the class, dtype, device, sizes, strides,
//! requires_grad, the conjugate and the negative bit, whether it is an
//! inference tensor, whether its memory is pinned, and the names of the
//! attributes the object has of its own (the keys of its `__dict__`,
//! `own_names`; an object whose `__dict__` has a key that is no exact str
//! has no key). No Python code runs in either, and no `__dict__` is made
//! for an object that has none.
//!
//! `holds` is ONE comparison, made in C++ (tensor_keys_hold of
//! csrc/tensor_ffi.h) for one object or for many: `Keys` lays the keys of
//! many objects out once (a region's constants, when its trace is over) and
//! `Keys::hold` asks them all in one call, in order, without making a list
//! or any Python object, and says how many hold from the first on.
//! `TensorKey::holds` is that call for one object.
//!
//! Pinned memory is a field because an operator answers by it without
//! leaving a trace: `x.pin_memory()` is `x` itself for a pinned `x` (the
//! traced graph has no node for it) and a pinned copy of any other.
//!
//! The last field is what every lookup of a name on a tensor rests on: a
//! name in the object's `__dict__` is found in front of a method and of
//! every other attribute of the class that is no data descriptor. A trace
//! that looks up a name the tensor does not have of its own reads the
//! class alone (reads.rs `attr`), and the key keeps every tensor that has
//! that name of its own out of the region.
//!
//! WHAT THE CLASS HAS UNDER A NAME (an operator, a method, a getter) is no
//! field of a key: `of` and `holds` say which class the object is of, by
//! address. That the two classes still have what they had is asked once
//! for all tensors, those a region is given and those it makes, with the
//! state a region is traced and entered under (ambient.rs `region_state`).
//!
//! WHEN A KEY IS TAKEN. A region is entered by the key a tensor had when
//! its trace first saw the tensor, never by the one the traced body left:
//! for what the place is entered with (the arguments of a block or a span,
//! the tensors inside a container among them) that is before the body's
//! first instruction (torch/_rust_inductor's `_plan`, which the tracer
//! calls from `begin`; the guard's check is handed that key). A body may
//! change the key of such a tensor in place (`transpose_`, an `out=` that
//! is resized): the next call is compared with what the trace found, as
//! the place's index by shape is (region.rs `shape_atom`), and the graph
//! makes the change again (logtrace.py `_End.rekeyed` holds the two
//! together). A tensor the body reads from state is compared as the trace
//! leaves it, which is as the trace first saw it or the trace is no
//! region: one that is not as it was first asked (reads.rs `Keyed`), or
//! not as the first operator that took it found it (`_End.rekeyed`: a call
//! that is handed a tensor asks behind itself), is refused.
//!
//! May not assume: anything a key does not name. Which object the tensor
//! is, where its data is and what it shares with other tensors
//! (overlap.rs), its version counter, whether it is a leaf and what its
//! own attributes hold are other checks' or nobody's.

use pyo3::ffi::PyObject;
use pyo3::prelude::*;

use crate::bindings::ffi as tffi;

#[pyclass(frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct TensorKey {
    // nn.Parameter, or torch.Tensor: what Python code reads of the object
    // (`x.__class__`, a module's attribute store) and no operator does.
    parameter: bool,
    facts: tffi::TensorFacts,
    sizes: Vec<i64>,
    strides: Vec<i64>,
    // The names of the object's own attributes, sorted.
    own: Vec<String>,
    // `own` as the comparison reads it: each name's length (a u32), then
    // its bytes.
    names: Vec<u8>,
}

/// The keys of many objects, laid out for one comparison (see the module).
#[derive(Default)]
pub struct Keys {
    objs: Vec<usize>,
    rows: Vec<tffi::KeyRow>,
    dims: Vec<i64>,
    names: Vec<u8>,
    // Two words per object: the `__dict__` it had when its own names were
    // last found to be its key's, and that dict's version tag (0: none
    // yet; an object without a dict object has no name, and nothing of it
    // is kept). See own_names_seen of csrc/tensor_ffi.cpp.
    seen: Vec<usize>,
}

impl Keys {
    /// From now on `obj` is to have `key`. Whoever asks keeps the object
    /// alive: only its address is here.
    pub fn push(&mut self, obj: *mut PyObject, key: &TensorKey) {
        self.rows.push(tffi::KeyRow { facts: key.facts, parameter: key.parameter, rank: key.sizes.len(), dims_at: self.dims.len(), names: key.own.len(), names_at: self.names.len() });
        self.objs.push(obj as usize);
        self.dims.extend(&key.sizes);
        self.dims.extend(&key.strides);
        self.names.extend(&key.names);
        self.seen.extend([0, 0]);
    }

    /// How many of the objects, from the first on, each have their key now:
    /// all of them, or the place of the first that does not. With `homes`
    /// (two per object; or empty) the home and the storage (tensor_home) of
    /// each of those that hold are put there.
    pub unsafe fn hold(&mut self, homes: &mut [usize]) -> usize {
        tffi::tensor_keys_hold(&self.objs, &self.rows, &self.dims, &self.names, &super::plain_tensor_types(), homes, &mut self.seen)
    }

    /// Whether every object is where `homes` says, as `hold` put it there
    /// for all of them: nothing else of a key is asked.
    pub unsafe fn at(&self, homes: &[usize]) -> bool {
        tffi::tensor_homes_are(&self.objs, homes)
    }
}

/// The names of the attributes `obj` has of its own: the keys of its
/// `__dict__`, sorted (none for an object without one, or with an empty
/// one). None where they cannot be told: something else sits where the
/// `__dict__` is, or a key is no exact str.
pub unsafe fn own_names(obj: *mut PyObject) -> Option<Vec<String>> {
    use pyo3::ffi;
    let d = super::ffi::tr_instance_dict(obj);
    if d.is_null() {
        return Some(vec![]);
    }
    if ffi::PyDict_Check(d) == 0 {
        return None;
    }
    let mut names = vec![];
    let (mut at, mut key, mut value) = (0, std::ptr::null_mut(), std::ptr::null_mut());
    while ffi::PyDict_Next(d, &mut at, &mut key, &mut value) != 0 {
        if ffi::Py_TYPE(key) != &raw mut ffi::PyUnicode_Type {
            return None;
        }
        let mut n: ffi::Py_ssize_t = 0;
        let text = ffi::PyUnicode_AsUTF8AndSize(key, &mut n);
        if text.is_null() {
            // (A name that is no UTF-8 text.)
            ffi::PyErr_Clear();
            return None;
        }
        names.push(String::from_utf8_lossy(std::slice::from_raw_parts(text as *const u8, n as usize)).into_owned());
    }
    names.sort();
    Some(names)
}

impl TensorKey {
    pub unsafe fn of(obj: *mut PyObject) -> Option<TensorKey> {
        let class = pyo3::ffi::Py_TYPE(obj) as usize;
        let parameter = super::plain_tensor_types().iter().position(|t| *t == class)? == 1;
        let t = tffi::tensor_by_type(obj as usize).as_ref()?;
        let mut facts = tffi::TensorFacts::default();
        if !tffi::tensor_key(t, &mut facts) {
            return None;
        }
        let own = own_names(obj)?;
        let mut names = vec![];
        for name in &own {
            // (No name is that long: the object would have no key.)
            names.extend(u32::try_from(name.len()).ok()?.to_ne_bytes());
            names.extend(name.as_bytes());
        }
        // (A tensor that has a key has sizes and strides to read.)
        Some(TensorKey { parameter, facts, sizes: tffi::tensor_sizes(t).ok()?.to_vec(), strides: tffi::tensor_strides(t).ok()?.to_vec(), own, names })
    }

    pub unsafe fn holds(&self, obj: *mut PyObject) -> bool {
        // The sizes, then the strides, as a row finds them.
        let rank = self.sizes.len();
        let (mut few, many);
        let dims: &[i64] = if rank <= 8 {
            few = [0i64; 16];
            few[..rank].copy_from_slice(&self.sizes);
            few[rank..2 * rank].copy_from_slice(&self.strides);
            &few[..2 * rank]
        } else {
            many = [self.sizes.as_slice(), &self.strides].concat();
            &many
        };
        let row = tffi::KeyRow { facts: self.facts, parameter: self.parameter, rank, dims_at: 0, names: self.own.len(), names_at: 0 };
        tffi::tensor_keys_hold(&[obj as usize], &[row], dims, &self.names, &super::plain_tensor_types(), &mut [], &mut []) == 1
    }
}

// As a guard prints it: the fields that are not a plain tensor's follow the
// sizes and strides.
impl std::fmt::Display for TensorKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let k = &self.facts;
        write!(f, "tensor({} {} {:?} stride {:?})", tffi::dtype_name(k.dtype), tffi::device_name(k.device_type, k.device_index), self.sizes, self.strides)?;
        let flags = [(self.parameter, "Parameter"), (k.bits & 1 != 0, "requires_grad"), (k.bits & 2 != 0, "conj"), (k.bits & 4 != 0, "neg"), (k.bits & 8 != 0, "inference"), (k.bits & 16 != 0, "pinned")];
        flags.iter().filter(|(on, _)| *on).try_for_each(|(_, name)| write!(f, " {name}"))?;
        if self.own.is_empty() { Ok(()) } else { write!(f, " attributes {}", self.own.join(",")) }
    }
}

#[pymethods]
impl TensorKey {
    /// The key of ``x``, or None for an object that has none (see the
    /// module).
    #[staticmethod]
    #[pyo3(name = "of")]
    fn of_object(x: &Bound<'_, PyAny>) -> Option<TensorKey> {
        unsafe { TensorKey::of(x.as_ptr()) }
    }

    /// Whether ``x`` has this key now.
    #[pyo3(name = "holds")]
    fn holds_object(&self, x: &Bound<'_, PyAny>) -> bool {
        unsafe { self.holds(x.as_ptr()) }
    }

    /// Whether the tensor has the conjugate or the negative bit: its memory
    /// is not its values, and code made to read memory takes no such tensor.
    #[getter]
    fn marked(&self) -> bool {
        self.facts.bits & 6 != 0
    }

    /// This key with other sizes, strides and ``requires_grad``, and every
    /// other field as it is: the key of a tensor of this key once operators
    /// have changed those of it in place (what an operator can change of
    /// the tensor it is handed and returns).
    fn moved(&self, sizes: Vec<i64>, strides: Vec<i64>, requires_grad: bool) -> TensorKey {
        let mut key = self.clone();
        (key.sizes, key.strides) = (sizes, strides);
        key.facts.bits = (key.facts.bits & !1) | u8::from(requires_grad);
        key
    }

    fn __repr__(&self) -> String {
        self.to_string()
    }
}
