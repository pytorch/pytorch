//! The two classes of plain tensors, as the engine first saw them.
//!
//! An operator, a subscript, a length, an iteration, a method or a getter of
//! a tensor is what the tensor's class has under a name, in the class or in
//! a base. Two askers take them for torch's own: the guard of a version
//! whose operators the optimizer made aten operators (Check::PlainTensor)
//! and what a region is traced and entered under (ambient.rs region_state).
//! Everything the engine knows of torch.Tensor and nn.Parameter it learned
//! from runs made since its first look, so the one statement both ask is:
//! THE CLASS HAS UNDER EVERY NAME WHAT IT HAD THEN, OR MORE THAT NOTHING
//! COULD HAVE ASKED FOR.
//!
//! Given: the two classes by address (exec/mod.rs finds them), under the
//! GIL. Nothing here runs code of the program, and NOTHING OF THE PROGRAM'S
//! IS HELD: of a class the engine keeps the texts of its own names, the
//! addresses of its bases, of its order of classes and of its metaclass,
//! and its version tag. What the class has under a name is never read.
//!
//! How a change is known. CPython is asked to tell: at the first look the
//! own dict of every class of the two that can be assigned to is given to
//! one dict watcher (PyDict_Watch). CPython calls `told` before every
//! store into such a dict and every removal from it, by whatever road the
//! store comes (an assignment to the class, `del`, type.__setattr__, a
//! write to the dict itself that CPython's own class machinery never
//! hears of), with the key. `told` writes down which dict, which kind of
//! change and the key's text, and forgets the two tags; it calls nothing.
//! What is no store into a dict (`__bases__`, `__class__`, `__name__`,
//! `__qualname__` of a class) CPython answers by taking the class's
//! version tag away, as it does on every assignment to a class or to a
//! class it inherits from; it never gives a tag twice.
//!
//! Guarantees: `class` and `changed` answer in ONE COMPARISON while nothing
//! was told and no tag moved: the tag taken at the last look is the valid
//! one. When it is not, what was told since is gone through in its order
//! (every class of the two that can be assigned to: `Had`):
//! - a name of the closed list NEW_BY_THE_INTERPRETER that the class did
//!   not have: CPython writes these into a class by itself on first use
//!   (the first copy or pickle of an instance, the first read of the
//!   class's annotations);
//! - a name the class did not have that is no `__dunder__` and that no
//!   class after it in its order of classes, and no class of its
//!   metaclass's order, has: it fills no slot of the type and shadows
//!   nothing, and what asked for it by name while it was missing asked the
//!   class's dict, which is a read of its own;
//! are what the class has from then on, with the new tag (the look is taken
//! again). ANYTHING ELSE ends the statement for the rest of the process,
//! with the class and the first name in a sentence: a name the class had
//! is assigned or deleted (also one that is put back at once: both stores
//! are told), a new `__dunder__`, a new name a base or the metaclass has,
//! other bases, another metaclass, a key that is no str, a dict cleared or
//! filled as a whole, a store the class's tag did not move for, more
//! stores between two looks than MOST, no tag from CPython, no watcher
//! left in the process, AND A TAG THAT MOVED WITH NOTHING TOLD (`__name__`
//! or `__qualname__` assigned, a name assigned the object it had): what
//! the engine saw of an instruction while the class carried the program's
//! code must not license a plan once the code is gone again. For the same
//! reason the statement is asked wherever a visit of an instruction is
//! recorded (effects.rs commit_pending), so that it ends there and then.
//!
//! May not assume: that a class is as first seen because nothing was told
//! of it NOW; what was told is looked at only when an asker looks.
//! NOT COVERED: the getters of `type` called on the class directly
//! (`type.__dict__["__name__"].__set__(torch.Tensor, ...)`, the same for
//! `__class__` through `object`): no store and no tag; C code that writes
//! a dict's memory without the dict's functions; the dict of a class that
//! cannot be assigned to (torch._C.TensorBase, object) written behind its
//! back; and a flag of the class that C code sets with neither
//! (collections.abc.Sequence.register: the flag is what `match` reads of
//! a class, and no region holds a `match`: test_vm_gate.py pins that).

use super::ffi::{tr_names_asks_class, tr_type_immutable, tr_type_lookup, tr_type_version, tr_type_version_is, GilCell, PyDict_AddWatcher, PyDict_Watch, tr_holders_own};
use pyo3::ffi::{self, PyObject, PyTypeObject};
use std::collections::HashSet;
use std::os::raw::c_int;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

// What CPython itself writes into a class on first use, each with the
// program that shows it: `copy.copy(tensor)` or `pickle.dumps(tensor)`
// (copyreg caches the names of the class's slots), and
// `nn.Parameter.__annotations__` (a class without annotations gets an
// empty dict on the first read).
const NEW_BY_THE_INTERPRETER: [&[u8]; 2] = [b"__slotnames__", b"__annotations__"];

const NAMES: [&str; 2] = ["torch.Tensor", "torch.nn.Parameter"];

// How every sentence of a statement that ended goes on.
const REST: &str = "tensors are in no region for the rest of the process";

// PyDict_WatchEvent (cpython/dictobject.h), the three kinds that are one
// name; every other kind (cloned, cleared, deallocated) ends the statement.
const ADDED: c_int = 0;
const MODIFIED: c_int = 1;
const DELETED: c_int = 2;

// How many stores are kept between two looks; one more ends the statement.
const MOST: usize = 1024;

// One store into a watched dict: the dict by address, the kind, and the
// key's text (None: no exact str, or one that is no text).
struct Told {
    dict: usize,
    event: c_int,
    name: Option<Vec<u8>>,
}

// The watcher's state. It is the process's and not a `Seen`'s because
// CPython hands a watcher's callback nothing to find one by; there is one
// `Seen` per process (exec/mod.rs PLAIN_TENSORS).
// What was told since the last look, in its order.
static TOLD: GilCell<Vec<Told>> = GilCell::new(Vec::new());
// The tag each of the two classes had at the last look (0: none: never as
// seen). `told` forgets both.
static TAGS: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];
// Whether the statement still stands (what is told after it ended is of
// no use and is not kept).
static LISTENING: AtomicBool = AtomicBool::new(false);

// The text of an exact str, from its code points; None for one that has
// a lone surrogate. (Not PyUnicode_AsUTF8AndSize: that writes a cache
// into the str and can fail.)
unsafe fn text(s: *mut PyObject) -> Option<Vec<u8>> {
    let (len, data, kind) = (ffi::PyUnicode_GET_LENGTH(s) as usize, ffi::PyUnicode_DATA(s), ffi::PyUnicode_KIND(s));
    let at = |i: usize| match kind {
        ffi::PyUnicode_1BYTE_KIND => u32::from(*data.cast::<u8>().add(i)),
        ffi::PyUnicode_2BYTE_KIND => u32::from(*data.cast::<u16>().add(i)),
        _ => *data.cast::<u32>().add(i),
    };
    (0..len).map(|i| char::from_u32(at(i))).collect::<Option<String>>().map(String::into_bytes)
}

// CPython calls this before it changes a watched dict (dictobject.c
// _PyDict_SendEvent), under the GIL, also with an exception pending. It
// writes down what it is told and forgets the tags, so that the next asker
// compares. It calls nothing of CPython (the key's type and code points
// are read from the object), so no code of the program runs here, nothing
// is raised or cleared, and nothing is held.
unsafe extern "C" fn told(event: c_int, dict: *mut PyObject, key: *mut PyObject, _new: *mut PyObject) -> c_int {
    if LISTENING.load(Ordering::Relaxed) {
        let told = &mut *TOLD.get();
        if told.len() < MOST {
            let name = if key.is_null() || ffi::PyUnicode_CheckExact(key) == 0 { None } else { text(key) };
            told.push(Told { dict: dict as usize, event, name });
        }
        for tag in &TAGS {
            tag.store(0, Ordering::Relaxed);
        }
    }
    0
}

pub struct Seen {
    // torch.Tensor and nn.Parameter, by address (0: not found).
    pub classes: [usize; 2],
    had: GilCell<Had>,
}

struct Had {
    // Every class of the two orders of classes that can be assigned to.
    classes: Vec<Class>,
    // Why the statement ended, once it has.
    ended: Option<&'static str>,
}

struct Class {
    at: usize,
    name: String,
    meta: usize,
    bases: Vec<usize>,
    order: Vec<usize>,
    // The class's own dict, by address: what `told` names.
    dict: usize,
    // The class's own names, as texts: what it had at the first look and
    // what joined since (see the module). The objects under them are the
    // program's: not held, not read.
    names: HashSet<Vec<u8>>,
    // The class's tag at the last look.
    tag: u32,
}

unsafe fn items(tuple: *mut PyObject) -> Vec<usize> {
    if tuple.is_null() || ffi::PyTuple_CheckExact(tuple) == 0 {
        return vec![];
    }
    (0..ffi::PyTuple_GET_SIZE(tuple)).map(|i| ffi::PyTuple_GET_ITEM(tuple, i) as usize).collect()
}

impl Class {
    // None if the class's own dict is no exact dict or has a key that is
    // no exact str or no text.
    unsafe fn of(tp: *mut PyTypeObject, name: String) -> Option<Class> {
        let dict = (*tp).tp_dict;
        if dict.is_null() || ffi::PyDict_CheckExact(dict) == 0 {
            return None;
        }
        let mut names = HashSet::new();
        let (mut pos, mut key, mut value) = (0, std::ptr::null_mut(), std::ptr::null_mut());
        while ffi::PyDict_Next(dict, &raw mut pos, &raw mut key, &raw mut value) != 0 {
            if ffi::PyUnicode_CheckExact(key) == 0 {
                return None;
            }
            names.insert(text(key)?);
        }
        Some(Class {
            at: tp as usize,
            name,
            meta: ffi::Py_TYPE(tp.cast()) as usize,
            bases: items((*tp).tp_bases),
            order: items((*tp).tp_mro),
            dict: dict as usize,
            names,
            tag: 0,
        })
    }

    // What is no store into the class's dict: its metaclass, its bases,
    // its order of classes, against what they were.
    unsafe fn shaped(&self) -> Result<(), String> {
        let tp = self.at as *mut PyTypeObject;
        if ffi::Py_TYPE(tp.cast()) as usize != self.meta {
            return Err(format!("{}.__class__ was assigned", self.name));
        }
        if items((*tp).tp_bases) != self.bases || items((*tp).tp_mro) != self.order {
            return Err(format!("{}.__bases__ was assigned", self.name));
        }
        Ok(())
    }

    // Whether a class after this one in its order, or a class of the
    // metaclass's order, has `name`: what a new name would shadow. (True
    // where that cannot be asked.)
    unsafe fn shadows(&self, name: &[u8]) -> bool {
        let key = ffi::PyUnicode_FromStringAndSize(name.as_ptr().cast(), name.len() as ffi::Py_ssize_t);
        if key.is_null() {
            ffi::PyErr_Clear();
            return true;
        }
        let found = self.order.iter().skip(1).chain([&self.meta]).any(|c| tr_names_asks_class(*c as *mut PyTypeObject) == 0 || !tr_type_lookup(*c as *mut PyTypeObject, key).is_null());
        ffi::Py_DECREF(key);
        found
    }

    // One store into the class's dict: Ok if it is a name that is new and
    // changes nothing (see the module), which the class has from here on;
    // else what ends the statement.
    unsafe fn hears(&mut self, told: &Told) -> Result<(), String> {
        let (ADDED | MODIFIED | DELETED) = told.event else {
            return Err(format!("the names of {} were removed or replaced as a whole", self.name));
        };
        let Some(name) = &told.name else {
            return Err(format!("{} has a name that is no str", self.name));
        };
        let text = String::from_utf8_lossy(name);
        // CPython takes the tag of a class that is assigned to. A store it
        // did not, went into the dict behind the class: what CPython and
        // the engine remember of the class's names was not thrown away.
        if tr_type_version_is(self.at as *mut PyTypeObject, self.tag) != 0 {
            return Err(format!("{}.{text} was stored in the dict of the class and not through the class", self.name));
        }
        let dunder = name.len() > 4 && name.starts_with(b"__") && name.ends_with(b"__");
        match told.event {
            ADDED if !self.names.contains(name) && (NEW_BY_THE_INTERPRETER.contains(&name.as_slice()) || !dunder && !self.shadows(name)) => {
                self.names.insert(name.clone());
                Ok(())
            }
            DELETED => Err(format!("{}.{text} was deleted", self.name)),
            _ => Err(format!("{}.{text} was assigned", self.name)),
        }
    }
}

impl Had {
    // What was told since the last look, in its order: whether a name
    // joined, or the class and what ends the statement.
    unsafe fn heard(&mut self, told: &[Told]) -> Result<bool, (usize, String)> {
        for (at, class) in self.classes.iter().enumerate() {
            class.shaped().map_err(|what| (at, what))?;
        }
        if told.len() >= MOST {
            return Err((0, format!("the two classes were stored into {MOST} times or more between two calls")));
        }
        for one in told {
            // (A dict that is none of the classes' is not watched; were
            // one told of, the statement ends.)
            let Some(at) = self.classes.iter().position(|c| c.dict == one.dict) else {
                return Err((0, "a dict that is no class's was told of".to_string()));
            };
            self.classes[at].hears(one).map_err(|what| (at, what))?;
        }
        Ok(!told.is_empty())
    }
}

impl Seen {
    /// The first look. `classes`: torch.Tensor and nn.Parameter by address
    /// (0: not found).
    pub unsafe fn look(classes: [usize; 2]) -> Seen {
        let mut had = Had { classes: vec![], ended: None };
        if classes.contains(&0) {
            had.ended = Some("torch.Tensor or torch.nn.Parameter was not found when the engine first looked");
        } else if !items((*(classes[1] as *mut PyTypeObject)).tp_mro).contains(&classes[0]) {
            // `changed` asks nn.Parameter's tag for both classes.
            had.ended = Some("torch.nn.Parameter did not inherit from torch.Tensor when the engine first looked");
        } else {
            for class in classes.iter().flat_map(|c| items((*(*c as *mut PyTypeObject)).tp_mro)) {
                let tp = class as *mut PyTypeObject;
                if tr_type_immutable(tp) != 0 || had.classes.iter().any(|c| c.at == class) {
                    continue;
                }
                let name = match classes.iter().position(|c| *c == class) {
                    Some(at) => NAMES[at].to_string(),
                    None => std::ffi::CStr::from_ptr((*tp).tp_name).to_string_lossy().into_owned(),
                };
                match Class::of(tp, name) {
                    Some(class) => had.classes.push(class),
                    None => had.ended = Some("a class of plain tensors had a name that is no str when the engine first looked"),
                }
            }
        }
        if had.ended.is_none() {
            // CPython has eight watchers for a process (torch's guards
            // take two); with none left the engine would not be told.
            // (The entry's walk knows this callback by its address from
            // here on: csrc/exec_ops.c, TOLD IS NOT CHANGED.)
            tr_holders_own(told as *const std::ffi::c_void);
            let watcher = PyDict_AddWatcher(told);
            if watcher < 0 || had.classes.iter().any(|c| PyDict_Watch(watcher, c.dict as *mut PyObject) < 0) {
                ffi::PyErr_Clear();
                had.ended = Some("CPython had no dict watcher left for the classes of plain tensors when the engine first looked; tensors are in no region in this process");
            }
        }
        let seen = Seen { classes, had: GilCell::new(had) };
        seen.take();
        seen
    }

    // The tags of the classes as they are now, for the next looks.
    unsafe fn take(&self) {
        let had = &mut *self.had.get();
        for class in &mut had.classes {
            class.tag = tr_type_version(class.at as *mut PyTypeObject);
        }
        for (class, tag) in self.classes.iter().zip(&TAGS) {
            let now = if had.ended.is_some() { 0 } else { tr_type_version(*class as *mut PyTypeObject) };
            if now == 0 && had.ended.is_none() {
                had.ended = Some("CPython gives a class of plain tensors no version tag");
            }
            tag.store(now, Ordering::Relaxed);
        }
        LISTENING.store(had.ended.is_none(), Ordering::Relaxed);
    }

    // The one comparison: the class has the tag of the last look.
    unsafe fn as_seen(&self, at: usize) -> bool {
        let tag = TAGS[at].load(Ordering::Relaxed);
        tag != 0 && tr_type_version_is(self.classes[at] as *mut PyTypeObject, tag) != 0
    }

    // A tag moved or a store was told: what was told since the last look
    // (see the module). Only what changes nothing is taken as what the
    // classes have from here on; anything else ends the statement, and so
    // does a tag that moved with nothing told.
    #[cold]
    unsafe fn compare(&self) -> Option<&'static str> {
        let had = &mut *self.had.get();
        // Taken whole and first: what is told from here on is of the next
        // look.
        let told = std::mem::take(&mut *TOLD.get());
        if had.ended.is_some() {
            return had.ended;
        }
        let said = match had.heard(&told) {
            Ok(true) => None,
            Ok(false) => {
                let moved = usize::from(self.as_seen(0));
                Some(format!("{} is not as it was when the engine first looked: it was assigned to since and no name of it was stored (the class was renamed, or a name was assigned the object it had); {REST}", NAMES[moved]))
            }
            Err((at, what)) => Some(format!("{} is not as it was when the engine first looked: {what} since; {REST}", had.classes[at].name)),
        };
        had.ended = said.map(|said| &*Box::leak(said.into_boxed_str()));
        self.take();
        (*self.had.get()).ended
    }

    /// Which of the two classes `tp` is (0: torch.Tensor, 1: nn.Parameter),
    /// only while that class is as seen (see the module).
    pub unsafe fn class(&self, tp: *mut PyTypeObject) -> Option<usize> {
        let at = self.classes.iter().position(|c| *c == tp as usize)?;
        (self.as_seen(at) || self.compare().is_none() && self.as_seen(at)).then_some(at)
    }

    /// Why the two classes are not as seen, if they are not (see the
    /// module): asked where a region is traced and where it is entered, so
    /// that none is from then on, whichever tensors it is given or makes.
    pub unsafe fn changed(&self) -> Option<&'static str> {
        // nn.Parameter inherits from torch.Tensor, and CPython takes the
        // tag of every subclass along with the tag of a class that is
        // assigned to: so Parameter's tag says that both classes are as
        // seen, in one comparison. (Were it no subclass any more, its own
        // bases were assigned, which takes its tag too.)
        if self.as_seen(1) {
            return None;
        }
        self.compare()
    }

    /// Why the statement ended, if it has: what a report says once.
    pub unsafe fn ended(&self) -> Option<&'static str> {
        (*self.had.get()).ended
    }
}
