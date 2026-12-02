//! Which objects nobody but a trace's records refers to: the count of a
//! sweep (made.rs, THE THREE RECORDS), as a function that writes nothing.
//!
//! Given: every reference the records looked at own, as addresses, one per
//! reference (`refs`); whether the record of what the run made holds an
//! object by one more reference (`held`).
//!
//! Guarantees
//!   - `alone` names an object only if its reference count IS the number of
//!     times `refs` names it, and one more where `held` says so: every
//!     reference to it is one of the records'. The count is read, never
//!     written.
//!   - Every shortfall errs to "somebody else refers to it": a reference
//!     of the records that `refs` does not name leaves a count, and the
//!     object stays. So does an object on a reference cycle, and what only
//!     such an object holds: no count says that nothing reaches them
//!     (made.rs, A REFERENCE CYCLE STAYS).
//!   - Nothing of the program runs, and nothing of the interpreter is
//!     called: a reference count is a field of an object's header. No
//!     Python object is made; nothing is freed, cleared or changed.
//!
//! May not assume: that an object named here dies when the records let go
//! (the finalizer of something else may hand it out again). The caller
//! lets go of references it owns and of nothing else.

use pyo3::ffi;
use pyo3::ffi::PyObject;

// The objects every reference to which is one of `refs` (sorted here), or
// those and the one of the record that `held` speaks for.
pub fn alone(refs: &mut Vec<usize>, held: impl Fn(usize) -> bool) -> Vec<usize> {
    refs.sort_unstable();
    let mut out = vec![];
    let mut i = 0;
    while i < refs.len() {
        let at = refs[i];
        let n = refs[i..].iter().take_while(|o| **o == at).count();
        let has = unsafe { ffi::Py_REFCNT(at as *mut PyObject) };
        if has == n as isize || (has == n as isize + 1 && held(at)) {
            out.push(at);
        }
        i += n;
    }
    out
}
