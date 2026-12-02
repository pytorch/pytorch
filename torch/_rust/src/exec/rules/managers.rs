// The lines of a `with`: BEFORE_WITH, by the class of its one operand, the
// context manager.
//
// The interpreter's BEFORE_WITH looks `__enter__` and `__exit__` up on the
// CLASS of the manager (never on the object), binds what it found under
// `__exit__` to the manager, calls what it found under `__enter__` and
// leaves both results on the stack. The `with` is left through that bound
// method: a plain call of it with three Nones where the body ends, returns,
// breaks or continues, and WITH_EXCEPT_START where the body raises.
//
// There is ONE line: a manager of a class on the closed list of groups.rs
// (Group::ListedManager), which has under `__enter__` and `__exit__` the
// exact Python functions it had when the engine first looked. An operand
// of any other class (a class of the program, a subclass of a listed one,
// torch.inference_mode, a listed class that was given another function
// under either name) has no line, and the instruction stops a trace there
// as it did for every class before.
//
// What it is given
//   - by rules::license, through the `before` of the row: the manager,
//     before the instruction runs.
// What it guarantees
//   - what the instruction depends on besides which object the manager is,
//     is handed to exec/reads.rs before it runs: what the class has under
//     both names, and, for a manager that was there before the run, which
//     class it is of (an instance can be given another class). A manager
//     the run made by calling its class is of that class on every run, and
//     no reference to it is held: it dies where it died without the read;
//   - the row names the function the instruction enters (enters()). It
//     says NOTHING of what `__enter__` and `__exit__` do: their frames are
//     asked about one instruction at a time, as any frame under the body,
//     and the call of the bound `__exit__` is a call like any other. So a
//     listed manager that changes the thread's state merges only where
//     every instruction of those two functions has a rule of its own;
//   - nothing here runs code of the program or makes anything on first use.
// What it may not assume
//   - that a listed class's functions only read: contextlib.nullcontext's do,
//     the others' write the manager and the thread's state.

use pyo3::ffi;
use pyo3::ffi::PyObject;

use super::super::{made, reads};
use super::groups::{manager_functions, manager_names};
use super::{Before, Class, Enters, Group, Line, Read, Res, Row, Says, Scalars, Site, What, Write};

const MANAGER: &[(i8, Class)] = &[(0, Class::Group(Group::ListedManager))];

// Why the instruction sits in no region where the manager is of any other
// class, for the optimizer's verdict (mod.rs's pure_instr).
pub const UNLISTED: &str = "it looks up and calls __enter__ or __exit__ of an object whose class is not one of the listed context managers";

pub const LINES: &[Line] = &[Line::Row(Row {
    operands: MANAGER,
    reads: &[Read::Class],
    writes: Write::None,
    result: Res::Return,
    enters: Enters::Named,
    scalars: Scalars::None,
    why: "The manager is of a class on the closed list of context managers, which has under __enter__ and __exit__ the exact Python functions it had when the engine first looked: the instruction binds the second to the manager, enters the first, once, and its results are that bound method and what the function returns. What the class has under both names and, for a manager that was there before the run, which class it is of are what a region is checked on; what the two functions do is asked about as their frames run, one instruction at a time.",
    before: Some(listed),
    form: "",
})];

pub const BEFORES: &[Says] = &[(
    listed as Before,
    "with_listed",
    "Refuses nothing. Records what the class of the manager has under __enter__ and __exit__ (reads::class_has) and, for a manager that no call of its class under the run made, which class it is of (reads::class_of); names the function the instruction enters (rules::names).",
)];

// The manager of the instruction at `site` and what its class had under the
// two names at first; None for an operand whose class is not on the list.
unsafe fn manager(site: &Site) -> Option<(*mut PyObject, [*mut PyObject; 2])> {
    let object = site.operands.first().copied().filter(|o| !o.is_null())?;
    Some((object, manager_functions(ffi::Py_TYPE(object))?))
}

pub unsafe fn listed(_: &Row, _: &What, site: &Site) -> Result<(), String> {
    // (The row's class took the operand: it is a listed manager.)
    let Some((object, _)) = manager(site) else { return Err("its manager is of no listed class".into()) };
    let new = made::new_instance(object);
    for name in manager_names() {
        if new {
            reads::class_has(object, name);
        } else {
            reads::class_of(object, name);
        }
    }
    Ok(())
}

// The function BEFORE_WITH enters on the manager at `site`: what its class
// has under `__enter__`. (What it has under `__exit__` is bound, not
// entered: the call of that method is an instruction of its own.)
pub unsafe fn enters(_: &Row, _: &What, site: &Site) -> [*mut PyObject; 2] {
    [manager(site).map_or(std::ptr::null_mut(), |(_, first)| first[0]), std::ptr::null_mut()]
}
