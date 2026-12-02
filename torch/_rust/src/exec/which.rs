// Which object a float is, asked by an instruction of a traced body under
// TORCH_RUST_TRACE=log.
//
// Under `log` a region knows a float it is handed (an argument, an item of a
// container among the arguments, what a recorded read leads to) BY ITS VALUE
// ONLY: the entry compares its bits (exact.rs: 0.0 and -0.0 are two values,
// a NaN is a NaN of its bits). No stand-in runs in the float's place, so
// nothing else notices an instruction whose answer rests on which object the
// float is. Two calls whose floats have the same bits can differ in that
// answer, and the region would give the traced one.
//
// Given (run.rs's guarded): every instruction that a traced body or a frame
// under it is about to run, with its operands and, for a call, its callee.
//
// Guarantees: `asks` is Some(why), and the caller abandons the trace before
// the instruction runs, for
//   - `is` and `is not` between two exact floats;
//   - `is` and `is not` between two objects of one exact class whose objects
//     a region does not know apart either: an int, a str, a bytes, a tuple,
//     a torch.Size or a torch.device (compared by value: exact.rs), and a
//     list, a dict or a set (found by where it is among the arguments),
//     unless the run made one of the two (made.rs: such a one is no object
//     that was there before) or its reads lead to one of the two from
//     outside the arguments (reads::led_to: the region's reads hold to that
//     object, and identity.rs says of every holder inside the arguments
//     whether it is that one). Two objects of two classes are never one,
//     and an object of any other class is None, True or False, or is
//     compared by which object it is wherever a region checks it;
//   - an instruction that is handed a NaN (an exact float operand, or one
//     inside an exact tuple, list, dict or set that is an operand), unless
//     the instruction only moves its operands or reads a float operand's
//     value. The builtin containers compare an item by identity before they
//     compare by value, and a NaN hashes by its address: `a in [b]`,
//     `[a] == [b]`, `{a: 1}.get(b)`, `[a].index(b)` are True or found for
//     one NaN object and not for two of the same bits. What is looked for
//     must be a NaN or hold one for that: of a subscript only the key is
//     looked through, of `in` only the left operand, of a bound builtin
//     method only the arguments. A container is looked through DEPTH levels
//     deep and ITEMS items in all (one that holds itself: once); deeper or
//     larger counts as holding a NaN.
// Every kind of instruction that is not listed as a move abandons.
// (`id(f)` is no instruction of a region: the rule table stops it.)
//
// May not assume: that it sees a float that C code comes by another way (an
// attribute of an operand, a container of another class, deeper than DEPTH);
// that C code which tells two objects apart is seen (`id`, `operator.is_`:
// the rule table takes neither into a region).

use pyo3::ffi;
use pyo3::ffi::PyObject;

use super::ffi::*;
use crate::cfg::ir::{Instr, Op};
use crate::cfg::opcodes;

const DEPTH: usize = 16;
// (A trace that hands C code more than half as many items is refused for
// its reads.)
const ITEMS: u32 = 65536;

pub const IS: &str = "it asks which object a float argument is (`is` between two floats), and a region knows a float by its value";
pub const ONE: &str = "it asks which object a value is (`is` between two ints, strs or tuples, or two containers that its run neither made nor read from outside its arguments), and a region knows such an object by its value or by where it is among the arguments";
pub const NAN: &str = "it hands a NaN to code that tells objects apart before it compares values (a container's comparison, a hash), and a region knows a float by its value";

// Whether `o` is or holds a NaN; `left`: how many more items are looked at,
// `path`: the containers `o` is inside of.
unsafe fn nan(o: *mut PyObject, path: &mut Vec<usize>, left: &mut u32) -> bool {
    if o.is_null() {
        return false;
    }
    if ffi::PyFloat_CheckExact(o) != 0 {
        return ffi::PyFloat_AS_DOUBLE(o).is_nan();
    }
    let (tuple, list, dict, set) = (ffi::PyTuple_CheckExact(o) != 0, ffi::PyList_CheckExact(o) != 0, ffi::PyDict_CheckExact(o) != 0, ffi::PyAnySet_CheckExact(o) != 0);
    if !(tuple || list || dict || set) || path.contains(&(o as usize)) {
        return false;
    }
    if path.len() >= DEPTH {
        return true;
    }
    path.push(o as usize);
    let mut item = |x: *mut PyObject, path: &mut Vec<usize>| {
        if *left == 0 {
            return true;
        }
        *left -= 1;
        nan(x, path, left)
    };
    let found = if tuple {
        (0..ffi::PyTuple_GET_SIZE(o)).any(|i| item(ffi::PyTuple_GET_ITEM(o, i), path))
    } else if list {
        (0..ffi::PyList_GET_SIZE(o)).any(|i| item(ffi::PyList_GET_ITEM(o, i), path))
    } else if dict {
        let (mut pos, mut k, mut v) = (0, std::ptr::null_mut(), std::ptr::null_mut());
        let mut found = false;
        while !found && ffi::PyDict_Next(o, &mut pos, &mut k, &mut v) != 0 {
            found = item(k, path) || item(v, path);
        }
        found
    } else {
        let (mut pos, mut k, mut hash) = (0, std::ptr::null_mut(), 0);
        let mut found = false;
        while !found && ffi::_PySet_NextEntry(o, &mut pos, &mut k, &mut hash) != 0 {
            found = item(k, path);
        }
        found
    };
    path.pop();
    found
}

// Whether the callee's own code is Python: its frames' instructions are
// asked one by one.
unsafe fn python(callee: Option<*mut PyObject>) -> bool {
    callee.filter(|f| !f.is_null()).is_some_and(|f| ffi::PyFunction_Check(f) != 0 || (ffi::Py_TYPE(f) == &raw mut PyMethod_Type && ffi::PyFunction_Check(tr_bound_function(f)) != 0))
}

pub unsafe fn asks(ins: &Instr, callee: Option<*mut PyObject>, operands: &[*mut PyObject]) -> Option<&'static str> {
    use opcodes::*;
    if matches!(ins.op, Op::Bytecode { opcode: IS_OP, .. }) {
        let &[a, b] = operands else { return None };
        if a.is_null() || b.is_null() || ffi::Py_TYPE(a) != ffi::Py_TYPE(b) {
            return None;
        }
        if ffi::PyFloat_CheckExact(a) != 0 {
            return Some(IS);
        }
        let held = ffi::PyList_CheckExact(a) != 0 || ffi::PyDict_CheckExact(a) != 0 || (ffi::PyAnySet_CheckExact(a) != 0 && ffi::PyFrozenSet_CheckExact(a) == 0);
        let valued = ffi::PyLong_CheckExact(a) != 0 || ffi::PyUnicode_CheckExact(a) != 0 || ffi::PyBytes_CheckExact(a) != 0 || ffi::PyTuple_CheckExact(a) != 0 || super::torch_value_types().contains(&(ffi::Py_TYPE(a) as usize));
        let known = |o: *mut PyObject| super::made::is(o) || super::reads::led_to(o);
        return (valued || (held && !known(a) && !known(b))).then_some(ONE);
    }
    let at = |k: usize| operands.get(k).copied().unwrap_or(std::ptr::null_mut());
    // What is looked through, and whether an operand that is itself a float
    // counts. Nothing: the instruction only moves its operands, or reads a
    // float operand's value.
    let (looked, direct): (Vec<*mut PyObject>, bool) = match ins.op {
        Op::Const(_)
        | Op::Project(_)
        | Op::ToBool
        | Op::IsNone
        | Op::LoadLocal { .. }
        | Op::LoadLocalChecked { .. }
        | Op::StoreLocal { .. }
        | Op::DeleteLocal { .. }
        | Op::LoadGlobal(_)
        | Op::LoadGlobalIn { .. }
        | Op::LoadAttr(_)
        | Op::LoadMethod(_)
        | Op::StoreAttr(_)
        | Op::BuildTuple(_)
        | Op::GetIter
        | Op::IterNext
        | Op::Resume
        | Op::EvalBreaker
        | Op::MakeCell { .. }
        | Op::LoadDeref { .. }
        | Op::StoreDeref { .. }
        | Op::DeleteDeref { .. } => return None,
        // Between two floats the value decides; two containers compare
        // their items.
        Op::Binary(_) | Op::Compare(_) => (operands.to_vec(), false),
        Op::Call { .. } | Op::Bytecode { opcode: CALL_FUNCTION_EX, .. } if python(callee) => return None,
        Op::Bytecode { opcode, .. } => match opcode {
            BUILD_LIST | BUILD_SLICE | BUILD_STRING | FORMAT_VALUE | LIST_APPEND | LIST_EXTEND | UNPACK_SEQUENCE | UNPACK_EX | STORE_GLOBAL | STORE_NAME | RETURN_VALUE => return None,
            UNARY_NEGATIVE | UNARY_NOT => (operands.to_vec(), false),
            // The key (operands: container, key).
            BINARY_SUBSCR | DELETE_SUBSCR => (vec![at(1)], true),
            // The key (operands: value, container, key).
            STORE_SUBSCR => (vec![at(2)], true),
            // What is looked for (operands: it, the container).
            CONTAINS_OP => (vec![at(0)], true),
            _ => (operands.to_vec(), true),
        },
        _ => (operands.to_vec(), true),
    };
    let (mut path, mut left) = (Vec::new(), ITEMS);
    looked.iter().any(|o| !o.is_null() && (direct || ffi::PyFloat_CheckExact(*o) == 0) && nan(*o, &mut path, &mut left)).then_some(NAN)
}
