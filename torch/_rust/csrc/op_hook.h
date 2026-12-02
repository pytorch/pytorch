#pragma once

#include <cstdint>

namespace torch::rust {

// While enabled on a thread, every op reaching the PreDispatch key (that is,
// before autograd) is reported to Rust's on_torch_op and then continued. Ops
// that run inside a reported op are not reported. Enables nest; each needs a
// matching disable on the same thread.
void op_hook_enable();
void op_hook_disable();
// While enabled, stops (or restarts) running the hook.
void op_hook_pause(bool paused);

// The witness (src/exec/calls/witness.rs), apart from enable and pause above:
// while wanted on a thread, every op reaching the PreDispatch key at ANY depth
// is reported to Rust's on_witness_op, with no text made, and the key stays in
// the thread's include set below a reported op. The key is included iff the
// text above or the witness wants it. While one is `open` (wanted or paused),
// the storages that reported ops made or wrote are remembered, for
// WitnessWrite's `made` and on_witness_made; with none open they are
// forgotten. Returns op_hook_seeing().
bool op_hook_witness(bool wanted, bool open);
// Whether an op run now on this thread would reach the hook: false when
// something took the key out of the include set or put it into the exclude
// set (no_dispatch(), the end of a pre-dispatch mode, an op in flight that
// only the text path reported).
bool op_hook_seeing();
// How many reported ops are in flight on this thread.
std::uint32_t op_hook_depth();
// How many ops were reported on this thread so far: the n-th has the serial n.
std::uint64_t op_hook_serial();
// The serial of the innermost reported op in flight on this thread (0: none).
std::uint64_t op_hook_innermost();

// Whether `held` (a Python object, borrowed) is, by exact type, a kernel
// that torch.library.get_kernel handed out and the dispatcher runs it as
// compiled code: it has an unboxed function. A kernel written in Python has
// none (it is a boxed functor that calls a Python object), nor has one that
// was made of a boxed function. False for every other object, and where the
// answer cannot be read. Needs the GIL; runs no Python code.
bool kernel_compiled(std::uintptr_t held) noexcept;

// The operator log (src/exec/oplog.rs; the encoder is csrc/oplog.cpp): while
// wanted on a thread, every op that reaches the PreDispatch key with as many
// reported ops in flight as there were at this call is handed to Rust's
// on_oplog_op behind its kernel, with its arguments as they were before and
// its results. The key stays in the thread's include set below a logged op:
// an op inside it comes back to the hook, is counted on the logged op's
// record and adds its tags there; it gets no record. Returns
// op_hook_seeing().
bool op_hook_log(bool open);
// While open: stops (or restarts) logging; the depth of `open` stays.
void op_hook_log_pause(bool paused);

// Defined by the cxx bridge (src/bindings/ffi.rs).
struct TensorIdent;
struct LogTensor;
// What the log compares between operators: the autograd flags of the thread
// that decide what an op records (grad mode, inference mode, forward grad),
// autocast per device type with its dtype, the default dtype. Needs no GIL.
// All ones: it could not be read.
std::uint64_t oplog_word() noexcept;
// Gives back the weak counts a logged tensor holds (its TensorImpl and its
// storage).
void oplog_let_go(const LogTensor& tensor) noexcept;
// A new reference to the Python object of a logged tensor that is alive, 0
// for one that died. Needs the GIL and no error pending.
std::uintptr_t oplog_alive(std::uintptr_t weak) noexcept;
// A new reference to the torch.dtype, torch.layout, torch.memory_format or
// torch.device (`n`: its type, `value`: its index) a logged value of `kind`
// (a LogKind) names; 0 for another kind or a value torch has no object for.
// Needs the GIL and no error pending.
std::uintptr_t oplog_object(
    std::uint8_t kind,
    std::uint32_t n,
    std::int64_t value) noexcept;
// One record of the thread's open log for a call that is no operator (a
// callable that a pass merged into a region to be run as it is: what it ran
// was not logged). `index` names the call for the log's consumer; `args` and
// `outs` are `n_args` and `n_outs` tensors as Python holds them (borrowed):
// what the call was handed and what it returned, each held as an operator's
// tensors are. Needs the GIL. False: no window took the record.
bool oplog_call(
    std::int64_t index,
    const std::uintptr_t* args,
    std::size_t n_args,
    const std::uintptr_t* outs,
    std::size_t n_outs) noexcept;
// The identity of the tensor behind a Python object while that object lives:
// its TensorImpl and its storage (0: none). Zeros for what is no tensor, told
// by the object's type alone (never runs Python code).
void tensor_ident(std::uintptr_t py_obj, TensorIdent& out) noexcept;

} // namespace torch::rust
