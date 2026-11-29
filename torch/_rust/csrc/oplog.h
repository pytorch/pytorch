#pragma once

#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/stack.h>
#include <c10/util/SmallVector.h>
#include "torch_rust/src/bindings/ffi.rs.h"

#include <cstdint>
#include <string>
#include <string_view>

namespace torch::rust {

// One operator for the log (src/exec/oplog.rs). The PreDispatch hook makes it
// in front of the operator's kernel (the kernel takes the arguments off the
// stack) and tells it `returned` behind the kernel. One that is destroyed
// without having returned was left by an exception: it is logged as raised,
// with no results.
//
// A call that is no operator (oplog_call in op_hook.h) is a record too, made
// by `call` behind the call: its values are a number that names the call and
// the tensors it was handed, then the tensors it returned.
//
// Nothing here throws, takes the GIL or runs Python code. A tensor is held by
// two weak counts (its TensorImpl, its storage): the log keeps no tensor and
// no memory alive, and an address in it is never given to another object
// while the log has it. A tensor that answers for its sizes or its device in
// code of its own (a Python subclass under __torch_dispatch__, a functorch
// or functional wrapper, a nested tensor, symbolic sizes) is asked for
// neither. What cannot be read makes the record Unreadable; a value of a kind
// that is not listed in LogKind is Unknown.
class OpLogged {
 public:
  OpLogged(
      const c10::OperatorHandle& op,
      const torch::jit::Stack& stack,
      std::uint64_t serial) noexcept;
  OpLogged(const OpLogged&) = delete;
  OpLogged& operator=(const OpLogged&) = delete;
  ~OpLogged();
  void returned(const torch::jit::Stack& stack) noexcept;
  // An op ran inside this one: counted, and its tags are this record's too.
  void below(const c10::OperatorHandle& op) noexcept;
  // The record of a call that is no operator, sent: `args` and `outs` are
  // `n_args` and `n_outs` tensors as Python holds them (borrowed; one that
  // is no tensor makes the record Unreadable). False: no window took it.
  static bool call(
      std::int64_t index,
      const std::uintptr_t* args,
      std::size_t n_args,
      const std::uintptr_t* outs,
      std::size_t n_outs) noexcept;

 private:
  OpLogged() = default;
  void arguments(const torch::jit::Stack& stack);
  void results(const torch::jit::Stack& stack);
  void value(const c10::IValue& v, const c10::Type& declared);
  void tensor(const at::Tensor& t);
  void text(LogValue& out, std::string_view s);
  bool send() noexcept;

  // Null: the record of a call that is no operator.
  const c10::OperatorHandle* op_ = nullptr;
  LogHead head_{};
  c10::SmallVector<LogValue, 16> values_;
  c10::SmallVector<LogTensor, 8> tensors_;
  c10::SmallVector<std::int64_t, 32> sizes_;
  std::string text_;
  bool sent_ = false;
};

} // namespace torch::rust
