#pragma once

#include <torch/csrc/stable/c/shim.h>
#include <torch/csrc/stable/macros.h>
#include <torch/headeronly/macros/Macros.h>
#include <torch/headeronly/util/shim_utils.h>

#include <cstdint>
#include <optional>
#include <utility>

HIDDEN_NAMESPACE_BEGIN(torch, stable)

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0

/// Opaque owning transport for numeric or symbolic integers through the
/// dispatcher. Stores an inline integer or one owned heap reference; node
/// encoding is private to libtorch.
///
/// Minimum compatible version: PyTorch 2.16.
/// Build time minimum version: PyTorch 2.16.
///
/// Use maybe_as_int() to retrieve a concrete value without adding a guard.
/// Use guard_int(__FILE__, __LINE__) to explicitly materialize a symbolic
/// value. raw_word() returns raw encoded bits borrowing the owned reference,
/// not an integer value. release() transfers ownership of the encoded word to
/// the caller.
///
/// Box with from(sym), not from(sym.raw_word()): boxing borrowed bits as an
/// integer does not acquire a reference. SymInt(other.raw_word()) also
/// interprets the word as a numeric input, not as an existing node. Copy other
/// to share ownership, or use reclaim() only for a word whose reference has
/// been transferred to you.
class SymInt {
 public:
  /// Constructs inline zero, with no reference to own.
  SymInt() = default;

  /// Treats value as a numeric integer, not an encoded pointer word.
  /// Owns a new constant node below -2^62; otherwise stores the value inline.
  /* implicit */ SymInt(int64_t value) : data_(value) {
    if (is_heap_allocated()) {
      STABLE_TORCH_ERROR_CODE_CHECK(torch_symint_from_int(value, &data_));
    }
  }

  /// Shares other's node, acquiring another reference if heap allocated.
  SymInt(const SymInt& other) : data_(other.data_) {
    if (is_heap_allocated()) {
      STABLE_TORCH_ERROR_CODE_CHECK(torch_incref_symint(data_));
    }
  }

  /// Transfers ownership without incref and leaves other as inline zero.
  SymInt(SymInt&& other) noexcept : data_(other.release()) {}

  /// Copies other, acquiring its reference and releasing the previous one.
  SymInt& operator=(const SymInt& other) {
    SymInt copy(other);
    std::swap(data_, copy.data_);
    return *this;
  }

  /// Transfers ownership from other, releasing any displaced reference.
  SymInt& operator=(SymInt&& other) noexcept {
    SymInt moved(std::move(other));
    std::swap(data_, moved.data_);
    return *this;
  }

  /// Releases the owned reference, if any.
  ~SymInt() {
    if (is_heap_allocated()) {
      // Destructors must not throw; ignore the error code.
      (void)torch_decref_symint(data_);
    }
  }

  /// Returns the integer if known without adding a guard, or std::nullopt
  /// otherwise. A runtime hint alone does not make a symbolic value concrete.
  std::optional<int64_t> maybe_as_int() const {
    if (!is_heap_allocated()) {
      return data_;
    }
    int64_t value = 0;
    bool has_value = false;
    STABLE_TORCH_ERROR_CODE_CHECK(
        torch_symint_maybe_as_int(data_, &value, &has_value));
    if (has_value) {
      return value;
    }
    return std::nullopt;
  }

  /// Returns the concrete value, guarding a symbolic value if possible and
  /// throwing otherwise. Pass `__FILE__` and `__LINE__` for guard diagnostics.
  int64_t guard_int(const char* file, int64_t line) const {
    if (!is_heap_allocated()) {
      return data_;
    }
    int64_t value;
    STABLE_TORCH_ERROR_CODE_CHECK(
        torch_symint_guard_int(data_, file, line, &value));
    return value;
  }

  /// Borrows the word; copying it does not acquire another reference.
  int64_t raw_word() const {
    return data_;
  }

  /// Returns the encoded word and resets this value to zero.
  /// If the word owns a heap reference, adopt it with reclaim() or release it
  /// with torch_decref_symint(); discarding the word leaks that reference.
  [[nodiscard]] int64_t release() {
    return std::exchange(data_, 0);
  }

  /// Adopts word without incref; the caller gives up its reference.
  /// Use the copy constructor to share another SymInt's reference.
  static SymInt reclaim(int64_t word) {
    SymInt result;
    result.data_ = word;
    return result;
  }

 private:
  bool is_heap_allocated() const {
    return data_ < -(INT64_C(1) << 62);
  }

  int64_t data_ = 0;
};

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0

HIDDEN_NAMESPACE_END(torch, stable)
